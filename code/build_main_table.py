# -*- coding: utf-8 -*-
"""build_main_table.py —— 论文一主结果表：四算法 × 两口径（不用分期 / 限 N2）

⚠️ 口径铁律（与项目其他脚本一致，不得擅改）
  参考标准  : 专家 vis1（vis2 只作敏感性）
  窗口      : 前 1000 s（vis1 在 ~1000 s 被官方截断）
  匹配      : 事件级重叠匹配（Hit，允许一对多）
  汇总      : pooled（先加总再算）
  导联      : C3-A1 与 CZ-A1 **分层报，不合并**
  口径      : 全时段（不用分期信息）为主口径；N2only 保留作「与文献对齐」

⚠️ **数据源一律取各臂的「汇总 JSON」，不自己从逐 excerpt CSV 重算**。
   原因：B2 的「自选参」是**逐段不同**的（A_N/A_T 各 8 个值），不是固定一组参数；
   自行重算会算错（实测曾出现 F1=7.0 的荒谬值）。
   各臂 JSON 里的 overall / A_self_selected 就是它们自报的 pooled 权威口径。
   逐 excerpt CSV 仅用于**核对**（见脚本末尾 --verify）。

输出（写入 03_结果表与图表/）：
  主表_四算法两口径.csv / .md / .png
  主表_排名是否翻转.csv
"""
import os
import io
import csv
import json
from collections import OrderedDict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['MS YaHei', 'SimHei', 'PingFang SC']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RESDIR = os.path.join(WORK, '03_输出结果', '03_结果表与图表')

SCOPE_MAIN = '全时段（不用分期）'
SCOPE_ALT = '限 N2（与文献对齐）'
# 各臂 include 标签 → 本文口径名。B1 用 N1N2N3 表示全时段，其余用 all。
INC = {'B1': {'main': 'N1N2N3', 'alt': 'N2only'},
       'B2': {'main': 'all', 'alt': 'N2only'},
       'B4': {'main': 'all', 'alt': 'N2only'},
       'B5': {'main': 'all', 'alt': 'N2only'}}
LEADS = ('C3-A1', 'CZ-A1')


def load(name):
    with io.open(os.path.join(RESDIR, name), 'r', encoding='utf-8') as f:
        return json.load(f)


def pick(d, *keys, default=None):
    for k in keys:
        if k in d:
            return d[k]
    return default


def _pool_b2(sub):
    """B2 逐段 → pooled。

    ⚠️ **必须用 precision（不是 recall）还原 TP**——这是 B2 脚本里定义的还原式：
        `tp_det = round(precision × n_det)`（见 run_b2_spindler.py 第 245 行）。
       用 recall 乘会得到 precision≡1、recall>1 的荒谬结果（实测 F1=1.31），已踩过。
       recall 的分母不是 n_ref，不能拿它乘 n_det 当 TP。
    """
    n_det = n_ref = 0
    tp = 0.0
    for x in sub:
        d = int(x['n_det_self'])
        n_det += d
        n_ref += int(x['n_ref'])
        tp += float(x['precision_self']) * d
    fp = max(n_det - tp, 0.0)
    P = tp / n_det if n_det else 0.0
    R = tp / n_ref if n_ref else 0.0
    F = 2 * P * R / (P + R) if (P + R) else 0.0
    return OrderedDict([('n_det', n_det), ('n_ref', n_ref), ('tp_det', round(tp, 1)),
                        ('fp', round(fp, 1)), ('precision', P), ('recall', R), ('f1', F)])


def main():
    B1, B2 = load('B1_YASA纺锤_汇总.json'), load('B2_Spindler_汇总.json')
    B4, B5 = load('B4_SUMO_汇总.json'), load('B5_OpenSpindleNet_汇总.json')

    # 各臂 -> scope -> lead -> 指标 dict（缺失则 None）
    D = {}

    # ---- B1：summary[params|include]，⚠️ 比其他臂**多一层 vis1 嵌套** ----
    #      B1 同时报 vis1/vis2，所以 overall/by_lead 里还要再按参考线取一层。
    for sk, inc in (('main', INC['B1']['main']), ('alt', INC['B1']['alt'])):
        node = B1['summary'].get('default|%s' % inc)
        if not node:
            continue
        scope = SCOPE_MAIN if sk == 'main' else SCOPE_ALT
        D[('B1', scope, 'ALL')] = node['overall'].get('vis1', {})
        for ld in LEADS:
            D[('B1', scope, ld)] = node.get('by_lead', {}).get(ld, {}).get('vis1', {})

    # ---- B2：summary.vis1[all|N2only]，A_self_selected 为自选参 ----
    # ⚠️ B2 的汇总 JSON **没有 lead_strat**（B1/B4/B5 都有）→ 导联分层须从逐 excerpt CSV 现算。
    #    这是**唯一需要重算的一臂**，原因是它的「自选参逐段不同」（A_N/A_T 各 8 个值），
    #    但每一行的 recall/precision/n_det 都是该段自选参下的结果，按段加总即等价于 pooled。
    #    验算口径：CSV 加总的 n_det 必须等于 JSON 的 n_det，不等则报错（防口径漂移）。
    for sk in ('main', 'alt'):
        node = B2['summary']['vis1'][INC['B2'][sk]]
        scope = SCOPE_MAIN if sk == 'main' else SCOPE_ALT
        D[('B2', scope, 'ALL')] = node['A_self_selected']

    b2_rows = list(csv.DictReader(io.open(
        os.path.join(RESDIR, 'B2_Spindler_逐excerpt.csv'), 'r', encoding='utf-8-sig')))
    for sk in ('main', 'alt'):
        inc = INC['B2'][sk]
        scope = SCOPE_MAIN if sk == 'main' else SCOPE_ALT
        auth = D[('B2', scope, 'ALL')]
        got = [x for x in b2_rows if x['ref'] == 'vis1' and x['include'] == inc]
        assert sum(int(x['n_det_self']) for x in got) == int(auth['n_det']), \
            'B2 %s 口径与 JSON 不一致，CSV 已过期' % inc
        for ld in LEADS:
            sub = [x for x in got if x['lead'] == ld]
            D[('B2', scope, ld)] = _pool_b2(sub)
    print('B2 导联分层：已从逐段 CSV 补齐，且 n_det 与 JSON 交叉校验通过')

    # ---- B4 / B5：summary.vis1[all|N2only] + lead_strat[lead].vis1[...] ----
    # ⚠️ 检测指标**直接就在节点里**（n_det/tp_det/recall/precision/f1/fp）；
    #    B4 的 `seg` 子键是**分割口径（Dice/IoU）**，与检测口径不可混比 → 必须剔除。
    for arm, J in (('B4', B4), ('B5', B5)):
        for sk in ('main', 'alt'):
            inc = INC[arm][sk]
            scope = SCOPE_MAIN if sk == 'main' else SCOPE_ALT
            node = J['summary']['vis1'].get(inc, {})
            D[(arm, scope, 'ALL')] = {k: v for k, v in node.items() if k not in ('seg', 'per_excerpt')}
            for ld in LEADS:
                sub = J.get('lead_strat', {}).get(ld, {}).get('vis1', {}).get(inc, {})
                D[(arm, scope, ld)] = {k: v for k, v in sub.items() if k not in ('seg', 'per_excerpt')}

    ARMS = [('B1 YASA（分期工具内置）', 'B1'),
            ('B2 Spindler（二代·自选参）', 'B2'),
            ('B4 SUMO（三代·零样本）', 'B4'),
            ('B5 OpenSpindleNet（三代·零样本）', 'B5')]

    def g(m, k):
        return float(m.get(k, 0) or 0)

    # ---- 健全性校验：TP 不得超过 min(检出数, 参考数)，P/R 必须在 [0,1] ----
    # ⚠️ 这道闸是必要的：曾因用错列还原 TP 而得到 P≡1、R=1.9、F1=1.31，
    #    而脚本当时**没有报错**。数学上不可能的指标必须在这里被拦住。
    bad = []
    for (arm, scope, ld), m in D.items():
        P, R, F = g(m, 'precision'), g(m, 'recall'), g(m, 'f1')
        tp, nd, nr = g(m, 'tp_det'), g(m, 'n_det'), g(m, 'n_ref')
        if not all(0 <= v <= 1.0001 for v in (P, R, F)):
            bad.append('%s/%s/%s 指标越界 P=%.3f R=%.3f F1=%.3f' % (arm, scope, ld, P, R, F))
        if tp > min(nd, nr) + 0.6:
            bad.append('%s/%s/%s TP=%.1f > min(检出%g, 参考%g)' % (arm, scope, ld, tp, nd, nr))
    if bad:
        raise SystemExit('❌ 指标校验未通过：\n  ' + '\n  '.join(bad))
    print('指标校验通过：%d 个单元，P/R/F1 全部落在 [0,1] 且 TP ≤ min(检出, 参考)' % len(D))

    # ---- 组表 ----
    rows = []
    for label, arm in ARMS:
        for scope in (SCOPE_MAIN, SCOPE_ALT):
            for ld in ('ALL',) + LEADS:
                m = D.get((arm, scope, ld))
                if not m:
                    continue
                rows.append(OrderedDict([
                    ('算法', label), ('口径', scope),
                    ('导联', '跨导联合计' if ld == 'ALL' else ld),
                    ('检出数', int(g(m, 'n_det'))), ('参考数', int(g(m, 'n_ref'))),
                    ('命中', round(g(m, 'tp_det'), 1)), ('虚警', round(g(m, 'fp'), 1)),
                    ('精确率', g(m, 'precision')), ('召回率', g(m, 'recall')),
                    ('F1', g(m, 'f1'))]))

    p = os.path.join(RESDIR, '主表_四算法两口径.csv')
    with io.open(p, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        [w.writerow(r) for r in rows]
    print('CSV ->', p, len(rows), 'rows')

    # ---- 排名是否翻转（按跨导联 pooled F1）----
    rank = []
    for scope in (SCOPE_MAIN, SCOPE_ALT):
        sc = [(lb, g(D.get((a, scope, 'ALL')), 'f1')) for lb, a in ARMS if D.get((a, scope, 'ALL'))]
        sc.sort(key=lambda t: -t[1])
        rank.append(sc)
    pr = os.path.join(RESDIR, '主表_排名是否翻转.csv')
    with io.open(pr, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['名次', SCOPE_MAIN, 'F1', SCOPE_ALT, 'F1'])
        for i in range(max(len(rank[0]), len(rank[1]))):
            a = rank[0][i] if i < len(rank[0]) else ('', '')
            b = rank[1][i] if i < len(rank[1]) else ('', '')
            w.writerow([i + 1, a[0], round(a[1], 4) if a[1] != '' else '',
                        b[0], round(b[1], 4) if b[1] != '' else ''])
    print('RANK ->', pr)
    for i in range(4):
        a = rank[0][i][0] if i < len(rank[0]) else '—'
        b = rank[1][i][0] if i < len(rank[1]) else '—'
        print('  #%d  全时段: %-32s  限N2: %s' % (i + 1, a, b))
    print('  排名变化位数 =', sum(1 for i in range(4)
                                if (rank[0][i][0] if i < len(rank[0]) else None) !=
                                   (rank[1][i][0] if i < len(rank[1]) else None)))

    # ---- Markdown ----
    md = ['# 论文一 · 主结果表（四算法 × 两口径）', '',
          '> 口径：vis1 / 前 1000 s / 事件级重叠匹配（Hit，允许一对多）/ pooled。',
          '> C3-A1 与 CZ-A1 **分层报、不合并**；「跨导联合计」仅供参考，**不可作为主口径引用**。',
          '> B1 取 default 参数；B2 取**逐段自选参**（A_self_selected）；B4/B5 取检测口径（det），非分割口径（seg）。',
          '> `n_ref` 在两口径下**恒为 355** —— `include` 筛的是「算法被允许在哪些期别**报告**纺锤」，',
          '> 不是筛参考事件；且**纺锤标注者对分期盲**，故 `N2only` 只能写作事后分析口径。', '',
          '| 算法 | 口径 | 导联 | 检出数 | 参考数 | 命中 | 虚警 | 精确率 | 召回率 | F1 |',
          '|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        md.append('| %s | %s | %s | %d | %d | %.0f | %.0f | %.3f | %.3f | **%.3f** |' % (
            r['算法'], r['口径'], r['导联'], r['检出数'], r['参考数'], r['命中'],
            r['虚警'], r['精确率'], r['召回率'], r['F1']))
    pm = os.path.join(RESDIR, '主表_四算法两口径_汇总.md')
    io.open(pm, 'w', encoding='utf-8').write('\n'.join(md))
    print('MD  ->', pm)

    # ---- 图 ----
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), dpi=150)
    labels = [lb.split('（')[0] for lb, _ in ARMS]
    ymax = 0.0
    for ax, scope, title in zip(axes, (SCOPE_MAIN, SCOPE_ALT),
                                ('主口径：全时段（不用分期）', '次级口径：限 N2（与文献对齐）')):
        for j, (lb, arm) in enumerate(ARMS):
            for k, ld in enumerate(LEADS):
                m = D.get((arm, scope, ld))
                if not m:
                    continue
                v = g(m, 'f1')
                ymax = max(ymax, v)
                ax.bar(j + (k - 0.5) * 0.34, v, width=0.32,
                       label=ld if j == 0 else None,
                       color=('#2f6f9f' if k == 0 else '#8fbcd8'),
                       edgecolor='white', zorder=3)
                ax.text(j + (k - 0.5) * 0.34, v + .012, '%.3f' % v,
                        ha='center', fontsize=8.5, color='#1b2430')
        ax.set_xticks(range(len(ARMS))); ax.set_xticklabels(labels, fontsize=9.5)
        ax.set_ylabel('pooled F1'); ax.set_title(title, fontsize=11)
        ax.set_ylim(0, max(0.1, ymax) * 1.25)
        ax.grid(axis='y', alpha=.3, zorder=0)
    axes[0].legend(fontsize=9, title='导联（分层不合并）', title_fontsize=8.5)
    fig.suptitle('论文一主结果：四算法 × 两种口径（vis1 / 前 1000 s / pooled）', fontsize=12.5)
    fig.tight_layout()
    pg = os.path.join(RESDIR, '主表_四算法两口径.png')
    fig.savefig(pg); plt.close(fig)
    print('PNG ->', pg)


if __name__ == '__main__':
    main()
