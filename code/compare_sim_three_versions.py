# -*- coding: utf-8 -*-
"""compare_sim_three_versions.py —— 三版本对照：原版仿真 / 生理版仿真 / 真实臂

## 三列分别是什么
1. **原版仿真**（`SIM_汇总.json`）：慢波连续铺满 46.9 个/min、幅度均值 75 μV —— 慢波主导背景
2. **生理版仿真**（`PHYSIO_SIM_汇总.json`）：慢波 0.7 个/min、幅度均值 45 μV —— 与真实 N2 对齐
3. **真实臂**（`主表_四算法两口径.csv`，跨导联合计 / 全时段）：DREAMS vis1 前 1000 s

两版仿真共用**同一批 400 个注入纺锤**（纺锤掩码逐点一致，构建时已断言），
唯一变量是慢波，故两版之间的任何差异都可归因于背景生理性。

## ⚠️ 三列**不能比绝对值**
· 仿真臂的参考是 400 个参数化合成纺锤（高信噪比、起止清晰）
· 真实臂的参考是专家标注（含低幅、边界模糊事件）
→ 仿真臂的 F1 系统性偏高是**参考本身的差异**，不是算法更好。
本图只用于比较**排序**与**相对结构**，图内也标注这一点。
"""
import os
import io
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')

plt.rcParams['font.sans-serif'] = ['MS YaHei', 'SimHei', 'PingFang SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

ARMS = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']
CN = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler', 'B4_SUMO': 'SUMO',
      'B5_OSPN': 'OpenSpindleNet'}
KEY = {'B1_YASA': 'B1', 'B2_Spindler': 'B2', 'B4_SUMO': 'B4', 'B5_OSPN': 'B5'}
COL = {'orig': '#B0483C', 'physio': '#2E86AB', 'real': '#4A4A4A'}
LBL = {'orig': '原版仿真（慢波 46.9/min）',
       'physio': '生理版仿真（慢波 0.7/min）',
       'real': '真实臂（DREAMS vis1）'}


def load_ver(path):
    d = json.load(io.open(path, encoding='utf-8'))
    out = {}
    for a in ARMS:
        s = d.get(a)
        if s is None:
            continue
        out[a] = dict(f1=float(s['f1']), prec=float(s['precision']),
                      rec=float(s['recall']), n_det=int(s['n_det']),
                      n_ref=int(s['n_ref']))
    return out


def load_real():
    p = os.path.join(RES, '主表_四算法两口径.csv')
    d = pd.read_csv(p, encoding='utf-8-sig')
    d = d[(d['口径'] == '全时段（不用分期）') & (d['导联'] == '跨导联合计')]
    out = {}
    for a in ARMS:
        row = d[d['算法'].astype(str).str.startswith(KEY[a])]
        if not len(row):
            continue
        r = row.iloc[0]
        out[a] = dict(f1=float(r['F1']), prec=float(r['精确率']),
                      rec=float(r['召回率']), n_det=int(r['检出数']),
                      n_ref=int(r['参考数']))
    return out


def main():
    ver = {}
    p1 = os.path.join(RES, 'SIM_汇总.json')
    p2 = os.path.join(RES, 'PHYSIO_SIM_汇总.json')
    ver['orig'] = load_ver(p1)
    if not os.path.exists(p2):
        raise SystemExit('缺少 %s —— 先跑 SIM_MODEL=physio run_sim_eval.py' % p2)
    ver['physio'] = load_ver(p2)
    ver['real'] = load_real()

    # ── 对照表 ──────────────────────────────────────────────
    rows = []
    for a in ARMS:
        for k in ['orig', 'physio', 'real']:
            if a not in ver[k]:
                continue
            s = ver[k][a]
            rows.append(dict(arm=a, arm_cn=CN[a], version=k, version_cn=LBL[k],
                             f1=round(s['f1'], 4), prec=round(s['prec'], 4),
                             rec=round(s['rec'], 4), n_det=s['n_det'],
                             n_ref=s['n_ref']))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, 'SIM_三版本对照.csv'), index=False, encoding='utf-8-sig')

    lines = ['# 仿真臂两版本 vs 真实臂（只比排序，不比绝对值）', '',
             '| 算法 | 原版仿真 F1 | 生理版仿真 F1 | 真实臂 F1 |',
             '|---|---|---|---|']
    for a in ARMS:
        lines.append('| %s | %.3f | %.3f | %.3f |'
                     % (CN[a], ver['orig'][a]['f1'], ver['physio'][a]['f1'],
                        ver['real'][a]['f1']))
    # 排名
    def rank(v):
        return {a: r + 1 for r, a in enumerate(
            sorted(v, key=lambda z: -v[z]['f1']))}

    lines += ['', '| 算法 | 原版仿真排名 | 生理版仿真排名 | 真实臂排名 |', '|---|---|---|---|']
    rk = {k: rank(ver[k]) for k in ver}
    for a in ARMS:
        lines.append('| %s | %d | %d | %d |'
                     % (CN[a], rk['orig'][a], rk['physio'][a], rk['real'][a]))
    same_o = all(rk['orig'][a] == rk['real'][a] for a in ARMS)
    same_p = all(rk['physio'][a] == rk['real'][a] for a in ARMS)
    lines += ['', '- 原版仿真排序与真实臂一致：**%s**' % ('是' if same_o else '否'),
              '- 生理版仿真排序与真实臂一致：**%s**' % ('是' if same_p else '否')]
    md = '\n'.join(lines)
    io.open(os.path.join(RES, 'SIM_三版本对照.md'), 'w', encoding='utf-8').write(md)
    print(md)

    # ── 图：1×2 ─────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.6))

    w = 0.26
    xs = np.arange(len(ARMS))
    for i, k in enumerate(['orig', 'physio', 'real']):
        vals = [ver[k][a]['f1'] for a in ARMS]
        ax1.bar(xs + (i - 1) * w, vals, width=w, color=COL[k], label=LBL[k],
                edgecolor='white', linewidth=.6)
        for x, v in zip(xs + (i - 1) * w, vals):
            ax1.text(x, v + 0.012, '%.3f' % v, ha='center', va='bottom', fontsize=8)
    ax1.set_xticks(xs); ax1.set_xticklabels([CN[a] for a in ARMS])
    ax1.set_ylabel('F1')
    ax1.set_ylim(0, 1.26)
    # ⚠️ 图例占轴顶后标题会被压住，故用 pad 把标题再抬高（实测过 1.02 处必撞）
    ax1.set_title('(a) 三版本 F1（绝对值不可比，看排序）', fontsize=12, pad=30)
    ax1.grid(alpha=.25, ls=':', axis='y')
    # ⚠️ 图例放右上会压住 SUMO 的 0.900 标签（已实测），故抬到轴顶并留出 y 空间
    ax1.legend(fontsize=8.5, ncol=3, loc='upper center',
               bbox_to_anchor=(0.5, 1.02), frameon=False, columnspacing=1.2,
               handlelength=1.5)

    for a in ARMS:
        ys = [rk['orig'][a], rk['physio'][a], rk['real'][a]]
        ax2.plot([0, 1, 2], ys, marker='o', ms=9,
                 lw=3.2 if a == 'B4_SUMO' else 1.8,
                 color='#C0392B' if a == 'B4_SUMO' else '#8FA6B2',
                 zorder=3 if a == 'B4_SUMO' else 2)
        ax2.annotate(CN[a], (2.05, ys[2]), fontsize=9.5, va='center',
                     color='#C0392B' if a == 'B4_SUMO' else '#4A4A4A',
                     fontweight='bold' if a == 'B4_SUMO' else 'normal')
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(['原版仿真\n慢波 46.9/min', '生理版仿真\n慢波 0.7/min', '真实臂'])
    ax2.set_yticks([1, 2, 3, 4])
    ax2.set_yticklabels(['第 1', '第 2', '第 3', '第 4'])
    ax2.invert_yaxis()
    ax2.set_xlim(-0.25, 2.75)
    ax2.set_ylabel('排名（1 = 最好）')
    ax2.set_title('(b) 排名迁移：SUMO 从第 %d 回到第 %d'
                  % (rk['orig']['B4_SUMO'], rk['real']['B4_SUMO']), fontsize=12, pad=30)
    ax2.grid(alpha=.25, ls=':', axis='y')

    fig.subplots_adjust(left=0.07, right=0.93, top=0.88, bottom=0.14, wspace=0.28)
    p = os.path.join(RES, 'SIM_三版本对照.png')
    fig.savefig(p, dpi=170)
    plt.close(fig)
    print('\n图 -> %s' % p)


if __name__ == '__main__':
    main()
