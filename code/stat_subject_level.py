# -*- coding: utf-8 -*-
# stat_subject_level.py —— P0-A：受试者层面统计（回应「审稿人最可能一击致命的点」）
#
# 为什么必须做：
#   主表现有的统计（STAT_主结果统计支撑.md）以「段」为配对单位，n=8。
#   但 DREAMS 的 8 段来自 **8 个不同受试者**（已用 EDF patient_id 中的出生日期+记录号核实，
#   8 组标识两两不同），所以段 = 受试者，事件嵌套于受试者。
#   审稿人会问：「0.654 与 0.586 的差距，是算法差异还是这 8 位受试者的偶然组合？」
#   → 必须给出受试者层面的分布、配对检验、效应量与置信区间。
#
# 口径（写死，与 `主表_四算法两口径.csv` 的「全时段」行一致）：
#   参考 = vis1；Spindler 用 f1_self（自选参，非 oracle）；window = 0-1000；YASA 用 default
#   ⚠️ `include` 列是「**允许报纺锤的期别**」，不是「参考筛选」，且各臂取值不同：
#      YASA 表只有 N1N2N3/N2only，其余三臂只有 all/N2only。
#      主表「全时段」行对应 YASA=N1N2N3、其余=all。**不能统一取 N2only**，
#      否则 n_ref 从 355 变成 400，与主表口径不符（已实测：取 N2only 时四臂数值整体偏移）。
#   硬校验：受试者级中位数必须精确等于 0.470/0.612/0.654/0.587，否则口径错了。
#
# 统计方法：
#   - 描述：受试者级 F1 中位数 + IQR + 范围；bootstrap 95% CI
#   - 推断：Wilcoxon 符号秩（精确，n=8）+ 配对 bootstrap CI of ΔF1
#   - 多重比较：6 次两两比较 → Holm–Bonferroni
#   - 效应量：Cohen's d（配对版，dz）+ 秩双列相关 r = Z/sqrt(N)
#
# 关键词区分（写进论文用词铁律）：
#   「段级」与「受试者级」在此处**数值相同但含义不同**——因为 1 段 = 1 人。
#   若将来 MASS-SS2 到位（19 人 × 多段），两者会分离，届时必须分开报。
import os
import io
import json
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
DAT = os.path.join(WORK, '01_数据集', 'dreams', 'extracted')

ARMS = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']
CN = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler',
      'B4_SUMO': 'SUMO', 'B5_OSPN': 'OSPN'}
FILES = {'B1_YASA': 'B1_YASA纺锤_逐excerpt.csv',
         'B2_Spindler': 'B2_Spindler_逐excerpt.csv',
         'B4_SUMO': 'B4_SUMO_逐excerpt.csv',
         'B5_OSPN': 'B5_OpenSpindleNet_逐excerpt.csv'}
# ⚠️ Spindler 表同时含 f1_self / f1_oracle / f1_grid_*；主表口径 = 自选参 → 必须显式指定
F1_COL = {'B1_YASA': 'f1', 'B2_Spindler': 'f1_self',
          'B4_SUMO': 'f1', 'B5_OSPN': 'f1'}

INCLUDE = {'B1_YASA': 'N1N2N3', 'B2_Spindler': 'all',
           'B4_SUMO': 'all', 'B5_OSPN': 'all'}   # 见文件头：各臂取值不同，= 主表「全时段」
REF = 'vis1'
N_BOOT, SEED = 10000, 20261105
# 主表「全时段」口径下的受试者级中位数 —— 用来硬校验口径是否选对
EXPECT_MEDIAN = {'B1_YASA': 0.470, 'B2_Spindler': 0.612,
                 'B4_SUMO': 0.654, 'B5_OSPN': 0.587}


# ── 受试者标识：从 excerpt EDF 的 patient_id 提取（出生日期 + 记录号）──
def subject_ids():
    """返回 {excerpt:int -> 受试者键}，并用 EDF 头部做硬校验。
    为什么不用文件名：excerptN 是匿名编号，无法判断是否同源。
    EDF patient_id 字段形如 'DatabaseSpindles, excerpt3, man - 28/03/1957 - 2003-1085-508/1'，
    其中「出生日期 + 记录号」是受试者唯一标识。"""
    import re
    import edf_lib as E
    out, raw = {}, {}
    for i in range(1, 9):
        p = os.path.join(DAT, 'spindles', 'excerpt%d.edf' % i)
        h = E.read_header(p)
        pid = h.get('patient_id', '') or ''
        m = re.search(r'(\d{2}/\d{2}/\d{4})\s*-\s*(.+)$', pid)
        if not m:
            raise RuntimeError('excerpt%d 无法解析 patient_id: %r' % (i, pid))
        key = (m.group(1), m.group(2).strip())
        out[i] = key
        raw[i] = pid
    # 硬校验：8 段必须是 8 个不同受试者（否则「受试者级」= 「段级」的前提不成立）
    n_uniq = len(set(out.values()))
    assert n_uniq == 8, '受试者数 %d != 8，受试者级统计口径需重新设计' % n_uniq
    return out, raw


def load():
    """读四臂逐段 F1，统一到主表「全时段 + vis1」口径，返回 受试者 × 算法 的宽表。"""
    frames = []
    for a in ARMS:
        d = pd.read_csv(os.path.join(RES, FILES[a]), encoding='utf-8-sig')
        d = d[(d['include'].astype(str) == INCLUDE[a]) & (d['ref'].astype(str) == REF)].copy()
        if 'window_s' in d.columns:
            d = d[d['window_s'].astype(str).str.replace(' ', '') == '0-1000']
        if 'params' in d.columns:      # YASA 多一个 params 维度（default/loose/widefreq），主表用 default
            d = d[d['params'].astype(str) == 'default']
        d['excerpt'] = d['excerpt'].astype(str)
        assert len(d) == 8, '%s 在 %s/%s 下有 %d 行（应为 8）——口径筛错' % (
            a, INCLUDE[a], REF, len(d))
        assert d['excerpt'].is_unique, '%s 同一 excerpt 有多行' % a
        frames.append(d[['excerpt', 'lead', F1_COL[a]]].rename(columns={F1_COL[a]: a}))
    m = frames[0]
    for f in frames[1:]:
        m = m.merge(f.drop(columns='lead'), on='excerpt', how='inner')
    assert len(m) == 8, '合并后 %d 行' % m.shape[0]
    m = m.sort_values('excerpt').reset_index(drop=True)
    # ⭐ 口径硬校验：中位数与主表一致，否则后面所有统计都是废的
    for a in ARMS:
        got = float(np.median(m[a]))
        assert abs(got - EXPECT_MEDIAN[a]) < 1.5e-3, (
            '%s 中位数 %.4f 与主表 %.3f 不符 → include/ref/window 口径选错'
            % (a, got, EXPECT_MEDIAN[a]))
    return m


def boot_ci(x, n_boot=N_BOOT, seed=SEED, stat=np.median):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    bs = np.array([stat(rng.choice(x, size=len(x), replace=True)) for _ in range(n_boot)])
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def cohen_dz(x, y):
    """配对 Cohen's d（dz）= mean(diff) / sd(diff)；n<10 时需注明不稳定。"""
    d = np.asarray(x, float) - np.asarray(y, float)
    sd = d.std(ddof=1)
    return float(d.mean() / sd) if sd > 0 else float('nan')


def holm(pvals):
    """Holm–Bonferroni 校正，返回与输入同序的校正后 p。"""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    out = np.empty(m)
    prev = 0.0
    for k, i in enumerate(order):
        val = min(1.0, (m - k) * p[i])
        prev = max(prev, val)
        out[i] = prev
    return out


def wilcoxon_exact(x, y):
    """精确 Wilcoxon 符号秩。n=8 时 scipy 用精确分布（n<=25 自动 exact）。"""
    try:
        r = stats.wilcoxon(x, y, alternative='two-sided', method='exact')
        z = stats.norm.isf(r.pvalue / 2) if 0 < r.pvalue < 1 else float('nan')
        r_rbc = abs(z) / np.sqrt(len(x)) if np.isfinite(z) else float('nan')
        return float(r.pvalue), r_rbc
    except Exception:
        return float('nan'), float('nan')


def main():
    subj, raw = subject_ids()
    m = load()
    lines = []
    A = lines.append

    A('# 受试者层面统计（P0-A）')
    A('')
    A('> 口径：**vis1 参考 + 全时段（与主表「全时段」行一致）**，Spindler 取自选参（f1_self）。'
      '受试者级中位数已与主表逐臂核对（0.470 / 0.612 / 0.654 / 0.587）。')
    A('> 前提已核实：DREAMS 8 个 excerpt 来自 **8 个不同受试者**（EDF `patient_id` 中的'
      '「出生日期 + 记录号」两两不同），故本表中 **1 段 = 1 人**。')
    A('')

    # ── 0. 受试者溯源（审稿人可复核） ──
    A('## 0. 受试者溯源')
    A('')
    A('| excerpt | 导联 | 出生日期 | 记录号 | F1(YASA) | F1(Spindler) | F1(SUMO) | F1(OSPN) |')
    A('| --- | --- | --- | --- | --- | --- | --- | --- |')
    leads = pd.read_csv(os.path.join(RES, FILES['B4_SUMO']), encoding='utf-8-sig')
    leads = leads[(leads['include'] == INCLUDE['B4_SUMO']) & (leads['ref'] == REF)]
    leads['excerpt'] = leads['excerpt'].astype(str)
    leads = leads.set_index('excerpt')['lead']
    for _, r in m.iterrows():
        e = int(r['excerpt'])
        lk = str(r['excerpt'])
        A('| %d | %s | %s | %s | %.3f | %.3f | %.3f | %.3f |'
          % (e, leads[lk], subj[e][0], subj[e][1],
             r['B1_YASA'], r['B2_Spindler'], r['B4_SUMO'], r['B5_OSPN']))
    A('')

    # ── 1. 受试者级分布 ──
    A('## 1. 受试者级 F1 分布（n = 8 人）')
    A('')
    A('| 算法 | 中位数 | IQR | 最小–最大 | 均值 | 中位数 95%% CI（bootstrap, B=%d） |' % N_BOOT)
    A('| --- | --- | --- | --- | --- | --- |')
    desc = {}
    for a in ARMS:
        x = m[a].values
        q1, q3 = np.percentile(x, [25, 75])
        lo, hi = boot_ci(x)
        desc[a] = dict(median=float(np.median(x)), q1=float(q1), q3=float(q3),
                       min=float(x.min()), max=float(x.max()), mean=float(x.mean()),
                       ci_lo=lo, ci_hi=hi)
        A('| %s | %.3f | %.3f | %.3f–%.3f | %.3f | %.3f–%.3f |'
          % (CN[a], desc[a]['median'], q3 - q1, x.min(), x.max(),
             x.mean(), lo, hi))
    A('')

    # ── 2. 两两配对比较 ──
    A('## 2. 两两配对比较（受试者内，Wilcoxon 符号秩 + Holm）')
    A('')
    A('ΔF1 = 前者 − 后者（**同一受试者**内配对）。负值表示前者更差。')
    A('')
    A('| 比较 | 中位 ΔF1 | 配对 bootstrap 95% CI | Cohen\'s dz | 秩双列 r | 原始 p | Holm p | 结论 |')
    A('| --- | --- | --- | --- | --- | --- | --- | --- |')
    pairs, rows = [], []
    for i in range(len(ARMS)):
        for j in range(i + 1, len(ARMS)):
            pair = (ARMS[i], ARMS[j])
            pairs.append(pair)
            x, y = m[pair[0]].values, m[pair[1]].values
            d = x - y
            rng = np.random.default_rng(SEED)
            bs = np.array([np.median(rng.choice(d, len(d), replace=True)) for _ in range(N_BOOT)])
            ci = (np.percentile(bs, 2.5), np.percentile(bs, 97.5))
            p, rbc = wilcoxon_exact(x, y)
            rows.append(dict(a=pair[0], b=pair[1], med=float(np.median(d)),
                             lo=float(ci[0]), hi=float(ci[1]),
                             dz=cohen_dz(x, y), rbc=rbc, p=p))
    ph = holm([r['p'] for r in rows])
    for r, p_adj in zip(rows, ph):
        sig = '显著' if p_adj < 0.05 else '不显著'
        A('| %s − %s | %+.3f | %+.3f ~ %+.3f | %+.2f | %.2f | %.4f | %.4f | %s |'
          % (CN[r['a']], CN[r['b']], r['med'], r['lo'], r['hi'],
             r['dz'], r['rbc'], r['p'], p_adj, sig))
        r['p_holm'] = float(p_adj)
        r['sig'] = bool(p_adj < 0.05)
    A('')

    # ── 3. 排名稳定性 ──
    # ⚠️ 坑：m['excerpt'] 是从 CSV 读入后被 astype(str) 过的，与 int 比较永不相等
    #        → `m[m['excerpt'] != drop]` 会返回全表，8 行结果完全一样（已踩过）。
    #        正确做法：转成 int 再比。
    ex_ids = m['excerpt'].astype(int).values
    A('## 3. 排名稳定性（留一受试者）')
    A('')
    A('每次剔除 1 位受试者后重算受试者级中位数与排名，检查冠军是否依赖单一受试者。')
    A('')
    A('| 剔除的 excerpt | SUMO | Spindler | OSPN | YASA | 冠军 | 与全体是否同冠 |')
    A('| --- | --- | --- | --- | --- | --- | --- |')
    base_order = sorted(ARMS, key=lambda a: -float(np.median(m[a])))
    base_champ = base_order[0]
    champs = []
    for drop in range(1, 9):
        keep = ex_ids != drop
        assert keep.sum() == 7, '留一法剔除失败：剩 %d 行' % keep.sum()
        med = {a: float(np.median(m.loc[keep, a])) for a in ARMS}
        order = sorted(ARMS, key=lambda a: -med[a])
        champs.append(order[0])
        A('| %d | %.3f | %.3f | %.3f | %.3f | %s | %s |'
          % (drop, med['B4_SUMO'], med['B2_Spindler'],
             med['B5_OSPN'], med['B1_YASA'], CN[order[0]],
             '一致' if order[0] == base_champ else '**改变**'))
    from collections import Counter
    cnt = Counter(champs)
    A('')
    A('冠军分布：' + '，'.join('%s %d/%d' % (CN[k], v, len(champs)) for k, v in cnt.most_common()))
    A('')
    stable = len(cnt) == 1
    A('**结论**：' + ('排名在留一受试者下完全稳定（8/8 次同一冠军）。' if stable
                    else '排名**不完全稳定**，冠军随受试者变化（见上表），不能宣称单一最优。'))
    A('')

    # ── 4. 统计效力说明 ──
    A('## 4. 统计效力与解读边界')
    A('')
    A('- n = 8 人，Wilcoxon 精确检验的**最小可达双侧 p = 2 × (1/2)^8 = 0.0078**，'
      'Holm 校正 6 次后最小可达 p ≈ 0.047 —— **只有在 8/8 个受试者上同向时才能过 0.05 线**。')
    A('- 因此「不显著」在这里**不等于「无差异」**，只表示样本量不足以确立差异。'
      '论文中必须写「受试者级中位数更高，但 n=8 不足以在 5% 水平确立优势」，'
      '**禁止写「X 显著优于 Y」**。')
    A('- 配对设计已消除受试者间基线差异（这是本表相对 pooled 的主要优势），'
      '但无法消除单段 30 min 的窗口噪声。')
    A('')

    # ── 5. 与既有段级统计的关系 ──
    A('## 5. 与 `STAT_主结果统计支撑.md` 的关系')
    A('')
    A('已有段级统计与本表**数值应完全一致**（因为 1 段 = 1 人），差异只在**解读**：')
    A('')
    A('- 段级表述暗示「我们有很多独立观测」，容易被质疑伪重复；')
    A('- 受试者级表述如实承认「只有 8 位受试者」，并配以留一法稳定性，'
      '才是审稿人能接受的写法。')
    A('- MASS-SS2 到位后（19 人 × 多段），两者会真正分离，届时必须两套都报。')
    A('')

    txt = '\n'.join(lines)
    p_md = os.path.join(RES, 'STAT_受试者层面统计.md')
    io.open(p_md, 'w', encoding='utf-8').write(txt)

    # 逐受试者宽表
    out = m.copy()
    out['subject'] = [ '%s|%s' % (subj[int(e)][0], subj[int(e)][1]) for e in out['excerpt'] ]
    out['lead'] = [leads[str(e)] for e in out['excerpt']]
    out = out[['excerpt', 'subject', 'lead'] + ARMS]
    out.to_csv(os.path.join(RES, 'STAT_受试者层面_逐受试者.csv'),
               index=False, encoding='utf-8-sig')

    json.dump(dict(n_subject=8, include=INCLUDE, ref=REF,
                   desc=desc,
                   pairs=[{ 'a': r['a'], 'b': r['b'], 'median_delta': r['med'],
                            'ci': [r['lo'], r['hi']], 'dz': r['dz'], 'r_rbc': r['rbc'],
                            'p_raw': r['p'], 'p_holm': r['p_holm'], 'significant': r['sig']}
                           for r in rows],
                   loo_champions=[CN[c] for c in champs],
                   rank_stable=bool(stable)),
              io.open(os.path.join(RES, 'STAT_受试者层面统计.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)

    print(txt)
    print('\n结果 -> %s' % p_md)


if __name__ == '__main__':
    main()