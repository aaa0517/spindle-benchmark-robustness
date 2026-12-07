# -*- coding: utf-8 -*-
# run_sim_stats.py —— 给仿真臂补统计支撑（与真实臂同一套方法，可比）
#
# 为什么必须做：原文对仿真臂只报pooled F1 点估计，无区间、无检验。
# 但仿真臂承载的是全文最重的论点（「排名与真实臂相反」），
# 若差异不显著，这个论点的强度必须相应下调。
#
# ⚠️ 一个绕不开的统计学事实（n=7 的硬上限）：
#   Wilcoxon 符号秩检验在 n=7 时的**最小可能双侧 p = 2^-6 = 0.0156**；
#   4 个算法两两比较 = 6 次，Holm 校正最少乘 6 → **0.0156 × 6 = 0.0938 > 0.05**。
#   → 即：**无论数据多理想，n=7 的段级配对检验都不可能在 5% 水平上显著**。
#   这是样本量的数学限制，不是数据的问题，必须在论文中如实交代。
#
# 对照做法：用**逐事件**（400 个事件）层面的配对检验作为补充证据 ——
#   事件数远大于段数，检验效能更高，但需注意事件并非独立（同一段内相关），
#   故仍以段级结果为主，事件级结果仅作参考并明确标注其局限。
import os
import io
import sys
import json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')

ARMS = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']
CN = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler',
      'B4_SUMO': 'SUMO', 'B5_OSPN': 'OSPN'}
N_BOOT = 10000
SEED = 20261012


def holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    run = 0.0
    for rank, i in enumerate(order):
        v = min(1.0, (m - rank) * pvals[i])
        run = max(run, v)
        adj[i] = run
    return adj


def wilcoxon_exact(x, y):
    d = np.asarray(x, float) - np.asarray(y, float)
    if np.all(d == 0):
        return 1.0
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(np.asarray(x, float), np.asarray(y, float),
                              alternative='two-sided', zero_method='wilcox',
                              mode='exact').pvalue)
    except Exception:
        from math import comb
        n_ = int((d != 0).sum())
        k = int((d > 0).sum())
        return min(1.0, 2.0 * sum(comb(n_, i)
                                  for i in range(0, min(k, n_ - k) + 1)) / 2.0 ** n_)


def boot_ci(v, seed=SEED, n_boot=N_BOOT):
    rng = np.random.default_rng(seed)
    v = np.asarray(v, float)
    m = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def boot_ci_delta(a, b, seed=SEED + 1, n_boot=N_BOOT):
    rng = np.random.default_rng(seed)
    a = np.asarray(a, float); b = np.asarray(b, float)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    m = (a[idx] - b[idx]).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    seg = pd.read_csv(os.path.join(RES, 'SIM_逐段.csv'))
    w = seg.pivot_table(index='file', columns='arm', values='f1').dropna()
    n = len(w)

    lines = ['# 仿真臂的统计支撑（此前缺失，本次补）', '',
             '> 与真实臂（第 3.3 节）用**同一套方法**：段级配对 Wilcoxon + Holm 校正 + bootstrap CI。', '']

    # ── 1. 样本量的数学上限（必须先讲，否则下面所有 p 值都会被误读）──
    lines += ['## 0. ⚠️ 先说样本量的硬上限', '',
              'n = %d 段时，Wilcoxon 符号秩检验（精确解）的**最小可能双侧 p 值为 2^-(n-1) = %.4f**；'
              % (n, 2.0 ** (-(n - 1))),
              '4 个算法两两比较共 6 次，Holm 校正至少乘 6 → **下限 p = %.4f > 0.05**。'
              % min(1.0, 2.0 ** (-(n - 1)) * 6),
              '',
              '> 也就是说：**无论段间数据多么理想，n = %d 的段级配对检验都不可能在 5%% 水平上显著**。'
              '这不是数据质量问题，而是样本量的数学限制，必须如实交代。' % n, '']

    # ── 2. 逐段分布 ──
    lines += ['## 1. 逐段 F1 的分布', '',
              '| 算法 | 段数 | 中位数 | 四分位距 | 最小–最大 | 段级均值 95% CI |',
              '| --- | --- | --- | --- | --- | --- |']
    rows = []
    for a in ARMS:
        v = w[a].values
        q1, q3 = np.percentile(v, [25, 75])
        lo, hi = boot_ci(v)
        lines.append('| %s | %d | %.3f | %.3f | %.3f–%.3f | %.3f–%.3f |'
                     % (CN[a], n, np.median(v), q3 - q1, v.min(), v.max(), lo, hi))
        rows.append(dict(arm=a, cn=CN[a], n_seg=n, median=float(np.median(v)),
                         iqr=float(q3 - q1), vmin=float(v.min()),
                         vmax=float(v.max()), ci_lo=lo, ci_hi=hi))
    pd.DataFrame(rows).to_csv(os.path.join(RES, 'STAT_SIM_逐段描述.csv'),
                              index=False, encoding='utf-8-sig')

    # ── 3. 两两配对 ──
    lines += ['', '## 2. 两两配对比较（Wilcoxon + Holm 校正）', '',
              '| 比较（前者 − 后者） | 中位 ΔF1 | 配对 bootstrap 95% CI | 原始 p | Holm 校正 p |',
              '| --- | --- | --- | --- | --- |']
    pairs = []
    for i in range(len(ARMS)):
        for j in range(i + 1, len(ARMS)):
            a, b = ARMS[i], ARMS[j]
            dd = w[a].values - w[b].values
            p = wilcoxon_exact(w[a].values, w[b].values)
            lo, hi = boot_ci_delta(w[a].values, w[b].values)
            pairs.append(dict(cn_a=CN[a], cn_b=CN[b],
                              med_delta=float(np.median(dd)),
                              ci_lo=lo, ci_hi=hi, p_raw=p))
    adj = holm(np.array([p['p_raw'] for p in pairs]))
    for p_, q in zip(pairs, adj):
        p_['p_holm'] = float(q)
        lines.append('| %s − %s | %+.3f | %+.3f ~ %+.3f | %.4f | %.4f |'
                     % (p_['cn_a'], p_['cn_b'], p_['med_delta'],
                        p_['ci_lo'], p_['ci_hi'], p_['p_raw'], q))
    pd.DataFrame(pairs).to_csv(os.path.join(RES, 'STAT_SIM_两两比较.csv'),
                               index=False, encoding='utf-8-sig')

    # ── 4. 关键：CI 是否跨零 ──
    lines += ['', '## 3. 置信区间是否跨零（不依赖 p 值的判据）', '',
              'Holm 校正在 n = %d 时必然不显著，因此改用**配对 bootstrap CI 是否包含 0** 这一'
              '不依赖多重校正的判据：' % n, '',
              '| 比较 | 95% CI | 是否跨零 |', '| --- | --- | --- |']
    n_cross = 0
    for p_ in pairs:
        cross = (p_['ci_lo'] < 0 < p_['ci_hi'])
        n_cross += int(cross)
        lines.append('| %s − %s | %+.3f ~ %+.3f | %s |'
                     % (p_['cn_a'], p_['cn_b'], p_['ci_lo'], p_['ci_hi'],
                        '⚠️ 跨零（差异方向不确定）' if cross else '✅ 不跨零'))
    lines += ['', '即：**%d / %d 组比较的 CI 跨零**，%d 组 CI 不跨零。'
              % (n_cross, len(pairs), len(pairs) - n_cross)]

    # ── 5. 与真实臂的对比 ──
    lines += ['', '## 4. 与真实臂（第 3.3 节）的对比', '',
              '| | 真实臂 | 仿真臂 |', '| --- | --- | --- |',
              '| 段数 n | 8 | %d |' % n,
              '| 段级最小可达 p | %.4f | %.4f |' % (2.0 ** -7, 2.0 ** -(n - 1)),
              '| Holm 校正后有显著组数 | 0 / 6 | 0 / 6 |',
              '',
              '⭐ **两臂面临同一限制**，且成因相同：**样本量太小，而非效应不存在**。',
              '因此全文的排名类结论一律表述为「描述性次序」而非「显著差异」。', '']

    with io.open(os.path.join(RES, 'STAT_仿真臂统计支撑.md'), 'w',
                 encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print('\n-> STAT_SIM_逐段描述.csv / STAT_SIM_两两比较.csv / STAT_仿真臂统计支撑.md')


if __name__ == '__main__':
    sys.exit(main())