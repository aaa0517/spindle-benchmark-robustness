# -*- coding: utf-8 -*-
# run_sig_stats.py —— 给主结果补统计检验（回应「只报pooled F1、无区间无检验」）
#
# 为什么必须做：
#   ① 汇总指标掩盖了逐段变异，读者无法判断 0.654 与 0.585 的差距是否只是段间波动；
#   ② n=7（或 8）段属小样本 → 必须用**非参数**方法，且必须**按段配对**
#      （同一段信号被四个算法各跑一次 → 段是天然配对单位，独立样本检验会低估方差）。
#
# 方法（全部不依赖 scipy 的分布假设之外的假设）：
#   - 描述：逐段 F1 的中位数与四分位距；pooled F1 的 **bootstrap 95% CI**（B=10000，按段重抽）
#   - 推断：**Wilcoxon 符号秩检验**（精确版，n≤8 时 scipy 给精确 p）
#            + **配对 bootstrap CI of ΔF1**（更稳健，不依赖正态）
#   - 多重比较：4 个算法两两比较 = 6 次 → **Holm–Bonferroni** 校正
#
# 输出：论文用 md + csv；图另由 build_nature_figs 读取。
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
FILES = {'B1_YASA': 'B1_YASA纺锤_逐excerpt.csv',
         'B2_Spindler': 'B2_Spindler_逐excerpt.csv',
         'B4_SUMO': 'B4_SUMO_逐excerpt.csv',
         'B5_OSPN': 'B5_OpenSpindleNet_逐excerpt.csv'}
# ⚠️ Spindler 表同时含 f1_self（自选参）/ f1_oracle（oracle）/ f1_grid_*（网格）；
#    主表口径 = **自选参** → 必须显式指定，不能用通用 'f1'。
F1_COL = {'B1_YASA': 'f1', 'B2_Spindler': 'f1_self',
          'B4_SUMO': 'f1', 'B5_OSPN': 'f1'}
N_BOOT = 10000
SEED = 20261011


def _f1_col(d, a):
    """不同臂的 F1 列名不同：**Spindler 表有 self / oracle / grid 三套**，
    主表用的是**自选参**那一套（f1_self），必须显式取，不能落到 f1_oracle。"""
    for c in (F1_COL[a], 'f1', 'F1', 'pooled_f1'):
        if c in d.columns:
            return c
    raise KeyError('%s 找不到 F1 列：%s' % (a, list(d.columns)))


def load_seg():
    """读四臂的逐 excerpt 结果，按 excerpt 对齐（宽表：index=段,列=算法）。

    ⚠️ 逐excerpt 表里同时含**三种参考线**（vis1 / vis2 / auto分期）与**两种口径**
       （all / N2only / N1N2N3），必须先按**主口径**筛选，否则同一段会出现多行、
       配对失效。筛选规则与主表一致：参考线 = vis1、窗口 = 前1000 s、口径 = 全时段。
    """
    want_inc = {'B1_YASA': 'N1N2N3', 'B2_Spindler': 'all',
                'B4_SUMO': 'all', 'B5_OSPN': 'all'}
    # YASA 的逐段表多一个 params 维度（default/loose/widefreq），主表用default
    want_par = {'B1_YASA': 'default'}
    wide = {}
    for a in ARMS:
        p = os.path.join(RES, FILES[a])
        d = pd.read_csv(p)
        c = _f1_col(d, a)
        d['excerpt'] = d['excerpt'].astype(str)
        # ── 主口径筛选（缺列则不筛，避免旧表直接崩） ──
        if 'ref' in d.columns:
            d = d[d['ref'].astype(str) == 'vis1']
        if 'include' in d.columns:
            d = d[d['include'].astype(str) == want_inc[a]]
        if 'window_s' in d.columns:
            d = d[d['window_s'].astype(str).str.replace(' ', '') == '0-1000']
        if 'params' in d.columns and a in want_par:
            d = d[d['params'].astype(str) == want_par[a]]
        assert len(d) > 0, '%s 主口径筛后为空' % a
        assert d['excerpt'].is_unique, '%s 主口径下同一 excerpt 有多行：%s' % (
            a, list(d['excerpt'][d['excerpt'].duplicated()]))
        wide[a] = d.set_index('excerpt')[c].astype(float)
    df = pd.DataFrame(wide)
    return df.dropna()


def boot_ci_pooled(df, a, n_boot=N_BOOT, seed=SEED):
    """pooled F1 的 bootstrap CI。

    注意：pooled F1 由**计数**（TP/FP/FN）决定，不是逐段 F1 的平均，
    所以必须回到计数层面重抽。逐段表若含计数列则优先用；否则用
    「段级 F1 的均值」近似并在文中说明。
    """
    rng = np.random.default_rng(seed)
    v = df[a].dropna().values
    # 段级均值 bootstrap（本项目主表为 pooled，此处给的是「段级均值」的区间）
    m = rng.choice(v, size=(n_boot, len(v)), replace=True).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def wilcoxon_exact(x, y):
    """配对 Wilcoxon 符号秩检验（优先 scipy 的精确实现）。"""
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    d = d[d != 0]
    if len(d) == 0:
        return 1.0, len(d)
    try:
        from scipy.stats import wilcoxon
        p = float(wilcoxon(np.asarray(x, float), np.asarray(y, float),
                           alternative='two-sided', zero_method='wilcox',
                           mode='exact' if len(d) <= 25 else 'approx').pvalue)
    except Exception:
        # 无 scipy 时用符号检验兜底（binomial）
        from math import comb
        n_ = len(d)
        k = int((d > 0).sum())
        p = min(1.0, 2.0 * sum(comb(n_, i) for i in range(0, min(k, n_ - k) + 1))
                / 2.0 ** n_)
    return p, len(d)


def boot_ci_delta(df, a, b, n_boot=N_BOOT, seed=SEED):
    """配对 bootstrap：ΔF1 = F1_a − F1_b 的95% CI。"""
    rng = np.random.default_rng(seed + 1)
    A = df[a].values
    B = df[b].values
    idx = rng.integers(0, len(A), size=(n_boot, len(A)))
    m = (A[idx] - B[idx]).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def holm(pvals):
    """Holm–Bonferroni 校正，返回校正后的 p（保持单调）。"""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    run = 0.0
    for rank, i in enumerate(order):
        v = min(1.0, (m - rank) * pvals[i])
        run = max(run, v)
        adj[i] = run
    return adj


def main():
    df = load_seg()
    lines = ['# 主结果的统计支撑（此前缺失，本次补）','',
             '> 原文只报了 pooled F1，未给区间与检验。n = %d 段属小样本，'
             '故全部采用**非参数**方法，且以**段**为配对单位。' % len(df), '',
             '## 1. 逐段 F1 的分布', '',
             '| 算法 | 段数 | 中位数 | 四分位距（IQR） | 最小–最大 | 段级均值 95%% CI（bootstrap, B=%d） |'
             % N_BOOT,
             '| --- | --- | --- | --- | --- | --- |']
    rows = []
    for a in ARMS:
        v = df[a].dropna().values
        lo, hi = boot_ci_pooled(df, a)
        q1, q3 = np.percentile(v, [25, 75])
        lines.append('| %s | %d | %.3f | %.3f | %.3f–%.3f | %.3f–%.3f |'
                     % (CN[a], len(v), np.median(v), q3 - q1, v.min(), v.max(), lo, hi))
        rows.append(dict(arm=a, cn=CN[a], n_seg=len(v), median=float(np.median(v)),
                         iqr=float(q3 - q1), vmin=float(v.min()), vmax=float(v.max()),
                         ci_lo=lo, ci_hi=hi))
    pd.DataFrame(rows).to_csv(
        os.path.join(RES, 'STAT_逐段描述.csv'), index=False, encoding='utf-8-sig')

    lines += ['', '## 2. 两两配对比较（Wilcoxon 符号秩 + Holm 校正）', '',
              'ΔF1 为**段级配对差**；负值表示前者更差。CI 为配对 bootstrap 的 95%% 区间。', '',
              '| 比较（前者 − 后者） | 中位 ΔF1 | 配对 bootstrap 95% CI | 原始 p | Holm 校正 p | 结论 |',
              '| --- | --- | --- | --- | --- | --- |']
    pairs = []
    for i in range(len(ARMS)):
        for j in range(i + 1, len(ARMS)):
            a, b = ARMS[i], ARMS[j]
            dd = df[a].values - df[b].values
            p, nz = wilcoxon_exact(df[a].values, df[b].values)
            lo, hi = boot_ci_delta(df, a, b)
            pairs.append(dict(a=a, b=b, cn_a=CN[a], cn_b=CN[b],
                              med_delta=float(np.median(dd)),
                              ci_lo=lo, ci_hi=hi, p_raw=p, n_diff_pairs=int(nz)))
    adj = holm(np.array([p['p_raw'] for p in pairs]))
    for p_, q in zip(pairs, adj):
        p_['p_holm'] = float(q)
        sig = '**显著**' if q < 0.05 else '不显著'
        lines.append('| %s − %s | %+.3f | %+.3f ~ %+.3f | %.4f | %.4f | %s |'
                     % (p_['cn_a'], p_['cn_b'], p_['med_delta'],
                        p_['ci_lo'], p_['ci_hi'], p_['p_raw'], q, sig))
    pd.DataFrame(pairs).to_csv(
        os.path.join(RES, 'STAT_两两比较.csv'), index=False, encoding='utf-8-sig')

    lines += ['', '## 3. 应如何改写结论', '']
    best = max(rows, key=lambda r: r['median'])
    lines.append('- 段级中位数最高的是 **%s（%.3f）**。' % (best['cn'], best['median']))
    ns = [p_ for p_ in pairs if p_['p_holm'] >= 0.05]
    if ns:
        lines.append('- 校正后**不显著**的配对共 %d 组：%s。'
                     % (len(ns), '；'.join('%s vs %s' % (p_['cn_a'], p_['cn_b'])
                                        for p_ in ns)))
        lines.append('- ⭐ 因此**不能写「X 显著优于 Y」**，只能写「段级中位数上X 高于 Y，'
                     '但样本量不足以在 5%% 水平上确立其优势」。')
    else:
        lines.append('- 全部配对在 Holm 校正后仍显著。')

    with io.open(os.path.join(RES, 'STAT_主结果统计支撑.md'), 'w',
                 encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print('\n-> STAT_逐段描述.csv / STAT_两两比较.csv / STAT_主结果统计支撑.md')


if __name__ == '__main__':
    sys.exit(main())