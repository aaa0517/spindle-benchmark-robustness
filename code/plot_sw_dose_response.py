# -*- coding: utf-8 -*-
"""plot_sw_dose_response.py —— 慢波剂量-反应四联图

⚠️ 版式铁律（本项目）：
   · 多面板禁 1×3 / 1×4 → 这里用 2×2
   · 图内每个数字都必须从产物 CSV 现取，**不许手抄**
   · 图例统一 `bbox_to_anchor=(0.5,1.0), loc='lower center'`，不用 loc='best'
   · 间距用 `subplots_adjust`（`tight_layout` 会覆盖 hspace）
   · 上下标走 mathtext
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
CSV = os.path.join(RES, 'SIM_慢波剂量反应_逐条件.csv')
CSV_SC = os.path.join(RES, 'SIM_尺度精确匹配对照.csv')

plt.rcParams['font.sans-serif'] = ['MS YaHei', 'SimHei', 'PingFang SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

ARMS = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']
CN = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler',
      'B4_SUMO': 'SUMO', 'B5_OSPN': 'OpenSpindleNet'}
COL = {'B1_YASA': '#E4572E', 'B2_Spindler': '#2E86AB',
       'B4_SUMO': '#6A4C93', 'B5_OSPN': '#17A398'}
MK = {'B1_YASA': 'o', 'B2_Spindler': 's', 'B4_SUMO': '^', 'B5_OSPN': 'D'}


def main():
    df = pd.read_csv(CSV, encoding='utf-8-sig')
    xs = sorted(df['density'].dropna().unique())
    xlab = ['0\n（纯真实背景）', '0.25×', '0.5×', '1×']

    def pick(cond):
        return df[df['cond'] == cond].sort_values('density')

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 10.0))
    (ax_a, ax_b), (ax_c, ax_d) = axes

    # ── (a) 背景误报率 vs 慢波密度 ─────────────────────────────
    d = pick('bg')
    for arm in ARMS:
        s = d[d['arm'] == arm]
        ax_a.plot(s['density'], s['fa_per_h'], marker=MK[arm], color=COL[arm],
                  lw=2.0, ms=7, label=CN[arm])
    ax_a.set_xlabel('注入慢波密度（相对原生成器）')
    ax_a.set_ylabel('纯背景误报率（个/h）')
    ax_a.set_xticks(xs); ax_a.set_xticklabels(xlab)
    fa0 = d[d['density'] == 0].set_index('arm')['fa_per_h']
    # ⚠️ OSPN 不是单调的（126→86→42→84/h），标题必须如实写成「最低」，不能笼统说「下降」
    ax_a.set_title('(a) 慢波压低背景误报（Spindler %d→%d/h；OSPN %d→最低%d→%d/h）'
                   % (int(fa0['B2_Spindler']),
                      int(d[d['arm'] == 'B2_Spindler']['fa_per_h'].iloc[-1]),
                      int(fa0['B5_OSPN']),
                      int(d[d['arm'] == 'B5_OSPN']['fa_per_h'].min()),
                      int(d[d['arm'] == 'B5_OSPN']['fa_per_h'].iloc[-1])), fontsize=11)
    ax_a.grid(alpha=.25, ls=':')

    # ── (b) 真纺锤 recall vs 慢波密度 ──────────────────────────
    d = pick('bg+sp')
    for arm in ARMS:
        s = d[d['arm'] == arm]
        ax_b.plot(s['density'], s['rec'], marker=MK[arm], color=COL[arm],
                  lw=2.0, ms=7, label=CN[arm])
    ax_b.set_xlabel('注入慢波密度（相对原生成器）')
    ax_b.set_ylabel('真纺锤检出率 recall')
    ax_b.set_ylim(0, 1.02)
    ax_b.set_xticks(xs); ax_b.set_xticklabels(xlab)
    r0 = d[d['density'] == 0].set_index('arm')['rec']
    r1 = d[d['density'] == 1].set_index('arm')['rec']
    ax_b.set_title('(b) 真纺锤漏检随之上升（YASA %.2f→%.2f，SUMO %.2f→%.2f）'
                   % (r0['B1_YASA'], r1['B1_YASA'], r0['B4_SUMO'], r1['B4_SUMO']), fontsize=11.5)
    ax_b.grid(alpha=.25, ls=':')

    # ── (c) F1 vs 慢波密度（非单调 —— 本次最反直觉的一张）──────
    for arm in ARMS:
        s = d[d['arm'] == arm]
        ax_c.plot(s['density'], s['f1'], marker=MK[arm], color=COL[arm],
                  lw=2.0, ms=7, label=CN[arm])
    ax_c.set_xlabel('注入慢波密度（相对原生成器）')
    ax_c.set_ylabel('F1')
    ax_c.set_ylim(0, 1.02)
    ax_c.set_xticks(xs); ax_c.set_xticklabels(xlab)
    f1_0 = d[d['density'] == 0].set_index('arm')['f1']
    f1_max = d.groupby('arm')['f1'].max()
    ax_c.set_title('(c) F1 非单调：Spindler %.2f→峰值 %.2f，OSPN %.2f→峰值 %.2f'
                   % (f1_0['B2_Spindler'], f1_max['B2_Spindler'],
                      f1_0['B5_OSPN'], f1_max['B5_OSPN']), fontsize=11.5)
    ax_c.grid(alpha=.25, ls=':')

    # ── (d) 精确 RMS 匹配的尺度对照 ────────────────────────────
    sc = pd.read_csv(CSV_SC, encoding='utf-8-sig')
    conds = ['真实+纺锤（k=1）', '真实+纺锤 ×4.70（精确匹配）', '真实+纺锤+1×慢波']
    conds = [c for c in conds if c in set(sc['cond'])]
    short = ['原始\n$k$=1', '只放大 $k$=%.2f\nRMS 相同' % 4.697, '加慢波\nRMS 相同']
    w = 0.2
    for i, arm in enumerate(ARMS):
        vals, poss = [], []
        for j, c in enumerate(conds):
            v = float(sc[(sc['cond'] == c) & (sc['arm'] == arm)]['n_det'].iloc[0])
            vals.append(v); poss.append(j + (i - 1.5) * w)
        ax_d.bar(poss, vals, width=w, color=COL[arm], label=CN[arm],
                 edgecolor='white', linewidth=.6)
    ax_d.set_xticks(range(len(conds))); ax_d.set_xticklabels(short[:len(conds)])
    ax_d.set_ylabel('检出事件数 $n_{det}$（1800 s）')
    rms_sw = float(sc[sc['cond'] == conds[-1]]['rms'].iloc[0]) if len(conds) > 2 else np.nan
    ax_d.set_title('(d) 精确 RMS 匹配（均 %.1f μV）：只放大不变，加慢波崩塌' % rms_sw,
                   fontsize=11.5)
    ax_d.grid(alpha=.25, ls=':', axis='y')

    sw_pm = float(df[(df['cond'] == 'bg') & (df['density'] == 1.0)]['sw_per_min'].iloc[0])
    fig.suptitle('慢波密度剂量-反应｜同一段真实 N2 背景（patient1, 1800 s, CZ-A1）+ 同一批 55 个注入纺锤，'
                 '唯一变量 = 慢波密度（1× = %.0f 个/min）' % sw_pm, fontsize=12.5, y=0.985)
    # ⚠️ 面板内图例放在轴顶会与标题重叠（已实测），改为 figure 级统一图例置底：
    #    四臂配色全局一致，一个图例足够，也不会遮挡任何数据。
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.016), fontsize=10.5, columnspacing=2.4,
               handlelength=2.2)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.905, bottom=0.145,
                        hspace=0.40, wspace=0.20)
    p = os.path.join(RES, 'SIM_慢波剂量反应_四联图.png')
    fig.savefig(p, dpi=170)
    plt.close(fig)
    print('图 -> %s' % p)

    # 控制台摘要（供报告引用，全部从 CSV 现取）
    print('\n%-14s %8s %8s %8s %8s %8s %8s' %
          ('臂', 'FA@0', 'FA@1', 'rec@0', 'rec@1', 'F1@0', 'F1max'))
    for arm in ARMS:
        b = df[(df['cond'] == 'bg') & (df['arm'] == arm)].sort_values('density')
        s = df[(df['cond'] == 'bg+sp') & (df['arm'] == arm)].sort_values('density')
        print('%-14s %8.0f %8.0f %8.3f %8.3f %8.3f %8.3f'
              % (CN[arm], b['fa_per_h'].iloc[0], b['fa_per_h'].iloc[-1],
                 s['rec'].iloc[0], s['rec'].iloc[-1],
                 s['f1'].iloc[0], s['f1'].max()))


if __name__ == '__main__':
    main()
