# -*- coding: utf-8 -*-
"""Fig. 2（英文稿）—— Error propagated from automated staging.

三个面板，全部读 C1_级联误差_逐条件.csv（真实结果，不硬编码）：
  (a) 同一批检测在三类分期来源下的 pooled F1（技师 / DREAMS 自动 / YASA 自动）
  (b) 相对「不用分期」下限的变化：负 = 加了分期反而更差
  (c) 可达率 = 实测 F1 ÷ 上限 F1max，F1max = 2f/(1+f)，
      f = 参考事件落在允许期内的事件占比。这一格说明损失来自「上限被压低」
      而不是「检测能力下降」——同样的检测，换了更严的掩码，可达率反而更接近 1。

设计要点
  · 7 个 arm 用横向排列，而非把算法名横着挤（原名太长会重叠）
  · (a)(b) 用同一 arm 顺序，读者可上下对照同一行
  · (c) 的上限线用虚线，实测值用实心点，一眼看出「差多少才到上限」
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
OUT = os.path.join(WORK, '03_输出结果', '04_论文正式稿', '_英译', 'v2_20261202', 'figs_en')

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'axes.labelsize': 8.5, 'axes.titlesize': 9,
    'xtick.labelsize': 7.4, 'ytick.labelsize': 7.6,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.7, 'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})

INK, INK2 = '#22242A', '#5A5C63'
# arm 顺序：按技师上限从低到高，读者从下往上读成「能力递增」
ARMS = [('B1_default', 'YASA default', 'YASA\ndefault'),
        ('B1_widefreq', 'YASA 11–16 Hz', 'YASA\n11–16 Hz'),
        ('B1_loose', 'YASA loose', 'YASA\nloose'),
        ('B2_self', 'Spindler self-selected', 'Spindler\nself-sel.'),
        ('B2_oracle', 'Spindler oracle', 'Spindler\noracle'),
        ('B4_sumo', 'SUMO', 'SUMO'),
        ('B5_ospn', 'OpenSpindleNet', 'OSPN')]
LEV = [('N2|tech', 'Technician (ceiling)', '#2E7D8F'),
       ('N2|auto_dreams', 'DREAMS auto', '#D9A038'),
       ('N2|auto_yasa_full', 'YASA auto', '#B5433E')]


def main():
    df = pd.read_csv(os.path.join(RES, 'C1_级联误差_逐条件.csv'),
                     encoding='utf-8-sig')

    def get(arm, lev, col='f1'):
        r = df[(df.arm == arm) & (df.level == lev)]
        return float(r[col].iloc[0]) if len(r) else np.nan

    fig = plt.figure(figsize=(7.35, 5.75))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.95], width_ratios=[1.0, 0.86],
                          hspace=0.50, wspace=0.30,
                          left=0.185, right=0.985, top=0.925, bottom=0.235)

    # ── (a) 三类分期来源下的 F1（分组柱）──
    ax = fig.add_subplot(gs[0, :])
    nA, nL = len(ARMS), len(LEV)
    w = 0.24
    xs = np.arange(nA)
    for k, (lev, lab, c) in enumerate(LEV):
        vals = [get(a, lev) for a, _, _ in ARMS]
        ax.bar(xs + (k - 1) * w, vals, width=w * 0.92, color=c, ec='white',
               lw=0.5, label=lab, zorder=3)
    ax.set_xticks(xs)
    ax.set_xticklabels([s for _, _, s in ARMS], fontsize=7.0, linespacing=1.15)
    ax.set_ylabel('Pooled F1 (restricted to N2)')
    ax.set_ylim(0, 0.74)
    ax.set_title('(a) The same detectors under three staging sources',
                 loc='left', fontweight='bold', pad=4)
    # 三类分期来源的图例：统一放整图底部（用户要求图例一律在下方，避免压标题）
    h_lev = [Patch(facecolor=c, ec='white', lw=0.5, label=lab) for _, lab, c in LEV]
    fig.legend(handles=h_lev, frameon=False, fontsize=6.6, ncol=3,
               loc='lower center', bbox_to_anchor=(0.5, 0.035),
               columnspacing=2.2, handletextpad=0.45, handlelength=1.1,
               borderaxespad=0)
    ax.grid(axis='y', alpha=0.15, lw=0.5)

    # ── (b) 相对「不用分期」的变化 ──
    ax = fig.add_subplot(gs[1, 0])
    for k, (lev, lab, c) in enumerate(LEV):
        d = [get(a, lev) - get(a, 'none') for a, _, _ in ARMS]
        ax.bar(xs + (k - 1) * w, d, width=w * 0.92, color=c, ec='white',
               lw=0.5, zorder=3)
    ax.axhline(0, color=INK2, lw=0.8, zorder=4)
    ax.set_xticks(xs)
    ax.set_xticklabels([s for _, _, s in ARMS], fontsize=5.6, linespacing=1.15,
                       rotation=38, ha='right', rotation_mode='anchor')
    ax.set_ylabel('Δ F1 vs. no staging')
    ax.set_ylim(-0.30, 0.055)
    ax.set_title('(b) Change relative to the un-restricted floor',
                 loc='left', fontweight='bold', fontsize=8.6)
    ax.grid(axis='y', alpha=0.15, lw=0.5)

    # ── (c) 可达率：实测 F1 ÷ 上限 F1max ──
    ax = fig.add_subplot(gs[1, 1])
    lev, lab3, c3 = LEV[0]      # 用技师掩码示意「上限 vs 实测」
    for k, (a, _, _) in enumerate(ARMS):
        tp_ref = float(df[(df.arm == a) & (df.level == lev)].tp_ref.iloc[0])
        n_ref = float(df[(df.arm == a) & (df.level == lev)].n_ref.iloc[0])
        f = tp_ref / n_ref                      # 参考事件在允许期内的占比
        fmax = 2 * f / (1 + f)                  # 理论上限（P=1, R=f）
        obs = get(a, lev)
        ax.plot([k, k], [obs, fmax], color='#C9CBD0', lw=1.4, zorder=2,
                solid_capstyle='round')
        ax.scatter([k], [fmax], s=30, facecolors='none', edgecolors=c3,
                   linewidths=1.0, zorder=4, marker='^')
        ax.scatter([k], [obs], s=26, color=c3, zorder=5,
                   edgecolors='white', linewidths=0.6)
        # 达标率标在「上限三角」右侧、整体抬高到数据上方，避免压住连线与相邻点
        # 左侧点靠右上方标注，右侧点靠左上方标注，避免相邻标注互相挤压
        # 一律标在竖线中段右侧（两臂之间必有空档），不再碰顶部上限与相邻标注；
        # 右侧两臂改标左侧，避开右边界
        right = k < nA - 2
        ax.annotate('%.2f' % (obs / fmax), xy=(k, (obs + fmax) / 2),
                    xytext=(4.0 if right else -4.0, 0),
                    textcoords='offset points', fontsize=6.0,
                    color=INK2, va='center', ha='left' if right else 'right')
    ax.set_xticks(range(nA))
    ax.set_xticklabels([s for _, _, s in ARMS], fontsize=5.6, linespacing=1.15,
                       rotation=38, ha='right', rotation_mode='anchor')
    ax.set_ylabel('F1 (technician mask)')
    ax.set_ylim(0, 1.02)
    ax.set_title('(c) Attainability ceiling', loc='left', fontweight='bold',
                 fontsize=8.6)
    ax.legend(handles=[
        Line2D([], [], marker='^', ls='', mfc='none', mec=c3, ms=5.0,
               label='Ceiling $F1_{max}$=2$f$/(1+$f$)'),
        Line2D([], [], marker='o', ls='', color=c3, ms=4.5,
               label='Measured F1')],
        frameon=False, fontsize=5.8, loc='upper center', ncol=2,
        bbox_to_anchor=(0.5, -0.42), handletextpad=0.4, columnspacing=1.0,
        labelspacing=0.25, borderaxespad=0)
    ax.grid(axis='y', alpha=0.15, lw=0.5)

    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, 'fig2_cascade.png')
    fig.savefig(p, dpi=340, bbox_inches='tight', facecolor='white',
                pad_inches=0.04)
    fig.savefig(p.replace('.png', '.pdf'), bbox_inches='tight',
                facecolor='white', pad_inches=0.04)
    print('saved:', p)


if __name__ == '__main__':
    main()