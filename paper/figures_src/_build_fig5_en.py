# -*- coding: utf-8 -*-
"""Fig. 5 (English) — dose-response + dense gradient.

The previous version carried a single "8.2x: ranking first flips" vertical line.
That reading is no longer defensible after the six-segment replication: the
reversal point is segment-specific.  This version replaces the line with the
distribution of per-segment zero crossings (1.6-8.0x).
"""
import os
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
OUT = os.path.join(WORK, '03_输出结果', '04_论文正式稿', '_英译',
                   'v2_20261202', 'figs_en')

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'axes.labelsize': 8.5, 'axes.titlesize': 9.2,
    'xtick.labelsize': 7.4, 'ytick.labelsize': 7.4,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.7, 'pdf.fonttype': 42, 'ps.fonttype': 42,
})

ARM = {'B1_YASA': ('YASA', 0), 'B2_Spindler': ('Spindler', 1),
       'B4_SUMO': ('SUMO', 2), 'B5_OSPN': ('OpenSpindleNet', 3)}
COL = ['#4C72B0', '#DD8452', '#55A868', '#C44E52']
MK = ['o', 's', '<', '>']


def multi_thresholds():
    p = os.path.join(RES, 'SIM_密集梯度_多段_SUMOvsSpindler过零.csv')
    if not os.path.exists(p):
        return []
    d = pd.read_csv(p, encoding='utf-8-sig')
    return [float(x) for x in d['zc'].dropna()]


def main():
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))

    # (a) dose-response
    ax = axes[0]
    dr = pd.read_csv(os.path.join(RES, 'SIM_慢波剂量反应_逐条件.csv'),
                     encoding='utf-8-sig')
    dr = dr[dr.cond.astype(str).str.startswith('bg+sp')]
    for key, (nm, ci) in ARM.items():
        s = dr[dr.arm == key].groupby('density')['f1'].mean()
        ax.plot(s.index, s.values, '-', color=COL[ci], lw=1.0, zorder=3)
        ax.scatter(s.index, s.values, s=11, color=COL[ci], marker=MK[ci],
                   alpha=0.9, linewidths=0.35, edgecolors='white', zorder=4)
    ax.set_xlabel('Slow-oscillation density (× real N2)')
    ax.set_ylabel('F1')
    ax.set_xticks([0, 0.25, 0.5, 1.0])
    ax.set_xlim(-0.08, 1.10)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title('(a) Dose–response', loc='left', fontweight='bold', pad=5)
    ax.grid(alpha=0.15, lw=0.5)

    # (b) dense gradient with per-segment thresholds
    ax = axes[1]
    gr = pd.read_csv(os.path.join(RES, 'SIM_慢波密集梯度_逐条件.csv'),
                     encoding='utf-8-sig')
    gr = gr[gr.cond_kind.astype(str) == 'bg+sp']
    for key, (nm, ci) in ARM.items():
        s = gr[gr.arm == key].groupby('x_real')['f1'].mean().sort_index()
        s = s[s.index > 0]
        ax.plot(s.index, s.values, '-', color=COL[ci], lw=1.0, zorder=3,
                label=nm)
        ax.scatter(s.index, s.values, s=10, color=COL[ci], marker=MK[ci],
                   alpha=0.9, linewidths=0.3, edgecolors='white', zorder=4)

    th = multi_thresholds()
    if th:
        lo, hi = min(th), max(th)
        ax.axvspan(lo, hi, color='#FBE3E1', zorder=1, alpha=0.85)
        for j, x in enumerate(sorted(th)):
            ax.scatter([x], [0.055], s=22, marker='^', facecolors='none',
                       edgecolors='#B03A2E', linewidths=1.0, zorder=7)
        ax.annotate('%d segments: flip at %.1f–%.1f×\n'
                    '(no single universal threshold)' % (len(th), lo, hi),
                    xy=(0.97, 0.34), xycoords='axes fraction', fontsize=5.8,
                    color='#8B3A34', ha='right', va='top', linespacing=1.25,
                    bbox=dict(boxstyle='round,pad=0.22', fc='white',
                              ec='#E8BCBA', lw=0.5, alpha=0.94))

    ax.set_xscale('log')
    ax.set_xlabel('Slow-oscillation density (× real N2)')
    ax.set_ylabel('F1')
    ax.set_ylim(-0.02, 1.02)
    ax.set_title('(b) Dense gradient', loc='left', fontweight='bold', pad=5)
    ax.grid(alpha=0.15, lw=0.5)

    handles = [plt.Line2D([0], [0], color=COL[i], marker=MK[i], ms=4.5,
                          lw=1.0, label=ARM[k][0])
               for i, k in enumerate(ARM)]
    fig.legend(handles=handles, frameon=False, fontsize=6.4,
               loc='lower center', ncol=4, bbox_to_anchor=(0.5, 0.015),
               columnspacing=1.1, handletextpad=0.35, handlelength=1.2)
    fig.subplots_adjust(left=0.095, right=0.988, top=0.90, bottom=0.24,
                        wspace=0.30)
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, 'fig5_dose_response.png')
    fig.savefig(p, dpi=340, facecolor='white', bbox_inches='tight',
                pad_inches=0.04)
    fig.savefig(p.replace('.png', '.pdf'), bbox_inches='tight',
                facecolor='white', pad_inches=0.04)
    print('saved:', p)
    print('thresholds:', [round(x, 2) for x in th])


if __name__ == '__main__':
    main()