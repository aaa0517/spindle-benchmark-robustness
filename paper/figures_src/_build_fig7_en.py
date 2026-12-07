# -*- coding: utf-8 -*-
"""Fig. 7 (English) — three versions of the controlled arm vs. the real-data arm.

Reads the same JSON/CSV as compare_sim_three_versions.py; no numbers are hardcoded.
Absolute F1 is not comparable across versions (synthetic vs. expert reference),
so the figure is explicitly framed as a ranking comparison.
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
OUT = os.path.join(WORK, '03_输出结果', '04_论文正式稿', '_英译',
                   'v2_20261202', 'figs_en')

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'axes.labelsize': 9, 'axes.titlesize': 9.5,
    'xtick.labelsize': 8.2, 'ytick.labelsize': 8.2,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.7, 'pdf.fonttype': 42, 'ps.fonttype': 42,
})

ARMS = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']
NAME = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler',
        'B4_SUMO': 'SUMO', 'B5_OSPN': 'OSPN'}
KEY = {'B1_YASA': 'B1', 'B2_Spindler': 'B2', 'B4_SUMO': 'B4', 'B5_OSPN': 'B5'}
COL = {'orig': '#B0483C', 'physio': '#2E86AB', 'real': '#4A4A4A'}
LBL = {'orig': 'Initial (49.2 sw/min)',
       'physio': 'Physiological (0.7 sw/min)',
       'real': 'Real data (DREAMS vis1)'}


def load_ver(path):
    d = json.load(io.open(path, encoding='utf-8'))
    return {a: dict(f1=float(d[a]['f1'])) for a in ARMS if a in d}


def load_real():
    d = pd.read_csv(os.path.join(RES, '主表_四算法两口径.csv'),
                    encoding='utf-8-sig')
    d = d[(d['口径'] == '全时段（不用分期）') & (d['导联'] == '跨导联合计')]
    out = {}
    for a in ARMS:
        row = d[d['算法'].astype(str).str.startswith(KEY[a])]
        if len(row):
            out[a] = dict(f1=float(row.iloc[0]['F1']))
    return out


def rank(v):
    return {a: i + 1 for i, a in enumerate(sorted(v, key=lambda z: -v[z]['f1']))}


def main():
    ver = {'orig': load_ver(os.path.join(RES, 'SIM_汇总.json')),
           'physio': load_ver(os.path.join(RES, 'PHYSIO_SIM_汇总.json')),
           'real': load_real()}
    rk = {k: rank(ver[k]) for k in ver}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.15),
                                   gridspec_kw=dict(width_ratios=[1.12, 1.0]))

    # (a) horizontal grouped bars
    # 2026-12-06 重做：竖版柱状图里 12 个三位小数标签必然与相邻柱打架
    # （0.606/0.384 叠在 YASA 蓝柱上、0.654 被 SUMO 蓝柱吞、0.831 与 0.818 挤成团，
    # 压低字号后又看不清）。改为横向分组条形图：数值写在每根条右端外侧，
    # 标签只会在水平方向延伸，永不与其它条重叠，字号也能放大到可读。
    ys = np.arange(len(ARMS))[::-1]
    h = 0.26
    for i, k in enumerate(['orig', 'physio', 'real']):
        vals = [ver[k][a]['f1'] for a in ARMS]
        ax1.barh(ys + (1 - i) * h, vals, height=h * 0.92, color=COL[k],
                 ec='white', lw=0.5, label=LBL[k], zorder=3)
        for y, v in zip(ys + (1 - i) * h, vals):
            ax1.text(v + 0.012, y, '%.3f' % v, ha='left', va='center',
                     fontsize=6.4, color='#333333', zorder=6)
    ax1.set_yticks(ys)
    ax1.set_yticklabels([NAME[a] for a in ARMS])
    ax1.set_xlabel('Pooled F1')
    ax1.set_xlim(0, 1.10)
    ax1.set_ylim(-0.62, len(ARMS) - 0.38)
    ax1.set_title('(a) F1 under three versions (rank, not magnitude)',
                  loc='left', fontweight='bold', fontsize=8.4, pad=6)
    ax1.grid(alpha=0.18, ls=':', axis='x', lw=0.5)

    # (b) rank migration
    for a in ARMS:
        ys = [rk['orig'][a], rk['physio'][a], rk['real'][a]]
        hot = (a == 'B4_SUMO')
        ax2.plot([0, 1, 2], ys, marker='o', ms=7.5,
                 lw=2.8 if hot else 1.5,
                 color='#C0392B' if hot else '#8FA6B2', zorder=3 if hot else 2)
        ax2.annotate(NAME[a], (2.06, ys[2]), fontsize=7.6, va='center',
                     color='#C0392B' if hot else '#333333',
                     fontweight='bold' if hot else 'normal')
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(['Initial\n49.2/min', 'Physiological\n0.7/min', 'Real\ndata'],
                        fontsize=7.4)
    ax2.set_yticks([1, 2, 3, 4])
    ax2.set_yticklabels(['1st', '2nd', '3rd', '4th'])
    ax2.invert_yaxis()
    ax2.set_xlim(-0.22, 2.62)
    ax2.set_ylim(0.6, 4.4)
    ax2.set_ylabel('Rank (1 = best)')
    ax2.set_title('(b) SUMO: %d → %d → %d' %
                  (rk['orig']['B4_SUMO'], rk['physio']['B4_SUMO'],
                   rk['real']['B4_SUMO']),
                  loc='left', fontweight='bold', fontsize=8.4, pad=6)
    ax2.grid(alpha=0.18, ls=':', axis='y', lw=0.5)

    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=COL[k], ec='none')
                        for k in ('orig', 'physio', 'real')],
               labels=[LBL[k] for k in ('orig', 'physio', 'real')],
               frameon=False, fontsize=7.0, ncol=3,
               loc='lower center', bbox_to_anchor=(0.5, 0.015),
               columnspacing=1.6, handlelength=1.2, handletextpad=0.5)
    fig.subplots_adjust(left=0.105, right=0.90, top=0.90, bottom=0.26, wspace=0.40)
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, 'fig7_three_versions.png')
    fig.savefig(p, dpi=340, facecolor='white', bbox_inches='tight', pad_inches=0.04)
    fig.savefig(p.replace('.png', '.pdf'), bbox_inches='tight',
                facecolor='white', pad_inches=0.04)
    print('saved:', p)


if __name__ == '__main__':
    main()