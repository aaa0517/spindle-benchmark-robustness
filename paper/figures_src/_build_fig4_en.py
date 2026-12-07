# -*- coding: utf-8 -*-
"""Fig. 4（英文稿）—— Why a single F1 cannot carry the conclusion.

三个面板，全部读真实结果表，不硬编码：
  (a) 每个算法的检出被拆成 命中 / 虚警 / 漏检（堆叠，数的可视化）
  (b) 精确率–召回率配对显示：F1 是两者的调和平均，一端高另一端低时 F1 会骗人
  (c) 纯背景误报率（7 段 × 1800 s，对数轴）：F1 完全看不见的维度

设计要点
  · 三段式而不是六个柱：同一根柱子内比较三种构成，读者一眼看出「多报」还是「漏报」
  · (b) 用哑铃图（dumbbell）：同一算法的 P 与 R 用一条线连起来，
    线越长 = 两者越失衡 = F1 越不可信。比并排双柱更直接。
  · (c) 对数轴必须：0 与 237 同轴线性画会让前三个算法挤成一条线
  · 所有文字不进绘图区，标题在左上、说明在各自面板内留白处
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
OUT = os.path.join(WORK, '03_输出结果', '04_论文正式稿', '_英译', 'v2_20261202', 'figs_en')

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'axes.labelsize': 8.6, 'axes.titlesize': 9,
    'xtick.labelsize': 7.8, 'ytick.labelsize': 7.8,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.7, 'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})

INK, INK2 = '#22242A', '#5A5C63'
NAMES = ['YASA', 'Spindler', 'SUMO', 'OpenSpindleNet']
SHORT = ['YASA', 'Spindler', 'SUMO', 'OSPN']
COL = ['#55565A', '#1F5FA8', '#C0504D', '#7B5EA7']
C_TP, C_FP, C_FN = '#3C7A5A', '#D08A3E', '#C9CBD0'   # 命中 / 虚警 / 漏检

FILES = ['B1_YASA纺锤_逐excerpt.csv', 'B2_Spindler_逐excerpt.csv',
         'B4_SUMO_逐excerpt.csv', 'B5_OpenSpindleNet_逐excerpt.csv']
FLT = [dict(ref='vis1', include='N1N2N3', params='default', window_s='0-1000'),
       dict(ref='vis1', include='all'),
       dict(ref='vis1', include='all'),
       dict(ref='vis1', include='all')]


def load_counts():
    """返回每臂 (tp_det, n_det, tp_ref, n_ref) 的加总。"""
    out = []
    for f, flt, nm in zip(FILES, FLT, NAMES):
        df = pd.read_csv(os.path.join(RES, f), encoding='utf-8-sig')
        for k, v in flt.items():
            if k in df.columns:
                df = df[df[k].astype(str) == v]
        assert len(df) == 8, (nm, len(df))
        if nm == 'Spindler':
            tp_det = float((df.precision_self * df.n_det_self).round().sum())
            tp_ref = float((df.recall_self * df.n_ref).round().sum())
            n_det = float(df.n_det_self.sum())
        else:
            tp_det = float(df.tp_det.sum())
            tp_ref = float(df.tp_ref.sum())
            n_det = float(df.n_det.sum())
        out.append((tp_det, n_det, tp_ref, float(df.n_ref.sum())))
    return out


def main():
    cnt = load_counts()
    P = [c[0] / c[1] for c in cnt]
    R = [c[2] / c[3] for c in cnt]
    F = [2 * p * r / (p + r) for p, r in zip(P, R)]

    fig, axes = plt.subplots(1, 3, figsize=(7.3, 2.65),
                             gridspec_kw={'width_ratios': [1.15, 0.92, 1.0],
                                          'wspace': 0.34})
    x = np.arange(4)

    # ── (a) 命中 / 虚警 / 漏检 堆叠 ──
    ax = axes[0]
    TP = [c[0] for c in cnt]
    FP = [c[1] - c[0] for c in cnt]
    FN = [c[3] - c[2] for c in cnt]
    b1 = ax.bar(x, TP, width=0.62, color=C_TP, ec='white', lw=0.6,
                label='True positives')
    b2 = ax.bar(x, FP, width=0.62, bottom=TP, color=C_FP, ec='white', lw=0.6,
                label='False positives')
    b3 = ax.bar(x, FN, width=0.62, bottom=np.array(TP) + np.array(FP),
                color=C_FN, ec='white', lw=0.6, label='Missed')
    # 段内数字：只标占比最大的那一段，避免密排
    for i in range(4):
        ax.text(i, TP[i] / 2, '%d' % TP[i], ha='center', va='center',
                fontsize=6.6, color='white', fontweight='bold')
        if FP[i] > 40:
            ax.text(i, TP[i] + FP[i] / 2, '%d' % FP[i], ha='center',
                    va='center', fontsize=6.4, color='white')
        if FN[i] > 40:
            ax.text(i, TP[i] + FP[i] + FN[i] / 2, '%d' % FN[i], ha='center',
                    va='center', fontsize=6.4, color=INK2)
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT, fontsize=7.4)
    ax.set_ylabel('Events')
    ax.set_ylim(0, 940)
    ax.set_title('(a) Composition of each output (real-data arm)', loc='left',
                 fontweight='bold')
    ax.legend(frameon=False, fontsize=6.2, loc='lower center', ncol=3,
              bbox_to_anchor=(0.5, -0.42), handletextpad=0.4,
              columnspacing=1.1, handlelength=1.0, borderaxespad=0)
    ax.grid(axis='y', alpha=0.15, lw=0.5)

    # ── (b) P–R 哑铃图 ──
    ax = axes[1]
    for i in range(4):
        ax.plot([P[i], R[i]], [i, i], color=COL[i], lw=1.6, alpha=0.45,
                solid_capstyle='round', zorder=2)
        ax.scatter([P[i]], [i], s=34, color=COL[i], marker='o', zorder=4,
                   edgecolors='white', linewidths=0.7)
        ax.scatter([R[i]], [i], s=34, color=COL[i], marker='s', zorder=4,
                   edgecolors='white', linewidths=0.7)
    ax.set_yticks(range(4))
    ax.set_yticklabels(SHORT, fontsize=7.4)
    ax.set_ylim(-0.6, 3.6)
    ax.invert_yaxis()
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel('Value')
    ax.set_title('(b) Precision vs recall (real-data arm)', loc='left', fontweight='bold')
    ax.grid(axis='x', alpha=0.15, lw=0.5)
    # 图例：圆=precision 方=recall，放底部图外
    ax.legend(handles=[Line2D([], [], marker='o', ls='', color=INK2,
                              ms=4.5, label='Precision'),
                       Line2D([], [], marker='s', ls='', color=INK2,
                              ms=4.5, label='Recall')],
              frameon=False, fontsize=6.2, loc='lower center', ncol=2,
              bbox_to_anchor=(0.5, -0.42), handletextpad=0.4,
              columnspacing=1.2)

    # ── (c) 纯背景误报率（线性轴箱线图）──
    # 原菱形散点+对数轴难以辨认：0 值需贴轴底、菱形含义不直观。
    # 改为线性轴箱线图：箱=四分位距，中线=中位数，须=范围，圆点=各段。
    ax = axes[2]
    bg = pd.read_csv(os.path.join(RES, 'SIM_纯背景假阳性.csv'),
                     encoding='utf-8-sig')
    arm2nm = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler',
              'B4_SUMO': 'SUMO', 'B5_OSPN': 'OpenSpindleNet'}
    bxp_stats = []
    means = []
    for i, nm in enumerate(NAMES):
        v = bg[bg.arm == [k for k, vv in arm2nm.items() if vv == nm][0]]
        r = v.rate_per_h.astype(float).values
        q1, med, q3 = np.percentile(r, [25, 50, 75])
        bxp_stats.append(dict(label=SHORT[i], whislo=float(r.min()),
                              q1=float(q1), med=float(med), q3=float(q3),
                              whishi=float(r.max()), fliers=[]))
        means.append(float(r.mean()))
        # 各段原始点（轻微抖动避免重叠）
        ax.scatter(np.full(len(r), i) + np.linspace(-0.10, 0.10, len(r)),
                   r, s=9, color=COL[i], alpha=0.5, linewidths=0, zorder=3)
    b = ax.bxp(bxp_stats, positions=np.arange(len(NAMES)), widths=0.42,
               showfliers=False, patch_artist=True, zorder=4,
               boxprops=dict(edgecolor='#333333', linewidth=0.8),
               medianprops=dict(color='#111111', linewidth=1.3),
               whiskerprops=dict(color='#333333', linewidth=0.8),
               capprops=dict(color='#333333', linewidth=0.8))
    for i, patch in enumerate(b['boxes']):
        patch.set_facecolor(COL[i])
        patch.set_alpha(0.42)
    # 均值标注放在须线上方
    for i, m in enumerate(means):
        ax.annotate('%.0f' % m, xy=(i, bxp_stats[i]['whishi']),
                    xytext=(0, 7), textcoords='offset points',
                    ha='center', va='bottom', fontsize=6.6,
                    fontweight='bold', color=COL[i])
    ax.set_title('(c) Background only', loc='left', fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT, fontsize=7.4)
    ax.set_ylim(-12, 340)
    ax.set_yticks([0, 50, 100, 150, 200, 250, 300])
    ax.set_ylabel('False pos. / hour')
    ax.grid(axis='y', alpha=0.15, lw=0.5)
    ax.text(0.5, -0.42, '7 segments × 30 min, no spindles present; '
                        'box = IQR, line = median, dots = segments.\n'
                        'Labels above whiskers = mean rate.',
            transform=ax.transAxes, fontsize=6.0, color=INK2,
            ha='center', va='top', linespacing=1.45)

    fig.subplots_adjust(left=0.075, right=0.99, top=0.90, bottom=0.30)
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, 'fig4_f1_composition.png')
    fig.savefig(p, dpi=340, bbox_inches='tight', facecolor='white',
                pad_inches=0.04)
    fig.savefig(p.replace('.png', '.pdf'), bbox_inches='tight',
                facecolor='white', pad_inches=0.04)
    print('saved:', p)
    print('F1:', ' '.join('%.3f' % f for f in F))
    print('P :', ' '.join('%.3f' % p for p in P))
    print('R :', ' '.join('%.3f' % r for r in R))


if __name__ == '__main__':
    main()