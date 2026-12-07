# -*- coding: utf-8 -*-
"""Fig. 6 (English) — dense slow-wave gradient, four panels.

All panel numbers are read from the published CSV/JSON products; no result is
hardcoded.  Panel (d) no longer draws a single "8.2x" vertical line: the
threshold is segment-dependent, so it is drawn as a shaded band spanning the
observed per-segment thresholds, with the individual values marked.

Sources
  SIM_慢波密集梯度_逐条件.csv / .json       single published segment
  SIM_密集梯度_多段_汇总.json              6 DREAMS clean-background segments
  SIM_密集梯度_真实标注_汇总.json          8 DREAMS excerpts, expert reference
"""
import os
import io
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
OUT = os.path.join(WORK, '03_输出结果', '04_论文正式稿', '_英译',
                   'v2_20261202', 'figs_en')

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8.6,
    'axes.labelsize': 8.4, 'axes.titlesize': 8.8,
    'xtick.labelsize': 7.6, 'ytick.labelsize': 7.6,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.7, 'pdf.fonttype': 42, 'ps.fonttype': 42,
})

ARMS = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']
NAME = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler',
        'B4_SUMO': 'SUMO', 'B5_OSPN': 'OpenSpindleNet'}
SHORT = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler',
         'B4_SUMO': 'SUMO', 'B5_OSPN': 'OSPN'}
COL = {'B1_YASA': '#4C72B0', 'B2_Spindler': '#DD8452',
       'B4_SUMO': '#55A868', 'B5_OSPN': '#C44E52'}
MK = {'B1_YASA': 'o', 'B2_Spindler': 's', 'B4_SUMO': '<', 'B5_OSPN': '>'}
BASE = '0 无慢波（基线）'
REAL_RATE = 0.7
TOL = 0.02
GEN_LO, GEN_HI = 44.2, 63.4
TICKS = [0.375, 0.7159, 1.4318, 2.8636, 5.7273, 11.4545, 22.9091, 45.8182]
TICKLBL = ['0.38', '0.72', '1.43', '2.86', '5.73', '11.5', '22.9', '45.8']
SEG_TXT = 'spindle-free backgrounds (n=6)'
EXP_TXT = 'expert-referenced excerpts (n=2)'


def shape_of(v):
    dv = np.diff(np.asarray(v, dtype=float))
    s = np.sign(np.round(dv, 12))
    nz = s[s != 0]
    if len(nz) == 0:
        return 'flat'
    chg = int(np.sum(nz[1:] != nz[:-1]))
    if chg == 0:
        return 'monotonic down' if nz[0] < 0 else 'monotonic up'
    if chg == 1 and nz[0] > 0:
        return 'rise then fall'
    if chg == 1 and nz[0] < 0:
        return 'fall then rise'
    return 'non-monotonic'


def style_x(ax):
    ax.set_xscale('log')
    ax.set_xlim(TICKS[0] * 0.74, TICKS[-1] * 1.60)
    ax.set_xticks(TICKS)
    ax.set_xticklabels(TICKLBL, fontsize=6.4)
    # 首档与次档在对数轴上只差 0.28 个数量级，缩小字号防重叠

    ax.set_xlabel('Injected slow-wave density (events/min, log scale)')
    ax.grid(alpha=0.22, ls=':', which='both', lw=0.5)


def thresholds():
    """返回带与逐点标注所需数据；缺文件则跳过。"""
    out = {}
    # 用 SUMO−Spindler 的 ΔF1 过零点：只盯头两名互换这一关键事件，
    # 不受 OSPN/YASA 在低密度档的抖动干扰（后者会让 first_flip_x 出现 0.71x 的假值）。
    p = os.path.join(RES, 'SIM_密集梯度_多段_SUMOvsSpindler过零.csv')
    if os.path.exists(p):
        d = pd.read_csv(p, encoding='utf-8-sig')
        v = [float(x) for x in d['zc'].dropna()]
        if v:
            out['multi'] = v
    p = os.path.join(RES, 'SIM_密集梯度_真实标注_汇总.json')
    if os.path.exists(p):
        d = json.load(io.open(p, encoding='utf-8'))
        v = []
        for scope in ('ALL', 'C3-A1'):
            z = d.get('summary', {}).get(scope, {}).get('sumo_spindler_zero_cross')
            if z:
                v.append(float(z))
        if v:
            out['expert'] = v
    return out


def main():
    d = pd.read_csv(os.path.join(RES, 'SIM_慢波密集梯度_逐条件.csv'),
                    encoding='utf-8-sig')
    arms = [a for a in ARMS if a in set(d.arm)]
    sp = d[d.cond_kind == 'bg+sp']
    gb = d[d.cond_kind == 'bg']
    base = sp[sp.cond == BASE].set_index('arm')['f1']
    fa0 = gb[gb.cond == BASE].set_index('arm')['fa_per_h']
    g = sp[(sp.cond != BASE) & (~sp.cond.str.startswith('REF'))]
    piv = g.pivot_table(index='sw_per_min', columns='arm', values='f1').sort_index()
    gb2 = gb[(gb.cond != BASE) & (~gb.cond.str.startswith('REF'))]
    pivb = gb2.pivot_table(index='sw_per_min', columns='arm',
                           values='fa_per_h').sort_index()
    dens = piv.index.values

    stats = {}
    for a in arms:
        v = (piv[a] - base[a]).values
        first = next((k for k in range(len(v)) if abs(v[k]) >= TOL), None)
        stats[a] = dict(v=v, first=first, shape=shape_of(v),
                        imax=int(np.argmax(v)))
    groups = {}
    for a in arms:
        groups.setdefault(stats[a]['shape'], []).append(SHORT[a])
    order_shape = ['monotonic down', 'rise then fall', 'non-monotonic',
                   'fall then rise', 'monotonic up', 'flat']
    shape_txt = '; '.join('%s: %s' % (k, '/'.join(groups[k]))
                          for k in order_shape if k in groups)

    low = [abs(stats[a]['v'][k]) for a in arms
           for k in range(len(dens)) if dens[k] <= 0.75 * REAL_RATE]
    max_low = max(low) if low else 0.0
    crosses = [(stats[a]['first'], a) for a in arms
               if stats[a]['first'] is not None]
    k_first, a_first = min(crosses) if crosses else (None, None)

    base_order = tuple(sorted(arms, key=lambda a: -base[a]))
    orders = {r: tuple(sorted(arms, key=lambda a: -piv.loc[r, a])) for r in dens}
    flip = next((r for r in dens if orders[r] != base_order), None)

    # 宽度比例 1:1.22：右下 (d) 的阈值带横跨整个对数轴，需要更多横向空间
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.4),
                             gridspec_kw=dict(width_ratios=[1.0, 1.22]))

    # (a)
    ax = axes[0, 0]
    ax.axvspan(0.5 * REAL_RATE, 3.0 * REAL_RATE, color='#EAF3E8', zorder=0)
    ax.text(0.55 * REAL_RATE, 0.07,
            'Real N2 band 0.35-2.1/min\n(amplitude unchanged)',
            fontsize=6.3, color='#3D6B35', va='bottom', ha='left',
            linespacing=1.28,
            bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='none', alpha=.82))
    for a in arms:
        ax.plot(dens, piv[a].values, marker=MK[a], ms=4.2, lw=1.35,
                color=COL[a], zorder=3)
        ax.axhline(base[a], color=COL[a], ls=':', lw=0.8, alpha=.55, zorder=1)
    style_x(ax)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel('Pooled F1 (simulation matching)')
    ax.set_title('(a) F1 by density', loc='left',
                 fontweight='bold', fontsize=8.2, pad=4)

    # (b)
    ax = axes[0, 1]
    ax.axvspan(0.5 * REAL_RATE, 3.0 * REAL_RATE, color='#EAF3E8', zorder=0)
    ax.axhspan(-TOL, TOL, color='#F2F2F2', zorder=0)
    ax.axhline(0, color='k', lw=0.8, zorder=1)
    for a in arms:
        ax.plot(dens, stats[a]['v'], marker=MK[a], ms=4.2, lw=1.35,
                color=COL[a], zorder=3)
    style_x(ax)
    y0, y1 = ax.get_ylim()
    ax.set_ylim(y0, y1 + (y1 - y0) * 0.17)
    ax.text(0.03, 0.06,
            'Grey band = +/-0.02\nMax |Delta F1| in real band: %.3f\n'
            'First breach: %s @ %.2f/min'
            % (max_low, SHORT[a_first] if a_first else '-',
               dens[k_first] if k_first is not None else np.nan),
            transform=ax.transAxes, fontsize=5.6, va='bottom', ha='left',
            color='#555555', linespacing=1.25,
            bbox=dict(boxstyle='round,pad=0.20', fc='white',
                      ec='#DDDDDD', lw=.5, alpha=.92))
    ax.set_ylabel('Delta F1 vs. no-slow-wave baseline')
    ax.set_title('(b) Change from baseline', loc='left',
                 fontweight='bold', fontsize=8.2, pad=4)

    # (c)
    ax = axes[1, 0]
    ax.axvspan(0.5 * REAL_RATE, 3.0 * REAL_RATE, color='#EAF3E8', zorder=0)
    for a in arms:
        ax.plot(dens, pivb[a].values, marker=MK[a], ms=4.2, lw=1.35,
                color=COL[a], zorder=3)
        ax.axhline(fa0[a], color=COL[a], ls=':', lw=0.8, alpha=.55, zorder=1)
    style_x(ax)
    if pivb.min().min() <= 0.5:
        lo_, hi_ = ax.get_ylim()
        ax.set_ylim(min(-4.0, lo_), hi_)
    ax.set_ylabel('Background-only detections (per hour)')
    ax.set_title('(c) False positives fall with density',
                 loc='left', fontweight='bold', fontsize=8.2, pad=5)

    # (d) rank migration
    # 2026-12-06 重做：原版把「Spindle-free backgrounds 1.6-8.0x」与
    # 「Expert reference 0.3x, 4.8x」两个白底文本框压在 1st/2nd 的曲线上，
    # 字把线全盖住了。现在改为：①阈值证据移到面板上方的独立窄带，
    # 与曲线区完全分离；②文字竖排到图右侧、逐点贴着自己的三角标，
    # 既不压线也不互相叠；③曲线数据区缩到下方 60%。
    ax = axes[1, 1]
    th = thresholds()
    # 曲线数据区
    ax.set_ylim(4.62, 0.94)
    style_x(ax)
    ax.set_yticks([1, 2, 3, 4])
    ax.set_yticklabels(['1st', '2nd', '3rd', '4th'])
    ax.set_ylabel('Rank at that density')
    ax.set_title('(d) Reversal is segment-dependent',
                 loc='left', fontweight='bold', fontsize=8.2, pad=30)

    # —— 上方阈值证据带（axes 分数坐标 0.80~1.14，完全在曲线区之外）——
    y_multi, y_expert = 1.115, 1.020
    if 'multi' in th:
        mv = sorted(th['multi'])
        for xv in mv:
            ax.plot([xv], [y_multi], marker='^', ms=4.4, mfc='none',
                    mec='#B03A2E', mew=0.9, clip_on=False, zorder=6,
                    transform=ax.get_xaxis_transform())
        ax.plot([min(mv), max(mv)], [y_multi, y_multi], color='#C06B63',
                lw=0.8, ls='-', clip_on=False, zorder=5,
                transform=ax.get_xaxis_transform())
        # 文字压在带的上方（空心三角与文字保持间距，不相互压盖）
        ax.text(min(mv), y_multi + 0.030, SEG_TXT, fontsize=5.7,
                color='#8B3A34', ha='left', va='bottom', clip_on=False,
                transform=ax.get_xaxis_transform())
    if 'expert' in th:
        ev = sorted(th['expert'])
        for xv in ev:
            ax.plot([xv], [y_expert], marker='^', ms=4.4, mfc='none',
                    mec='#C98B2E', mew=0.9, clip_on=False, zorder=6,
                    transform=ax.get_xaxis_transform())
        ax.plot([min(ev), max(ev)], [y_expert, y_expert], color='#D0A45E',
                lw=0.8, ls='-', clip_on=False, zorder=5,
                transform=ax.get_xaxis_transform())
        ax.text(min(ev), y_expert + 0.030, EXP_TXT, fontsize=5.7,
                color='#8A5F17', ha='left', va='bottom', clip_on=False,
                transform=ax.get_xaxis_transform())

    # —— 曲线（画在证据带之后，保证线在最上层）——
    for a in arms:
        ys = [orders[r].index(a) + 1 for r in dens]
        ax.plot(dens, ys, marker=MK[a], ms=5, lw=1.6, color=COL[a], zorder=3)
        ax.axhline(base_order.index(a) + 1, color=COL[a], ls=':',
                   lw=0.8, alpha=.5, zorder=1)
    ax.set_ylim(4.62, 0.94)
    ax.axvspan(GEN_LO, GEN_HI, color='#FDECEA', zorder=0, alpha=0.55)
    ax.annotate('Published generator\n44.2-63.4/min',
                xy=(GEN_HI * 1.03, 4.52), xytext=(0, 0), textcoords='offset points',
                fontsize=5.6, color='#A33', va='center', ha='left',
                bbox=dict(boxstyle='round,pad=0.14', fc='white',
                          ec='none', alpha=.85))
    ax.set_xlabel('Injected slow-wave density (events/min, log scale)')

    handles = [Line2D([0], [0], color=COL[a], marker=MK[a], ms=5, lw=1.5,
                      label=NAME[a]) for a in arms]
    handles.append(Line2D([0], [0], color='#888888', ls=':', lw=1.0,
                          label='no-slow-wave baseline'))
    fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False,
               fontsize=7.0, columnspacing=1.2, handlelength=1.8,
               bbox_to_anchor=(0.5, 0.018))

    fig.subplots_adjust(left=0.098, right=0.988, top=0.912, bottom=0.155,
                        hspace=0.52, wspace=0.21)
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, 'fig6_dense_gradient.png')
    fig.savefig(p, dpi=340, facecolor='white', bbox_inches='tight',
                pad_inches=0.04)
    fig.savefig(p.replace('.png', '.pdf'), bbox_inches='tight',
                facecolor='white', pad_inches=0.04)
    print('saved:', p)
    print('thresholds used:', {k: [round(x, 2) for x in v]
                               for k, v in th.items()})


if __name__ == '__main__':
    main()