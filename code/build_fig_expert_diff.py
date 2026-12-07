# -*- coding: utf-8 -*-
"""组会教学图 v2：真实 EEG 上双专家纺锤判读分歧（DREAMS excerpt6, C3-A1）

v2 改动（按用户反馈）：
  1. 不再依赖图例——每个被标注的事件段在波形上直接打**同色淡底**，
     有色底的波形段 = 对应人标出的纺锤；
  2. 每个面板直接给箭头文字标注指出争议点；
  3. 面板标题与色带拉开距离、泳道名放左侧，消除文字重叠。

三个窗口（τ=0.5 onset 一对一贪心，与正文 3.6 同口径）：
  (a) 861-880 s 明确区  (b) 798-824 s 密集分歧区  (c) 128-148 s 边缘区
预处理 = 论文主口径：0.3-35 Hz 带通（fs=100）。
输出：03_输出结果/03_结果表与图表/组会_双专家判读分歧波形.png/.pdf
"""
import os
import sys

import numpy as np
from scipy.signal import butter, filtfilt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig_style_T2 import rc, INK, INK2, RES  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import edf_lib as E  # noqa: E402

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..',
                    '01_数据集', 'dreams', 'extracted', 'spindles')

# 三类事件的固定语义色
BOTH = '#3C8F5A'   # 两人一致
ONLY1 = '#C0504D'  # 仅专家 1
ONLY2 = '#1F5FA8'  # 仅专家 2
A_FILL = 0.16      # 波形淡底透明度


def load(fn):
    ev = []
    for line in open(fn, encoding='utf-8'):
        p = line.strip().split()
        if len(p) == 2:
            try:
                ev.append((float(p[0]), float(p[1])))
            except ValueError:
                pass
    return ev


def match(v1, v2, tau=0.5):
    pairs = sorted((abs(a[0] - b[0]), i, j)
                   for i, a in enumerate(v1) for j, b in enumerate(v2))
    u1, u2, M = set(), set(), []
    for d, i, j in pairs:
        if d > tau:
            break
        if i in u1 or j in u2:
            continue
        u1.add(i)
        u2.add(j)
        M.append((v1[i], v2[j]))
    O1 = [v1[i] for i in range(len(v1)) if i not in u1]
    O2 = [v2[j] for j in range(len(v2)) if j not in u2]
    return M, O1, O2


def main():
    rc()
    # ⚠️ 信号必须取 spindles/ 子集（与 Visual_scoring 标注同源：CZ-A1, 200 Hz）。
    #    artifacts/ 子集是另一段记录窗，时间基不同——v1 曾错用导致标注与波形错位。
    #    直接复用主流程装载器，保证与论文主表同一信号、同一预处理（0.3-35 Hz → 100 Hz）。
    from load_dreams_spindle import load_excerpt
    d = load_excerpt(6)
    xf = np.asarray(d['x'], dtype=float)
    fs = float(d['fs'])
    t = np.arange(len(xf)) / fs
    lead = d['lead']

    sp = DATA
    v1 = [(o, dd) for o, dd in load(os.path.join(sp, 'Visual_scoring1_excerpt6.txt')) if o < 885]
    v2 = [(o, dd) for o, dd in load(os.path.join(sp, 'Visual_scoring2_excerpt6.txt')) if o < 885]
    M, O1, O2 = match(v1, v2)

    wins = [
        dict(t0=861, t1=880, pan='(a)',
             ttl='明确区：教科书式纺锤，两位专家意见一致',
             note='绿底 = 两人一致：各标 2 个，\n起点只差 0.06 / 0.15 秒',
             ax_pt=(871.1, 1.05), tx_pt=(0.03, 0.80)),
        dict(t0=798, t1=824, pan='(b)',
             ttl='密集区：同一段波形，专家 1 标 6 个、专家 2 只认 2 个',
             note='这 5 段红底：专家 1 判为纺锤，\n专家 2 不认可',
             ax_pt=(807.4, 1.05), tx_pt=(0.03, 0.80)),
        dict(t0=128, t1=148, pan='(c)',
             ttl='边缘区：像纺锤、但也可能只是 12 Hz 左右背景节律',
             note='红底这一段（141.5 s）：\n只有专家 1 判为纺锤',
             ax_pt=(141.8, 1.05), tx_pt=(0.03, 0.80)),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.0),
                             gridspec_kw={'hspace': 0.78})

    Y1, Y2, HG = 1.03, 1.175, 0.105  # 两条泳道（axes 分数坐标）

    for ax, w in zip(axes, wins):
        t0, t1 = w['t0'], w['t1']
        m = (t >= t0) & (t <= t1)
        ylo = np.percentile(xf[m], 0.3) - 18
        yhi = np.percentile(xf[m], 99.7) + 18
        ax.set_ylim(ylo, yhi)

        # ── 事件段直接在波形上打同色淡底（画在波形之下）──
        for o, d in O2:
            if t0 <= o <= t1:
                ax.axvspan(o, o + d, color=ONLY2, alpha=A_FILL, zorder=1)
        for (e1, e2) in M:
            lo = min(e1[0], e2[0])
            hi = max(e1[0] + e1[1], e2[0] + e2[1])
            if t0 <= e1[0] <= t1:
                ax.axvspan(lo, hi, color=BOTH, alpha=A_FILL, zorder=1)
        for o, d in O1:
            if t0 <= o <= t1:
                ax.axvspan(o, o + d, color=ONLY1, alpha=A_FILL, zorder=1)

        ax.plot(t[m], xf[m], color=INK, lw=0.85, zorder=3)
        ax.set_xlim(t0, t1)
        ax.set_ylabel('%s (μV)' % lead)
        ax.set_xlabel('时间 (s)')

        # ── 泳道色带（与淡底同色，起"是谁标的"索引作用）──
        for (e1, e2) in M:
            if t0 <= e1[0] <= t1:
                ax.add_patch(Rectangle((e1[0], Y1), max(e1[1], 0.35), HG,
                                       transform=ax.get_xaxis_transform(),
                                       fc=BOTH, ec='none', clip_on=False))
                ax.add_patch(Rectangle((e2[0], Y2), max(e2[1], 0.35), HG,
                                       transform=ax.get_xaxis_transform(),
                                       fc=BOTH, ec='none', clip_on=False))
        for o, d in O1:
            if t0 <= o <= t1:
                ax.add_patch(Rectangle((o, Y1), max(d, 0.35), HG,
                                       transform=ax.get_xaxis_transform(),
                                       fc=ONLY1, ec='none', clip_on=False))
        for o, d in O2:
            if t0 <= o <= t1:
                ax.add_patch(Rectangle((o, Y2), max(d, 0.35), HG,
                                       transform=ax.get_xaxis_transform(),
                                       fc=ONLY2, ec='none', clip_on=False))

        # 泳道名（左侧，不压任何元素）
        xl, xr = ax.get_xlim()
        span = xr - xl
        ax.text(xl - span * 0.012, Y1 + HG / 2, '专家 1',
                transform=ax.get_xaxis_transform(), fontsize=8.2, color=INK2,
                ha='right', va='center', clip_on=False)
        ax.text(xl - span * 0.012, Y2 + HG / 2, '专家 2',
                transform=ax.get_xaxis_transform(), fontsize=8.2, color=INK2,
                ha='right', va='center', clip_on=False)

        # 标题放最上（色带顶约 1.28，pad 加大避免重叠）
        ax.set_title(w['ttl'], loc='left', fontsize=9.8, color=INK, pad=34)
        ax.text(-0.02, 1.44, w['pan'], transform=ax.transAxes, fontsize=10.5,
                fontweight='bold', ha='center', va='center', color=INK,
                bbox=dict(boxstyle='round,pad=0.3', fc='#E8E8E6', ec='none'),
                clip_on=False)

        # 直接箭头标注（文字放在色带上方的留白区）
        ax.annotate(w['note'], xy=w['ax_pt'], xytext=w['tx_pt'],
                    xycoords=('data', 'axes fraction'),
                    textcoords=('axes fraction', 'axes fraction'),
                    fontsize=8.6, color=INK, va='center', ha='left', zorder=8,
                    bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#C9C9C6',
                              lw=0.7, alpha=0.92),
                    arrowprops=dict(arrowstyle='-|>', color=INK2, lw=1.0,
                                    connectionstyle='arc3,rad=-0.15'))

        # 标尺（右下角内部，白底框防压波形）
        ax.plot([t1 - span * 0.16, t1 - span * 0.06],
                [ylo + (yhi - ylo) * 0.08] * 2,
                color=INK, lw=2.6, solid_capstyle='butt', zorder=7)
        ax.text(t1 - span * 0.01, ylo + (yhi - ylo) * 0.08, '2 s',
                fontsize=7.6, color=INK, va='center', ha='left', zorder=7,
                bbox=dict(boxstyle='round,pad=0.18', fc='white', ec='none', alpha=0.85))

    fig.subplots_adjust(top=0.865, bottom=0.062, left=0.095, right=0.985)
    out = os.path.join(RES, '组会_双专家判读分歧波形')
    fig.savefig(out + '.png', dpi=340, bbox_inches='tight', facecolor='white')
    fig.savefig(out + '.pdf', bbox_inches='tight', facecolor='white')
    print('saved:', out)


if __name__ == '__main__':
    main()
