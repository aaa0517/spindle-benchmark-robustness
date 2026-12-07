# -*- coding: utf-8 -*-
"""Fig. 2（英文投稿稿）—— DREAMS excerpt 6 同一段真实 EEG 上的双专家判读分歧。

2026-12-06 版：把此前误写到 figs_en 的中文版 fig3 覆盖为英文版。
（中文版脚本已备份为 _build_fig3_zh_hold.py，中文稿另用。）

设计约束
  1. 全英文；
  2. 标题、注释、泳道名三者不重叠——波形行与注释行各自独立定位；
  3. 图内只有波形 + 色带 + 泳道 + 标尺，说明文字一律放在波形下方的独立行；
  4. 图例统一放整图底部（用户要求：图例一律在下方，不压面板）。

数据与口径与正文 III-D 完全一致：spindles/ 子集（CZ-A1, 200 Hz），
预处理 0.3–35 Hz 带通后降至 100 Hz，τ=0.5 s onset 一对一贪心匹配。
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
CODE = os.path.join(WORK, '02_代码')
OUT = os.path.join(WORK, '03_输出结果', '04_论文正式稿', '_英译', 'v2_20261202', 'figs_en')
DATA = os.path.join(WORK, '01_数据集', 'dreams', 'extracted', 'spindles')
sys.path.insert(0, CODE)

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'axes.labelsize': 8.4, 'xtick.labelsize': 7.6, 'ytick.labelsize': 7.6,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': 0.7, 'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
    'xtick.major.size': 2.4, 'ytick.major.size': 2.4,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})

INK, INK2 = '#22242A', '#5A5C63'
BOTH, ONLY1, ONLY2 = '#2F7D4F', '#B33A3A', '#1F5FA8'
A_FILL = 0.13
GRID = dict(color='#9A9CA2', lw=0.5, alpha=0.13)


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
    """τ=0.5 s 起点差一对一贪心（与正文 III-D 同口径）。"""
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
    from load_dreams_spindle import load_excerpt
    d = load_excerpt(6)
    xf = np.asarray(d['x'], dtype=float)
    fs = float(d['fs'])
    t = np.arange(len(xf)) / fs
    lead = d['lead']

    v1 = [(o, dd) for o, dd in
          load(os.path.join(DATA, 'Visual_scoring1_excerpt6.txt')) if o < 885]
    v2 = [(o, dd) for o, dd in
          load(os.path.join(DATA, 'Visual_scoring2_excerpt6.txt')) if o < 885]
    M, O1, O2 = match(v1, v2)

    panels = [
        dict(t0=861.0, t1=880.0, tag='(a)',
             title='Unambiguous region: textbook spindles, both experts agree',
             note='Green: marked by both experts. Two events, onsets differing by '
                  '0.06 s and 0.15 s.'),
        dict(t0=798.0, t1=824.0, tag='(b)',
             title='Dense region: same waveform, expert 1 marks 6 events, expert 2 accepts 2',
             note='Red: marked by expert 1 alone (five events); blue: expert 2 alone. '
                  'The annotation density, not the signal, carries the disagreement.'),
        dict(t0=128.0, t1=148.0, tag='(c)',
             title='Borderline region: spindle-like, but possibly a 12 Hz background rhythm',
             note='Red event at 141.5 s: expert 1 only. The green event was accepted by both.'),
    ]

    # 2026-12-06 重写布局：此前 fig.text + 手算 y 反复出现「注释压下一块标题」。
    # 改为 GridSpec 每块三行（标题 / 波形+泳道 / 注释），行距由布局常数固定，
    # 标题与注释写在独立的文字轴上，不再与波形抢同一段 figure 坐标。
    n = len(panels)
    fig = plt.figure(figsize=(7.1, 8.6))
    row_h = [0.024, 1.0, 0.018]          # 标题 / 波形 / 注释 的相对高度（等高，只放一行）
    gs = fig.add_gridspec(n * 3, 1, height_ratios=row_h * n,
                          hspace=1.15, left=0.135, right=0.985,
                          top=0.955, bottom=0.075)
    axes, txts = [], []
    for i in range(n):
        a_title = fig.add_subplot(gs[i * 3 + 0])
        a_wave = fig.add_subplot(gs[i * 3 + 1])
        a_note = fig.add_subplot(gs[i * 3 + 2])
        for a in (a_title, a_note):
            a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_visible(False)
            a.patch.set_alpha(0)
        axes.append(a_wave)
        txts.append((a_title, a_note))

    Y1, Y2, HG = 1.06, 1.185, 0.09       # 泳道（axes 分数 y），顶端≈1.275

    for gi, (w, (a_title, a_note)) in enumerate(zip(panels, txts)):
        ax = axes[gi]
        t0, t1 = w['t0'], w['t1']
        m = (t >= t0) & (t <= t1)
        ylo, yhi = np.percentile(xf[m], 0.3), np.percentile(xf[m], 99.7)
        pad = (yhi - ylo) * 0.10
        ax.set_ylim(ylo - pad, yhi + pad)

        for o, dd in O2:
            if t0 <= o <= t1:
                ax.axvspan(o, o + dd, color=ONLY2, alpha=A_FILL, lw=0, zorder=1)
        for (e1, e2) in M:
            lo = min(e1[0], e2[0])
            hi = max(e1[0] + e1[1], e2[0] + e2[1])
            if t0 <= e1[0] <= t1:
                ax.axvspan(lo, hi, color=BOTH, alpha=A_FILL, lw=0, zorder=1)
        for o, dd in O1:
            if t0 <= o <= t1:
                ax.axvspan(o, o + dd, color=ONLY1, alpha=A_FILL, lw=0, zorder=1)

        ax.plot(t[m], xf[m], color=INK, lw=0.68, zorder=4)
        ax.set_xlim(t0, t1)
        ax.grid(axis='y', **GRID)
        ax.set_axisbelow(True)
        ax.set_ylabel('%s (uV)' % lead, color=INK2, labelpad=2)
        ax.tick_params(axis='both', colors=INK2, pad=2.2)
        if gi < n - 1:
            ax.tick_params(axis='x', labelbottom=False)
        else:
            ax.set_xlabel('Time within excerpt (s)', color=INK2, labelpad=3)

        span = t1 - t0
        xft = ax.get_xaxis_transform()

        for (e1, e2) in M:
            if t0 <= e1[0] <= t1:
                ax.add_patch(Rectangle((e1[0], Y1), max(e1[1], span * 0.010), HG,
                                       transform=xft, fc=BOTH, ec='none',
                                       clip_on=False, zorder=6))
                ax.add_patch(Rectangle((e2[0], Y2), max(e2[1], span * 0.010), HG,
                                       transform=xft, fc=BOTH, ec='none',
                                       clip_on=False, zorder=6))
        for o, dd in O1:
            if t0 <= o <= t1:
                ax.add_patch(Rectangle((o, Y1), max(dd, span * 0.010), HG,
                                       transform=xft, fc=ONLY1, ec='none',
                                       clip_on=False, zorder=6))
        for o, dd in O2:
            if t0 <= o <= t1:
                ax.add_patch(Rectangle((o, Y2), max(dd, span * 0.010), HG,
                                       transform=xft, fc=ONLY2, ec='none',
                                       clip_on=False, zorder=6))

        for yy, lab in ((Y1 + HG / 2, 'Expert 1'), (Y2 + HG / 2, 'Expert 2')):
            ax.text(-0.020, yy, lab, transform=ax.transAxes, fontsize=7.2,
                    color=INK2, ha='right', va='center', clip_on=False)

        a_title.text(0.0, 1.0, w['tag'], fontsize=9.2, fontweight='bold',
                     color=INK, ha='left', va='center', transform=a_title.transAxes)
        a_title.text(0.036, 1.0, w['title'], fontsize=8.0, color=INK,
                     ha='left', va='center', transform=a_title.transAxes)

        a_note.text(0.0, 1.0, w['note'], fontsize=7.2, color=INK2,
                    ha='left', va='center', linespacing=1.4,
                    transform=a_note.transAxes)

        # 时间标尺
        x0 = t1 - span * 0.115
        ybar = ax.get_ylim()[0] + (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.075
        ax.plot([x0, x0 + 2.0], [ybar, ybar], color=INK, lw=2.3,
                solid_capstyle='butt', zorder=8)
        ax.text(x0 + 2.0 + span * 0.008, ybar, '2 s', fontsize=7.0, color=INK,
                va='center', ha='left', zorder=8,
                bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.9))

    # 整图图例：底部居中
    handles = [
        Rectangle((0, 0), 1, 1, fc=BOTH, alpha=0.32, ec='none',
                  label='Both experts'),
        Rectangle((0, 0), 1, 1, fc=ONLY1, alpha=0.32, ec='none',
                  label='Expert 1 only'),
        Rectangle((0, 0), 1, 1, fc=ONLY2, alpha=0.32, ec='none',
                  label='Expert 2 only'),
        Line2D([], [], color=INK, lw=0.7, label='EEG (%s, 0.3-35 Hz)' % lead),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False,
               fontsize=7.4, bbox_to_anchor=(0.55, 0.010),
               handlelength=1.4, columnspacing=2.0, handletextpad=0.5)

    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, 'fig2_expert_disagreement.png')
    fig.savefig(p, dpi=340, bbox_inches='tight', facecolor='white', pad_inches=0.05)
    fig.savefig(p.replace('.png', '.pdf'), bbox_inches='tight', facecolor='white',
                pad_inches=0.05)
    print('saved:', p)
    print('matched=%d  only1=%d  only2=%d' % (len(M), len(O1), len(O2)))


if __name__ == '__main__':
    main()