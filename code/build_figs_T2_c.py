# -*- coding: utf-8 -*-
"""build_figs_T2_c.py —— fig11–fig14 按 T2「期刊叙事」样式重绘（第 5 章）

fig11 慢波密集梯度四联图｜fig12 慢波机制链｜fig13 三版本对照｜fig14 2×2 析因
取数逻辑沿用 plot_dense_gradient.py / compare_sim_three_versions.py /
plot_2x2_multi.py / plot_sw_dose_response.py，仅换样式、清结论句标题。
"""
import os
import io
import json
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fig_style_T2 import (rc, letter, title, shared_legend, arm_handles,
                          save, ARM, ORDER, NAME, SHORT, COL,
                          GOOD, BAD, INK, INK2, INK3, BASE)

WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
MK = {'B1_YASA': 'o', 'B2_Spindler': 's', 'B4_SUMO': '^', 'B5_OSPN': 'D'}

REAL_RATE = 0.7
TOL = 0.02
GEN_LO, GEN_HI = 44.2, 63.4
TICKS = [0.358, 0.716, 1.432, 2.864, 5.727, 11.455, 22.909, 45.818]
TICKLBL = ['0.36', '0.72', '1.43', '2.86', '5.73', '11.5', '22.9', '45.8']
BASE_COND = '0 无慢波（基线）'
REALBAND = '#E8F1E6'


def J(fn, base=RES):
    return json.load(io.open(os.path.join(base, fn), 'r', encoding='utf-8'))


def xlog(ax, xlabel='注入慢波密度（个/min，对数）'):
    ax.set_xscale('log')
    ax.set_xlim(TICKS[0] * 0.76, TICKS[-1] * 1.44)
    ax.set_xticks(TICKS)
    ax.set_xticklabels(TICKLBL, fontsize=BASE - 2.2)
    ax.set_xlabel(xlabel)


def shape_of(v):
    dv = np.diff(np.asarray(v, dtype=float))
    s = np.sign(np.round(dv, 12))
    nz = s[s != 0]
    if len(nz) == 0:
        return '持平'
    chg = int(np.sum(nz[1:] != nz[:-1]))
    if chg == 0:
        return '单调下降' if nz[0] < 0 else '单调上升'
    if chg == 1 and nz[0] > 0:
        return '先升后降'
    if chg == 1 and nz[0] < 0:
        return '先降后升'
    return '非单调波动'


# ══════════════════════════════════════════════════════════════
def fig11_dense_gradient():
    """慢波密度密集梯度：只变密度时四臂行为"""
    rc()
    d = pd.read_csv(os.path.join(RES, 'SIM_慢波密集梯度_逐条件.csv'),
                    encoding='utf-8-sig')
    arms = [a for a in ORDER if a in set(d.arm)]
    sp = d[d.cond_kind == 'bg+sp']
    gb = d[d.cond_kind == 'bg']
    base = sp[sp.cond == BASE_COND].set_index('arm')['f1']
    fa0 = gb[gb.cond == BASE_COND].set_index('arm')['fa_per_h']

    g = sp[(sp.cond != BASE_COND) & (~sp.cond.str.startswith('REF'))]
    piv = g.pivot_table(index='sw_per_min', columns='arm', values='f1').sort_index()
    gb2 = gb[(gb.cond != BASE_COND) & (~gb.cond.str.startswith('REF'))]
    pivb = gb2.pivot_table(index='sw_per_min', columns='arm',
                           values='fa_per_h').sort_index()
    dens = piv.index.values

    stats = {}
    for a in arms:
        v = (piv[a] - base[a]).values
        first = next((k for k in range(len(v)) if abs(v[k]) >= TOL), None)
        stats[a] = dict(v=v, first=first, shape=shape_of(v))
    crosses = [(stats[a]['first'], a) for a in arms if stats[a]['first'] is not None]
    k_first, a_first = min(crosses) if crosses else (None, None)

    base_order = tuple(sorted(arms, key=lambda a: -base[a]))
    orders = {r: tuple(sorted(arms, key=lambda a: -piv.loc[r, a])) for r in dens}
    flip = next((r for r in dens if orders[r] != base_order), None)

    fig = plt.figure(figsize=(7.6, 7.4))
    gs = fig.add_gridspec(2, 2, hspace=0.52, wspace=0.30,
                          left=0.105, right=0.975, top=0.875, bottom=0.155)

    def band(ax):
        ax.axvspan(0.5 * REAL_RATE, 3.0 * REAL_RATE, color=REALBAND, zorder=0)

    # ── (a) F1 绝对 ──
    ax = fig.add_subplot(gs[0, 0])
    band(ax)
    for a in arms:
        ax.plot(dens, piv[a].values, marker=MK[a], ms=3.6, lw=1.5,
                color=ARM[a], zorder=3, mec='white', mew=0.5)
        ax.axhline(base[a], color=ARM[a], ls=':', lw=0.9, alpha=0.60, zorder=1)
    xlog(ax)
    ax.set_ylim(0, 1.04)
    ax.set_ylabel('pooled $F_1$')
    title(ax, '$F_1$ 随慢波密度')
    letter(ax, 'a')

    # ── (b) ΔF1 ──
    ax = fig.add_subplot(gs[0, 1])
    band(ax)
    ax.axhspan(-TOL, TOL, color='#F0F0EE', zorder=0)
    ax.axhline(0, color='#3A3A3A', lw=0.9, zorder=1)
    for a in arms:
        ax.plot(dens, stats[a]['v'], marker=MK[a], ms=3.6, lw=1.5,
                color=ARM[a], zorder=3, mec='white', mew=0.5)
    xlog(ax)
    y0, y1 = ax.get_ylim()
    ax.set_ylim(y0 - 0.03, y1 + (y1 - y0) * 0.10)
    ax.set_ylabel(r'$\Delta F_1$（相对无慢波基线）')
    title(ax, '相对基线的变化')
    letter(ax, 'b')

    # ── (c) 误报率 ──
    ax = fig.add_subplot(gs[1, 0])
    band(ax)
    for a in arms:
        ax.plot(dens, pivb[a].values, marker=MK[a], ms=3.6, lw=1.5,
                color=ARM[a], zorder=3, mec='white', mew=0.5)
        ax.axhline(fa0[a], color=ARM[a], ls=':', lw=0.9, alpha=0.60, zorder=1)
    xlog(ax)
    if pivb.min().min() <= 0.5:
        lo_, hi_ = ax.get_ylim()
        ax.set_ylim(min(-4.0, lo_), hi_)
    ax.set_ylabel('纯背景误报（个/h）')
    title(ax, '纯背景误报随密度')
    letter(ax, 'c')

    # ── (d) 名次迁移 ──
    ax = fig.add_subplot(gs[1, 1])
    ax.axvspan(GEN_LO, GEN_HI, color='#F8E3E0', zorder=0)
    for a in arms:
        ys = [orders[r].index(a) + 1 for r in dens]
        ax.plot(dens, ys, marker=MK[a], ms=5.0, lw=1.6, color=ARM[a], zorder=3,
                mec='white', mew=0.5)
        ax.axhline(base_order.index(a) + 1, color=ARM[a], ls=':', lw=0.9,
                   alpha=0.55, zorder=1)
    xlog(ax)
    ax.set_yticks([1, 2, 3, 4])
    ax.set_yticklabels(['第1', '第2', '第3', '第4'])
    ax.set_ylim(4.55, 0.45)
    ax.set_ylabel('名次')
    if flip is not None:
        ax.axvline(flip, color=BAD, ls='--', lw=1.0, zorder=2)
    title(ax, '名次迁移')
    letter(ax, 'd')

    h, l = arm_handles(arms)
    h.append(Line2D([0], [0], color='#8A8A8E', ls=':', lw=1.0))
    l.append('同色点线 = 该臂无慢波基线')
    h.append(Rectangle((0, 0), 1, 1, fc=REALBAND, ec='none'))
    l.append('真实密度 0.35–2.1 个/min')
    shared_legend(fig, h, l, ncol=3, y=0.015, bottom=True)

    if flip is not None and a_first is not None:
        print('    首次翻转 %.1f×；最早越界 %s @ %.2f 个/min'
              % (flip / REAL_RATE, SHORT[a_first], dens[k_first]))
    return save(fig, 'fig11_慢波密集梯度')


# ══════════════════════════════════════════════════════════════
def fig12_sw_mechanism():
    """慢波机制链：剂量-反应（绝对 F1）＋ 相对基线的降幅"""
    rc()
    d = pd.read_csv(os.path.join(RES, 'SIM_慢波密集梯度_逐条件.csv'),
                    encoding='utf-8-sig')
    arms = [a for a in ORDER if a in set(d.arm)]
    sp = d[d.cond_kind == 'bg+sp']
    base = sp[sp.cond == BASE_COND].set_index('arm')['f1']
    g = sp[(sp.cond != BASE_COND) & (~sp.cond.str.startswith('REF'))]
    piv = g.pivot_table(index='sw_per_min', columns='arm', values='f1').sort_index()
    dens = piv.index.values

    fig = plt.figure(figsize=(7.6, 4.4))
    gs = fig.add_gridspec(1, 2, wspace=0.30, left=0.105, right=0.975,
                          top=0.855, bottom=0.185)

    # ── (a) 绝对 F1 ──
    ax = fig.add_subplot(gs[0, 0])
    ax.axvspan(0.5 * REAL_RATE, 3.0 * REAL_RATE, color=REALBAND, zorder=0)
    for a in arms:
        ax.plot(dens, piv[a].values, marker=MK[a], ms=3.6, lw=1.6,
                color=ARM[a], zorder=3, mec='white', mew=0.5)
        ax.axhline(base[a], color=ARM[a], ls=':', lw=0.9, alpha=0.55, zorder=1)
    xlog(ax)
    ax.set_ylim(0, 1.04)
    ax.set_ylabel('pooled $F_1$')
    title(ax, '绝对水平')
    letter(ax, 'a', x=-0.145)

    # ── (b) 相对基线的降幅 ──
    ax = fig.add_subplot(gs[0, 1])
    ax.axvspan(0.5 * REAL_RATE, 3.0 * REAL_RATE, color=REALBAND, zorder=0)
    ax.axhline(0, color='#3A3A3A', lw=0.9, zorder=1)
    ax.axhspan(-TOL, TOL, color='#F0F0EE', zorder=0)
    for a in arms:
        ax.plot(dens, (piv[a] - base[a]).values, marker=MK[a], ms=3.6, lw=1.6,
                color=ARM[a], zorder=3, mec='white', mew=0.5)
    xlog(ax)
    ax.set_ylabel(r'$\Delta F_1$（相对无慢波基线）')
    title(ax, '相对基线')
    letter(ax, 'b', x=-0.145)

    h, l = arm_handles(arms)
    h.append(Rectangle((0, 0), 1, 1, fc=REALBAND, ec='none'))
    l.append('真实密度 0.35–2.1 个/min')
    shared_legend(fig, h, l, ncol=3, y=0.015, bottom=True)
    return save(fig, 'fig12_慢波机制链')


def fig13_three_versions():
    """三版本对照：初版 / QPS / 生理版 + 真实臂"""
    rc()
    G = J('SIM_汇总.json')
    Q = J('QPS_SIM_汇总.json')
    P = J('PHYSIO_SIM_汇总.json')
    mt = pd.read_csv(os.path.join(RES, '主表_四算法两口径.csv'))
    mt = mt[(mt['口径'] == '全时段（不用分期）') & (mt['导联'] == '跨导联合计')]
    _km = {'B1_YASA': 'B1 YASA', 'B2_Spindler': 'B2 Spindler',
           'B4_SUMO': 'B4 SUMO', 'B5_OSPN': 'B5 OpenSpindleNet'}
    real = {k: float(mt[mt['算法'].str.startswith(v)]['F1'].iloc[0])
            for k, v in _km.items()}

    VER = [('初版（49.2 慢波/min）', G, '#9A9A9E'),
           ('QPS 生成器', Q, '#7E6BA8'),
           ('生理版（0.7 慢波/min）', P, '#3C8F5A')]

    fig = plt.figure(figsize=(7.6, 6.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.10], hspace=0.56,
                          left=0.105, right=0.975, top=0.875, bottom=0.095)

    # ── (a) 四臂 F1：三版本 + 真实臂 ──
    ax = fig.add_subplot(gs[0])
    x = np.arange(4)
    w = 0.195
    for k, (lab, dd, col) in enumerate(VER):
        vv = [dd[a]['f1'] for a in ORDER]
        ax.bar(x + (k - 1.5) * w, vv, w, label=lab, color=col,
               zorder=3, ec='white', lw=0.5)
    ax.plot(x, [real[a] for a in ORDER], ls='none', marker='_', ms=17,
            mew=2.0, color=INK, zorder=5, label='真实数据臂')
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[a] for a in ORDER])
    ax.set_ylabel('pooled $F_1$')
    ax.set_ylim(0, 1.10)
    title(ax, '三个仿真版本与真实臂的 $F_1$')
    letter(ax, 'a')

    # ── (b) 名次阶梯：哪一版与真实臂同序 ──
    ax = fig.add_subplot(gs[1])
    real_rank = sorted(ORDER, key=lambda a: -real[a])
    cols = [(real_rank, '真实数据臂', INK)] + \
           [(sorted(ORDER, key=lambda a: -dd[a]['f1']), lab, col)
            for lab, dd, col in VER]
    for k, (rk, lab, col) in enumerate(cols):
        for i, a in enumerate(rk):
            ax.add_patch(Rectangle((k * 1.10, 3.20 - i), 1.00, 0.68,
                                   color=ARM[a], alpha=0.90, ec='none'))
            ax.text(k * 1.10 + 0.50, 3.54 - i, NAME[a], ha='center',
                    va='center', fontsize=BASE - 2.6, color='white',
                    fontweight='bold')
        ax.text(k * 1.10 + 0.50, 4.06, lab, ha='center', va='bottom',
                fontsize=BASE - 2.2, color=col, fontweight='bold',
                wrap=True)
    ax.set_xlim(-0.08, 4.42)
    ax.set_ylim(-0.10, 4.52)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_visible(False)
    title(ax, '名次')
    letter(ax, 'b', x=-0.055)

    # ⚠️ ax.get_legend_handles_labels() 只拿到【当前轴】的句柄，a 面板的图例
    #    会整体丢失（本轮实测：图里没有任何图例，读者无从知道灰/紫/绿是哪一版）
    #    → 手工构造，并且必须包含"黑色横线 = 真实数据臂"
    from matplotlib.lines import Line2D as _L
    h = [Rectangle((0, 0), 1, 1, fc=c, ec='none') for _, _, c in VER]
    l = [lab for lab, _, _ in VER]
    h.append(_L([0], [0], ls='none', marker='_', ms=11, mew=2.0, color=INK))
    l.append('真实数据臂')
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.972),
               ncol=4, handlelength=1.1, handleheight=0.9,
               columnspacing=1.2, frameon=False, fontsize=BASE - 1.8)
    return save(fig, 'fig13_三版本对照')


# ══════════════════════════════════════════════════════════════
def fig14_multi_2x2():
    """2×2 析因（多段）：密度是主因"""
    rc()
    df = pd.read_csv(os.path.join(RES, 'SIM_慢波2x2析因_多段.csv'),
                     encoding='utf-8-sig')
    js = J('SIM_慢波2x2析因_多段_汇总.json')
    C0 = '0 无慢波（基线）'
    C1 = 'P1 密度生理/幅度原样'
    C2 = 'P2 密度生理/幅度生理'
    CD = 'D 密度原样/幅度原样（1×）'
    segs = list(dict.fromkeys(df['seg']))
    piv = {s: df[df['seg'] == s].pivot_table(index='cond', columns='arm',
                                             values='f1') for s in segs}
    rsw = {s: float(df[df['seg'] == s]['real_sw_per_min'].iloc[0]) for s in segs}
    rev = {v: k for k, v in NAME.items()}
    real_key = [rev[nm] for nm in js['real_order']]

    fig = plt.figure(figsize=(7.6, 7.4))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.30, 0.95, 0.85], hspace=0.62,
                          left=0.185, right=0.975, top=0.875, bottom=0.135)

    # ── (a) 分段 ΔF1 ──
    ax = fig.add_subplot(gs[0])
    show = [(C2, 'P2', 0.92), (C1, 'P1', 0.42)]
    bh = 0.105
    yticks, seg_span = [], {}
    y = 0.0
    for s in segs:
        base = piv[s].loc[C0]
        y0 = y
        for c, cn, al in show:
            for j, a in enumerate(ORDER):
                v = float(piv[s].loc[c, a] - base[a])
                ax.barh(y + (j - 1.5) * bh, v, bh * 0.86, color=ARM[a],
                        edgecolor='white', lw=0.4, alpha=al, zorder=3)
            yticks.append(y)
            y += 0.56
        seg_span[s] = (y0 - 0.28, y - 0.28)
        y += 0.40
    ax.axvline(0, color='#3A3A3A', lw=0.9, zorder=4)
    ax.set_yticks(yticks)
    ax.set_yticklabels([''] * len(yticks))
    ax.invert_yaxis()
    # x 范围按实际数据收缩（原 ±0.085 会让左侧留一大片空白，柱子挤在右半边）
    _allv = [float(piv[s].loc[c, a] - piv[s].loc[C0, a])
             for s in segs for c, _, _ in show for a in ORDER]
    _lo, _hi = min(min(_allv), -0.022), max(max(_allv), 0.022)
    pad = (_hi - _lo) * 0.12
    ax.set_xlim(_lo - pad, _hi + pad)
    for v in (-0.02, 0.02):
        ax.axvline(v, color='#7A7A7E', ls=':', lw=0.9, zorder=2)
    for s in segs:
        y0, y1 = seg_span[s]
        ax.annotate('%s\n%.2f 个/min' % (s, rsw[s]),
                    xy=(0.0, (y0 + y1) / 2.0),
                    xycoords=ax.get_yaxis_transform(),
                    xytext=(-62, 0), textcoords='offset points',
                    fontsize=BASE - 2.4, va='center', ha='left', color=INK,
                    linespacing=1.35,
                    bbox=dict(boxstyle='round,pad=0.28', fc='#F2F2F0',
                              ec='#C8C8C6', lw=0.6))
        if s != segs[0]:
            ax.axhline(y0 - 0.20, color='#E0E0DE', lw=1.0)
    ax.set_ylim(y - 0.58, -0.58)
    ax.set_xlabel(r'$\Delta F_1$（相对同段无慢波基线）')
    ax.grid(alpha=0.22, ls=':', axis='x')
    title(ax, r'三个背景下 P1 与 P2 的 $\Delta F_1$')
    letter(ax, 'a', x=-0.315)

    # ── (b) 名次迁移 ──
    ax = fig.add_subplot(gs[1])
    conds_b = [(C0, '基线'), (C2, 'P2 双生理'), (CD, 'D 全原样')]
    for a in ORDER:
        ys = []
        for c, _ in conds_b:
            order = sorted(ORDER, key=lambda k: -np.mean(
                [float(piv[s].loc[c, k]) for s in segs if c in piv[s].index]))
            ys.append(order.index(a) + 1)
        ax.plot(range(3), ys, marker=MK[a], ms=5.0, lw=1.6, color=ARM[a],
                zorder=3, mec='white', mew=0.6)
    for i, a in enumerate(real_key):
        ax.axhline(i + 1, color=ARM[a], ls=':', lw=0.9, alpha=0.55, zorder=1)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels([nm for _, nm in conds_b])
    ax.set_yticks([1, 2, 3, 4])
    ax.set_yticklabels(['第1', '第2', '第3', '第4'])
    ax.set_xlim(-0.32, 2.32)
    ax.set_ylim(4.55, 0.62)
    ax.set_ylabel('名次')
    title(ax, '名次迁移（虚线 = 真实臂）')
    letter(ax, 'b', x=-0.315)

    # ── (c) 密度 vs max|ΔF1| ──
    ax = fig.add_subplot(gs[2])
    xs = [rsw[s] for s in segs]
    ys = [js['summary'][s]['max_abs_delta_P2'] for s in segs]
    ref = 0.052
    ax.axhline(ref, color='#6A6A6E', ls='--', lw=1.0, zorder=1)
    # ⚠️ 贴左边会把 y 轴顶部刻度 0.06 压住（实测踩过）→ 移到右端
    ax.text(max(xs) * 1.80, ref * 1.04, '相邻名次最小差 0.052',
            fontsize=BASE - 2.6, va='bottom', ha='right', color=INK3)
    for s, x, yv in zip(segs, xs, ys):
        ax.plot([x, x], [0, yv], color=BAD, lw=1.3, alpha=0.50, zorder=2)
        ax.scatter([x], [yv], s=48, c=BAD, zorder=4, edgecolor='white', lw=1.0)
        ax.annotate('%s  %.3f' % (s, yv), (x, yv), textcoords='offset points',
                    xytext=(9, 5), ha='left', va='bottom',
                    fontsize=BASE - 2.6, color=INK)
    ax.set_xlabel('该段真实 N2 背景的慢波密度（个/min）')
    ax.set_ylabel(r'P2 的 max$|\Delta F_1|$')
    ax.set_ylim(0, ref * 1.35)
    ax.set_xlim(0, max(xs) * 1.85)
    title(ax, 'P2 偏移与真实密度')
    letter(ax, 'c', x=-0.315)

    h, l = arm_handles()
    h.append(Rectangle((0, 0), 1, 1, fc='#8A8A8E', alpha=0.92, ec='none'))
    h.append(Rectangle((0, 0), 1, 1, fc='#8A8A8E', alpha=0.42, ec='none'))
    l += ['P2 双生理', 'P1 只降密度']
    shared_legend(fig, h, l, ncol=6, y=0.972)
    return save(fig, 'fig14_2x2多段')


if __name__ == '__main__':
    print('生成 T2 样式图 fig11–fig14')
    for fn in (fig11_dense_gradient, fig12_sw_mechanism,
               fig13_three_versions, fig14_multi_2x2):
        try:
            fn()
        except Exception as e:
            import traceback
            print('  [%s] 失败：%s' % (fn.__name__, str(e)[:220]))
            traceback.print_exc()
    print('完成')