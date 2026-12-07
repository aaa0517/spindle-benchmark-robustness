# -*- coding: utf-8 -*-
"""plot_dense_gradient.py —— 慢波密度密集梯度的四联图（2×2）

## 图要回答四件事
(a) 只变密度时 F1 怎么走？四臂形状是否相同？
(b) 相对无慢波基线的 ΔF1 从哪一档开始超出「不可区分」范围？
(c) 纯背景误报率随密度怎么变？（验证「慢波是误报清除器」——注意 OSPN 非单调）
(d) 四臂**名次**随密度怎么变？在哪一档首次翻转？翻转密度是否远低于生成器实际用的 63–90×？

## 铁律（本项目已踩过的坑）
· 图内所有数字从产物现取；标题由数据算出来，禁止硬编码结论。
· 多面板禁用 1×3/1×4 → 本图用 2×2。
· 图例 figure 级置底 + bottom 留白（禁 loc='best'）。
· 不用 tight_layout 覆盖 hspace，改 subplots_adjust。
· 减号用 ASCII '-'（SimHei 缺 U+2212）。
· 形状判定不能只看「是否单调降到最低点」：对先升后降的臂，Δ 最小在最左端会被误判。
· 「先降后升」必须要求末值明显高于最低值，否则「降到 0 并保持 0」被误判。
· 标题长度要控住，右侧会被画布裁切（已实测）。
· `__main__` 必须在所有图函数之后。

用法：python plot_dense_gradient.py [后缀]
"""
import os
import sys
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

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

ARMS = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']
CN = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler',
      'B4_SUMO': 'SUMO', 'B5_OSPN': 'OpenSpindleNet'}
SHORT = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler',
         'B4_SUMO': 'SUMO', 'B5_OSPN': 'OSPN'}
COL = {'B1_YASA': '#4C72B0', 'B2_Spindler': '#DD8452',
       'B4_SUMO': '#55A868', 'B5_OSPN': '#C44E52'}
MK = {'B1_YASA': 'o', 'B2_Spindler': 's', 'B4_SUMO': '^', 'B5_OSPN': 'D'}
BASE = '0 无慢波（基线）'
REAL_RATE = 0.7
TOL = 0.02                     # 「不可区分」带：真实臂主表相邻名次最小差 0.052 的约 38%
GEN_LO, GEN_HI = 44.2, 63.4    # 已发布 7 段仿真实测慢波密度（个/min）

TICKS = [0.358, 0.716, 1.432, 2.864, 5.727, 11.455, 22.909, 45.818]
TICKLBL = ['0.36', '0.72', '1.43', '2.86', '5.73', '11.5', '22.9', '45.8']


def load(suf=''):
    d = pd.read_csv(os.path.join(RES, 'SIM_慢波密集梯度_逐条件%s.csv' % suf),
                    encoding='utf-8-sig')
    j = json.load(open(os.path.join(RES, 'SIM_慢波密集梯度_汇总%s.json' % suf),
                       encoding='utf-8'))
    return d, j


def shape_of(v):
    """按方向变化次数判形状。

    ⚠️ 不能只判「是否单调降到最低点」：对「先升后降」的臂，
       Δ 的最小值在最左端（=0）→ 会被误判成单调下降（已实测踩到）。
    """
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


def style_x(ax):
    ax.set_xscale('log')
    ax.set_xlim(TICKS[0] * 0.74, TICKS[-1] * 1.46)
    ax.set_xticks(TICKS)
    ax.set_xticklabels(TICKLBL, fontsize=9.4)
    ax.set_xlabel('注入慢波密度（个/min，对数轴）', fontsize=10.4)
    ax.grid(alpha=.24, ls=':', which='both')


def main():
    suf = sys.argv[1] if len(sys.argv) > 1 else ''
    d, j = load(suf)

    arms = [a for a in ARMS if a in set(d.arm)]
    assert arms, '产物里没有任何已知臂：%s' % sorted(set(d.arm))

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

    # ── 统计量：全部由数据算，标题据此生成 ──
    stats = {}
    for a in arms:
        v = (piv[a] - base[a]).values
        first = next((k for k in range(len(v)) if abs(v[k]) >= TOL), None)
        stats[a] = dict(v=v, first=first, shape=shape_of(v), imax=int(np.argmax(v)))

    groups = {}
    for a in arms:
        groups.setdefault(stats[a]['shape'], []).append(SHORT[a])
    seq = ['单调下降', '先升后降', '非单调波动', '先降后升', '单调上升', '持平']
    shape_txt = '；'.join('%s %s' % ('/'.join(groups[k]), k) for k in seq if k in groups)

    low = [abs(stats[a]['v'][k]) for a in arms
           for k in range(len(dens)) if dens[k] <= 0.75]
    max_low = max(low) if low else 0.0
    crosses = [(stats[a]['first'], a) for a in arms if stats[a]['first'] is not None]
    k_first, a_first = min(crosses) if crosses else (None, None)

    # 名次与首次翻转
    base_order = tuple(sorted(arms, key=lambda a: -base[a]))
    orders = {r: tuple(sorted(arms, key=lambda a: -piv.loc[r, a])) for r in dens}
    flip = next((r for r in dens if orders[r] != base_order), None)

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 10.4))

    # ══════════ (a) F1 绝对曲线 ══════════
    ax = axes[0, 0]
    ax.axvspan(0.5 * REAL_RATE, 3.0 * REAL_RATE, color='#EAF3E8', zorder=0)
    ax.text(0.58 * REAL_RATE, 0.09, '真实密度区间 0.35–2.1 个/min\n（幅度仍为原样）',
            fontsize=8.2, color='#3D6B35', va='bottom', ha='left', linespacing=1.35,
            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=.78))
    for a in arms:
        ax.plot(dens, piv[a].values, marker=MK[a], ms=6.5, lw=1.9, color=COL[a], zorder=3)
        ax.axhline(base[a], color=COL[a], ls=':', lw=1.0, alpha=.55, zorder=1)
    style_x(ax)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel('F1（pooled，重叠 ≥20% 一对一）', fontsize=10.4)
    ax.set_title('(a) 只变密度（幅度固定为生成器原样）时的 F1 走势\n%s'
                 % shape_txt, fontsize=10.6, pad=8, linespacing=1.45)

    # ══════════ (b) ΔF1 ══════════
    ax = axes[0, 1]
    ax.axvspan(0.5 * REAL_RATE, 3.0 * REAL_RATE, color='#EAF3E8', zorder=0)
    ax.axhspan(-TOL, TOL, color='#F2F2F2', zorder=0)
    ax.axhline(0, color='k', lw=1.0, zorder=1)
    for a in arms:
        ax.plot(dens, stats[a]['v'], marker=MK[a], ms=6.5, lw=1.9, color=COL[a], zorder=3)
    style_x(ax)
    y0, y1 = ax.get_ylim()
    ax.set_ylim(y0, y1 + (y1 - y0) * 0.14)
    ax.text(TICKS[0] * 0.80, y1 + (y1 - y0) * 0.09,
            '灰带 = ±0.02（真实臂主表相邻名次最小差 0.052 的 38%）',
            fontsize=8.2, va='top', ha='left', color='#555555',
            bbox=dict(boxstyle='round,pad=0.22', fc='white', ec='#DDDDDD', lw=.6))
    ax.set_ylabel('ΔF1（相对同段无慢波基线）', fontsize=10.4)
    ax.set_title('(b) 真实密度（≤1×）内 |ΔF1| 最大 %.3f；最早越界的是 %s @ %.2f 个/min'
                 % (max_low, SHORT[a_first] if a_first else '—',
                    dens[k_first] if k_first is not None else np.nan),
                 fontsize=10.6, pad=8)

    # ══════════ (c) 背景误报率 ══════════
    ax = axes[1, 0]
    ax.axvspan(0.5 * REAL_RATE, 3.0 * REAL_RATE, color='#EAF3E8', zorder=0)
    for a in arms:
        ax.plot(dens, pivb[a].values, marker=MK[a], ms=6.5, lw=1.9, color=COL[a], zorder=3)
        ax.axhline(fa0[a], color=COL[a], ls=':', lw=1.0, alpha=.55, zorder=1)
    style_x(ax)
    if pivb.min().min() <= 0.5:
        lo_, hi_ = ax.get_ylim()
        ax.set_ylim(min(-4.0, lo_), hi_)
    dip = []
    for a in arms:
        y = pivb[a].values
        jm = int(np.argmin(y))
        # 必须要求末值明显高于最低值，否则「降到 0 后一直保持 0」会被误判成先降后升
        if 0 < jm < len(y) - 1 and y[-1] > y[jm] + max(5.0, 0.1 * y[0]):
            dip.append('%s 最低 %.0f/h @ %.1f 后回升至 %.0f/h'
                       % (SHORT[a], y[jm], dens[jm], y[-1]))
    ax.set_ylabel('纯背景段误报率（个/h）', fontsize=10.4)
    ax.set_title('(c) 误报率随密度：%s'
                 % ('；'.join(dip) if dip else '各臂单调下降（无回升）'),
                 fontsize=10.6, pad=8)

    # ══════════ (d) 名次迁移 ══════════
    ax = axes[1, 1]
    ax.axvspan(GEN_LO, GEN_HI, color='#FDECEA', zorder=0)
    ax.text(GEN_HI * 0.985, 0.52, '生成器实际\n44.2–63.4 个/min', fontsize=8.0,
            color='#A33', va='center', ha='right', linespacing=1.3,
            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=.8))
    for a in arms:
        ys = [orders[r].index(a) + 1 for r in dens]
        ax.plot(dens, ys, marker=MK[a], ms=8, lw=2.0, color=COL[a], zorder=3)
        ax.axhline(base_order.index(a) + 1, color=COL[a], ls=':', lw=1.0,
                   alpha=.5, zorder=1)
    style_x(ax)
    ax.set_yticks([1, 2, 3, 4])
    ax.set_yticklabels(['第1', '第2', '第3', '第4'], fontsize=10)
    ax.set_ylim(4.6, 0.4)
    ax.set_ylabel('名次（按该密度下的 F1）', fontsize=10.4)
    # ⚠️ 6 段复测证明翻转阈值是段特异量：不能再用单段 8.2× 竖线当作普适阈值。
    #    改画多段 ΔF1 过零的范围带，并把单段翻转点作为「其中一段」标出。
    _zp = os.path.join(RES, 'SIM_密集梯度_多段_SUMOvsSpindler过零.csv')
    if os.path.exists(_zp):
        _zdf = pd.read_csv(_zp, encoding='utf-8-sig')
        _zv = [float(x) for x in _zdf['zc'].dropna()]
    else:
        _zv = []
    if _zv:
        _lo, _hi = min(_zv), max(_zv)
        ax.axvspan(_lo * REAL_RATE, _hi * REAL_RATE, color='#FBE3E1',
                   zorder=0, alpha=.9)
        for _x in _zv:
            ax.scatter([_x * REAL_RATE], [4.35], marker='v', s=30,
                       facecolors='none', edgecolors='#B03A2E',
                       linewidths=1.0, zorder=6)
        ax.annotate('6 段独立背景：翻转 %.1f–%.1f×\n（段特异，非单一阈值）'
                    % (_lo, _hi),
                    xy=(TICKS[0] * 0.78, 3.62),
                    ha='left', va='center', fontsize=8.0, color='#8B3A34',
                    bbox=dict(boxstyle='round,pad=0.2', fc='white',
                              ec='#E8BCBA', lw=.5, alpha=.92))
    if flip is not None:
        moved = [(SHORT[a], base_order.index(a) + 1, orders[flip].index(a) + 1)
                 for a in arms if orders[flip].index(a) != base_order.index(a)]
        ttl = ('(d) 名次：单段 %.1f× 首翻；多段为 %.1f–%.1f×'
               % (flip / REAL_RATE,
                  min(_zv) if _zv else flip / REAL_RATE,
                  max(_zv) if _zv else flip / REAL_RATE))
    else:
        ttl = '(d) 名次：全部档位都与无慢波基线同序'
    ax.set_title(ttl, fontsize=10.6, pad=8)

    # figure 级图例置底
    handles = [Line2D([0], [0], color=COL[a], marker=MK[a], ms=6.5, lw=1.9,
                      label=CN[a]) for a in arms]
    handles.append(Line2D([0], [0], color='#888888', ls=':', lw=1.1,
                          label='同色点线 = 该臂无慢波基线'))
    fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False,
               fontsize=9.6, columnspacing=1.6, handlelength=2.0,
               bbox_to_anchor=(0.5, 0.020))

    fig.subplots_adjust(left=0.070, right=0.978, top=0.942, bottom=0.115,
                        hspace=0.40, wspace=0.20)
    p = os.path.join(RES, 'SIM_慢波密集梯度_四联图%s.png' % suf)
    fig.savefig(p, dpi=205, facecolor='white')
    print('图 -> %s' % p)

    # ── 图文一致性核对 ──
    print('\n【核对：图标题 vs 实测】')
    for a in arms:
        st = stats[a]
        f = st['first']
        print('  %-14s 基线 %.3f  形状=%-5s  Δ极点 %+.3f @ %.2f  首次|Δ|≥%.2f @ %s'
              % (CN[a], base[a], st['shape'], st['v'][st['imax']], dens[st['imax']], TOL,
                 '%.2f (%.1f×)' % (dens[f], dens[f] / REAL_RATE) if f is not None else '未超'))
    print('\n【名次】')
    for r in dens:
        star = '  ← 与基线不同序' if orders[r] != base_order else ''
        print('  %6.2f 个/min (%5.1f×):  %s%s'
              % (r, r / REAL_RATE, ' > '.join(SHORT[a] for a in orders[r]), star))
    print('  基线名次 = %s' % ' > '.join(SHORT[a] for a in base_order))
    print('  首次翻转 = %s' % ('%.3f 个/min (%.1f×)'
                              % (flip, flip / REAL_RATE) if flip is not None else '无'))


if __name__ == '__main__':
    main()
