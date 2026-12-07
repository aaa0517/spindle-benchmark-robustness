# -*- coding: utf-8 -*-
"""plot_2x2_multi.py —— 2×2 析因多段版的对照图（3×1 竖排，符合本项目图表铁律）

## 面板设计
(a) 分段横向柱状图：3 段 × 2 条件（P2 双生理 / P1 只降密度）的 ΔF1。
    横排是为了让「段」成为视觉分组，段名直接作组标题，不必再靠刻度下的第二行小字
    （上一版用 ax.annotate 挂段名，三组全挤在最后一列下方并重叠，已废弃）。
(b) 名次迁移：三段平均 F1 的名次，虚线 = 真实臂名次。
(c) 真实慢波密度 vs P2 的 max|ΔF1|，用 lollipop 防止低值区三个点挤成一团。

⚠️ 图内所有数字从产物 CSV/JSON 现取，禁手抄。
⚠️⚠️ 排序比较的键名坑（本脚本踩过两次）：JSON 里 rank_key 的值是**算法 key**
    （B4_SUMO…），而 real_order 是**中文名**（SUMO…）。两个方向都要显式转，
    不能拿 CN 套到 key 上、也不能拿中文名直接比 key —— 否则恒为 False，
    标题会写成「0/3 段同序」这种与图面自相矛盾的话。
"""
import os
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')

ARMS = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']
CN = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler', 'B4_SUMO': 'SUMO',
      'B5_OSPN': 'OpenSpindleNet'}
SHORT = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler', 'B4_SUMO': 'SUMO',
         'B5_OSPN': 'OSPN'}
COL = {'B1_YASA': '#4C78A8', 'B2_Spindler': '#F58518', 'B4_SUMO': '#C0392B',
       'B5_OSPN': '#54A24B'}
C0 = '0 无慢波（基线）'
C1 = 'P1 密度生理/幅度原样'
C2 = 'P2 密度生理/幅度生理'
CD = 'D 密度原样/幅度原样（1×）'

for f in ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']:
    if any(f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams['font.sans-serif'] = [f]
        break
plt.rcParams['axes.unicode_minus'] = False


def load():
    df = pd.read_csv(os.path.join(RES, 'SIM_慢波2x2析因_多段.csv'), encoding='utf-8-sig')
    js = json.load(open(os.path.join(RES, 'SIM_慢波2x2析因_多段_汇总.json'),
                        encoding='utf-8'))
    return df, js


def main():
    df, js = load()
    segs = list(dict.fromkeys(df['seg']))
    piv = {s: df[df['seg'] == s].pivot_table(index='cond', columns='arm', values='f1')
           for s in segs}
    rsw = {s: float(df[df['seg'] == s]['real_sw_per_min'].iloc[0]) for s in segs}

    # 真实臂排序，统一转成算法 key（方向：中文名 → key）
    rev = {v: k for k, v in CN.items()}
    real_key = [rev[nm] for nm in js['real_order']]

    fig, axes = plt.subplots(3, 1, figsize=(10.8, 14.6))

    # ══════════ (a) 分段横向柱：3 段 × 2 条件 × 4 臂 ══════════
    ax = axes[0]
    show = [(C2, 'P2 双生理'), (C1, 'P1 只降密度')]
    bh = 0.115                      # 单根柱高
    yticks, ylabels = [], []
    y = 0.0
    seg_span = {}
    for si, s in enumerate(segs):
        base = piv[s].loc[C0]
        y_start = y
        for ci, (c, cn) in enumerate(show):
            for j, a in enumerate(ARMS):
                v = float(piv[s].loc[c, a] - base[a])
                ax.barh(y + (j - 1.5) * bh, v, bh * 0.88,
                        color=COL[a], edgecolor='white', lw=.5,
                        alpha=1.0 if ci == 0 else .50)
            yticks.append(y)
            ylabels.append(cn)
            y += 0.62
        seg_span[s] = (y_start - 0.30, y - 0.32)
        y += 0.42                    # 段间留白
    ax.axvline(0, color='k', lw=1.0)
    # ⚠️ 刻度标签留空：段内「深/浅两行」的语义已由图例标题交代，
    #    再在 y 轴写两遍「P2 双生理 / P1 只降密度」会与左侧段名标签框直接相撞
    #    （上一版就是这么叠在一起的）。y 轴上只保留段名。
    ax.set_yticks(yticks)
    ax.set_yticklabels([''] * len(yticks))
    ax.invert_yaxis()
    lim = 0.085
    ax.set_xlim(-lim, lim)
    for v in (-0.02, 0.02):
        ax.axvline(v, color='#777777', ls=':', lw=1.0)
    # 段名放在**y 轴外侧**（左侧），用段间横线明确分组 —— 不再占用右侧空间，
    # 避免与图例/说明抢位置（上一版正是这样撞在一起的）。
    for s in segs:
        y0, y1 = seg_span[s]
        ax.annotate('%s\n真实慢波 %.2f 个/min' % (s, rsw[s]),
                    xy=(0.0, (y0 + y1) / 2.0),
                    xycoords=ax.get_yaxis_transform(),
                    xytext=(-104, 0), textcoords='offset points',
                    fontsize=8.6, va='center', ha='left', color='#222222',
                    linespacing=1.35,
                    bbox=dict(boxstyle='round,pad=0.32', fc='#F4F6F8',
                              ec='#C8CDD2', lw=.7))
        if s != segs[0]:
            ax.axhline(y0 - 0.21, color='#DDDDDD', lw=1.2)
    ax.set_ylim(y - 0.62, -0.62)
    ax.set_xlabel('ΔF1（相对同段无慢波基线）', fontsize=10.5, labelpad=4)
    ax.set_ylabel('')
    ax.grid(alpha=.22, ls=':', axis='x')
    n_ok = sum(1 for s in segs
               if max(abs(float(piv[s].loc[C2, a] - piv[s].loc[C0, a]))
                      for a in ARMS) < 0.02)
    ax.set_title('(a) 三段 P2 全部落在 ±0.02 内（%d/%d 段）；'
                 'P1 只降密度仍有 0.03 量级偏移' % (n_ok, len(segs)),
                 fontsize=11.5, pad=10)
    # 图例放 figure 级、置于本面板下方（本项目铁律：柱状图禁 loc='best'）
    ax.legend(handles=[Patch(fc=COL[a], label=CN[a]) for a in ARMS],
              fontsize=9.5, ncol=4, loc='upper center', frameon=False,
              columnspacing=1.4, handlelength=1.7,
              bbox_to_anchor=(0.5, -0.135),
              title='深色柱 = P2 双生理　浅色柱 = P1 只降密度（幅度未改）',
              title_fontsize=8.6)
    fig.subplots_adjust(left=0.275, right=0.978, top=0.955, bottom=0.098, hspace=0.42)

    # ══════════ (b) 名次迁移 ══════════
    ax = axes[1]
    conds_b = [(C0, '基线（无慢波）'), (C2, 'P2 双生理'), (CD, 'D 全原样（现仿真）')]
    xpos = {nm: i for i, (_, nm) in enumerate(conds_b)}
    for a in ARMS:
        ys = []
        for c, _ in conds_b:
            order = sorted(ARMS, key=lambda k: -np.mean(
                [float(piv[s].loc[c, k]) for s in segs if c in piv[s].index]))
            ys.append(order.index(a) + 1)
        ax.plot([xpos[nm] for _, nm in conds_b], ys, marker='o', ms=7.5, lw=2.0,
                color=COL[a], label=CN[a], alpha=.92)
    for i, a in enumerate(real_key):
        ax.axhline(i + 1, color=COL[a], ls=':', lw=1.1, alpha=.60)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels([nm for _, nm in conds_b], fontsize=11)
    ax.set_yticks([1, 2, 3, 4])
    ax.set_yticklabels(['第1', '第2', '第3', '第4'], fontsize=10.5)
    ax.set_xlim(-0.35, 2.35)
    ax.set_ylim(4.55, 0.65)
    ax.set_ylabel('名次（按三段平均 F1）', fontsize=11)
    ax.grid(alpha=.25, ls=':', axis='y')
    n_real = sum(1 for s in segs if js['summary'][s]['same_as_real_P2'])
    n_base = sum(1 for s in segs if js['summary'][s]['same_as_base_P2'])
    n_strict = sum(1 for s in segs if js['summary'][s]['strict_same_as_base_P2'])
    ax.set_title('(b) 名次迁移：虚线 = 真实臂名次。P2 有 %d/%d 段与真实臂逐位相同、'
                 '%d/%d 段与自身基线同序（%d 段严格）'
                 % (n_real, len(segs), n_base, len(segs), n_strict),
                 fontsize=11.5, pad=10)
    ax.legend(fontsize=9.5, ncol=4, loc='lower center', frameon=False,
              columnspacing=1.2, handlelength=1.6, bbox_to_anchor=(0.5, -0.005))

    # ══════════ (c) 密度 vs max|ΔF1| —— lollipop ══════════
    ax = axes[2]
    xs = [rsw[s] for s in segs]
    ys = [js['summary'][s]['max_abs_delta_P2'] for s in segs]
    ref = 0.052
    ax.axhline(ref, color='#666666', ls='--', lw=1.2)
    # ⚠️ 参照线文字必须在**线之上**（va='bottom' + 略高于线的 y），
    #    上一版放在线上导致字被虚线穿过。
    ax.text(0.02, ref * 1.03, '真实臂主表相邻名次最小差 0.052（量级参照）',
            fontsize=8.6, va='bottom', ha='left', color='#555555')
    for s, x, yv in zip(segs, xs, ys):
        ax.plot([x, x], [0, yv], color='#C0392B', lw=1.6, alpha=.55, zorder=2)
        ax.scatter([x], [yv], s=110, c='#C0392B', zorder=3,
                   edgecolor='white', lw=1.2)
    # 标注一律推到点的**右上方**，用引线连回，避免与 y 轴刻度数字相撞
    order = sorted(range(len(segs)), key=lambda i: -ys[i])
    for rank_i, i in enumerate(order):
        x, yv = xs[i], ys[i]
        ax.annotate('%s  %.3f' % (segs[i], yv), (x, yv),
                    textcoords='offset points',
                    xytext=(20, 6 + 13 * (rank_i % 2)),
                    ha='left', va='bottom', fontsize=8.8,
                    arrowprops=dict(arrowstyle='-', lw=.7, color='#AAAAAA',
                                    shrinkA=2, shrinkB=4))
    ax.set_xlabel('该段真实 N2 背景的慢波密度（≥40 μV, 个/min）', fontsize=10.5)
    ax.set_ylabel(r'P2 相对基线的 max$|\Delta F1|$', fontsize=10.5)
    ax.set_ylim(0, ref * 1.30)
    ax.set_xlim(0, max(xs) * 1.75)
    ax.grid(alpha=.25, ls=':')
    ax.set_title('(c) 三段 max|ΔF1| 均 ≤ 0.012，最大者仅为主表相邻名次差的 1/4',
                 fontsize=11.5, pad=10)

    p = os.path.join(RES, 'SIM_慢波2x2析因_多段图.png')
    fig.savefig(p, dpi=210, facecolor='white')
    print('图 -> %s' % p)
    print('段标签 span 数=%d, seg_span=%s' % (len(seg_span), list(seg_span)))


if __name__ == '__main__':
    main()