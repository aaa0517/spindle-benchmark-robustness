# -*- coding: utf-8 -*-
"""build_figs_T2_a.py —— fig1–fig5 按 T2「期刊叙事」样式重绘

用户 2026-11-21 拍板：证据层统一 T2。本脚本只改**样式**，
数据全部沿用原 build_nature_figs.py 的取数逻辑与产物文件，不改任何读数。

T2 相对旧版的四条改动（对应诊断出的四类问题）
1. 配色：四臂统一走 fig_style_T2.ARM，不再逐图各自取色
2. 标题：面板标题只写变量名（"事件级解构"），删掉结论句（"三臂准而不全"）
3. 图例：共享置顶，不用 loc='best'
4. 编号：灰底胶囊、固定在 y 轴标签外侧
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
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fig_style_T2 import (rc, letter, title, shared_legend, arm_handles,
                          save, xticks_arm, ARM, ORDER, NAME, SHORT, COL,
                          GOOD, BAD, INK, INK2, INK3, FN_FILL, PANEL_FACE, BASE)

RES = os.path.join(os.path.normpath(os.path.join(HERE, '..')),
                   '03_输出结果', '03_结果表与图表')


def J(fn):
    return json.load(io.open(os.path.join(RES, fn), 'r', encoding='utf-8'))


# ══════════════════════════════════════════════════════════════
def fig1_real_vs_sim():
    """真实数据臂 vs 受控参考臂：F1 对照 / 名次 / 纯背景误报"""
    rc()
    mt = pd.read_csv(os.path.join(RES, '主表_四算法两口径.csv'))
    mt = mt[(mt['口径'] == '全时段（不用分期）') & (mt['导联'] == '跨导联合计')]
    _km = {'B1_YASA': 'B1 YASA', 'B2_Spindler': 'B2 Spindler',
           'B4_SUMO': 'B4 SUMO', 'B5_OSPN': 'B5 OpenSpindleNet'}
    real = {k: float(mt[mt['算法'].str.startswith(v)]['F1'].iloc[0])
            for k, v in _km.items()}
    g = J('SIM_汇总.json')
    bg = pd.read_csv(os.path.join(RES, 'SIM_纯背景假阳性.csv'))

    fig = plt.figure(figsize=(7.4, 8.4))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.25, 0.95, 0.95],
                          hspace=0.62, left=0.13, right=0.975,
                          top=0.895, bottom=0.065)

    # ── (a) 两臂 F1：点线图 ──
    ax = fig.add_subplot(gs[0])
    fr = [real[a] for a in ORDER]
    fs = [g[a]['f1'] for a in ORDER]
    for i, a in enumerate(ORDER):
        ax.plot([0, 1], [fr[i], fs[i]], '-', color=ARM[a], lw=1.6,
                alpha=0.5, zorder=1)
        ax.scatter(0, fr[i], s=62, color=ARM[a], zorder=3,
                   edgecolors='white', linewidths=1.4)
        ax.scatter(1, fs[i], s=52, color=ARM[a], zorder=3, marker='D',
                   edgecolors='white', linewidths=1.4)
    # ⚠️ 真实臂四个值挤在 0.38–0.66，"偶数上/奇数更上"的交替偏移会把
    #    0.654/0.586/0.534 三个标签压成一团（实测踩过）。改为按数值间隔
    #    做**自下而上的避让堆叠**：低于最小行距就往上顶一行。
    MINDY = 0.064   # 标签最小垂直间距（数据坐标）
    for xs, vv in ((0, fr), (1, fs)):
        order = np.argsort(vv)                      # 从小到大
        prev = -9.9
        for i in order:
            y = max(vv[i] + 0.026, prev + MINDY)
            ax.text(xs, y, '%.3f' % vv[i], ha='center', va='bottom',
                    fontsize=BASE - 1.6, color=INK,
                    bbox=dict(boxstyle='round,pad=0.10', fc='white',
                              ec='none', alpha=0.88))
            prev = y
    ax.set_xlim(-0.30, 1.30)
    ax.set_ylim(-0.05, 1.02)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['真实数据臂\n（专家标注）', '受控参考臂\n（真值已知）'])
    ax.set_ylabel('pooled $F_1$')
    ax.set_xlim(-0.30, 1.30)
    title(ax, '两个参考条件下的 $F_1$')
    letter(ax, 'a', x=-0.175, y=1.02)

    # ── (b) 名次阶梯 ──
    ax = fig.add_subplot(gs[1])
    rr = sorted(ORDER, key=lambda a: -real[a])
    ss = sorted(ORDER, key=lambda a: -g[a]['f1'])
    for i, a in enumerate(rr):
        ax.add_patch(Rectangle((0.06, 3.28 - i), 0.86, 0.68,
                               color=ARM[a], alpha=0.90, ec='none'))
        ax.text(0.49, 3.62 - i, NAME[a], ha='center', va='center',
                fontsize=BASE - 1.4, color='white', fontweight='bold')
    for i, a in enumerate(ss):
        ax.add_patch(Rectangle((1.42, 3.28 - i), 0.86, 0.68,
                               color=ARM[a], alpha=0.90, ec='none'))
        ax.text(1.85, 3.62 - i, NAME[a], ha='center', va='center',
                fontsize=BASE - 1.4, color='white', fontweight='bold')
    for i in range(4):
        ax.text(0.02, 3.62 - i, '%d' % (i + 1), ha='right', va='center',
                fontsize=BASE - 1.4, color=INK3)
    ax.axvline(1.17, color='#CFCECE', lw=1.0, ls='--')
    ax.set_xlim(-0.14, 2.42)
    ax.set_ylim(-0.10, 4.22)
    ax.set_xticks([0.49, 1.85])
    ax.set_xticklabels(['真实数据臂', '受控参考臂'])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_visible(False)
    title(ax, '名次')
    letter(ax, 'b', x=-0.175, y=1.02)

    # ── (c) 纯背景误报 ──
    ax = fig.add_subplot(gs[2])
    tot = [int(bg[bg.arm == a].n_fp.sum()) for a in ORDER]
    rk = np.argsort(tot)
    ax.barh(np.arange(4), [tot[i] for i in rk],
            color=[ARM[ORDER[i]] for i in rk], height=0.60, zorder=3)
    for k, i in enumerate(rk):
        v = tot[i]
        ax.text(v + max(tot) * 0.018, k, '%d（%.1f/h）' % (v, v / 3.5),
                va='center', fontsize=BASE - 1.8, color=INK)
    ax.set_yticks(np.arange(4))
    ax.set_yticklabels([NAME[ORDER[i]] for i in rk])
    ax.set_xlabel('假阳性事件数（7 段合计 3.5 h）')
    ax.set_xlim(0, max(tot) * 1.46)
    ax.grid(axis='y', visible=False)
    title(ax, '纯背景上的假阳性')
    letter(ax, 'c', x=-0.175, y=1.02)

    h, l = arm_handles()
    shared_legend(fig, h, l, ncol=4, y=0.968)
    return save(fig, 'fig1_真实vs仿真')


# ══════════════════════════════════════════════════════════════
def fig2_timing():
    """起止时刻误差"""
    rc()
    seg = pd.read_csv(os.path.join(RES, 'SIM_逐段.csv'))
    ev = pd.read_csv(os.path.join(RES, 'SIM_逐事件.csv'))

    fig = plt.figure(figsize=(7.4, 7.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.18, 1.0], hspace=0.52,
                          wspace=0.30, left=0.125, right=0.975,
                          top=0.895, bottom=0.085)

    # ── (a) |Δstart| ──
    ax = fig.add_subplot(gs[0, 0])
    ds = [seg[seg.arm == a].abs_start_ms.dropna() for a in ORDER]
    bp = ax.boxplot(ds, patch_artist=True, widths=0.58, showfliers=False,
                    medianprops=dict(color='white', lw=1.6),
                    whiskerprops=dict(color='#6A6A6E', lw=0.9),
                    capprops=dict(color='#6A6A6E', lw=0.9),
                    boxprops=dict(lw=0.9))
    for p_, a in zip(bp['boxes'], ORDER):
        p_.set_facecolor(ARM[a])
        p_.set_edgecolor(ARM[a])
        p_.set_alpha(0.88)
    ax.axhline(167, color=BAD, ls='--', lw=1.2, zorder=1)
    # ⚠️ x=3.42 处会压住 SUMO 的下须线（实测踩过）→ 贴左右两端各留一处空白
    ax.text(0.30, 178, '专家间\n167 ms', color=BAD, fontsize=BASE - 2.2,
            ha='left', va='bottom', linespacing=1.4,
            bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.9))
    ax.set_xticks(np.arange(1, 5))
    ax.set_xticklabels([SHORT[a] for a in ORDER])
    ax.set_ylabel(r'$|\Delta\mathrm{start}|$ (ms)')
    ax.set_ylim(0, 400)
    title(ax, '起始时刻')
    letter(ax, 'a')

    # ── (b) |Δend| ──
    ax = fig.add_subplot(gs[0, 1])
    de = [seg[seg.arm == a].abs_end_ms.dropna() for a in ORDER]
    bp = ax.boxplot(de, patch_artist=True, widths=0.58, showfliers=False,
                    medianprops=dict(color='white', lw=1.6),
                    whiskerprops=dict(color='#6A6A6E', lw=0.9),
                    capprops=dict(color='#6A6A6E', lw=0.9),
                    boxprops=dict(lw=0.9))
    for p_, a in zip(bp['boxes'], ORDER):
        p_.set_facecolor(ARM[a])
        p_.set_edgecolor(ARM[a])
        p_.set_alpha(0.88)
    ax.axhline(167, color=BAD, ls='--', lw=1.2, zorder=1)
    ax.set_xticks(np.arange(1, 5))
    ax.set_xticklabels([SHORT[a] for a in ORDER])
    ax.set_ylabel(r'$|\Delta\mathrm{end}|$ (ms)')
    ax.set_ylim(0, 540)
    title(ax, '结束时刻')
    letter(ax, 'b')

    # ── (c) 逐事件二维偏差 ──
    ax = fig.add_subplot(gs[1, :])
    for a in ORDER:
        d = ev[ev.arm == a]
        ax.scatter(d.d_start_ms, d.d_end_ms, s=13, alpha=0.55,
                   color=ARM[a], edgecolors='none', label=NAME[a], zorder=3)
    ax.axhline(0, color='#3A3A3A', lw=0.9, zorder=1)
    ax.axvline(0, color='#3A3A3A', lw=0.9, zorder=1)
    lim = 600
    ax.plot([-lim, lim], [-lim, lim], '--', color='#CFCECE', lw=1.0, zorder=1)
    ax.text(0.97, 0.06, r'$y=-x$', transform=ax.transAxes, ha='right',
            va='bottom', color=INK3, fontsize=BASE - 1.6,
            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.85))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel('起始偏差 (ms)')
    ax.set_ylabel('结束偏差 (ms)')
    title(ax, '逐事件时序偏差')
    letter(ax, 'c', x=-0.135, y=1.02)

    h, l = arm_handles()
    shared_legend(fig, h, l, ncol=4, y=0.968)
    return save(fig, 'fig2_时序误差')


# ══════════════════════════════════════════════════════════════
def fig3_recall_precision():
    """检测性能解构：TP/FN/FP、P/R、计数误差、两生成器对照"""
    rc()
    g = J('SIM_汇总.json')
    q = J('QPS_SIM_汇总.json')

    fig = plt.figure(figsize=(7.4, 7.2))
    gs = fig.add_gridspec(2, 2, hspace=0.60, wspace=0.34,
                          left=0.105, right=0.975, top=0.855, bottom=0.085)

    x = np.arange(4)

    # ── (a) 事件级解构 ──
    ax = fig.add_subplot(gs[0, 0])
    tp = [g[a]['tp'] for a in ORDER]
    fn_ = [g[a]['fn'] for a in ORDER]
    fp = [g[a]['fp'] for a in ORDER]
    w = 0.56
    ax.bar(x, tp, w, color=COL, zorder=3, ec='white', lw=0.8)
    ax.bar(x, fn_, w, bottom=tp, color=FN_FILL, zorder=3, ec='white', lw=0.8)
    ax.bar(x, fp, w, bottom=[t + f for t, f in zip(tp, fn_)],
           color='white', ec='#9A9A9E', lw=0.8, hatch='///', zorder=3)
    for i in range(4):
        v = tp[i]
        if v >= 0.13 * 400:
            ax.text(i, v / 2, str(v), ha='center', va='center',
                    color='white', fontsize=BASE - 1.6, fontweight='bold', zorder=5)
        else:
            ax.text(i + 0.33, v / 2, str(v), ha='left', va='center',
                    color=ARM[ORDER[i]], fontsize=BASE - 1.6,
                    fontweight='bold', zorder=6)
    xticks_arm(ax)
    ax.set_ylabel('事件数')
    ax.set_ylim(0, 470)
    title(ax, '命中 / 漏检 / 虚警')
    letter(ax, 'a')

    # ── (b) 精确率与召回率 ──
    ax = fig.add_subplot(gs[0, 1])
    P = [g[a]['precision'] for a in ORDER]
    R = [g[a]['recall'] for a in ORDER]
    bw = 0.34
    ax.bar(x - bw / 2, P, bw, color=COL, zorder=3, ec='white', lw=0.8)
    ax.bar(x + bw / 2, R, bw, color='white', ec=COL, lw=1.5, hatch='....', zorder=3)
    for i in range(4):
        ax.text(i - bw / 2, P[i] + 0.024, '%.2f' % P[i], ha='center',
                fontsize=BASE - 2.0, color=INK)
        ax.text(i + bw / 2, R[i] + 0.024, '%.2f' % R[i], ha='center',
                fontsize=BASE - 2.0, color=INK)
    xticks_arm(ax)
    ax.set_ylim(0, 1.22)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel('比例')
    title(ax, '精确率与召回率')
    letter(ax, 'b')

    # ── (c) 检出总量偏差 ──
    ax = fig.add_subplot(gs[1, 0])
    ce = [100.0 * (g[a]['n_det'] - g[a]['n_ref']) / g[a]['n_ref'] for a in ORDER]
    cc = [BAD if v < 0 else GOOD for v in ce]
    ax.bar(x, ce, 0.56, color=cc, zorder=3, ec='white', lw=0.8)
    ax.axhline(0, color='#3A3A3A', lw=1.0, zorder=4)
    for i, v in enumerate(ce):
        ax.text(i, v + (2.5 if v > 0 else -2.5), '%+.0f%%' % v, ha='center',
                va='bottom' if v > 0 else 'top', fontsize=BASE - 1.8, color=INK)
    xticks_arm(ax)
    ax.set_ylabel('相对真值 (%)')
    lo, hi = min(ce), max(ce)
    ax.set_ylim(lo - 20, hi + 20)
    title(ax, '检出总量偏差')
    letter(ax, 'c')

    # ── (d) 两种生成器 ──
    ax = fig.add_subplot(gs[1, 1])
    f1 = [g[a]['f1'] for a in ORDER]
    f2 = [q[a]['f1'] for a in ORDER]
    ax.bar(x - bw / 2, f1, bw, color=COL, zorder=3, ec='white', lw=0.8)
    ax.bar(x + bw / 2, f2, bw, color='white', ec='#7A7A7E', lw=1.3,
           hatch='xxx', zorder=3)
    for i in range(4):
        ax.text(i - bw / 2, f1[i] + 0.022, '%.2f' % f1[i], ha='center',
                fontsize=BASE - 2.0, color=INK)
        ax.text(i + bw / 2, f2[i] + 0.022, '%.2f' % f2[i], ha='center',
                fontsize=BASE - 2.0, color=INK)
    xticks_arm(ax)
    ax.set_ylim(0, 1.06)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel('$F_1$')
    title(ax, '两种生成器')
    letter(ax, 'd')

    h, l = arm_handles()
    h += [Rectangle((0, 0), 1, 1, fc=FN_FILL, ec='none'),
          Rectangle((0, 0), 1, 1, fc='white', ec='#9A9A9E', hatch='///')]
    l += ['漏检', '虚警']
    shared_legend(fig, h, l, ncol=6, y=0.988)
    return save(fig, 'fig3_性能解构')


# ══════════════════════════════════════════════════════════════
def fig4_param_scan():
    """参数扫描：N/T 响应面"""
    rc()
    d = pd.read_csv(os.path.join(RES, 'SIM_参数扫描_NT.csv'))
    piv = d.pivot_table(index='T', columns='N', values='F1')
    NN, TT = np.meshgrid(piv.columns.values, piv.index.values)
    Z = piv.values

    fig = plt.figure(figsize=(7.4, 7.0))
    gs = fig.add_gridspec(2, 2, hspace=0.50, wspace=0.34,
                          left=0.115, right=0.965, top=0.885, bottom=0.085)

    # ── (a) 响应面 ──
    ax = fig.add_subplot(gs[0, :])
    im = ax.contourf(NN, TT, Z, levels=np.linspace(0, 1, 21), cmap='YlGnBu')
    cs = ax.contour(NN, TT, Z, levels=[0.3, 0.5, 0.7, 0.9],
                    colors='white', linewidths=1.0)
    ax.clabel(cs, inline=True, fontsize=BASE - 2.6, fmt='%.1f')
    ax.plot(0.13, 0.20, marker='*', ms=13, color=BAD, mec='white', mew=0.7,
            ls='', label='B 臂自选参数', zorder=5)
    ax.set_xlabel('N（原子密度 /s）')
    ax.set_ylabel('T（归一化阈值）')
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.015)
    cb.set_label('$F_1$', fontsize=BASE - 0.5)
    cb.ax.tick_params(labelsize=BASE - 2.0)
    cb.outline.set_linewidth(0.6)
    # ⚠️ loc=lower right 时图例压在深色热区上、且与右下红星重叠（实测踩过）→ 移到坐标框上方
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1.005), frameon=False,
              fontsize=BASE - 2.0, handletextpad=0.3, borderaxespad=0)
    title(ax, '$F_1$ 响应面', pad=22)
    letter(ax, 'a', x=-0.145, y=1.02)

    # ── (b) N 扫描 ──
    ax = fig.add_subplot(gs[1, 0])
    sub = d[np.isclose(d['T'], 0.40)].sort_values('N')
    ax.plot(sub['N'], sub['F1'], '-o', color=ARM['B2_Spindler'], lw=1.5,
            ms=4.2, mec='white', mew=0.8, zorder=3)
    ax.axhline(0.5, color=BAD, ls='--', lw=1.0, zorder=1)
    ax.axvline(0.13, color='#9A9A9E', ls=':', lw=1.2, zorder=1)
    ax.text(0.155, 0.435, '自选 N', color='#6A6A6E', fontsize=BASE - 2.0,
            rotation=90, va='bottom')
    ax.set_xlabel('N（原子密度 /s）')
    ax.set_ylabel('$F_1$  (T = 0.40)')
    ax.set_ylim(0.35, 1.00)
    title(ax, 'N 扫描')
    letter(ax, 'b')

    # ── (c) T 扫描 ──
    ax = fig.add_subplot(gs[1, 1])
    sub2 = d[np.isclose(d['N'], 0.12)].sort_values('T')
    ax.plot(sub2['T'], sub2['F1'], '-s', color='#42949E', lw=1.5,
            ms=3.8, mec='white', mew=0.8, zorder=3)
    ax.axvline(0.20, color='#9A9A9E', ls=':', lw=1.2, zorder=1)
    ax.set_xlabel('T（归一化阈值）')
    ax.set_ylabel('$F_1$  (N = 0.12)')
    ax.set_ylim(0.35, 1.00)
    title(ax, 'T 扫描')
    letter(ax, 'c')

    return save(fig, 'fig4_参数扫描')


# ══════════════════════════════════════════════════════════════
def fig5_cascade():
    """级联误差 C1–C4：上游分期误差对下游检测的影响"""
    rc()
    import glob
    f = sorted(glob.glob(os.path.join(RES, 'C1_级联误差_汇总.json')))
    if not f:
        print('  (跳过 fig5：未找到 C1 汇总)')
        return None
    df = pd.DataFrame(J('C1_级联误差_汇总.json')['rows'])

    lv_order = ['不用分期（下限）', '技师(上限)·限N2',
                'DREAMS自动·限N2', 'YASA自动(+EOG+EMG)·限N2']
    have = [l for l in lv_order if l in set(df.level_label)]
    arms = sorted(df.arm.unique())
    LBL5 = {'B1_default': 'YASA\n默认', 'B1_loose': 'YASA\n宽松',
            'B1_widefreq': 'YASA\n宽频', 'B2_oracle': 'Spindler\noracle',
            'B2_self': 'Spindler\n自选', 'B4_sumo': 'SUMO',
            'B5_ospn': 'OpenSpindleNet'}
    LV_SHORT = {'不用分期（下限）': '不用分期',
                '技师(上限)·限N2': '技师（上限）',
                'DREAMS自动·限N2': 'DREAMS 自动',
                'YASA自动(+EOG+EMG)·限N2': 'YASA 自动'}
    # 分期来源用中性顺序色阶（不是四臂，不用臂色）
    LV_COL = ['#8C8C90', '#42949E', '#E0A33E', '#B64342']

    fig = plt.figure(figsize=(7.4, 7.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.0], hspace=0.58,
                          left=0.115, right=0.975, top=0.885, bottom=0.10)

    x = np.arange(len(arms))
    w = 0.80 / max(len(have), 1)

    # ── (a) 各分期来源下的 F1 ──
    ax = fig.add_subplot(gs[0])
    for k, lv in enumerate(have):
        vv = [float(df[(df.arm == a) & (df.level_label == lv)].f1.mean())
              for a in arms]
        ax.bar(x + (k - (len(have) - 1) / 2) * w, vv, w,
               label=LV_SHORT.get(lv, lv), color=LV_COL[k % len(LV_COL)],
               zorder=3, ec='white', lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([LBL5.get(a, a) for a in arms], fontsize=BASE - 1.5)
    ax.set_ylabel('pooled $F_1$')
    ax.set_ylim(0, 0.95)
    title(ax, '各分期来源下的 $F_1$')
    letter(ax, 'a', x=-0.14, y=1.02)

    # ── (b) 相对不用分期的变化 ──
    ax = fig.add_subplot(gs[1])
    base_lv = have[0] if have else None
    vv0 = [float(df[(df.arm == a) & (df.level_label == base_lv)].f1.mean())
           for a in arms]
    srcs = [l for l in have if l != base_lv]
    ww = 0.80 / max(len(srcs), 1)
    for k, lv in enumerate(srcs):
        v = [float(df[(df.arm == a) & (df.level_label == lv)].f1.mean())
             for a in arms]
        # ⚠️ 符号：降幅 = 当前 - 不用分期。旧版写 base-current 导致全部为正值，
        #    与「负值 = 比不用分期更差」的标题自相矛盾（本轮核对数据后修正）。
        drop = [s - b for b, s in zip(vv0, v)]
        ax.bar(x + (k - (len(srcs) - 1) / 2) * ww, drop, ww,
               label=LV_SHORT.get(lv, lv), color=LV_COL[(k + 1) % len(LV_COL)],
               zorder=3, ec='white', lw=0.5)
    ax.axhline(0, color='#3A3A3A', lw=1.0, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([LBL5.get(a, a) for a in arms], fontsize=BASE - 1.5)
    ax.set_ylabel(r'$\Delta F_1$（当前 − 不用分期）')
    lo = min(min([float(df[(df.arm == a) & (df.level_label == lv)].f1.mean())
                  for a in arms]) - v0 for lv in srcs for v0 in [0])
    title(ax, '相对不用分期的变化（负 = 变差）')
    letter(ax, 'b', x=-0.14, y=1.02)

    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.968),
               ncol=4, handlelength=1.0, handleheight=0.9,
               columnspacing=1.2, frameon=False, fontsize=BASE - 1.4)
    return save(fig, 'fig5_级联误差')


if __name__ == '__main__':
    print('生成 T2 样式图 fig1–fig5')
    for fn in (fig1_real_vs_sim, fig2_timing, fig3_recall_precision,
               fig4_param_scan, fig5_cascade):
        try:
            fn()
        except Exception as e:
            import traceback
            print('  [%s] 失败：%s' % (fn.__name__, str(e)[:200]))
            traceback.print_exc()
    print('完成')