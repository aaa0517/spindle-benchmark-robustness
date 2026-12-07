# -*- coding: utf-8 -*-
"""build_figs_T2_b.py —— fig6–fig10 按 T2「期刊叙事」样式重绘

数据取数逻辑与 build_nature_figs.py 一致，仅换样式并删掉面板标题里的结论句。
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
                          GOOD, BAD, INK, INK2, INK3, FN_FILL, BASE)

WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
HIGHLIGHT = '#F2C94C'   # 真值窗口底色（原 PALETTE['highlight'] 过饱和）
LOG = os.path.join(HERE, '_运行日志')


def J(fn, base=RES):
    return json.load(io.open(os.path.join(base, fn), 'r', encoding='utf-8'))


# ══════════════════════════════════════════════════════════════
def fig6_clean_bg_scan():
    """背景纯净化：候选窗口 74 → 真干净 26"""
    rc()
    cand = J('sim_background_candidates.json', LOG)
    ver = J('sim_background_verified.json', LOG)
    clean = [c['rec'] for c in ver['clean']]
    hasd = [c['rec'] for c in ver['has_detect']]
    recs = sorted(set(clean) | set(hasd))
    nc = {r: clean.count(r) for r in recs}
    nh = {r: hasd.count(r) for r in recs}

    fig = plt.figure(figsize=(7.4, 5.8))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.72], hspace=0.52,
                          left=0.115, right=0.975, top=0.885, bottom=0.105)

    # ── (a) 逐患者 ──
    ax = fig.add_subplot(gs[0])
    x = np.arange(len(recs))
    ax.bar(x, [nh[r] for r in recs], 0.60, color='#E9A6A1',
           label='含纺锤（剔除）', zorder=3, ec='white', lw=0.6)
    ax.bar(x, [nc[r] for r in recs], 0.60, bottom=[nh[r] for r in recs],
           color=GOOD, label='真干净（采用）', zorder=3, ec='white', lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(recs, rotation=18, ha='right', fontsize=BASE - 1.6)
    ax.set_ylabel('滑动窗口数（步长 300 s）')
    title(ax, '逐患者窗口纯净化')
    letter(ax, 'a')

    # ── (b) 合计 ──
    ax = fig.add_subplot(gs[1])
    tot_n = sum(nc.values()) + sum(nh.values())
    tot_c = sum(nc.values())
    bars = ax.bar([0, 1], [tot_n - tot_c, tot_c], 0.44,
                  color=['#E9A6A1', GOOD], zorder=3, ec='white', lw=0.6)
    for i, (v, lab) in enumerate([(tot_n - tot_c, '%d 个\n%.0f%%' % (
            tot_n - tot_c, 100 * (tot_n - tot_c) / tot_n)),
            (tot_c, '%d 个\n%.0f%%' % (tot_c, 100 * tot_c / tot_n))]):
        ax.text(i, v + tot_n * 0.025, lab, ha='center', va='bottom',
                fontsize=BASE - 1.2, color=INK, fontweight='bold',
                linespacing=1.4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['含纺锤\n（未被标注 ≠ 不存在）', '真干净\n（检测器实扫确认）'])
    ax.set_ylabel('候选窗口数')
    ax.set_ylim(0, tot_n * 1.22)
    ax.grid(axis='x', visible=False)
    title(ax, '合计')
    letter(ax, 'b')

    h, l = ax.get_legend_handles_labels()
    ax_up = fig.axes[0]
    h, l = ax_up.get_legend_handles_labels()
    shared_legend(fig, h, l, ncol=2, y=0.968)
    return save(fig, 'fig6_背景纯净化')


# ══════════════════════════════════════════════════════════════
def fig7_sim_signal():
    """合成信号构造：真值已知"""
    rc()
    import edf_writer as EW
    # ⚠️ 必须用**生理版**（simp_ 前缀）：初版（sim_）注入 1365 个慢波 / 58 个纺锤，
    #    波形被慢波完全主导，把"合成纺锤"画出来其实是慢波，会误导读者。
    #    生理版慢波 21 个、纺锤 58 个，掩码与原版逐点一致。
    f = 'simp_patient6_2003-11-02_t7800.edf'
    d = os.path.join(WORK, '03_输出结果', '02_完整性清单', 'sim_edf_physio')
    x, fs = EW.read_back(os.path.join(d, f), 'CZ-A1')
    tr = J(f.replace('.edf', '_truth.json'), d)
    sp = [e for e in tr['events'] if e['kind'] == 'spindle']

    fig = plt.figure(figsize=(7.4, 6.6))
    gs = fig.add_gridspec(3, 1, height_ratios=[2.6, 1.9, 1.3], hspace=0.55,
                          left=0.115, right=0.975, top=0.955, bottom=0.095)

    # ── (a) 前 120 s ──
    ax = fig.add_subplot(gs[0])
    t = np.arange(len(x)) / fs
    ax.plot(t, x, lw=0.4, color='#3A3A3A', zorder=2)
    for e in sp[:6]:
        ax.axvspan(e['true_start'], e['true_end'], color=HIGHLIGHT,
                   alpha=0.85, lw=0, zorder=1)
    ax.set_xlim(0, 120)
    ax.set_ylim(-190, 190)
    ax.set_ylabel('振幅 (μV)')
    ax.set_xlabel('时间 (s)')
    title(ax, '合成信号前 120 s')
    letter(ax, 'a')

    # ── (b) 单个纺锤放大 ──
    ax = fig.add_subplot(gs[1])
    e = sp[0]
    a = int((e['true_start'] - 0.6) * fs)
    b_ = int((e['true_end'] + 0.8) * fs)
    seg = x[a:b_]
    tt = np.arange(a, b_) / fs
    ax.plot(tt, seg, lw=0.9, color='#222222', zorder=2)
    ax.axvspan(e['true_start'], e['true_end'], color=HIGHLIGHT,
               alpha=0.7, lw=0, zorder=1)
    ymax = np.abs(seg).max()
    ax.annotate('', xy=(e['true_start'], ymax * 1.06),
                xytext=(e['true_end'], ymax * 1.06),
                arrowprops=dict(arrowstyle='<->', color=BAD, lw=1.2))
    ax.text((e['true_start'] + e['true_end']) / 2, ymax * 1.14,
            '真值 %.2f–%.2f s（%.2f s）\n$f_0$ = %.1f Hz　A = %.0f μV　β = %.1f Hz/s'
            % (e['true_start'], e['true_end'],
               e['true_end'] - e['true_start'], e['f0'], e['A'], e['beta']),
            ha='center', va='bottom', fontsize=BASE - 2.0, color=BAD,
            linespacing=1.5)
    ax.set_ylim(-ymax * 1.18, ymax * 1.62)
    ax.set_xlabel('时间 (s)')
    ax.set_ylabel('振幅 (μV)')
    title(ax, '单个合成纺锤')
    letter(ax, 'b')

    # ── (c) 功率谱 ──
    ax = fig.add_subplot(gs[2])
    seg2 = x[int(5 * fs):int(35 * fs)]
    F = np.abs(np.fft.rfft(seg2 * np.hanning(len(seg2)))) ** 2
    fr = np.fft.rfftfreq(len(seg2), 1 / fs)
    sel = (fr >= 1) & (fr <= 30)
    ax.fill_between(fr[sel], 0, F[sel], color='#3775BA', alpha=0.80,
                    lw=0, zorder=2)
    ax.axvspan(11, 16, color=HIGHLIGHT, alpha=0.45, lw=0, zorder=1)
    ax.set_yscale('log')
    ax.set_xlabel('频率 (Hz)')
    ax.set_ylabel('功率')
    ax.set_xlim(1, 30)
    title(ax, '功率谱（阴影 = 11–16 Hz）')
    letter(ax, 'c')

    return save(fig, 'fig7_合成信号')


# ══════════════════════════════════════════════════════════════
def fig8_pure_fp():
    """纯背景误报：混合信号 vs 纯背景"""
    rc()
    bg = pd.read_csv(os.path.join(RES, 'SIM_纯背景假阳性.csv'))
    g = J('SIM_汇总.json')
    seg = pd.read_csv(os.path.join(RES, 'SIM_逐段.csv'))

    hrs = (seg.dur_s.sum() / len(ORDER)) / 3600.0
    rate_mix = [g[a]['fp'] / hrs for a in ORDER]
    rate_bg = [bg[bg.arm == a].rate_per_h.mean() for a in ORDER]

    fig = plt.figure(figsize=(7.4, 7.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05], hspace=0.60,
                          wspace=0.36, left=0.115, right=0.975,
                          top=0.875, bottom=0.095)

    # ── (a) 两口径并列 ──
    ax = fig.add_subplot(gs[0, 0])
    x = np.arange(4)
    w = 0.36
    # 混合信号统一浅灰（那是"装置"口径），纯背景用各臂本色（那是"算法"口径）
    ax.bar(x - w / 2, rate_mix, w, color='#C4C6CA', zorder=3,
           ec='white', lw=0.6, label='混合信号')
    ax.bar(x + w / 2, rate_bg, w, color=COL, zorder=3,
           ec='white', lw=0.6, label='纯背景')
    ymax8 = max(rate_bg + rate_mix)
    for i in range(4):
        # ⚠️ 0 值不标（贴轴会与相邻标签糊成一片）；小值标签左对齐错开半个柱宽
        if rate_mix[i] >= 1:
            ax.text(i - w / 2, rate_mix[i] + ymax8 * 0.025, '%.0f' % rate_mix[i],
                    ha='center', va='bottom', fontsize=BASE - 2.4, color=INK2)
        if rate_bg[i] >= 1:
            ax.text(i + w / 2, rate_bg[i] + ymax8 * 0.025, '%.0f' % rate_bg[i],
                    ha='center', va='bottom', fontsize=BASE - 2.4, color=INK)
    xticks_arm(ax)
    ax.set_ylabel('虚警密度（个/小时）')
    ax.set_ylim(0, max(rate_bg + rate_mix) * 1.28)
    title(ax, '两种信号上的虚警')
    letter(ax, 'a')

    # ── (b) 对数刻度排序 ──
    ax = fig.add_subplot(gs[0, 1])
    o = np.argsort(rate_bg)
    ax.barh(np.arange(4), [rate_bg[i] for i in o],
            color=[ARM[ORDER[i]] for i in o], height=0.58, zorder=3)
    for k, i in enumerate(o):
        v = rate_bg[i]
        # 对数轴上 0 值无处可放 → 固定贴左端
        ax.text(v * 1.25 if v >= 0.05 else 0.13, k,
                ('%.1f' % v) if v >= 0.05 else '0',
                va='center', fontsize=BASE - 2.4, color=INK)
    ax.set_xscale('symlog', linthresh=0.1)
    ax.set_yticks(np.arange(4))
    ax.set_yticklabels([NAME[ORDER[i]] for i in o], fontsize=BASE - 1.4)
    ax.set_xlim(0, max(rate_bg) * 3.2)
    ax.set_xlabel('纯背景虚警（个/小时，对数）')
    ax.grid(axis='y', visible=False)
    title(ax, '排序')
    letter(ax, 'b')

    # ── (c) 逐段明细 ──
    ax = fig.add_subplot(gs[1, :])
    recs = sorted(bg.rec.unique())
    xs = np.arange(len(recs))
    ww = 0.20
    for k, a_ in enumerate(ORDER):
        d = bg[bg.arm == a_]
        vv = [int(d[d.rec == r].n_fp.sum()) for r in recs]
        ax.bar(xs + (k - 1.5) * ww, vv, ww, label=SHORT[a_],
               color=ARM[a_], zorder=3, ec='white', lw=0.4)
    ax.set_xticks(xs)
    ax.set_xticklabels(recs, rotation=16, ha='right', fontsize=BASE - 1.8)
    ax.set_ylabel('假阳性个数（7 段合计）')
    title(ax, '逐患者明细（每位 7 段 × 1800 s）')
    letter(ax, 'c', x=-0.14)

    h, l = arm_handles()
    shared_legend(fig, h, l, ncol=4, y=0.972)
    return save(fig, 'fig8_纯背景误报')


# ══════════════════════════════════════════════════════════════
def fig9_stats():
    """段级变异与配对检验"""
    rc()
    import run_sig_stats as S
    df = S.load_seg()
    desc = pd.read_csv(os.path.join(RES, 'STAT_逐段描述.csv'))
    cmp_ = pd.read_csv(os.path.join(RES, 'STAT_两两比较.csv'))

    fig = plt.figure(figsize=(7.4, 8.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.55,
                          wspace=0.40, left=0.115, right=0.975,
                          top=0.895, bottom=0.13)

    # ── (a) 逐段 F1 ──
    ax = fig.add_subplot(gs[0, :])
    xs = np.arange(len(df))
    for a in ORDER:
        v = df[a].values
        ax.plot(xs, v, '-', color=ARM[a], lw=1.2, alpha=0.45, zorder=1)
        ax.scatter(xs, v, s=34, color=ARM[a], zorder=3,
                   edgecolors='white', linewidths=0.9)
        ax.axhline(float(np.median(v)), color=ARM[a], ls='--',
                   lw=1.1, alpha=0.85, zorder=2)
    ax.set_xticks(xs)
    ax.set_xticklabels(['excerpt %d' % (i + 1) for i in xs], rotation=32,
                       ha='right', fontsize=BASE - 1.6)
    ax.set_ylabel('段级 $F_1$')
    ax.set_ylim(0, 0.88)
    title(ax, '逐段 $F_1$（虚线 = 各臂中位数）')
    letter(ax, 'a', x=-0.135)

    # ── (b) 中位数 + bootstrap CI ──
    ax = fig.add_subplot(gs[1, 0])
    d = desc.set_index('cn').loc[[SHORT[a] for a in ORDER]]
    for i, (cn, r) in enumerate(d.iterrows()):
        a_ = [k for k in ORDER if SHORT[k] == cn][0]
        ax.plot([r.ci_lo, r.ci_hi], [i, i], '-', color=ARM[a_],
                lw=7, alpha=0.40, solid_capstyle='round', zorder=2)
        ax.scatter([r['median']], [i], s=58, color=ARM[a_], zorder=4,
                   edgecolors='white', linewidths=1.2)
        ax.text(r.ci_hi + 0.018, i, '%.3f' % r['median'], va='center',
                fontsize=BASE - 2.0, color=INK)
    ax.set_yticks(np.arange(4))
    ax.set_yticklabels([SHORT[a] for a in ORDER], fontsize=BASE - 1.4)
    ax.set_xlim(0.18, 0.92)
    ax.set_ylim(-0.6, 3.6)
    ax.set_xlabel('段级中位数 $F_1$')
    ax.grid(axis='y', visible=False)
    title(ax, '中位数与 95% CI')
    letter(ax, 'b', x=-0.22)

    # ── (c) Holm 校正 p 值矩阵 ──
    ax = fig.add_subplot(gs[1, 1])
    n_a = len(ORDER)
    P = np.ones((n_a, n_a))
    for _, r in cmp_.iterrows():
        i = ORDER.index(r.a); j = ORDER.index(r.b)
        P[i, j] = P[j, i] = r.p_holm
    np.fill_diagonal(P, np.nan)
    im = ax.imshow(P, cmap='RdYlGn_r', vmin=0, vmax=0.65)
    ax.set_xticks(range(n_a))
    ax.set_xticklabels([SHORT[a] for a in ORDER], rotation=28, ha='right',
                       fontsize=BASE - 2.0)
    ax.set_yticks(range(n_a))
    ax.set_yticklabels([SHORT[a] for a in ORDER], fontsize=BASE - 2.0)
    ax.grid(False)
    for i in range(n_a):
        for j in range(n_a):
            v = P[i, j]
            if v == v:
                rgba = im.cmap(im.norm(v))
                luma = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                tcol = 'white' if luma < 0.5 else 'black'
            else:
                tcol = 'black'
            ax.text(j, i, '--' if not (v == v) else '%.3f' % v,
                    ha='center', va='center', fontsize=BASE - 2.4, color=tcol)
    title(ax, 'Holm 校正 $p$ 值')
    letter(ax, 'c', x=-0.28)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cb.set_label('$p$', fontsize=BASE - 0.5)
    cb.ax.tick_params(labelsize=BASE - 2.2)
    cb.outline.set_linewidth(0.6)

    h, l = arm_handles()
    shared_legend(fig, h, l, ncol=4, y=0.968)
    return save(fig, 'fig9_统计支撑')


# ══════════════════════════════════════════════════════════════
def fig10_three_truth():
    """三档真值来源对照"""
    rc()
    G = J('SIM_汇总.json')
    Q = J('QPS_SIM_汇总.json')
    R = J('REAL_SIM_汇总.json')
    SRC = [('高斯窗（主分析）', G, '#4C72B0'),
           ('QPS（敏感性）', Q, '#7E6BA8'),
           ('真实波形切片', R, '#C0504D')]

    fig = plt.figure(figsize=(7.4, 7.4))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.0, 1.0, 1.0], hspace=0.62,
                          left=0.115, right=0.975, top=0.885, bottom=0.085)

    # ── (a) 三档 F1 ──
    ax = fig.add_subplot(gs[0])
    x = np.arange(4)
    w = 0.26
    for k, (lab, dd, col) in enumerate(SRC):
        vv = [dd[a]['f1'] for a in ORDER]
        ax.bar(x + (k - 1) * w, vv, w, label=lab, color=col,
               zorder=3, ec='white', lw=0.5)
    xticks_arm(ax)
    ax.set_ylabel('pooled $F_1$')
    ax.set_ylim(0, 1.04)
    title(ax, '三档真值来源下的 $F_1$')
    letter(ax, 'a')

    # ── (b) 名次阶梯 ──
    ax = fig.add_subplot(gs[1])
    for k, (lab, dd, col) in enumerate(SRC):
        rk = sorted(ORDER, key=lambda a: -dd[a]['f1'])
        for i, a_ in enumerate(rk):
            ax.add_patch(Rectangle((k * 1.12, 3.22 - i), 1.02, 0.70,
                                   color=ARM[a_], alpha=0.90, ec='none'))
            ax.text(k * 1.12 + 0.51, 3.57 - i, NAME[a_], ha='center',
                    va='center', fontsize=BASE - 2.4, color='white',
                    fontweight='bold')
        ax.text(k * 1.12 + 0.51, 4.12, lab, ha='center', fontsize=BASE - 1.8,
                color=INK2)
    ax.set_xlim(-0.10, 3.46)
    ax.set_ylim(-0.12, 4.44)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_visible(False)
    title(ax, '名次')
    letter(ax, 'b')

    # ── (c) 起始时刻误差 ──
    ax = fig.add_subplot(gs[2])
    for k, (lab, dd, col) in enumerate(SRC):
        vv = [dd[a]['med_abs_start_ms'] for a in ORDER]
        ax.bar(x + (k - 1) * w, vv, w, label=lab, color=col,
               zorder=3, ec='white', lw=0.5)
    ax.axhline(167, color=BAD, ls='--', lw=1.0, zorder=4)
    # ⚠️ 放右下角会压 OSPN 三根柱（实测踩过）→ 移到左上，且 ymax 留 15% 余量防顶到面板上沿
    ax.text(0.02, 0.955, '专家间 167 ms', transform=ax.transAxes,
            color=BAD, fontsize=BASE - 2.2, ha='left', va='top',
            bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.92))
    xticks_arm(ax)
    ax.set_ylabel(r'$|\Delta\mathrm{start}|$ (ms)')
    ax.set_ylim(0, 470)
    title(ax, '起始时刻误差')
    letter(ax, 'c')

    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 0.968),
               ncol=3, handlelength=1.0, handleheight=0.9,
               columnspacing=1.4, frameon=False, fontsize=BASE - 1.4)
    return save(fig, 'fig10_三档真值对照')


if __name__ == '__main__':
    print('生成 T2 样式图 fig6–fig10')
    for fn in (fig6_clean_bg_scan, fig7_sim_signal, fig8_pure_fp,
               fig9_stats, fig10_three_truth):
        try:
            fn()
        except Exception as e:
            import traceback
            print('  [%s] 失败：%s' % (fn.__name__, str(e)[:200]))
            traceback.print_exc()
    print('完成')