# -*- coding: utf-8 -*-
"""build_nature_figs.py —— 用 Nature-Figure 规范重做论文全部图表

规范来源：`~/.workbuddy/skills/nature-figure__skillhub`
  · 调色板 PALETTE（蓝=主要方法、绿=改进、红=对照、灰=基线）
  · 字体 Helvetica 回退栈、大面板 24pt/线宽3、紧凑图 15–16pt/线宽2
  · 去上/右边框、frameless legend、dpi=300、PDF+PNG 双格式
  · 多指标对照用**超宽画布**（figsize 28×6 或 45×12），让指标从左到右读成叙事

数据全部从产物 CSV/JSON 现取，不硬编码。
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

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
FIGD = os.path.join(WORK, '03_输出结果', '04_论文正式稿', 'figs')

# ── Nature-Figure 规范常量 ──
PALETTE = {
    "blue_main": "#0F4D92", "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE", "green_2": "#AADCA9", "green_3": "#8BCF8B",
    "red_1": "#F6CFCB", "red_2": "#E9A6A1", "red_strong": "#B64342",
    "neutral": "#CFCECE", "highlight": "#FFD700",
    "teal": "#42949E", "violet": "#9A4D8E",
}
DEFAULT_COLORS = [PALETTE["blue_main"], PALETTE["green_3"], PALETTE["red_strong"],
                  PALETTE["teal"], PALETTE["violet"], PALETTE["neutral"]]

CN = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler',
      'B4_SUMO': 'SUMO', 'B5_OSPN': 'OpenSpindleNet'}
ORDER = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']
SHORT = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler',
         'B4_SUMO': 'SUMO', 'B5_OSPN': 'OSPN'}   # 轴标签用短名，防重叠
# 四臂固定配色：蓝=二代、teal=一代、红=三代A、紫=三代B（语义：传统 vs 深度学习要能区分）
ARM_COLOR = {'B1_YASA': '#5A5A5A', 'B2_Spindler': PALETTE['blue_main'],
             'B4_SUMO': PALETTE['red_strong'], 'B5_OSPN': PALETTE['violet']}


def apply_style(font_size=16, axes_lw=2):
    """Nature-Figure 出版样式（+ 中文可用性保障）。"""
    # ⚠️ 先探测本机有哪些中文字体，避免「Arial 优先」导致 CJK 字形缺失变成方框。
    #    matplotlib 按 font.sans-serif 列表**依次回退**，但若第一项存在（Helvetica/Arial），
    #    则 CJK 字符找不到字形时会画成方框 —— 故必须把**中文字体放在 Arial 之前**。
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    cn_fonts = [n for n in ['Microsoft YaHei', 'SimHei', 'PingFang SC',
                            'Noto Sans CJK SC', 'Source Han Sans SC',
                            'WenQuanYi Micro Hei'] if n in have]
    stack = (cn_fonts[:1] + ['Arial', 'Helvetica', 'DejaVu Sans']) if cn_fonts \
        else ['Arial', 'Helvetica', 'DejaVu Sans']
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': stack,
        'axes.unicode_minus': False,
        'font.size': font_size,
        'axes.linewidth': axes_lw,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.labelsize': font_size,
        'xtick.labelsize': font_size - 2,
        'ytick.labelsize': font_size - 2,
        'legend.fontsize': font_size - 3,
        'legend.frameon': False,
        'svg.fonttype': 'none',
        'pdf.fonttype': 42,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
    })
    if cn_fonts:
        print('  [字体] 中文使用 %s' % cn_fonts[0])
    else:
        print('  [字体] ⚠️ 未找到中文字体，图表中文将显示为方框')


def save(fig, name, dpi=300):
    os.makedirs(FIGD, exist_ok=True)
    p = os.path.join(FIGD, name)
    fig.savefig(p + '.png', dpi=dpi, bbox_inches='tight', facecolor='white')
    fig.savefig(p + '.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('  ->', os.path.basename(name) + '.png/.pdf')
    return p


# ══════════════════════════════════════════════════════════════
def fig1_real_vs_sim():          # 真实臂 vs 仿真臂 排名对比（核心图，超宽）
    apply_style(24, 3)
    mt = pd.read_csv(os.path.join(RES, u'主表_四算法两口径.csv'))
    mt = mt[(mt['口径'] == '全时段（不用分期）') & (mt['导联'] == '跨导联合计')]
    _keymap = {'B1_YASA': 'B1 YASA', 'B2_Spindler': 'B2 Spindler',
               'B4_SUMO': 'B4 SUMO', 'B5_OSPN': 'B5 OpenSpindleNet'}
    real = {k: float(mt[mt['算法'].str.startswith(v)]['F1'].iloc[0])
            for k, v in _keymap.items()}
    g = json.load(io.open(os.path.join(RES, 'SIM_汇总.json'), 'r', encoding='utf-8'))
    q = json.load(io.open(os.path.join(RES, 'QPS_SIM_汇总.json'), 'r', encoding='utf-8'))
    bg = pd.read_csv(os.path.join(RES, 'SIM_纯背景假阳性.csv'))

    fig, axes = plt.subplots(3, 1, figsize=(11.5, 17), gridspec_kw={'hspace': .55})
    x = np.arange(4)
    lbl = [CN[a] for a in ORDER]

    # (a) 真实 vs 仿真：排名反转（**标签只放在图例里，轴上不标文字** → 不会重叠）
    ax = axes[0]
    fr = [real[a] for a in ORDER]
    fs = [g[a]['f1'] for a in ORDER]
    for i in range(4):
        ax.plot([0, 1], [fr[i], fs[i]], '-', color=ARM_COLOR[ORDER[i]],
                lw=2.4, alpha=.45, zorder=1)
    for i, a in enumerate(ORDER):
        ax.scatter(0, fr[i], s=320, color=ARM_COLOR[a], zorder=3,
                   edgecolors='white', linewidths=2.5)
        ax.scatter(1, fs[i], s=320, color=ARM_COLOR[a], zorder=3,
                   edgecolors='white', linewidths=2.5, marker='D')
    # 数值标签：按数值排序后**交替上下错开**，彻底避免与点/数字重叠
    for xs, vv in ((0, fr), (1, fs)):
        for r, i in enumerate(np.argsort(-np.array(vv))):
            dy = .055 if r % 2 == 0 else .125
            ax.text(xs, vv[i] + dy, '%.3f' % vv[i], ha='center', va='bottom',
                    fontsize=15.5,
                    bbox=dict(boxstyle='round,pad=0.12', fc='white',
                              ec='none', alpha=.82))
    ax.set_xlim(-.28, 1.28); ax.set_ylim(-.06, .82)
    ax.set_xticks([0, 1]); ax.set_xticklabels(['真实数据臂', '仿真臂'], fontsize=19)
    ax.set_ylabel('pooled F1')
    ax.legend(handles=[plt.Line2D([], [], marker='o', ls='', ms=13,
                                  color=ARM_COLOR[a], label=CN[a]) for a in ORDER],
              ncol=4, loc='upper center', bbox_to_anchor=(.5, -.10), fontsize=18)
    ax.set_title('(a) 同一算法在两个视角下的表现', fontsize=20, pad=16)

    # (b) 排名阶梯
    ax = axes[1]
    rr = sorted(ORDER, key=lambda a: -real[a])
    ss = sorted(ORDER, key=lambda a: -g[a]['f1'])
    for i, a in enumerate(rr):
        ax.add_patch(plt.Rectangle((0, 3.3 - i), 1, .72,
                                   color=ARM_COLOR[a], alpha=.92))
        ax.text(.5, 3.66 - i, CN[a], ha='center', va='center', fontsize=18)
        ax.text(-.08, 3.66 - i, '第%d' % (i + 1), ha='right', va='center', fontsize=16)
    for i, a in enumerate(ss):
        ax.add_patch(plt.Rectangle((1.5, 3.3 - i), 1, .72,
                                   color=ARM_COLOR[a], alpha=.92))
        ax.text(2.0, 3.66 - i, CN[a], ha='center', va='center', fontsize=18)
        ax.text(2.58, 3.66 - i, '第%d' % (i + 1), ha='left', va='center', fontsize=16)
    ax.set_xlim(-.5, 3.2); ax.set_ylim(-.55, 4.5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.axvline(1.25, color=PALETTE['neutral'], lw=1.8, ls='--')
    ax.text(.5, 4.22, '真实数据臂', ha='center', fontsize=19)
    ax.text(2.0, 4.22, '仿真臂', ha='center', fontsize=19)
    ax.text(1.25, -.10, 'SUMO 第1→第3 ｜ Spindler 第2→第1',
            color=PALETTE['red_strong'], fontsize=17, ha='center', va='top')
    ax.set_title('(b) 名次重排', fontsize=20, pad=16)

    # (c) 纯背景误报
    ax = axes[2]
    tot = [int(bg[bg.arm == a].n_fp.sum()) for a in ORDER]
    rank = np.argsort(tot)
    ax.barh(np.arange(4), [tot[i] for i in rank],
            color=[ARM_COLOR[ORDER[i]] for i in rank], height=.68)
    for k, i in enumerate(rank):
        v = tot[i]
        ax.text(v + 14, k, '%d个(%.1f/h)' % (v, v / 3.5), va='center', fontsize=17)
    ax.set_yticks(np.arange(4))
    ax.set_yticklabels([CN[ORDER[i]] for i in rank], fontsize=19)
    ax.set_xlabel('7段合计假阳性个数')
    ax.set_xlim(0, max(tot) * 1.42)
    ax.set_title('(c) 筛选背景（不含任何合成事件）上的误报\nSpindler 与 OpenSpindleNet 观察计数远高于 SUMO/YASA', fontsize=21, pad=14)

    fig.suptitle('真实数据横评与受控仿真参考臂的对照', fontsize=25, y=1.005)
    fig.tight_layout()
    return save(fig, 'fig1_真实vs仿真')


def fig2_timing():                # 起止时刻误差（核心图）
    apply_style(22, 3)
    g = json.load(io.open(os.path.join(RES, 'SIM_汇总.json'), 'r', encoding='utf-8'))
    q = json.load(io.open(os.path.join(RES, 'QPS_SIM_汇总.json'), 'r', encoding='utf-8'))
    seg = pd.read_csv(os.path.join(RES, 'SIM_逐段.csv'))
    ev = pd.read_csv(os.path.join(RES, 'SIM_逐事件.csv'))

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 15.8), gridspec_kw={'hspace': .62})

    ax = axes[0]
    ds = [seg[seg.arm == a].abs_start_ms.dropna() for a in ORDER]
    bp = ax.boxplot(ds, patch_artist=True, widths=.6, showfliers=False)
    for p_, a in zip(bp['boxes'], ORDER):
        p_.set_facecolor(ARM_COLOR[a]); p_.set_alpha(.85)
        p_.set_linewidth(2.5)
    for m in bp['medians']:
        m.set_color('black'); m.set_linewidth(2.5)
    for i, d_ in enumerate(ds, 1):
        ax.plot([i] * len(d_), d_, 'k.', alpha=.30, markersize=5)
    ax.axhline(167, color=PALETTE['red_strong'], ls='--', lw=3)
    # ⭐ 标注框放右上角空白区（x=1.5 会压 YASA 箱的上须，实测踩过）
    ax.text(3.45, 368, '专家间一致性\n167 ms', color=PALETTE['red_strong'],
            fontsize=15, ha='center', va='center', linespacing=1.35,
            bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='none', alpha=.88))
    ax.set_xticklabels([SHORT[a] for a in ORDER], fontsize=20)
    ax.set_ylabel('|Δstart|  (ms)')
    ax.set_ylim(0, 400)
    ax.set_title('(a) 起始时刻误差\n无一算法达到专家间一致性', fontsize=20, pad=12)

    ax = axes[1]
    de = [seg[seg.arm == a].abs_end_ms.dropna() for a in ORDER]
    bp = ax.boxplot(de, patch_artist=True, widths=.6, showfliers=False)
    for p_, a in zip(bp['boxes'], ORDER):
        p_.set_facecolor(ARM_COLOR[a]); p_.set_alpha(.85); p_.set_linewidth(2.5)
    for m in bp['medians']:
        m.set_color('black'); m.set_linewidth(2.5)
    ax.axhline(167, color=PALETTE['red_strong'], ls='--', lw=3)

    ax.set_xticklabels([SHORT[a] for a in ORDER], fontsize=20)
    ax.set_ylabel('|Δend|  (ms)')
    ax.set_ylim(0, 540)
    ax.set_title('(b) 结束时刻误差', fontsize=20, pad=12)

    ax = axes[2]
    for i, a in enumerate(ORDER):
        d = ev[ev.arm == a]
        ax.scatter(d.d_start_ms, d.d_end_ms, s=26, alpha=.55,
                   color=ARM_COLOR[a], label=CN[a], edgecolors='none')
    ax.axhline(0, color='black', lw=1.6)
    ax.axvline(0, color='black', lw=1.6)
    lim = 600
    ax.plot([-lim, lim], [-lim, lim], '--', color=PALETTE['neutral'], lw=2)
    # ⭐ 用 axes 坐标贴右下角 + 白底衬框：数据坐标贴边会被 bbox_inches='tight' 裁半（实测踩过）
    ax.text(0.98, 0.045, 'y = −x', transform=ax.transAxes, ha='right', va='bottom',
            color=PALETTE['neutral'], fontsize=16,
            bbox=dict(boxstyle='round,pad=.2', fc='white', ec='none', alpha=.85))
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel('起始偏差 (ms)'); ax.set_ylabel('结束偏差 (ms)')
    ax.legend(ncol=2, fontsize=16, loc='upper left', framealpha=.92,
              frameon=True, facecolor='white', edgecolor='none')
    ax.set_title('(c) 每个匹配事件的时序偏差\n右上加长 / 左上加长', fontsize=20, pad=12)

    fig.suptitle('起止时刻误差（真值已知，%d 个匹配事件）' % len(ev),
                 fontsize=24, y=1.005)
    fig.tight_layout()
    return save(fig, 'fig2_时序误差')


def fig3_recall_precision():      # 召回/精确率解构（超宽叙事）
    apply_style(22, 3)
    g = json.load(io.open(os.path.join(RES, 'SIM_汇总.json'), 'r', encoding='utf-8'))
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 12.4), gridspec_kw={'hspace': .52, 'wspace': .28})
    axes = axes.ravel()  # 2x2 -> 一维索引
    x = np.arange(4); lbl = [SHORT[a] for a in ORDER]
    col = [ARM_COLOR[a] for a in ORDER]

    # (a) 混淆矩阵解构
    ax = axes[0]
    tp = [g[a]['tp'] for a in ORDER]
    fn = [g[a]['fn'] for a in ORDER]
    fp = [g[a]['fp'] for a in ORDER]
    ax.bar(x, tp, .58, color=col, label='TP')
    ax.bar(x, fn, .58, bottom=tp, color=[PALETTE['red_1']] * 4, label='FN')
    ax.bar(x, fp, .58, bottom=[t + f for t, f in zip(tp, fn)],
           color=[PALETTE['neutral']] * 4, label='FP')
    for i, a in enumerate(ORDER):
        ax.text(i, tp[i] / 2, str(tp[i]), ha='center', va='center',
                color='white', fontsize=18, fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels(lbl, fontsize=18)
    ax.set_ylabel('事件数')
    # ⭐ 统一图例位（用户指定）：axes 上方外侧、左上角对齐；ncol=3 横排曾压 OSPN 堆叠柱
    ax.legend(fontsize=17, ncol=3, loc='lower left', bbox_to_anchor=(0, 1.0),
              borderaxespad=0, columnspacing=1.2, handlelength=1.4)
    ax.set_title('(a) 命中 / 漏检 / 虚警', fontsize=20, pad=44)

    # (b) P-R并列
    ax = axes[1]
    P = [g[a]['precision'] for a in ORDER]; R = [g[a]['recall'] for a in ORDER]
    ax.bar(x - .19, P, .36, color=col, label='精确率')
    ax.bar(x + .19, R, .36, color=[PALETTE['green_3']] * 4, label='召回率')
    for i in range(4):
        ax.text(i - .19, P[i] + .02, '%.2f' % P[i], ha='center', fontsize=15)
        ax.text(i + .19, R[i] + .02, '%.2f' % R[i], ha='center', fontsize=15)
    ax.set_xticks(x); ax.set_xticklabels(lbl, fontsize=18)
    # ⭐ 统一图例位：axes 上方外侧、左上角对齐（loc='best' 会压 OSPN 高柱数字）
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=16, ncol=2, loc='lower left', bbox_to_anchor=(0, 1.0),
              borderaxespad=0, columnspacing=1.2, handlelength=1.4)
    ax.set_title('(b) 三臂「准而不全」，YASA「全不准」', fontsize=20, pad=46)

    # (c) 计数误差
    ax = axes[2]
    ce = [100.0 * (g[a]['n_det'] - g[a]['n_ref']) / g[a]['n_ref'] for a in ORDER]
    cc = [PALETTE['red_strong'] if v < 0 else PALETTE['green_3'] for v in ce]
    ax.bar(x, ce, .58, color=cc)
    ax.axhline(0, color='black', lw=2)
    for i, v in enumerate(ce):
        ax.text(i, v + (4 if v > 0 else -9), '%+.0f%%' % v, ha='center',
                fontsize=17, fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels(lbl, fontsize=18)
    ax.set_ylabel('计数误差 (%)'); ax.set_ylim(-108, 42)
    ax.set_title('(c) 漏报为主，仅 OSPN 过检', fontsize=20, pad=12)

    # (d) F1 两生成器对照
    ax = axes[3]
    q = json.load(io.open(os.path.join(RES, 'QPS_SIM_汇总.json'), 'r', encoding='utf-8'))
    f1 = [g[a]['f1'] for a in ORDER]; f2 = [q[a]['f1'] for a in ORDER]
    ax.bar(x - .19, f1, .36, color=col, label='高斯窗生成器')
    ax.bar(x + .19, f2, .36, color=[PALETTE['teal']] * 4, label='QPS 生成器')
    for i in range(4):
        ax.text(i - .19, f1[i] + .02, '%.3f' % f1[i], ha='center', fontsize=14)
        ax.text(i + .19, f2[i] + .02, '%.3f' % f2[i], ha='center', fontsize=14)
    ax.set_xticks(x); ax.set_xticklabels(lbl, fontsize=18)
    # ⭐ 同 (b)：图例放 axes 上方外侧、左上角对齐（loc='best' 会压 YASA 柱顶数字）
    ax.set_ylim(0, 1.00)
    ax.legend(fontsize=16, ncol=2, loc='lower left', bbox_to_anchor=(0, 1.0),
              borderaxespad=0, columnspacing=1.2, handlelength=1.4)
    ax.set_title('(d) 更换生成器后名次不变', fontsize=20, pad=46)

    fig.suptitle('检测性能的解构：漏报主导，且对生成器形式稳健',
                 fontsize=24, y=1.02)
    fig.tight_layout()
    return save(fig, 'fig3_性能解构')


def fig4_param_scan():            # 参数扫描曲面
    apply_style(20, 3)
    d = pd.read_csv(os.path.join(RES, 'SIM_参数扫描_NT.csv'))
    piv = d.pivot_table(index='T', columns='N', values='F1')
    NN, TT = np.meshgrid(piv.columns.values, piv.index.values)
    Z = piv.values

    fig = plt.figure(figsize=(10.5, 14.6))
    ax = fig.add_subplot(3, 1, 1)
    im = ax.contourf(NN, TT, Z, levels=np.linspace(0, 1, 21), cmap='YlGnBu')
    fig.colorbar(im, ax=ax, label='F1')
    cs = ax.contour(NN, TT, Z, levels=[.3, .5, .7, .9], colors='white', linewidths=1.6)
    ax.clabel(cs, inline=True, fontsize=13, fmt='%.1f')
    ax.plot(.13, .20, 'r*', ms=26, label='B 臂自选参')
    ax.set_xlabel('N（原子密度 /s）'); ax.set_ylabel('T（归一化阈值）')
    ax.legend(fontsize=15, loc='lower left')
    ax.set_title('(a) F1 响应面', fontsize=19, pad=10)

    ax = fig.add_subplot(3, 1, 2)
    sub = d[np.isclose(d['T'], 0.40)].sort_values('N')
    ax.plot(sub['N'], sub['F1'], '-o', color=PALETTE['blue_main'], lw=3, ms=8)
    ax.axhline(.5, color=PALETTE['red_strong'], ls='--', lw=2.5)
    ax.text(.10, .52, 'F1 = 0.5', color=PALETTE['red_strong'], fontsize=15)
    ax.axvline(.13, color=PALETTE['neutral'], ls=':', lw=2.5)
    ax.set_xlabel('N（原子密度 /s）'); ax.set_ylabel('F1')
    ax.set_ylim(.35, .98)
    ax.set_title('(b) N 是真敏感参数（单调上升）', fontsize=19, pad=10)

    ax = fig.add_subplot(3, 1, 3)
    sub2 = d[np.isclose(d['N'], 0.12)].sort_values('T')
    ax.plot(sub2['T'], sub2['F1'], '-s', color=PALETTE['teal'], lw=3, ms=8)
    ax.axvline(.20, color=PALETTE['neutral'], ls=':', lw=2.5)
    ax.set_xlabel('T（归一化阈值）'); ax.set_ylabel('F1')
    ax.set_ylim(.35, .98)
    # ⭐ 注释放 0.81 数据线下方：放线上方会被水平数据线穿过（实测踩过）
    ax.text(.42, .60, '曲线近乎水平\nT 不进入检测决策\n（名义参数）',
            fontsize=16, color=PALETTE['red_strong'], ha='center')
    ax.set_title('(c) T 完全平坦', fontsize=19, pad=10)

    fig.suptitle('参数扫描：真值已知时可问「偏离多远会崩」',
                 fontsize=23, y=1.03)
    # ⚠️ tight_layout 会把三面板间距压得过小 → 改显式 subplots_adjust（用户要求面板间距加大）
    fig.subplots_adjust(top=.94, bottom=.055, left=.10, right=.97, hspace=.52)
    return save(fig, 'fig4_参数扫描')


def fig5_cascade():               # 级联误差 C1–C4
    apply_style(20, 3)
    import glob
    f = sorted(glob.glob(os.path.join(RES, 'C1_级联误差_汇总.json')))
    if not f:
        print('  (跳过图 5：未找到 C1 汇总)')
        return None
    c1 = json.load(io.open(f[0], 'r', encoding='utf-8'))['rows']
    df = pd.DataFrame(c1)
    # ⚠️ level 名必须与 C1 产物一致（实测）：
    #    none / N2|tech「技师(上限)·限N2」/ N2|auto_dreams「DREAMS自动·限N2」/ ...
    lv_order = ['不用分期（下限）', '技师(上限)·限N2',
                'DREAMS自动·限N2', 'YASA自动(+EOG+EMG)·限N2']
    lv_order = [l for l in lv_order if l in set(df.level_label)]
    have = lv_order
    tech_lv = [l for l in have if '技师' in l]
    arms = sorted(df.arm.unique())

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 14.2), gridspec_kw={'hspace': .70})
    ax = axes[0]
    x = np.arange(len(arms)); w = .8 / max(len(have), 1)
    cols = [PALETTE['blue_main'], PALETTE['green_3'],
            PALETTE['red_strong'], PALETTE['violet']]
    for k, lv in enumerate(have):
        vv = [float(df[(df.arm == a) & (df.level_label == lv)].f1.mean()) for a in arms]
        ax.bar(x + (k - (len(have) - 1) / 2) * w, vv, w, label=lv.replace('·限N2', ''),
               color=cols[k % 4])
    ax.set_xticks(x)
    # DeepSeek29：横轴不得用内部代号（b1 default 等）→ 中文描述
    LBL5 = {'B1_default': 'YASA\n默认参数', 'B1_loose': 'YASA\n宽松参数',
            'B1_widefreq': 'YASA\n宽频参数', 'B2_oracle': 'Spindler\noracle 参数',
            'B2_self': 'Spindler\n逐段自选', 'B4_sumo': 'SUMO',
            'B5_ospn': 'OpenSpindleNet'}
    ax.set_xticklabels([LBL5.get(a, a) for a in arms], fontsize=13)
    ax.set_ylabel('pooled F1')
    # ⭐ 统一图例位（用户指定）：axes 上方外侧、左上角对齐——loc='best' 压第一组柱顶（实测）
    ax.legend(fontsize=13, ncol=2, loc='lower left', bbox_to_anchor=(0, 1.0),
              borderaxespad=0, columnspacing=1.0, handlelength=1.3)
    ax.set_title('(a) 换分期来源后的 F1', fontsize=19, pad=56)

    ax = axes[1]
    base_lv = have[0] if have else None
    vv0 = [float(df[(df.arm == a) & (df.level_label == base_lv)].f1.mean()) for a in arms]
    srcs = [l for l in have if l != base_lv]
    for k, lv in enumerate(srcs):
        v = [float(df[(df.arm == a) & (df.level_label == lv)].f1.mean()) for a in arms]
        drop = [(b - s) for b, s in zip(vv0, v)]
        ax.bar(x + (k - (len(srcs) - 1) / 2) * .3, drop, .28,
               label=lv.split('·')[0], color=cols[(k + 1) % 4])
    ax.axhline(0, color='black', lw=2)
    ax.set_xticks(x)
    ax.set_xticklabels([LBL5.get(a, a) for a in arms], fontsize=13)
    ax.set_ylabel('F1 变化（相对不用分期）')
    # ⭐ 同 (a)：图例放 axes 上方外侧、左上角对齐
    ax.legend(fontsize=13, ncol=3, loc='lower left', bbox_to_anchor=(0, 1.0),
              borderaxespad=0, columnspacing=1.0, handlelength=1.3)
    ax.set_title('(b) 级联误差的代价\n（负值 = 比不用分期更差）', fontsize=19, pad=44)

    ax = axes[2]
    ax.axis('off')
    txt = ('级联误差的三条结论\n\n'
           '① 幅度\n   F1 下降 0.06–0.18\n\n'
           '② 落点\n   全部在睡眠内部的\n   N2/N3 边界\n\n'
           '③ 机制\n   可达率上限的变化与实测下降方向一致\n'
           '   （重要机制之一）；由于掩码可能同时\n'
           '   改变信号构成，不能完全归因于上限')
    # ⚠️ 不能指定 family='Arial'：Arial 无 CJK 字形，中文全部渲染成方框（实测踩过）
    ax.text(0, .98, txt, va='top', ha='left', fontsize=17, linespacing=1.7)
    ax.set_title('(c) 小结', fontsize=19, pad=10)

    fig.suptitle('上游分期误差对下游检测的影响', fontsize=23, y=1.075)
    # ⚠️ 不能用 fig.tight_layout()：它会重排并覆盖 gridspec 的 hspace，
    #    导致 (a) 的两行 x 标签与 (b) 标题重叠（实测踩过）
    fig.subplots_adjust(top=.93, bottom=.05, left=.11, right=.97)
    return save(fig, 'fig5_级联误差')


def fig6_clean_bg_scan():         # 背景纯净化：74 窗 → 26 干净
    apply_style(20, 3)
    import glob
    cand = json.load(io.open(os.path.join(HERE, '_运行日志',
                                'sim_background_candidates.json'), 'r', encoding='utf-8'))
    ver = json.load(io.open(os.path.join(HERE, '_运行日志',
                              'sim_background_verified.json'), 'r', encoding='utf-8'))
    clean = [c['rec'] for c in ver['clean']]
    hasd = [c['rec'] for c in ver['has_detect']]
    recs = sorted(set(clean) | set(hasd))
    nc = {r: clean.count(r) for r in recs}
    nh = {r: hasd.count(r) for r in recs}

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 12.6), gridspec_kw={'hspace': .58})
    ax = axes[0]
    x = np.arange(len(recs))
    ax.bar(x, [nh[r] for r in recs], .62, color=PALETTE['red_1'],
           label='含纺锤（剔除）')
    ax.bar(x, [nc[r] for r in recs], .62, bottom=[nh[r] for r in recs],
           color=PALETTE['green_3'], label='真干净（采用）')
    ax.set_xticks(x); ax.set_xticklabels(recs, rotation=20, fontsize=14)
    ax.set_ylabel('滑动窗口数（步长 300 s）')
    # ⭐ 统一图例位：axes 上方外侧、左上角对齐（用户统一要求）
    ax.legend(fontsize=16, ncol=2, loc='lower left', bbox_to_anchor=(0, 1.0),
              borderaxespad=0, columnspacing=1.2, handlelength=1.4)
    ax.set_title('(a) 逐患者窗口纯净化结果\n仅 patient6 / patient1 有干净段',
                 fontsize=19, pad=46)

    ax = axes[1]
    tot_n = sum(nc.values()) + sum(nh.values())
    tot_c = sum(nc.values())
    ax.bar([0, 1], [tot_n - tot_c, tot_c], .5,
           color=[PALETTE['red_1'], PALETTE['green_3']])
    ax.text(0, (tot_n - tot_c) / 2 + 6, '%d\n%.0f%%' % (tot_n - tot_c,
            100 * (tot_n - tot_c) / tot_n), ha='center', fontsize=19,
            fontweight='bold')
    ax.text(1, tot_c / 2 + 6, '%d\n%.0f%%' % (tot_c, 100 * tot_c / tot_n),
            ha='center', fontsize=19, fontweight='bold')
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['含纺锤\n（没被标注≠没有）', '真干净\n（检测器实扫确认）'],
                       fontsize=16)
    ax.set_ylabel('窗口数')
    ax.set_title('(b) 仅 35% 的候选窗口真正无纺锤', fontsize=19, pad=10)

    fig.suptitle('背景纯净化：「没被标注过」不等于「真的没有」',
                 fontsize=23, y=1.02)
    fig.tight_layout()
    return save(fig, 'fig6_背景纯净化')


def fig7_sim_signal():            # 合成信号长什么样（真值可视）
    apply_style(20, 3)
    import sys
    sys.path.insert(0, HERE)
    import edf_writer as EW
    f = 'sim_patient6_2003-11-02_t7800.edf'
    x, fs = EW.read_back(os.path.join(WORK, '03_输出结果', '02_完整性清单',
                                      'sim_edf', f), 'CZ-A1')
    tr = json.load(io.open(os.path.join(WORK, '03_输出结果', '02_完整性清单',
                             'sim_edf', f.replace('.edf', '_truth.json')),
                           'r', encoding='utf-8'))
    sp = [e for e in tr['events'] if e['kind'] == 'spindle']

    fig, axes = plt.subplots(3, 1, figsize=(15, 11.8),
                             gridspec_kw={'height_ratios': [3, 2, 1.4], 'hspace': .38})
    t = np.arange(len(x)) / fs
    ax = axes[0]
    ax.plot(t, x, lw=.5, color='#333333')
    for e in sp[:6]:
        ax.axvspan(e['true_start'], e['true_end'], color=PALETTE['highlight'],
                   alpha=.65, lw=0)
    ax.set_xlim(0, 120)
    ax.set_ylabel('振幅 (μV)')
    ax.set_title('(a) 合成信号前 120 s（黄色 = 真值纺锤窗口，其余为真实 DREAMS 背景）',
                 fontsize=19, loc='left')

    ax = axes[1]
    e = sp[0]
    a = int((e['true_start'] - 0.6) * fs); b = int((e['true_end'] + 0.8) * fs)
    ax.plot(np.arange(a, b) / fs, x[a:b], lw=1.1, color='#222222')
    ax.axvspan(e['true_start'], e['true_end'], color=PALETTE['highlight'],
               alpha=.55, lw=0)
    ax.annotate('', xy=(e['true_start'], np.abs(x[a:b]).max() * 1.02),
                xytext=(e['true_end'], np.abs(x[a:b]).max() * 1.02),
                arrowprops=dict(arrowstyle='<->', color=PALETTE['red_strong'], lw=2.4))
    # ⭐ 文字抬到 max*1.16 并加大行距：1.06 时两行红字与双向箭头挤在一起（实测踩过）
    # ⭐ 用 mathtext 写 f0：Unicode 下标 ₀ 在 YaHei 中缺字形会渲染成方框（实测踩过）
    ax.text((e['true_start'] + e['true_end']) / 2, np.abs(x[a:b]).max() * 1.16,
            ('真值 %.2f–%.2f s（%.2f s）\n$f_0$=%.1f Hz  A=%.0f μV  β=%.1f Hz/s'
             % (e['true_start'], e['true_end'], e['true_end'] - e['true_start'],
                e['f0'], e['A'], e['beta'])),
            ha='center', va='bottom', fontsize=15, linespacing=1.55,
            color=PALETTE['red_strong'])
    # ⭐ 文字在 max*1.16 处会超出 axes 上沿、悬到上一面板下方（实测）→ 显式 ylim 收进面板
    ax.set_ylim(-np.abs(x[a:b]).max() * 1.12, np.abs(x[a:b]).max() * 1.52)
    ax.set_xlabel('时间 (s)'); ax.set_ylabel('振幅 (μV)')
    ax.set_title('(b) 单个合成纺锤的放大', fontsize=19, loc='left')

    ax = axes[2]
    seg = x[int(5 * fs):int(35 * fs)]
    F = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))) ** 2
    fr = np.fft.rfftfreq(len(seg), 1 / fs)
    sel = (fr >= 1) & (fr <= 30)
    ax.fill_between(fr[sel], 0, F[sel], color=PALETTE['blue_secondary'], alpha=.75)
    ax.axvspan(11, 16, color=PALETTE['highlight'], alpha=.45, lw=0)
    ax.set_yscale('log')
    ax.set_xlabel('频率 (Hz)'); ax.set_ylabel('功率')
    ax.set_title('(c) 功率谱（黄色区 = 纺锤频带）', fontsize=19, loc='left')

    fig.suptitle('仿真信号构造：真值已知（背景为真无纺锤的真实 N2 段）',
                 fontsize=23, y=.985)
    # ⚠️ tight_layout 压面板间距 → 改显式 subplots_adjust（用户要求面板间距加大）
    fig.subplots_adjust(top=.93, bottom=.06, left=.06, right=.98, hspace=.42)
    return save(fig, 'fig7_合成信号')



if __name__ == '__main__':
    pass  # ⚠️ main 块已移到文件末尾：fig8/9/10 定义在本行之后，
          #     放在这里会导致它们不在调用列表里而被静默漏画（实测踩过：fig9 三次改版都没生效）


def fig8_pure_fp():              # 纯背景误报：混合信号 vs 纯背景的对比（5.7 专用）
    apply_style(21, 3)
    import pandas as pd
    bg = pd.read_csv(os.path.join(RES, 'SIM_纯背景假阳性.csv'))
    g = json.load(io.open(os.path.join(RES, 'SIM_汇总.json'), 'r', encoding='utf-8'))
    seg = pd.read_csv(os.path.join(RES, 'SIM_逐段.csv'))

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 14.6), gridspec_kw={'hspace': .70})
    rate_bg = [bg[bg.arm == a].rate_per_h.mean() for a in ORDER]
    # 混合信号上的虚警密度（换算成个/小时，两段总时长相同，可直接比）
    hrs = (seg.dur_s.sum() / len(ORDER)) / 3600.0
    rate_mix = [g[a]['fp'] / hrs for a in ORDER]

    # (a) 两口径并列
    ax = axes[0]
    x = np.arange(4); w = .34
    ax.bar(x - w / 2, rate_mix, w, color=PALETTE['blue_secondary'],
           label='混合信号（含合成纺锤）')
    ax.bar(x + w / 2, rate_bg, w, color=PALETTE['red_strong'],
           label='纯背景（无任何纺锤）')
    for i in range(4):
        ax.text(i - w / 2, rate_mix[i] + 5, '%.0f' % rate_mix[i], ha='center', fontsize=15)
        ax.text(i + w / 2, rate_bg[i] + 5, '%.0f' % rate_bg[i], ha='center',
                fontsize=15, fontweight='bold')
    ax.set_xticks(x); ax.set_xticklabels([SHORT[a] for a in ORDER], fontsize=20)
    ax.set_ylabel('虚警密度（个/小时）')
    ax.set_ylim(0, max(rate_bg + rate_mix) * 1.22)
    # ⭐ 统一图例位：axes 上方外侧、左上角对齐（用户统一要求）
    ax.legend(fontsize=17, ncol=2, loc='lower left', bbox_to_anchor=(0, 1.0),
              borderaxespad=0, columnspacing=1.2, handlelength=1.4)
    ax.set_title('(a) 同一检测器在两种信号上的虚警', fontsize=20, pad=46)

    # (b) 对数刻度：突出「差 1–2 个数量级」
    ax = axes[1]
    o = np.argsort(rate_bg)
    ax.barh(np.arange(4), [rate_bg[i] for i in o],
            color=[ARM_COLOR[ORDER[i]] for i in o], height=.62)
    for k, i in enumerate(o):
        v = rate_bg[i]
        ax.text(v + 4, k, ('%d' % round(v)) if v >= 1 else '0',
                va='center', fontsize=18, fontweight='bold')
    ax.set_xscale('symlog', linthresh=1)
    ax.set_yticks(np.arange(4))
    ax.set_yticklabels([SHORT[ORDER[i]] for i in o], fontsize=20)
    ax.set_xlim(0, max(rate_bg) * 1.9)
    ax.set_xlabel('纯背景虚警（个/小时，对数刻度）')
    ax.set_title('(b) 纯背景上 Spindler 与 OSPN 观察计数远高于 SUMO/YASA', fontsize=20, pad=12)

    # (c) 逐段明细
    ax = axes[2]
    recs = sorted(bg.rec.unique())
    xs = np.arange(len(recs)); ww = .2
    for k, a in enumerate(ORDER):
        d = bg[bg.arm == a]
        vv = [int(d[d.rec == r].n_fp.sum()) for r in recs]
        ax.bar(xs + (k - 1.5) * ww, vv, ww, label=SHORT[a], color=ARM_COLOR[a])
    ax.set_xticks(xs); ax.set_xticklabels(recs, rotation=18, fontsize=15)
    ax.set_ylabel('假阳性个数 / 段')
    # ⭐ 统一图例位：axes 上方外侧、左上角对齐（用户统一要求）
    ax.legend(fontsize=15, ncol=4, loc='lower left', bbox_to_anchor=(0, 1.0),
              borderaxespad=0, columnspacing=1.0, handlelength=1.3)
    ax.set_title('(c) 逐段明细（7 段 × 1800 s）', fontsize=20, pad=46)

    fig.suptitle('纯背景对照：混合信号会掩盖背景误报', fontsize=24, y=1.03)
    fig.tight_layout()
    return save(fig, 'fig8_纯背景误报')


def fig9_stats():                    # §3.3 统计支撑：逐段 F1 + 配对检验
    """段级 F1 分布 + 配对bootstrap CI + Holm 校正后的 p 值矩阵。"""
    apply_style(21, 3)
    import pandas as pd
    from scipy.stats import wilcoxon
    import run_sig_stats as S           # 复用同一套筛选与检验逻辑，避免两处口径漂移

    df = S.load_seg()
    desc = pd.read_csv(os.path.join(RES, 'STAT_逐段描述.csv'))
    cmp_ = pd.read_csv(os.path.join(RES, 'STAT_两两比较.csv'))

    fig = plt.figure(figsize=(11, 15))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.35, 1, 1], hspace=.72)

    # ── (a) 逐段 F1：每段一条连线，直接看出段间波动远大于组间差距 ──
    ax = fig.add_subplot(gs[0])
    xs = np.arange(len(df))
    for a in ORDER:
        v = df[a].values
        ax.plot(xs, v, '-', color=ARM_COLOR[a], lw=1.6, alpha=.55, zorder=1)
        ax.scatter(xs, v, s=95, color=ARM_COLOR[a], label=SHORT[a], zorder=3,
                   edgecolors='white', linewidths=1.8)
    for k, a in enumerate(ORDER):
        m = float(np.median(df[a].values))
        ax.axhline(m, color=ARM_COLOR[a], ls='--', lw=2.2, alpha=.9, zorder=2)
    ax.set_xticks(xs)
    ax.set_xticklabels(['excerpt %d' % (i + 1) for i in xs], rotation=38,
                       ha='right', fontsize=17)
    ax.set_ylabel('段级 F1')
    ax.set_ylim(0, .86)
    ax.legend(fontsize=16, ncol=4, loc='upper left', framealpha=.92,
              frameon=True, facecolor='white', edgecolor='none')
    ax.set_title('(a) 逐段 F1：段间波动大于组间差距\n虚线 = 各臂中位数',
                 fontsize=20, pad=12)

    # ── (b) 段级中位数 + bootstrap 95% CI ──
    ax = fig.add_subplot(gs[1])
    d = desc.set_index('cn').loc[[SHORT[a] for a in ORDER]]
    yy = np.arange(len(d))
    for i, (cn, r) in enumerate(d.iterrows()):
        ax.plot([r.ci_lo, r.ci_hi], [i, i], '-', color=ARM_COLOR[
            [a for a in ORDER if SHORT[a] == cn][0]], lw=9, alpha=.42,
            solid_capstyle='round')
        ax.scatter([r['median']], [i], s=290, color=ARM_COLOR[
            [a for a in ORDER if SHORT[a] == cn][0]], zorder=3,
            edgecolors='white', linewidths=2.2)
        ax.text(r.ci_hi + .022, i, '%.3f' % r['median'], va='center', fontsize=17)
    ax.set_yticks(yy)
    ax.set_yticklabels([SHORT[a] for a in ORDER], fontsize=19)
    ax.set_xlim(.20, .86)
    ax.set_xlabel('段级中位数 F1（粗线 = bootstrap 95% CI）')
    ax.set_title('(b) 中位数与95% 置信区间', fontsize=20, pad=12)

    # ── (c) Holm 校正后的 p 值矩阵（直接读 CSV，避免二次校正）──
    ax = fig.add_subplot(gs[2])
    n_a = len(ORDER)
    P = np.ones((n_a, n_a))
    for _, r in cmp_.iterrows():
        i = ORDER.index(r.a); j = ORDER.index(r.b)
        P[i, j] = P[j, i] = r.p_holm
    np.fill_diagonal(P, np.nan)
    im = ax.imshow(P, cmap='RdYlGn_r', vmin=0, vmax=.65)
    ax.set_xticks(range(n_a))
    ax.set_xticklabels([SHORT[a] for a in ORDER], rotation=20,
                       ha='right', fontsize=13)
    ax.set_yticks(range(n_a)); ax.set_yticklabels([SHORT[a] for a in ORDER], fontsize=14)
    for i in range(n_a):
        for j in range(n_a):
            v = P[i, j]
            # ⭐ 文字颜色按底色实际亮度自适应（静态阈值 v<.30 会把橙黄底也判成白字，对比度反而差）
            if v == v:
                rgba = im.cmap(im.norm(v))
                luma = .299 * rgba[0] + .587 * rgba[1] + .114 * rgba[2]
                tcol = 'white' if luma < .5 else 'black'
            else:
                tcol = 'black'
            ax.text(j, i, '--' if not (v == v) else '%.3f' % v, ha='center',
                    va='center', fontsize=12,
                    color=tcol,
                    fontweight='normal' if i == j else 'bold')
    ax.set_title('(c) Holm 校正后的 p 值\n全部 > 0.05 → 无显著差异',
                 fontsize=20, pad=12)
    # ⭐ 底部判据文字已删：与标题第二行重复，且在竖排布局下被画布下缘裁切（实测踩过）
    cb = fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
    cb.set_label('Holm 校正后的 p 值', fontsize=15)
    cb.ax.tick_params(labelsize=14)

    fig.suptitle('段级变异与配对检验：n = 8 时无法确立任一算法的精度优势',
                 fontsize=23, y=1.06)
    # ⭐ left=.15：(c) 热力图的 y 轴算法名标签较长，默认边距会把「Spindler」等裁掉一半
    fig.subplots_adjust(top=.94, left=.15, right=.90)
    return save(fig, 'fig9_统计支撑')


def fig10_three_truth():            # 三档真值来源对照（自证风险排除）
    """高斯窗 / QPS / 真实切片 —— 事件是否真实，是否改变排名？"""
    apply_style(21, 3)
    import pandas as pd
    G = json.load(io.open(os.path.join(RES, 'SIM_汇总.json'), 'r', encoding='utf-8'))
    Q = json.load(io.open(os.path.join(RES, 'QPS_SIM_汇总.json'), 'r', encoding='utf-8'))
    R = json.load(io.open(os.path.join(RES, 'REAL_SIM_汇总.json'), 'r', encoding='utf-8'))
    SRC = [('参数化合成\n（高斯窗，主分析）', G, '#4C72B0'),
           ('参数化合成\n（QPS 六参数）', Q, '#7E6BA8'),
           ('真实纺锤切片\n（事件为真）', R, '#C0504D')]
    # ⭐ 图例/列头统一用短标签：长标签会让图例带过高过宽、与标题或柱体重叠（实测踩过）
    SRC_SHORT = ['高斯窗（主分析）', 'QPS（敏感性）', '真实波形切片']

    fig, axes = plt.subplots(3, 1, figsize=(11, 15.8), gridspec_kw={'hspace': .58})

    # ── (a) 三档F1 并列 ──
    ax = axes[0]
    x = np.arange(4); w = .26
    for k, (lab, d, col) in enumerate(SRC):
        vv = [d[a]['f1'] for a in ORDER]
        ax.bar(x + (k - 1) * w, vv, w, label=SRC_SHORT[k], color=col)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[a] for a in ORDER], fontsize=20)
    ax.set_ylabel('pooled F1')
    ax.set_ylim(0, 1.0)
    # ⭐ 统一图例位：axes 上方外侧、左上角对齐（用户指定），标题 pad 让位
    ax.legend(fontsize=15, ncol=3, loc='lower left', bbox_to_anchor=(0, 1.0),
              borderaxespad=0, columnspacing=1.2, handlelength=1.4,
              framealpha=.94, frameon=True, facecolor='white', edgecolor='none')
    ax.set_title('(a) 换真值来源，排名不变', fontsize=20, pad=46)

    # ── (b) 名次阶梯：三列并排 ──
    ax = axes[1]
    for k, (lab, d, col) in enumerate(SRC):
        rk = sorted(ORDER, key=lambda a: -d[a]['f1'])
        for i, a in enumerate(rk):
            ax.add_patch(plt.Rectangle((k * 1.16, 3.2 - i), 1.16, .76,
                                       color=ARM_COLOR[a], alpha=.9))
            ax.text(k * 1.16 + .55, 3.58 - i, SHORT[a], ha='center', va='center',
                    fontsize=16)
        ax.text(k * 1.16 + .58, 4.16, SRC_SHORT[k],
                ha='center', fontsize=15)
        ax.text(k * 1.16 + .58, -.44, lab.split('\n')[-1], ha='center',
            fontsize=13, color='#555555')
    ax.set_xlim(-.25, 4.05)
    ax.set_ylim(-.8, 4.6)
    ax.set_xticks([]); ax.set_yticks([])
    for k in range(3):
        if k:
            ax.axvline(k * 1.16 - .10, color=PALETTE['neutral'], lw=1.5, ls='--')
    ax.text(1.95, 4.72, 'Spindler > OpenSpindleNet > SUMO > YASA（三档完全一致）',
            ha='center', fontsize=18, color='#222222', fontweight='bold')
    ax.set_title('(b) 名次阶梯', fontsize=20, pad=30)

    # ── (c) 时序误差：三档对照，看 Spindler 在真实事件上退化 ──
    ax = axes[2]
    xs = np.arange(4)
    for k, (lab, d, col) in enumerate(SRC):
        vv = [d[a]['med_abs_start_ms'] for a in ORDER]
        ax.bar(xs + (k - 1) * w, vv, w, label=SRC_SHORT[k], color=col)
    ax.axhline(167, color=PALETTE['red_strong'], ls='--', lw=3)
    ax.text(3.45, 250, '专家间 167 ms', color=PALETTE['red_strong'], fontsize=16,
            ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=.15', fc='white', ec='none', alpha=.9))
    ax.set_xticks(xs)
    ax.set_xticklabels([SHORT[a] for a in ORDER], fontsize=20)
    ax.set_ylabel('|Δstart|  (ms)')
    # ⭐ 同 (a)：图例放 axes 上方外侧左对齐（用户统一要求）
    ax.legend(fontsize=15, ncol=3, loc='lower left', bbox_to_anchor=(0, 1.0),
              borderaxespad=0, columnspacing=1.2, handlelength=1.4,
              framealpha=.94, frameon=True, facecolor='white', edgecolor='none')
    ax.set_title('(c) Spindler 在真实事件上时序退化\n%.0f ms → %.0f ms'
                 % (G['B2_Spindler']['med_abs_start_ms'],
                    R['B2_Spindler']['med_abs_start_ms']),
                 fontsize=20, pad=46)

    fig.suptitle('三档真值来源：事件是否真实，不改变排名，但改变时序精度',
                 fontsize=23, y=1.07)
    fig.subplots_adjust(top=.94, bottom=.08, hspace=.58)
    return save(fig, 'fig10_三档真值对照')


# ══ main（必须在所有图函数定义之后）══
if __name__ == '__main__':
    print('生成 Nature 规范图表 →', FIGD)
    for fn in (fig1_real_vs_sim, fig2_timing, fig3_recall_precision,
               fig4_param_scan, fig5_cascade, fig6_clean_bg_scan, fig7_sim_signal,
               fig8_pure_fp, fig9_stats, fig10_three_truth):
        try:
            fn()
        except Exception as e:
            import traceback
            print('  [%s] 失败：%s' % (fn.__name__, str(e)[:200]))
            traceback.print_exc()
    print('完成')
