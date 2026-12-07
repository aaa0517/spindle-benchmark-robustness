# -*- coding: utf-8 -*-
"""figure_style_templates.py —— 三套候选图表模板（同一数据、同一 fig3 四面板结构）

目的：让用户直接对比三套样式的观感差异，选定后统一重绘 14 张正文图。

数据源：SIM_汇总.json（仿真臂 pooled 指标，真实产物，不硬编码）
产出：03_输出结果/04_论文正式稿/_图模板候选/T{1,2,3}_样式对比.png

T1 「期刊极简」  —— Nature/JBHI 投稿主流：无标题、面板字母外置加粗、单一语义配色、行内图例
T2 「期刊叙事」  —— 面板标题保留（但只写"变量"不写"结论"）、灰底面板标、共享图例、注释带背景条
T3 「数据卡片」  —— 大字号、浅色面板底、数值徽标、分隔线，适合答辩/汇报与图文并读
"""
import os, io, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
OUT = os.path.join(WORK, '03_输出结果', '04_论文正式稿', '_图模板候选')
os.makedirs(OUT, exist_ok=True)

ORDER = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']
NAME = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler',
        'B4_SUMO': 'SUMO', 'B5_OSPN': 'OpenSpindleNet'}
SHORT = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler',
         'B4_SUMO': 'SUMO', 'B5_OSPN': 'OSPN'}

g = json.load(io.open(os.path.join(RES, 'SIM_汇总.json'), 'r', encoding='utf-8'))


def cjk_font():
    have = {f.name for f in font_manager.fontManager.ttflist}
    for n in ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'Source Han Sans SC']:
        if n in have:
            return n
    return 'DejaVu Sans'


CJK = cjk_font()


# ══════════════════════════════════════════════════════════════
# 样式令牌：三套各自一套，逐项对齐
# ══════════════════════════════════════════════════════════════
STYLES = {
    # ── T1 期刊极简：单一中性底、语义配色、无面板标题 ──
    'T1': dict(
        name='期刊极简（Nature / JBHI 主流）',
        base=9, ratio=1.0,
        arm={'B1_YASA': '#4A4A4A', 'B2_Spindler': '#0F4D92',
             'B4_SUMO': '#B64342', 'B5_OSPN': '#6A3D9A'},
        accent_good='#3C8F5A', accent_bad='#C4453D',
        fn='#D8D8D8', panel_face='white',
        panel_edge=False, letter_style='bold_outside',
        panel_title=False, legend='inline',
        grid=False, value_badge=False,
    ),
    # ── T2 期刊叙事：保留变量名标题、浅灰面板、共享图例 ──
    'T2': dict(
        name='期刊叙事（带变量名标题 + 共享图例）',
        base=9.5, ratio=1.0,
        arm={'B1_YASA': '#55565A', 'B2_Spindler': '#1F5FA8',
             'B4_SUMO': '#C0504D', 'B5_OSPN': '#7B5EA7'},
        accent_good='#3C8F5A', accent_bad='#C4453D',
        fn='#CDCDCD', panel_face='#FAFAF8',
        panel_edge=True, letter_style='chip',
        panel_title=True, legend='shared',
        grid=True, value_badge=False,
    ),
    # ── T3 数据卡片：大字号、值徽标、横分隔 ──
    'T3': dict(
        name='数据卡片（大字号 + 数值徽标，适合汇报）',
        base=11, ratio=1.0,
        arm={'B1_YASA': '#3F3F46', 'B2_Spindler': '#1155A8',
             'B4_SUMO': '#B03A2E', 'B5_OSPN': '#6C4AB6'},
        accent_good='#2E7D4F', accent_bad='#B03A2E',
        fn='#DCDCDC', panel_face='#F6F7F9',
        panel_edge=True, letter_style='solid_chip',
        panel_title=True, legend='shared',
        grid=False, value_badge=True,
    ),
}


def base_rc(s):
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': [CJK, 'DejaVu Sans'],
        'axes.unicode_minus': False,
        'font.size': s['base'],
        'axes.linewidth': 0.9,
        'axes.edgecolor': '#333333',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'xtick.labelsize': s['base'] - 0.5,
        'ytick.labelsize': s['base'] - 0.5,
        'xtick.major.width': 0.9,
        'ytick.major.width': 0.9,
        'xtick.major.size': 3.2,
        'ytick.major.size': 3.2,
        'legend.fontsize': s['base'] - 0.8,
        'legend.frameon': False,
        'figure.facecolor': 'white',
        'savefig.facecolor': 'white',
        'pdf.fonttype': 42,
        'axes.facecolor': s['panel_face'],
    })


def panel_letter(ax, letter, s, idx=0):
    """面板编号：T1 外置加粗；T2 灰底胶囊；T3 实心胶囊"""
    st = s['letter_style']
    if st == 'bold_outside':
        ax.text(-0.085, 1.10, letter, transform=ax.transAxes,
                fontsize=s['base'] + 2.5, fontweight='bold',
                ha='left', va='bottom', color='#111111')
    else:
        # ⚠️ 胶囊必须放在 y 轴标签**外侧**（x<0 且足够远），否则会压掉顶部刻度数字
        fill = '#E8E8E6' if st == 'chip' else '#2B2B2B'
        tc = '#222222' if st == 'chip' else 'white'
        ax.text(-0.155, 1.045, letter, transform=ax.transAxes,
                fontsize=s['base'] + 1.2, fontweight='bold',
                ha='center', va='center', color=tc, zorder=6,
                bbox=dict(boxstyle='round,pad=0.34', fc=fill, ec='none'),
                clip_on=False)


def panel_title(ax, txt, s):
    if s['panel_title']:
        ax.set_title(txt, fontsize=s['base'] + 0.6, color='#2B2B2B',
                     loc='left', pad=7, fontweight='normal')


def finish(ax, s):
    if s['grid']:
        ax.grid(axis='y', color='#E3E3E0', lw=0.7, zorder=0)
        ax.set_axisbelow(True)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_color('#3A3A3A')
        ax.spines[sp].set_linewidth(0.9)


# ══════════════════════════════════════════════════════════════
def draw(key):
    s = STYLES[key]
    base_rc(s)

    fig = plt.figure(figsize=(7.6, 7.0))
    gs = fig.add_gridspec(2, 2, hspace=0.46, wspace=0.30,
                          left=0.085, right=0.975, top=0.90, bottom=0.075)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]),
            fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])]

    x = np.arange(4)
    lbl = [SHORT[a] for a in ORDER]
    col = [s['arm'][a] for a in ORDER]

    # ── (a) 命中 / 漏检 / 虚警 ──
    ax = axes[0]
    tp = [g[a]['tp'] for a in ORDER]
    fn_ = [g[a]['fn'] for a in ORDER]
    fp = [g[a]['fp'] for a in ORDER]
    w = 0.56
    ax.bar(x, tp, w, color=col, zorder=3, ec='white', lw=0.8)
    ax.bar(x, fn_, w, bottom=tp, color=s['fn'], zorder=3, ec='white', lw=0.8)
    ax.bar(x, fp, w, bottom=[t + f for t, f in zip(tp, fn_)],
           color='white', ec=s['fn'], lw=0.9, hatch='///', zorder=3)
    for i in range(4):
        v = tp[i]
        # ⚠️ 深色段过短时白字压到灰底上不可读 → 改为在段外标注
        if v >= 0.13 * 400:
            ax.text(i, v / 2, str(v), ha='center', va='center', color='white',
                    fontsize=s['base'] - 1.2, fontweight='bold', zorder=5)
        else:
            ax.text(i + 0.34, v / 2, str(v), ha='left', va='center',
                    color=s['arm'][ORDER[i]], fontsize=s['base'] - 1.2,
                    fontweight='bold', zorder=6)
    ax.set_xticks(x); ax.set_xticklabels(lbl)
    ax.set_ylabel('事件数', labelpad=4)
    if s['legend'] == 'inline':
        h = [Rectangle((0, 0), 1, 1, fc='#777777'), Rectangle((0, 0), 1, 1, fc=s['fn']),
             Rectangle((0, 0), 1, 1, fc='white', ec=s['fn'], hatch='///')]
        ax.legend(h, ['命中 TP', '漏检 FN', '虚警 FP'], ncol=3, loc='upper left',
                  bbox_to_anchor=(0, 1.02), handlelength=1.1, handleheight=0.9,
                  columnspacing=1.0, borderpad=0.1, labelspacing=0.2)
    panel_title(ax, '事件级解构', s)
    panel_letter(ax, 'a', s)
    finish(ax, s)

    # ── (b) 精确率 / 召回率 ──
    ax = axes[1]
    P = [g[a]['precision'] for a in ORDER]
    R = [g[a]['recall'] for a in ORDER]
    bw = 0.35
    ax.bar(x - bw / 2, P, bw, color=col, zorder=3, ec='white', lw=0.8)
    ax.bar(x + bw / 2, R, bw, color='white', ec=col, lw=1.6, hatch='....', zorder=3)
    for i in range(4):
        ax.text(i - bw / 2, P[i] + .025, '%.2f' % P[i], ha='center',
                fontsize=s['base'] - 2, color='#333333')
        ax.text(i + bw / 2, R[i] + .025, '%.2f' % R[i], ha='center',
                fontsize=s['base'] - 2, color='#333333')
    ax.set_xticks(x); ax.set_xticklabels(lbl)
    ax.set_ylim(0, 1.20); ax.set_yticks([0, .25, .5, .75, 1.0])
    ax.set_ylabel('比例', labelpad=4)
    if s['legend'] == 'inline':
        h = [Rectangle((0, 0), 1, 1, fc='#666666'),
             Rectangle((0, 0), 1, 1, fc='white', ec='#666666', hatch='....')]
        ax.legend(h, ['精确率 P', '召回率 R'], ncol=2, loc='upper left',
                  bbox_to_anchor=(0, 1.02), handlelength=1.1, handleheight=0.9,
                  columnspacing=1.0, borderpad=0.1, labelspacing=0.2)
    panel_title(ax, '精确率与召回率', s)
    panel_letter(ax, 'b', s)
    finish(ax, s)

    # ── (c) 计数误差 ──
    ax = axes[2]
    ce = [100.0 * (g[a]['n_det'] - g[a]['n_ref']) / g[a]['n_ref'] for a in ORDER]
    cc = [s['accent_bad'] if v < 0 else s['accent_good'] for v in ce]
    ax.bar(x, ce, 0.56, color=cc, zorder=3, ec='white', lw=0.8)
    ax.axhline(0, color='#3A3A3A', lw=1.0, zorder=4)
    for i, v in enumerate(ce):
        ax.text(i, v + (7 if v > 0 else -13), '%+.0f%%' % v, ha='center',
                fontsize=s['base'] - 1.5, color='#2B2B2B',
                fontweight='bold' if s['value_badge'] else 'normal')
    ax.set_xticks(x); ax.set_xticklabels(lbl)
    ax.set_ylabel('计数误差 (%)', labelpad=4)
    lo, hi = min(ce), max(ce)
    ax.set_ylim(lo - 26, hi + 26)
    panel_title(ax, '检出总量偏差', s)
    panel_letter(ax, 'c', s)
    finish(ax, s)

    # ── (d) F1 ──
    ax = axes[3]
    F = [g[a]['f1'] for a in ORDER]
    ax.bar(x, F, 0.56, color=col, zorder=3, ec='white', lw=0.8)
    for i, v in enumerate(F):
        if s['value_badge']:
            ax.text(i, v + 0.03, '%.3f' % v, ha='center', va='bottom',
                    fontsize=s['base'] - 1.4, fontweight='bold', color='white',
                    bbox=dict(boxstyle='round,pad=0.28', fc=col[i], ec='none'), zorder=6)
        else:
            ax.text(i, v + 0.025, '%.3f' % v, ha='center', va='bottom',
                    fontsize=s['base'] - 1.4, color='#2B2B2B')
    ax.set_xticks(x); ax.set_xticklabels(lbl)
    ax.set_ylim(0, max(F) * 1.24)
    ax.set_ylabel('$F_1$', labelpad=2)
    panel_title(ax, '综合 $F_1$', s)
    panel_letter(ax, 'd', s)
    finish(ax, s)

    # ── 共享图例（T2 / T3）──
    if s['legend'] == 'shared':
        h = [Rectangle((0, 0), 1, 1, fc=s['arm'][a], ec='none') for a in ORDER]
        lab = [NAME[a] for a in ORDER]
        h += [Rectangle((0, 0), 1, 1, fc='#BBBBBB', ec='none'),
              Rectangle((0, 0), 1, 1, fc='white', ec='#BBBBBB', hatch='///')]
        lab += ['漏检 FN', '虚警 FP']
        fig.legend(h, lab, loc='upper center', bbox_to_anchor=(0.5, 0.985),
                   ncol=6, handlelength=1.0, handleheight=0.9,
                   columnspacing=1.3, frameon=False)

    p = os.path.join(OUT, '%s_样式对比.png' % key)
    fig.savefig(p, dpi=340, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('  ->', p)
    return p


if __name__ == '__main__':
    print('数据源:', os.path.join(RES, 'SIM_汇总.json'))
    print('中文字体:', CJK)
    for k in ['T1', 'T2', 'T3']:
        draw(k)
    print('完成。三套模板已生成 ->', OUT)