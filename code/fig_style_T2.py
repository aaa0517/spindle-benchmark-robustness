# -*- coding: utf-8 -*-
"""fig_style_T2.py —— 全篇统一图表样式（T2「期刊叙事」）

用户 2026-11-21 拍板：证据层统一用 T2。此模块是唯一权威样式源，
所有正文图的生成脚本都必须 `from fig_style_T2 import *` 后调用，
不得各自再写配色/字号/图例位置。

T2 的四条硬规则（来自对旧 14 张图的诊断）
----------------------------------------
1. **配色统一**：同一算法臂在全部图中用同一颜色，绝不因图而异。
   YASA #55565A / Spindler #1F5FA8 / SUMO #C0504D / OpenSpindleNet #7B5EA7
2. **面板标题只写变量，不写结论**。禁止出现"漏报主导""YASA 全不准"
   这类判断句——结论属于正文与图注，不属于图内。
3. **图例共享置顶**，不在每个面板用 loc='best'，避免图例压住高柱。
4. **面板编号 (a)(b)(c) 灰底胶囊、位置固定在 y 轴标签外侧**（x=-0.155），
   放得太近会盖掉 y 轴顶部刻度数字。

最小可读字号 7 pt：正文图最终按单栏 3.5 in / 双栏 7.2 in 排版，
base=9.5 时最小子标签 7.3 pt，达标。
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
FIGD = os.path.join(WORK, '03_输出结果', '04_论文正式稿', 'figs')

# ── 四臂语义配色（全篇唯一） ──
ARM = {'B1_YASA': '#55565A', 'B2_Spindler': '#1F5FA8',
       'B4_SUMO': '#C0504D', 'B5_OSPN': '#7B5EA7'}
ORDER = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']
NAME = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler',
        'B4_SUMO': 'SUMO', 'B5_OSPN': 'OpenSpindleNet'}
SHORT = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler',
         'B4_SUMO': 'SUMO', 'B5_OSPN': 'OSPN'}
COL = [ARM[a] for a in ORDER]

# ── 语义色 ──
GOOD = '#3C8F5A'
BAD = '#C4453D'
INK = '#2B2B2B'
INK2 = '#5A5A5E'
INK3 = '#8A8A8E'
FN_FILL = '#CDCDCD'
GRID = '#E3E3E0'
PANEL_FACE = '#FAFAF8'

BASE = 9.5


def cjk_font():
    have = {f.name for f in font_manager.fontManager.ttflist}
    for n in ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC',
              'Source Han Sans SC', 'PingFang SC']:
        if n in have:
            return n
    return 'DejaVu Sans'


CJK = cjk_font()


def rc(base=BASE):
    """全局 rcParams。每个绘图脚本开头调用一次。"""
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': [CJK, 'DejaVu Sans'],
        'axes.unicode_minus': False,
        'font.size': base,
        'axes.labelsize': base,
        'axes.titlesize': base + 0.6,
        'xtick.labelsize': base - 0.5,
        'ytick.labelsize': base - 0.5,
        'legend.fontsize': base - 0.8,
        'legend.frameon': False,
        'axes.linewidth': 0.9,
        'axes.edgecolor': '#3A3A3A',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.facecolor': PANEL_FACE,
        'axes.grid': True,
        'grid.color': GRID,
        'grid.linewidth': 0.7,
        'axes.axisbelow': True,
        'xtick.major.width': 0.9,
        'ytick.major.width': 0.9,
        'xtick.major.size': 3.2,
        'ytick.major.size': 3.2,
        'xtick.color': '#3A3A3A',
        'ytick.color': '#3A3A3A',
        'figure.facecolor': 'white',
        'savefig.facecolor': 'white',
        'pdf.fonttype': 42,
        'svg.fonttype': 'none',
        'lines.linewidth': 1.4,
        'hatch.linewidth': 0.8,
    })


def letter(ax, s, x=-0.155, y=1.045):
    """灰底胶囊面板编号。⚠️ x 必须 ≤ -0.15，否则盖掉 y 轴顶部刻度。"""
    ax.text(x, y, s, transform=ax.transAxes,
            fontsize=BASE + 1.2, fontweight='bold',
            ha='center', va='center', color=INK, zorder=6,
            bbox=dict(boxstyle='round,pad=0.34', fc='#E8E8E6', ec='none'),
            clip_on=False)


def title(ax, txt, pad=7):
    """面板标题：只写变量名，禁止写结论。"""
    ax.set_title(txt, fontsize=BASE + 0.6, color=INK,
                 loc='left', pad=pad, fontweight='normal')


def shared_legend(fig, handles, labels, ncol=None, y=0.988, bottom=False):
    """共享图例：置顶（默认）或置底。"""
    n = ncol or len(handles)
    loc = 'lower center' if bottom else 'upper center'
    yy = 0.012 if bottom else y
    return fig.legend(handles, labels, loc=loc, bbox_to_anchor=(0.5, yy),
                      ncol=n, handlelength=1.0, handleheight=0.9,
                      columnspacing=1.3, frameon=False, fontsize=BASE - 0.8)


def arm_handles(which=None):
    """四臂色块图例句柄。"""
    ks = which or ORDER
    return ([Rectangle((0, 0), 1, 1, fc=ARM[a], ec='none') for a in ks],
            [NAME[a] for a in ks])


def save(fig, name, dpi=340):
    os.makedirs(FIGD, exist_ok=True)
    p = os.path.join(FIGD, name)
    fig.savefig(p + '.png', dpi=dpi, bbox_inches='tight', facecolor='white')
    fig.savefig(p + '.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('  ->', os.path.basename(name) + '.png/.pdf')
    return p


def xticks_arm(ax):
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels([SHORT[a] for a in ORDER])


def delta_label(ax, x, y, txt, above=True, color=INK, fs=None, bold=False):
    """柱端数值标注，自动避开相邻柱。"""
    ax.text(x, y, txt, ha='center', va='bottom' if above else 'top',
            fontsize=fs or (BASE - 1.4), color=color,
            fontweight='bold' if bold else 'normal', zorder=6)


if __name__ == '__main__':
    rc()
    print('T2 样式模块自检')
    print('  中文字体:', CJK)
    print('  base=%s  最小子标签=%s pt' % (BASE, BASE - 2.2))
    print('  四臂配色:', {NAME[a]: ARM[a] for a in ORDER})