# -*- coding: utf-8 -*-
"""英文稿 v3 配图：多样图型（期刊级 4 面板 / 森林+热图+PR散点 /
波形证据 / 剂量曲线 / 名次斜率）。输出到 figs_en/，供 --realfigs 排版。
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
OUT = os.path.join(WORK, '03_输出结果', '04_论文正式稿', '_英译', 'v2_20261202', 'figs_en')
JR = os.path.join(WORK, '03_输出结果', '04_期刊级配图')
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9,
    'axes.labelsize': 9, 'axes.titlesize': 9.5,
    'xtick.labelsize': 8, 'ytick.labelsize': 8,
    'axes.spines.top': False, 'axes.spines.right': False,
})

NAMES = ['YASA', 'Spindler', 'SUMO', 'OpenSpindleNet']
COL = ['#55565A', '#1F5FA8', '#C0504D', '#7B5EA7']
MK = ['o', 's', '<', '>']


def load_main(b):
    """主口径逐段 F1：ref=vis1；YASA 另加 params=default / window_s=0-1000 /
    include=N1N2N3，其余 include=all。各臂恰好 8 段（逐 excerpt），
    pooled 与正文锚点 .384/.586/.654/.534 对齐。"""
    import pandas as pd
    specs = [('YASA', 'B1_YASA纺锤_逐excerpt.csv', 'f1', ('precision', 'recall'),
              {'ref': 'vis1', 'include': 'N1N2N3', 'params': 'default',
               'window_s': '0-1000'}),
             ('Spindler', 'B2_Spindler_逐excerpt.csv', 'f1_self',
              ('precision_self', 'recall_self'),
              {'ref': 'vis1', 'include': 'all'}),
             ('SUMO', 'B4_SUMO_逐excerpt.csv', 'f1', ('precision', 'recall'),
              {'ref': 'vis1', 'include': 'all'}),
             ('OSPN', 'B5_OpenSpindleNet_逐excerpt.csv', 'f1', ('precision', 'recall'),
              {'ref': 'vis1', 'include': 'all'})]
    out = []
    for nm, f, key, (pcol, rcol), flt in specs:
        df = pd.read_csv(os.path.join(b, f), encoding='utf-8-sig')
        for k, v in flt.items():
            df = df[df[k].astype(str) == v]
        df = df.sort_values('excerpt').reset_index(drop=True)
        v = np.asarray(df[key], float)
        assert len(v) == 8, (nm, len(v))
        out.append((nm, df['excerpt'].astype(str).tolist(), v,
                    (np.asarray(df[pcol], float), np.asarray(df[rcol], float))))
    return out


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('  ', name, os.path.getsize(p)//1024, 'KB')


def pooled_f1(b, nm):
    """按事件汇总计算 pooled F1，口径与正文表「四臂 pooled」完全一致。

    ⚠️ 关键细节（此前踩过）：真实臂匹配是**一对多**，故
       precision 用 Σtp_det/Σn_det，recall 用 Σtp_ref/Σn_ref，
       两者 TP 可以不等（SUMO 206 vs 205、Spindler 230 vs 231、OSPN 328 vs 320）。
       不能用 2·TP/(ND+NR) 的单 TP 简化式——那会算出 .588 而非正文的 .586。
    逐段 F1 的算术平均又是第三种口径（YASA .411 / Spindler .514），
    与 pooled 方向都不同，绝不能拿来标在主图上。
    """
    SPEC = {
        'YASA': ('B1_YASA纺锤_逐excerpt.csv',
                 dict(ref='vis1', include='N1N2N3', params='default',
                      window_s='0-1000'), 'tp_det', 'n_det', 'tp_ref', 'n_ref'),
        'Spindler': ('B2_Spindler_逐excerpt.csv',
                     dict(ref='vis1', include='all'), None,
                     'n_det_self', None, 'n_ref'),
        'SUMO': ('B4_SUMO_逐excerpt.csv',
                 dict(ref='vis1', include='all'), 'tp_det', 'n_det',
                 'tp_ref', 'n_ref'),
        'OSPN': ('B5_OpenSpindleNet_逐excerpt.csv',
                 dict(ref='vis1', include='all'), 'tp_det', 'n_det',
                 'tp_ref', 'n_ref'),
        'OpenSpindleNet': ('B5_OpenSpindleNet_逐excerpt.csv',
                           dict(ref='vis1', include='all'), 'tp_det', 'n_det',
                           'tp_ref', 'n_ref'),
    }
    fn, flt, tpd, nd, tpr, nr = SPEC[nm]
    df = pd.read_csv(os.path.join(b, fn), encoding='utf-8-sig')
    for k, v in flt.items():
        if k in df.columns:
            df = df[df[k].astype(str) == v]
    assert len(df) == 8, (nm, len(df))
    if tpd is None or tpd not in df.columns:
        # Spindler 无 tp 列，由 P·n_det 与 R·n_ref 分别反推（两者 TP 本可不等）
        tp_det = float((df['precision_self'] * df['n_det_self']).round().sum())
        tp_ref = float((df['recall_self'] * df['n_ref']).round().sum())
    else:
        tp_det, tp_ref = float(df[tpd].sum()), float(df[tpr].sum())
    P, R = tp_det / float(df[nd].sum()), tp_ref / float(df[nr].sum())
    return 2 * P * R / (P + R)


# ---------- Fig 1: 主结果 3 面板（蜂群图 / 逐段穿越 / P-R 散点） ----------
def _beeswarm(ax, vals, x, color, dot=16, step=0.048):
    """蜂群图：按值排序后向两侧交替扩张，保证点零重叠（n<=10 首选）。
    比箱线更诚实：8 个点全部可见，不会被 IQR 盒吞掉。"""
    v = np.asarray(vals, float)
    order = np.argsort(v, kind='mergesort')
    off = np.zeros(len(v))
    for rank, idx in enumerate(order):
        j, sign = divmod(rank, 2)
        off[idx] = 0.0 if j == 0 else sign * step * ((j + 1) // 2 + 0.5)
    ax.scatter(x + off, v, s=dot, color=color, alpha=0.85,
               edgecolors='white', linewidths=0.4, zorder=5)


def fig1():
    b = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
    d = load_main(b)  # [(nm, excerpts(8), f1(8), (prec(8), rec(8)))]

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.95))
    # (a) 箱线图（盒=四分位、中线=中位、须=1.5IQR）+ 全部 8 个点居中抖动叠加
    #     点叠在箱体上但要能看清：白描边 + 半透明，n=8 密度低不会糊
    ax = axes[0]
    f1s = [v for _, _, v, _ in d]
    bp = ax.boxplot(f1s, positions=range(4), widths=0.46, patch_artist=True,
                    showfliers=True,
                    boxprops=dict(lw=0.8),
                    medianprops=dict(color='#111111', lw=1.3),
                    whiskerprops=dict(lw=0.8, color='#444444'),
                    capprops=dict(lw=0.8, color='#444444'),
                    flierprops=dict(marker='o', ms=2.4, mew=0.4,
                                    markerfacecolor='none',
                                    markeredgecolor='#666666'))
    for k, (patch, c) in enumerate(zip(bp['boxes'], COL)):
        patch.set(facecolor=c, alpha=0.28, edgecolor=c, linewidth=0.8,
                  label=NAMES[k])
    rng = np.random.default_rng(11)
    for i, v in enumerate(f1s):
        ax.scatter(i + rng.uniform(-0.115, 0.115, len(v)), v, s=9,
                   color=COL[i], alpha=0.9, edgecolors='white',
                   linewidths=0.45, zorder=5)
    ax.set_xticks(range(4))
    ax.set_xticklabels(['YASA', 'Spindler', 'SUMO', 'OSPN'], fontsize=7.5)
    ax.set_xlim(-0.6, 3.6)
    ax.set_ylabel('F1 (reference: vis1)')

    # pooled F1 标注：正文核心数字必须能在图上直接读到。
    # ⚠️ 用 pooled（事件汇总），不是逐段平均；并断言与正文锚点一致。
    POOLED = [pooled_f1(b, nm) for nm in NAMES]
    ANCHOR = dict(zip(NAMES, [0.384, 0.586, 0.654, 0.534]))
    for nm, p in zip(NAMES, POOLED):
        assert abs(p - ANCHOR[nm]) < 0.0015, \
            'pooled F1 与正文锚点不符：%s 算得 %.4f，锚点 %.3f' % (nm, p, ANCHOR[nm])
    for i, (p, v) in enumerate(zip(POOLED, f1s)):
        # 标在每组数据最高点之上，不压箱体、不与 x 轴刻度冲突
        ax.annotate('%.3f' % p, xy=(i, float(np.max(v))), xytext=(0, 5),
                    textcoords='offset points', ha='center', va='bottom',
                    fontsize=7.4, fontweight='bold', color=COL[i])

    ax.set_title('(a) Per-excerpt F1  (n = 8)', loc='left',
                 fontweight='bold', fontsize=9, pad=6)
    ax.set_ylim(-0.05, 1.06)   # 顶部只留 pooled 标注的空间
    ax.grid(axis='y', alpha=0.15, lw=0.5)

    # (b) 逐段 Precision–Recall 散点 + F1 等值线（真实 P/R 列）
    #     散点图：每点 = 一个受试者的 P/R，F1 等值线给出"离全对有多远"
    ax = axes[1]
    gr = np.linspace(0.05, 1, 400)
    for lev in (0.3, 0.5, 0.7):
        gp = lev * gr / (2 * gr - lev)            # F1 = lev 等值线
        m = (gp > 0) & (gp <= 1.02)
        ax.plot(gr[m], gp[m], ':', color='#999999', lw=0.5)
        if m.any():
            ax.annotate('F1=%.1f' % lev, (gr[m][-1], gp[m][-1]), fontsize=5,
                        color='#777777', xytext=(-2, 2), textcoords='offset points')
    for i, (nm, ex, v, (pr, rc)) in enumerate(d):
        ax.scatter(pr, rc, s=8, color=COL[i], marker=MK[i], alpha=0.8,
                   linewidths=0, label=nm)
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
    ax.set_xlabel('Precision'); ax.set_ylabel('Recall')
    ax.set_title('(b) Per-excerpt P–R trade-off', loc='left',
                 fontweight='bold', fontsize=9)
    ax.grid(alpha=0.15, lw=0.5)
    # 图例统一放整图底部（用户要求：不压面板、不占坐标区）
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=6, ncol=4,
               loc='lower center', bbox_to_anchor=(0.5, 0.005),
               columnspacing=1.6, handletextpad=0.35, handlelength=1.0,
               borderaxespad=0)
    fig.subplots_adjust(bottom=0.235, top=0.90, left=0.07, right=0.99,
                        wspace=0.25)
    save(fig, 'fig1_main_result.png')


# ---------- Fig 2: 森林图 + 排名热图 + PR 散点 ----------
def fig2():
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.35))
    # a 森林图：中心 = 主口径 pooled F1（正文锚点），误差条 = 95% CI
    #   （由主口径 8 段逐段 SD 折算：t(7)·SD/√8），口径与图注一致
    import pandas as pd
    from scipy import stats
    ax = axes[0]
    b = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
    d2 = load_main(b)
    pooled = [0.384, 0.586, 0.654, 0.534]  # 与 d2/NAMES 同序：YASA,Spindler,SUMO,OSPN
    for i, ((nm, ex, v, _pr), c, m) in enumerate(zip(d2, COL, pooled)):
        y = i
        sd = v.std(ddof=1)
        ci = stats.t.ppf(0.975, len(v) - 1) * sd / np.sqrt(len(v))
        ax.plot([m - ci, m + ci], [y, y], color=c, lw=1.1)
        ax.plot(m, y, 'o', color=c, ms=4)
        ax.text(1.02, y, '%.3f' % m, transform=ax.get_yaxis_transform(),
                ha='left', va='center', fontsize=8, color='#333')
    # 显著性：6 组配对 Holm 校正后全不显著（dz 最近 YASA−SUMO p=.094）
    # → 显式标 n.s.，不让读者把 CI 重叠误读成"有差异"
    #   角标放到面板下方（y 轴外侧留白），不压 OpenSpindleNet 那行
    ax.text(0.02, 0.99, 'all pairwise: n.s. (Holm-corrected)',
            transform=ax.transAxes, fontsize=5.4, color='#777777',
            va='top', ha='left')
    ax.set_yticks(range(4)); ax.set_yticklabels(NAMES)
    # x 轴按真实 CI 范围收紧：四臂 pooled 落在 .38–.66，不再一端贴边
    ax.set_xlim(0.22, 0.80)
    ax.set_ylim(-0.6, 3.6)
    ax.set_xlabel('Pooled F1')
    ax.set_title('(a) Pooled F1; bars = 95% CI', loc='left', fontweight='bold')
    ax.grid(axis='x', alpha=0.18)

    # b 排名热图：从真实 τ 敏感性 CSV 读取（不手写）
    import pandas as pd
    ax = axes[1]
    tau_df = pd.read_csv(os.path.join(b, 'MATCH_tau敏感性_排名.csv'), encoding='utf-8-sig')
    cols = ['rank_B1_YASA', 'rank_B2_Spindler', 'rank_B4_SUMO', 'rank_B5_OSPN']
    sel = tau_df[tau_df.tau.isin([0.05, 0.3, 0.5, 1.0])].set_index('tau').loc[[0.05, 0.3, 0.5, 1.0]]
    ranks = sel[cols].values.astype(int)
    im = ax.imshow(ranks, cmap='Blues', aspect='auto', vmin=1, vmax=4)
    ax.set_xticks(range(4)); ax.set_xticklabels(['YASA', 'Spindler', 'SUMO', 'OSPN'], fontsize=7)
    ax.set_yticks(range(4)); ax.set_yticklabels(['τ=.05', 'τ=.3', 'τ=.5', 'τ=1'])
    for i in range(ranks.shape[0]):
        for j in range(ranks.shape[1]):
            ax.text(j, i, str(ranks[i, j]), ha='center', va='center', fontsize=9,
                    fontweight='bold' if ranks[i, j] == 1 else 'normal',
                    color='white' if ranks[i, j] <= 2 else '#222')
    # 标出 τ=0.05 行：极端容差下名次与主表不同（YASA 曾升至第 2）
    ax.add_patch(plt.Rectangle((-0.5, -0.5), 4, 1, fill=False,
                               edgecolor='#C0504D', lw=1.0, ls=(0, (3, 2))))
    ax.set_title('(b) Rank per τ (dark = 1st)', loc='left', fontweight='bold')

    # c τ 敏感性曲线：真实 CSV 的 f1 四列直接画（论文核心稳健性证据）
    #   注意口径：热图(b)只抽 4 档 τ，曲线(c)是全量 13 档 → 两者不矛盾，
    #   (c) 用大实心点标出 (b) 用的那 4 档，读者可逐点对上。
    ax = axes[2]
    TT = [0.05, 0.3, 0.5, 1.0]
    for j, (fcol, nm, c, mk) in enumerate(zip(
            ['f1_B1_YASA', 'f1_B2_Spindler', 'f1_B4_SUMO', 'f1_B5_OSPN'],
            NAMES, COL, MK)):
        ax.plot(tau_df.tau, tau_df[fcol], '-', color=c, lw=1.1, label=nm,
                zorder=3)
        sel = tau_df[tau_df.tau.isin(TT)]
        ax.scatter(sel.tau, sel[fcol], s=14, color=c, marker=mk,
                   linewidths=0.3, edgecolors='white', zorder=4)
    ax.set_xscale('log')
    # 稳健区间：τ≥0.50 后排序稳定为 SUMO>Spindler>OSPN>YASA
    ax.axvspan(0.5, tau_df.tau.max(), color='#009E73', alpha=0.05, lw=0)
    ax.axvline(0.5, color='#888', ls='--', lw=0.8)
    ax.set_ylim(0, 0.95)   # 顶部留白给区间标签
    ax.text(0.045, 0.985, 'unstable', transform=ax.transAxes,
            fontsize=5.4, color='#C0504D', va='top', ha='left')
    ax.text(0.985, 0.985, 'order stable  τ ≥ 0.50', transform=ax.transAxes,
            fontsize=5.4, color='#0a6b52', va='top', ha='right')
    # 标出 τ=0.05 处 YASA 反超 Spindler（热图首行第 2 名）——标签甩到右下空白
    r0 = tau_df[tau_df.tau == 0.05].iloc[0]
    ax.annotate('YASA > Spindler\nat τ=0.05', xy=(0.05, r0.f1_B1_YASA),
                xytext=(0.42, 0.10), fontsize=5.0, color='#55565A',
                arrowprops=dict(arrowstyle='-', lw=0.5, color='#AAAAAA',
                                connectionstyle='arc3,rad=-0.25'),
                ha='left', va='bottom', linespacing=1.25)
    ax.set_xlabel('Matching tolerance τ (s)'); ax.set_ylabel('F1')
    ax.set_title('(c) Sensitivity to τ (dots = τ in (b))', loc='left',
                 fontweight='bold')
    # 图例移到面板外下方（横排），绝不压任何曲线
    ax.grid(alpha=0.18)
    handles, labels = ax.get_legend_handles_labels()

    fig.suptitle('Effect size, rank stability and robustness to matching tolerance',
                 fontsize=10.5, fontweight='bold', y=1.02)
    # 图例挂在整张图底部（(c) 面板下），横向一排，绝不压任何面板内容
    fig.legend(handles, labels, frameon=False, fontsize=6.2, ncol=4,
               loc='lower center', bbox_to_anchor=(0.62, -0.06),
               columnspacing=1.4, handletextpad=0.35, handlelength=1.3)
    fig.tight_layout()
    save(fig, 'fig2_effect_rank_pr.png')


# ---------- Fig 3: 专家分歧波形证据（复用原图） ----------
def fig3():
    from PIL import Image
    src = os.path.join(WORK, '03_输出结果', '03_结果表与图表',
                       '组会_双专家判读分歧波形.png')
    if not os.path.exists(src):
        print('  MISS fig3 source'); return
    im = Image.open(src).convert('RGB')
    # 保留原图（中文标注），正式投稿前英文化
    im.save(os.path.join(OUT, 'fig3_expert_disagreement.png'))


# ---------- Fig 5: 慢波机制 —— 剂量-反应 + 密集梯度（真实 CSV 参数化重画） ----------
def _overlay_multiseg_threshold(ax):
    """在密集梯度面板上叠加「多段复测」的首次名次翻转阈值。

    数据：02_代码/sim_sw_gradient_multiseg.py 输出的
          SIM_密集梯度_多段_汇总.json（flip 字段，逐段 first_flip_x）。
    画法：每段一个空心竖排点，横向抖动避免重叠；旁边标受试者名。
    文件不存在时静默跳过（单段结果仍可正常出图）。
    """
    import json
    p = os.path.join(WORK, '03_输出结果', '03_结果表与图表',
                     'SIM_密集梯度_多段_汇总.json')
    if not os.path.exists(p):
        print('  [注意] 多段复测结果未找到，fig5(b) 仅显示单段阈值')
        return
    d = json.load(open(p, encoding='utf-8'))
    flip = d.get('flip', {})
    vals = [(k, v['first_flip_x']) for k, v in flip.items()
            if v.get('first_flip_x')]
    if not vals:
        return
    for i, (tag, x) in enumerate(sorted(vals, key=lambda t: t[1])):
        ax.scatter([x], [0.16], s=26, marker='^', facecolors='none',
                   edgecolors='#C0504D', linewidths=1.1, zorder=7)
        ax.annotate(tag.split('_')[0], xy=(x, 0.16), xytext=(0, -9),
                    textcoords='offset points', fontsize=5.0,
                    color='#C0504D', ha='center', va='top')
    xs = [x for _, x in vals]
    lo, hi = min(xs), max(xs)
    ax.annotate('%d independent segments:\nflip at %.1f–%.1f×'
                % (len(vals), lo, hi),
                xy=(0.98, 0.30), xycoords='axes fraction', fontsize=5.6,
                color='#C0504D', ha='right', va='bottom', linespacing=1.25,
                bbox=dict(boxstyle='round,pad=0.22', fc='white',
                          ec='#E8BCBA', lw=0.5, alpha=0.92))
    print('  已叠加 %d 段翻转阈值：%.2f–%.2f' % (len(vals), lo, hi))


def fig5():
    """a 剂量-反应：慢波密度 0/0.25/0.5/1.0×，各臂 F1 塌陷曲线 + 逐条件散点
       b 密集梯度：0.5–67× 连续梯度，标 8.2× 名次首翻阈值
       数据：SIM_慢波剂量反应_逐条件.csv / SIM_慢波密集梯度_逐条件.csv"""
    import pandas as pd
    b = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
    ARM = {'B1_YASA': ('YASA', 0), 'B2_Spindler': ('Spindler', 1),
           'B4_SUMO': ('SUMO', 2), 'B5_OSPN': ('OpenSpindleNet', 3)}

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.75))

    # (a) 剂量-反应：只取 bg+sp（有纺锤）条件，x = 慢波倍数
    #     y 轴按真实范围定：三条高位臂 .38–.95，YASA 塌到 .036 → 让曲线自己占满高度
    ax = axes[0]
    dr = pd.read_csv(os.path.join(b, 'SIM_慢波剂量反应_逐条件.csv'),
                     encoding='utf-8-sig')
    dr = dr[dr.cond.astype(str).str.startswith('bg+sp')]
    for key, (nm, ci) in ARM.items():
        s = dr[dr.arm == key].groupby('density')['f1'].mean()
        ax.plot(s.index, s.values, '-', color=COL[ci], lw=1.0, zorder=3,
                label=nm)
        ax.scatter(s.index, s.values, s=11, color=COL[ci], marker=MK[ci],
                   alpha=0.9, linewidths=0.35, edgecolors='white', zorder=4)
    ax.set_xlabel('Slow-oscillation density (× real N2)')
    ax.set_ylabel('F1')
    ax.set_xticks([0, 0.25, 0.5, 1.0])
    ax.set_xlim(-0.08, 1.10)
    ax.set_ylim(-0.02, 1.02)
    # 图例移到坐标外侧右上方，不压曲线
    ax.legend(frameon=False, fontsize=6, loc='upper center',
              bbox_to_anchor=(0.5, -0.30), ncol=4, handletextpad=0.3,
              borderaxespad=0.0, columnspacing=0.9, handlelength=1.1)
    ax.set_title('(a) Dose–response', loc='left', fontweight='bold', fontsize=9,
                 pad=6)
    ax.grid(alpha=0.15, lw=0.5)

    # (b) 密集梯度：x_real = 相对真实密度倍数，标 8.2× 首翻阈值
    ax = axes[1]
    gr = pd.read_csv(os.path.join(b, 'SIM_慢波密集梯度_逐条件.csv'),
                     encoding='utf-8-sig')
    gr = gr[gr.cond_kind.astype(str) == 'bg+sp']
    for key, (nm, ci) in ARM.items():
        s = gr[gr.arm == key].groupby('x_real')['f1'].mean().sort_index()
        s = s[s.index > 0]
        ax.plot(s.index, s.values, '-', color=COL[ci], lw=1.0, zorder=3,
                label=nm)
        ax.scatter(s.index, s.values, s=10, color=COL[ci], marker=MK[ci],
                   alpha=0.9, linewidths=0.3, edgecolors='white', zorder=4)
    # 8.2× 阈值：≤4.1× 四臂名次同序，8.2× 起 SUMO 让位 Spindler（首翻）
    ax.axvline(8.2, color='#C0504D', ls='--', lw=0.9, zorder=2)
    ax.annotate('8.2×: ranking\nfirst flips', xy=(8.2, 0.02), xycoords=('data',
                'axes fraction'), xytext=(3, 4), textcoords='offset points',
                fontsize=5.8, color='#C0504D', ha='left', va='bottom',
                linespacing=1.25)

    # ── 多段复测叠加：每段各自的首次名次翻转阈值 ──
    # 单段的 8.2× 只是 1 段证据；多段复测把「同一位次在各独立背景段上的
    # 翻转点」画成竖排小点，读者可直接看出阈值是否落在同一量级。
    _overlay_multiseg_threshold(ax)
    ax.set_xscale('log')
    ax.set_xlabel('Slow-oscillation density (× real N2)')
    ax.set_ylabel('F1')
    ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=False, fontsize=6, loc='upper center',
              bbox_to_anchor=(0.5, -0.30), ncol=4, handletextpad=0.3,
              borderaxespad=0.0, columnspacing=0.9, handlelength=1.1)
    ax.set_title('(b) Dense gradient', loc='left', fontweight='bold', fontsize=9,
                 pad=6)
    ax.grid(alpha=0.15, lw=0.5)
    fig.tight_layout()
    save(fig, 'fig5_dose_response.png')


# ---------- Fig 6: 三版本对照 —— 名次斜率（带 F1 标注）+ F1 热图 ----------
def fig6():
    stages = ['Initial\nsimulated', 'Physiological\nsimulated', 'Real\nDREAMS']
    # 三版本 F1（核自 ARM_仿真臂慢波机制.md §5.3 / REF 已发布主表）：
    # 原版 sim: Spindler .818 > OSPN .740 > SUMO .536 > YASA .178
    # 生理版:   SUMO .900 > Spindler .831 > OSPN .623 > YASA .606
    # 真实臂:   SUMO .654 > Spindler .586 > OSPN .534 > YASA .384
    arms = ['SUMO', 'Spindler', 'OSPN', 'YASA']
    F = {'SUMO': [0.536, 0.900, 0.654], 'Spindler': [0.818, 0.831, 0.586],
         'OSPN': [0.740, 0.623, 0.534], 'YASA': [0.178, 0.606, 0.384]}
    cs = {'SUMO': COL[2], 'Spindler': COL[1], 'OSPN': COL[3], 'YASA': COL[0]}
    mk = {'SUMO': MK[2], 'Spindler': MK[1], 'OSPN': MK[3], 'YASA': MK[0]}

    fig, ax = plt.subplots(figsize=(4.3, 2.7))
    M = np.array([F[nm] for nm in arms])                    # 4 arms x 3 versions
    ranks = np.argsort(np.argsort(-M, axis=0), axis=0) + 1  # 每列名次 1..4
    im = ax.imshow(ranks, cmap='YlOrRd_r', aspect='auto', vmin=1, vmax=4,
                   alpha=0.9)
    for i in range(4):
        for j in range(3):
            ax.text(j, i, '%.3f' % M[i, j], ha='center', va='center',
                    fontsize=7, color='white' if ranks[i, j] <= 2 else '#222',
                    fontweight='bold' if ranks[i, j] == 1 else 'normal')
    ax.set_xticks(range(3))
    ax.set_xticklabels(['Initial\nsim.', 'Physio.\nsim.', 'Real\nDREAMS'], fontsize=6.5)
    ax.set_yticks(range(4)); ax.set_yticklabels(arms, fontsize=7)
    ax.set_title('Pooled F1 (colour = rank within version)', loc='left',
                 fontweight='bold', fontsize=9)
    ax.set_xlabel('Detector version', fontsize=7.5)
    fig.tight_layout()
    save(fig, 'fig6_rank_migration.png')


if __name__ == '__main__':
    print('build v3 figures ->', OUT)
    fig1(); fig2(); fig3(); fig5(); fig6()
    print('done')
