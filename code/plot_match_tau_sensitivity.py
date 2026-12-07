# -*- coding: utf-8 -*-
"""plot_match_tau_sensitivity.py —— 匹配口径敏感性三联图

面板布局按项目铁律：多面板禁 1×3，用 3×1 或 2×2。
本图三个面板 → 用 2×2 但第 4 格专用作图例，避免图例压数据。

(a) F1–τ 曲线（四臂）           —— 看绝对水平随容差的变化
(b) 名次–τ 阶梯（四臂）         —— 看排序是否稳定（本文核心卖点）
(c) 相对变化 ΔF1 = F1(τ) − Hit 锚 —— 看各臂对口径的敏感度差异

所有数字一律从 MATCH_tau敏感性.{csv,json} 现取，不硬编码。
"""
import os
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['MS YaHei', 'SimHei', 'PingFang SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')

CN = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler',
      'B4_SUMO': 'SUMO', 'B5_OSPN': 'OpenSpindleNet'}
ARMS = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']
COL = {'B1_YASA': '#8FA6B2', 'B2_Spindler': '#2E86AB',
       'B4_SUMO': '#C0392B', 'B5_OSPN': '#E8A33D'}
MK = {'B1_YASA': 's', 'B2_Spindler': '^', 'B4_SUMO': 'o', 'B5_OSPN': 'D'}


def main():
    df = pd.read_csv(os.path.join(RES, 'MATCH_tau敏感性.csv'), encoding='utf-8-sig')
    J = json.load(open(os.path.join(RES, 'MATCH_tau敏感性.json'), encoding='utf-8'))
    ons = df[df['method'] == 'onset_1to1']
    anchor = J['anchor']
    taus = sorted(ons['tau'].unique())

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.4))
    fig.patch.set_facecolor('white')

    # ── (a) F1–τ 曲线 ──
    ax = axes[0][0]
    for a in ARMS:
        g = ons[ons['arm'] == a].sort_values('tau')
        ax.plot(g['tau'], g['f1'], marker=MK[a], ms=5.5, lw=2.2,
                color=COL[a], label=CN[a], zorder=3)
        # Hit 锚用空心点标在右端：与曲线右端点（τ 最大）并列，便于目视对比
        # ⚠️ 曾标在 τ=0 处 → 贴 Y 轴且与曲线起点叠在一起，已改
        ax.plot(max(taus) + 0.14, anchor[a]['f1'], marker='o', ms=9, mfc='none',
                mec=COL[a], mew=2.0, zorder=4, clip_on=False)
    ax.set_xlabel('匹配容差 τ（s）', fontsize=11)
    ax.set_ylabel('pooled F1（onset 一对一）', fontsize=11)
    ax.set_xlim(-0.05, max(taus) + 0.30)
    lo = min(ons['f1'].min(), min(v['f1'] for v in anchor.values()))
    ax.set_ylim(max(0, lo - 0.09), 1.0)
    ax.set_title('(a) F1 随匹配容差的变化（右侧空心点 = Hit 锚）', fontsize=11.5)
    ax.grid(alpha=.25, ls=':')

    # ── (b) 名次阶梯 ──
    ax = axes[0][1]
    for a in ARMS:
        g = ons[ons['arm'] == a].sort_values('tau')
        rk = g['rank'].to_numpy(float)
        ax.step(g['tau'], rk, where='mid', lw=2.4, color=COL[a],
                marker=MK[a], ms=5.0, label=CN[a], zorder=3)
    ax.set_yticks([1, 2, 3, 4])
    ax.set_yticklabels(['第1', '第2', '第3', '第4'], fontsize=10.5)
    ax.invert_yaxis()
    ax.set_xlabel('匹配容差 τ（s）', fontsize=11)
    ax.set_ylabel('名次（1 = 最好）', fontsize=11)
    ax.set_xlim(-0.05, max(taus) + 0.30)
    sumo_n, n_tau = J['sumo_first_n'], J['n_tau']
    ax.set_title('(b) 名次随 τ 的稳定性（SUMO 第一：%d/%d 个 τ）'
                 % (sumo_n, n_tau), fontsize=11.5)
    ax.grid(alpha=.25, ls=':')

    # ── (c) 相对变化 ──
    ax = axes[1][0]
    base = {a: anchor[a]['f1'] for a in ARMS}
    w = 0.16
    x = np.arange(len(taus))
    ax.set_xlim(-0.6, len(taus) - 0.4)
    for k, a in enumerate(ARMS):
        g = ons[ons['arm'] == a].sort_values('tau')
        d = g['f1'].to_numpy() - base[a]
        ax.bar(x + (k - 1.5) * w, d, width=w, color=COL[a], label=CN[a],
               edgecolor='white', lw=0.6, zorder=3)
    ax.axhline(0, color='#333', lw=1.1, zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels(['%.2f' % t for t in taus], rotation=60, ha='right', fontsize=8.4)
    ax.set_xlabel('匹配容差 τ（s）', fontsize=11)
    ax.set_ylabel('ΔF1（相对 Hit 锚）', fontsize=11)
    ax.set_title('(c) 各臂对口径的敏感度', fontsize=11.5)
    ax.grid(alpha=.25, ls=':', axis='y')
    ax.axvspan(-0.5, len(taus) - 0.5, color='none')

    # ── (d) 文字结论区（承接图例，避免图例压数据） ──
    ax = axes[1][1]
    ax.axis('off')
    rng = J['f1_range_by_arm']
    spans = sorted(((rng[a]['span'], a) for a in ARMS), reverse=True)
    lines = ['各臂 F1 跨度（max - min）：']
    for s, a in spans:
        lines.append('  %-14s %.3f' % (CN[a], s))
    lines += ['', '冠军分布（%d 个 τ）：' % n_tau]
    for k, v in J['champion_counts'].items():
        lines.append('  %-14s %d 次' % (k, v))
    lines += ['', '注：Hit（一对多）与 onset（一对一）',
              '计数基数不同，只比排序与趋势，',
              '不逐值比较。']
    ax.text(0.02, 0.96, '\n'.join(lines), va='top', ha='left', fontsize=10.2,
            transform=ax.transAxes,
            bbox=dict(boxstyle='round,pad=0.7', fc='#F7F9FA', ec='#C9D6DC', lw=1.0))

    # figure 级统一图例置底
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.012), fontsize=10.5,
               columnspacing=2.4, handlelength=2.2)
    fig.suptitle('真实臂匹配口径敏感性：DREAMS 8 段（8 名受试者），参考 vis1 / 0–1000 s',
                 fontsize=12.5, y=0.975)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.905, bottom=0.145,
                        hspace=0.34, wspace=0.20)

    p = os.path.join(RES, 'MATCH_口径敏感性_三联图.png')
    fig.savefig(p, dpi=200, facecolor='white')
    print('图 -> %s' % p)


if __name__ == '__main__':
    main()