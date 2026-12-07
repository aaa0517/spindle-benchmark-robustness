# -*- coding: utf-8 -*-
"""sim_sensitivity_report.py —— 生成器形式敏感性分析报告（主分析 vs QPS）

回答一个审稿人一定会问的问题：
    「你的排名会不会只是因为生成器恰好用了与Spindler（原子分解）相似的形式？」

对照设计（严格单变量）：
  · **同一批** 7 段真无纺锤背景（完全未用过的 DREAMS 患者）
  · **同一随机种子**、同一抽样逻辑 → 幅度/时长/频率/啁啹的抽样序列完全一致
  · 合成纺锤事件数两边都是 400
  · **唯一变化**：波形形式
      主分析= 高斯窗调制啁啹正弦（振幅包络对称）
      QPS   = 六参数二次正弦（振幅包络可不对称、峰值时刻可偏移）
  → 若排名一致，则结论**不依赖生成器形式**

输出：SIM_敏感性分析_生成器形式.md / .png
"""
import os
import io
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')

plt.rcParams['font.sans-serif'] = ['MS YaHei', 'SimHei', 'PingFang SC']
plt.rcParams['axes.unicode_minus'] = False

CN = {'B1_YASA': 'YASA（内置）', 'B2_Spindler': 'Spindler（二代）',
      'B4_SUMO': 'SUMO（三代）', 'B5_OSPN': 'OpenSpindleNet（三代）'}
# 真实数据臂（跨导联 pooled F1，全时段口径）—— 来自 build_main_table.py
REAL = {'B1_YASA': 0.384, 'B2_Spindler': 0.585, 'B4_SUMO': 0.654, 'B5_OSPN': 0.534}


def main():
    g = json.load(io.open(os.path.join(RES, 'SIM_汇总.json'), 'r', encoding='utf-8'))
    q = json.load(io.open(os.path.join(RES, 'QPS_SIM_汇总.json'), 'r', encoding='utf-8'))
    arms = [a for a in CN if a in g and a in q]

    L = ['# 敏感性分析：更换生成器形式后排名是否改变', '',
         '> **动机**：主分析用「高斯窗调制啁啹正弦」，形式上与 Spindler 的原子分解相近，',
         '> 可能给它相对优势 → 这是自证风险（铁律①）最可能被审稿人质疑的点。',
         '> **对照设计（严格单变量）**：同一批 7 段真无纺锤背景、**同一随机种子**、',
         '> 同一抽样逻辑（事件数两边都是 400）→ **唯一变化是波形形式**。', '',
         '| 算法 | 真实数据臂 F1 | 高斯窗 F1（主） | QPS F1 | ΔF1 | 主分析排名 | QPS 排名 |',
         '|---|---|---|---|---|---|---|']
    rg = sorted(arms, key=lambda a: -g[a]['f1'])
    rq = sorted(arms, key=lambda a: -q[a]['f1'])
    posg = {a: i + 1 for i, a in enumerate(rg)}
    posq = {a: i + 1 for i, a in enumerate(rq)}
    same_order = (rg == rq)
    for a in arms:
        L.append('| %s | %.3f（第%d） | **%.3f**（第%d） | **%.3f**（第%d） | %+.3f | %d | %d |'
                 % (CN[a], REAL[a], 1 + sorted(REAL.values(), reverse=True).index(REAL[a]),
                    g[a]['f1'], posg[a], q[a]['f1'], posq[a], q[a]['f1'] - g[a]['f1'], posg[a], posq[a]))

    L += ['', '## 结论', '']
    if same_order:
        L += ['> ### ✅ 排名**完全一致**，主排序为**' + ' > '.join(CN[a].split('（')[0] for a in rg) + '**。',
                '> 更换生成器形式后 F1 变动范围 %.3f–%.3f，但**没有发生名次交换**。'
                % (min(q[a]['f1'] - g[a]['f1'] for a in arms),
                   max(q[a]['f1'] - g[a]['f1'] for a in arms)),
                '',
                '→ 因此**「SUMO 在真实数据上第 1、仿真下第 3」这一核心发现不是生成器形式造成的**，',
                '  这一条自证风险已排除。']
    else:
        L += ['> ### ⚠️ 排名**发生变化**（这是必须如实报告的结果）：',
              '> 高斯窗排序：' + ' > '.join(CN[a].split('（')[0] for a in rg),
              '> QPS 排序：' + ' > '.join(CN[a].split('（')[0] for a in rq), '',
              '> → 说明排名**部分依赖生成器形式**，正文必须把它作为局限明确写出。']
    L += ['', '## 时序精度对照（同样只看是否稳定）', '',
          '| 算法 | \\|Δstart\\| 主 | \\|Δstart\\| QPS | \\|Δend\\| 主 | \\|Δend\\| QPS | 时长偏差 主 | 时长偏差 QPS |',
          '|---|---|---|---|---|---|---|']
    for a in arms:
        L.append('| %s | %.0f ms | %.0f ms | %.0f ms | %.0f ms | %+.0f ms | %+.0f ms |'
                 % (CN[a], g[a]['med_abs_start_ms'], q[a]['med_abs_start_ms'],
                    g[a]['med_abs_end_ms'], q[a]['med_abs_end_ms'],
                    g[a]['med_dur_bias_ms'], q[a]['med_dur_bias_ms']))
    n_expert = sum(1 for a in arms if (g[a]['med_abs_start_ms'] or 9e9) <= 167)
    n_expert_q = sum(1 for a in arms if (q[a]['med_abs_start_ms'] or 9e9) <= 167)
    L += ['', '- 专家间起始时刻差基线 **167 ms**；两种生成器下达到该水平的算法数：'
          '**主分析 %d/4、QPS %d/4**。' % (n_expert, n_expert_q)]
    n_below = sum(1 for a in arms if (g[a]['med_abs_end_ms'] or 9e9) <= 167)
    n_below_q = sum(1 for a in arms if (q[a]['med_abs_end_ms'] or 9e9) <= 167)
    L += ['- **结束**时刻达到 167 ms 的：主分析 **%d/4**、QPS **%d/4**。' % (n_below, n_below_q)]
    L += ['','## 参照系','',
          '- 人类专家之间起始时刻差：**0.167 ± 0.007 s**（SpindleNet 实测，15 名被试）',
          '- 真实数据上算法之间：0.15–0.20 s 均值、0.11–0.15 s SD（Tsanas 2015，8 算法）']
    md = os.path.join(RES, 'SIM_敏感性分析_生成器形式.md')
    io.open(md, 'w', encoding='utf-8').write('\n'.join(L))
    print('\n'.join(L))
    print('\n-> %s' % md)
    _plot(g, q, arms, rg, rq)
    return same_order


def _plot(g, q, arms, rg, rq):
    x = np.arange(len(arms)); w = 0.34
    fg = [g[a]['f1'] for a in arms]; fq = [q[a]['f1'] for a in arms]
    fs = [g[a]['med_abs_start_ms'] or 0 for a in arms]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=120)
    cn = [CN[a].split('（')[0] for a in arms]

    axes[0].bar(x - w / 2, [REAL[a] for a in arms], w, label='真实数据臂', color='#b0bec5')
    axes[0].bar(x, fg, w, label='仿真·高斯窗', color='#2f6f9f')
    axes[0].bar(x + w / 2, fq, w, label='仿真·QPS', color='#b5651d')
    for i in range(len(arms)):
        axes[0].text(i - w / 2, REAL[arms[i]] + .02, '%.2f' % REAL[arms[i]],
                     ha='center', fontsize=7.5)
        axes[0].text(i, fg[i] + .02, '%.2f' % fg[i], ha='center', fontsize=7.5)
        axes[0].text(i + w / 2, fq[i] + .02, '%.2f' % fq[i], ha='center', fontsize=7.5)
    axes[0].set_xticks(x); axes[0].set_xticklabels(cn, fontsize=9)
    axes[0].set_ylim(0, 1.05); axes[0].set_ylabel('pooled F1')
    axes[0].set_title('三组对照：排名是否依赖生成器形式', fontsize=11)
    axes[0].legend(fontsize=8); axes[0].grid(axis='y', alpha=.3)

    o1 = np.arange(len(rg)); o2 = np.arange(len(rq))
    axes[1].plot(o1, [rg.index(a) + 1 for a in arms], 'o-', color='#2f6f9f',
                 label='高斯窗排序', ms=7)
    axes[1].plot(o2, [rq.index(a) + 1 for a in arms], 's--', color='#b5651d',
                 label='QPS 排序', ms=7)
    for a in arms:
        axes[1].annotate(CN[a].split('（')[0], (o1[arms.index(a)], rg.index(a) + 1),
                         fontsize=7.5, xytext=(4, 4), textcoords='offset points')
    axes[1].set_xticks([]); axes[1].set_yticks([1, 2, 3, 4])
    axes[1].set_ylabel('排名（1=最好）')
    axes[1].set_title('排名稳定性（点重合=顺序一致）', fontsize=11)
    axes[1].legend(fontsize=8); axes[1].grid(alpha=.3)

    axes[2].bar(x - w / 2, fs, w, label='高斯窗', color='#2f6f9f')
    axes[2].bar(x + w / 2, [q[a]['med_abs_start_ms'] or 0 for a in arms], w,
                label='QPS', color='#b5651d')
    axes[2].axhline(167, color='#a8442a', ls='--', lw=1.5)
    axes[2].text(-0.45, 172, '专家间 167 ms', color='#a8442a', fontsize=8.5)
    axes[2].set_xticks(x); axes[2].set_xticklabels(cn, fontsize=9)
    axes[2].set_ylabel('|Δstart| 中位数 (ms)')
    axes[2].set_title('起止时刻误差：两种生成器对照', fontsize=11)
    axes[2].legend(fontsize=8); axes[2].grid(axis='y', alpha=.3)

    fig.suptitle('敏感性分析：更换生成器形式（高斯窗↔ QPS）后结论是否成立', fontsize=12.5)
    fig.tight_layout()
    out = os.path.join(RES, 'SIM_敏感性分析_生成器形式.png')
    fig.savefig(out); plt.close(fig)
    print('图-> %s' % out)


if __name__ == '__main__':
    ok = main()
    raise SystemExit(0 if ok else 0)   # 排名变化也要出报告，不算失败