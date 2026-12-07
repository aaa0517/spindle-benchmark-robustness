# -*- coding: utf-8 -*-
"""run_sim_bg_only.py —— 纯背景假阳性对照（学 BOSC 2026 的关键设计）

⭐ **为什么必须做这一项**
BOSC 2026（*J Neurosci Methods*）把合成纺锤加进随机背景后发现：
**光看「加了纺锤的段」分不出方法的特异性** —— 因为有的方法的「检出」其实是背景误报。
他们的杀手级对照是：**把纯背景（不含任何纺锤）单独喂给检测器**。
结果：传统方法在纯 1/f 噪声上检出 **657 个**假阳性，而 BOSC 只有 2 个。

我们目前的仿真臂只统计了「真值段里的 TP/FP」，
**没有单独量化「一段完全无纺锤的信号会被检出多少」**。
本脚本补上这一项：对 7 段**完全未注入**的干净背景，各臂跑一遍，统计假阳性数。

产出：SIM_纯背景假阳性.md / .csv / .png
"""
import os
import io
import sys
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
FINAL = os.path.join(HERE, '_运行日志', 'sim_background_final.json')

sys.path.insert(0, HERE)
import sim_detectors as SD      # noqa: E402
import edf_writer as EW# noqa: E402
import build_sim_edf as BSE     # noqa: E402  复用读背景

plt.rcParams['font.sans-serif'] = ['MS YaHei', 'SimHei', 'PingFang SC']
plt.rcParams['axes.unicode_minus'] = False


def main():
    segs = json.load(io.open(FINAL, 'r', encoding='utf-8'))
    rows = []
    for m in segs:
        bg, fs = BSE.read_bg(m['rec'], m['t0'], m['t1'])
        dur = len(bg) / fs
        for arm in SD.ARMS:
            try:
                ev = SD.run(arm, bg, fs)
                err = None
            except Exception as e:
                ev = np.zeros((0, 2)); err = str(e)[:100]
            dur_det = (ev[:, 1] - ev[:, 0]) if len(ev) else np.zeros(0)
            rows.append(dict(rec=m['rec'], date=m['date'], t0=m['t0'],
                             dur_s=round(dur, 1), arm=arm,
                             arm_cn=SD.ARM_CN[arm], n_fp=len(ev),
                             rate_per_h=round(3600.0 * len(ev) / dur, 2),
                             med_dur=(round(float(np.median(dur_det)), 3) if len(ev) else None),
                             error=err))
            print('  %-11s %-14s 假阳性 %3d 个（%.1f 个/小时）%s'
                  % (m['rec'], arm, len(ev), 3600.0 * len(ev) / dur,
                     ('  ERR:' + err) if err else ''))
        print('')

    df = pd.DataFrame(rows)
    p = os.path.join(RES, 'SIM_纯背景假阳性.csv')
    df.to_csv(p, index=False, encoding='utf-8-sig')

    lines = ['# 纯背景假阳性对照（不含任何合成纺锤的真实 N2 信号）', '',
             '> 学 BOSC 2026（*J Neurosci Methods*）：把**纯背景单独**喂给检测器，',
             '> 才能区分「真检出」与「背景误报」——只看加了纺锤的段做不到这一点。',
             '> 背景来自**完全未用过**的患者、且已验证真无纺锤；7 段 × 1800 s = %.0f 分钟/臂。'
             % (df.dur_s.sum() / len(SD.ARMS) / 60.0),
             '', '| 算法 | 7 段合计假阳性 | 平均 个/小时 | 各段检出数 |', '|---|---|---|---|']
    for arm in SD.ARMS:
        d = df[df.arm == arm]
        lines.append('| %s | **%d** | %.1f | %s |'
                     % (SD.ARM_CN[arm], int(d.n_fp.sum()),
                        d.rate_per_h.mean(),
                        ' / '.join(str(int(v)) for v in d.n_fp)))
    lines += ['', '## 解读', '',
              '- 若某臂在**纯背景**上检出数≈0，说明它在有纺锤段里的 TP 是可信的真检出；',
              '- 若某臂在纯背景上就检出很多，则它在混合信号里的「检出」相当一部分是**背景误报**，',
              '  其 F1 应结合本表重新审视（精确率可能只是被 TP 拉高）。']
    md = os.path.join(RES, 'SIM_纯背景假阳性.md')
    io.open(md, 'w', encoding='utf-8').write('\n'.join(lines))
    print('\n'.join(lines[5:]))
    _plot(df)
    print('\n-> %s' % md)


def _plot(df):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), dpi=120)
    arms = SD.ARMS
    tot = [int(df[df.arm == a].n_fp.sum()) for a in arms]
    cn = [SD.ARM_CN[a].split('（')[0] for a in arms]
    ax[0].bar(cn, tot, color=['#b0bec5', '#2f6f9f', '#8fbcd8', '#b5651d'])
    for i, v in enumerate(tot):
        ax[0].text(i, v + max(tot) * 0.02, str(v), ha='center', fontsize=10, fontweight='bold')
    ax[0].set_ylabel('7 段合计假阳性个数')
    ax[0].set_title('纯背景（无任何合成纺锤）上的假阳性', fontsize=11)
    ax[0].grid(axis='y', alpha=.3)

    recs = sorted(df.rec.unique())
    w = 0.2
    x = np.arange(len(recs))
    # ⚠️ 同一患者有多段（rec重复）→ 不能按 rec 做 set_index().reindex(recs)，
    #    pandas 会报 "cannot reindex on an axis with duplicate labels"（踩过一次）。
    #    改成按「(arm, 第几段)」分组，逐条摆放。
    for k, a in enumerate(arms):
        d = df[df.arm == a].reset_index(drop=True)
        # d 的行序与 recs 的分组顺序一致 → 用组内序号定位
        pos, cnt = {}, {}
        for i, r in enumerate(d.rec):
            cnt[r] = cnt.get(r, 0)
            pos.setdefault(r, []).append(cnt[r])
            cnt[r] += 1
        ys = []
        for r in recs:
            j = pos.get(r, [0])[0] if pos.get(r) else 0
            sel = d[d.rec == r].reset_index(drop=True)
            ys.append(int(sel.n_fp[j]) if j < len(sel) else 0)
        ax[1].bar(x + (k - 1.5) * w, ys, w, label=SD.ARM_CN[a].split('（')[0])
    ax[1].set_xticks(x); ax[1].set_xticklabels(recs, fontsize=8.5, rotation=15)
    ax[1].set_ylabel('假阳性个数 / 段')
    ax[1].set_title('逐段明细', fontsize=11)
    ax[1].legend(fontsize=8); ax[1].grid(axis='y', alpha=.3)

    fig.suptitle('纯背景假阳性对照：区分「真检出」与「背景误报」', fontsize=12.5)
    fig.tight_layout()
    out = os.path.join(RES, 'SIM_纯背景假阳性.png')
    fig.savefig(out); plt.close(fig)
    print('图-> %s' % out)


if __name__ == '__main__':
    main()