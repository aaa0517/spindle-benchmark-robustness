# -*- coding: utf-8 -*-
"""sim_scale_match_probe.py —— 「精确 RMS 匹配」的尺度对照（决定性判据）

## 为什么要单独跑这一条
主实验（`sim_sw_dose_response.py`）的尺度对照用了 k=1/2/4，x4 的 RMS 是 47.48 μV，
而 1× 慢波条件是 55.75 μV —— 同量级但**不完全相等**，审稿人会问
「是不是 x4 幅度还不够，再放大一点也会崩？」

这里把 k 解到 **RMS 完全相等**：
        k* = RMS(1× 慢波 + 纺锤) / RMS(纯真实背景 + 纺锤) ≈ 4.70
于是在**全局幅度完全相同**的两个信号上比较：
        ① 真实背景 + 纺锤，整体放大 4.70 倍（只有尺度，谱形不变）
        ② 真实背景 + 纺锤 + 慢波（尺度不变，谱形改变）
若 ① 的结果与 k=1 时逐字相同、而 ② 崩掉，则「抑制来自谱结构而非幅度」无懈可击。

⚠️ 只跑 bg 与 bg+sp 两个条件（不做密度扫描），故很快。
"""
import os
import sys
import json

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)

import sim_detectors as SD          # noqa: E402
from run_sim_eval import match, MIN_OVERLAP   # noqa: E402
from sim_sw_dose_response import (load_bg, build_slow_series, make_spindles,  # noqa: E402
                                  sig_stats, SW_LO, SW_HI, SEED)
import sim_generator as G           # noqa: E402

RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
ARMS = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']
CN = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler', 'B4_SUMO': 'SUMO',
      'B5_OSPN': 'OpenSpindleNet'}


def main():
    bg, fs = load_bg()
    dur = len(bg) / fs
    sp = make_spindles()
    sp_wave = G.render(sp, fs, dur)[0]
    sw_all = build_slow_series(SW_LO, SW_HI, SEED)
    sw_wave = G.render(sw_all, fs, dur)[0]
    ref = np.array([[e['start'], e['end']] for e in sp], dtype='float64')

    x_real = bg + sp_wave          # 真实背景 + 纺锤（尺度参照）
    x_sw = bg + sp_wave + sw_wave  # 再加 1× 慢波（谱形改变）
    r_real, r_sw = sig_stats(x_real, fs), sig_stats(x_sw, fs)

    # 用 bg+sp 这一对的 RMS 求 k*（与主实验尺度面板的口径一致）
    k = r_sw['rms'] / r_real['rms']
    print('RMS 匹配：真实背景+纺锤 %.3f μV → 1× 慢波 %.3f μV  ⇒ k* = %.3f'
          % (r_real['rms'], r_sw['rms'], k))
    print('（对照主实验的 x4：RMS %.2f μV，仍低于 1× 慢波的 %.2f μV）'
          % (r_real['rms'] * 4, r_sw['rms']))
    print('=' * 88)

    conds = [('真实+纺锤（k=1）', x_real),
             ('真实+纺锤 ×%.2f（精确匹配）' % k, x_real * k),
             ('真实+纺锤+1×慢波', x_sw)]
    rows = []
    for tag, x in conds:
        st = sig_stats(x, fs)
        print('\n[%s] RMS %.2f μV  慢波带功率 %.1f μV²  纺锤带功率 %.2f μV²'
              % (tag, st['rms'], st['sw_pow'], st['sa_pow']))
        for arm in ARMS:
            det = SD.run(arm, x, fs)
            pairs = match(det, ref, fs, MIN_OVERLAP)
            n_det, n_tp = len(det), len(pairs)
            prec = n_tp / n_det if n_det else 0.0
            rec = n_tp / len(ref)
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            rows.append(dict(cond=tag, arm=arm, n_det=n_det, n_tp=n_tp, n_fp=n_det - n_tp,
                             prec=prec, rec=rec, f1=f1, **st))
            print('   %-14s n_det=%4d  TP=%3d  FP=%4d  rec=%.3f  prec=%.3f  F1=%.3f'
                  % (CN[arm], n_det, n_tp, n_det - n_tp, rec, prec, f1))

    df = pd.DataFrame(rows)
    p = os.path.join(RES, 'SIM_尺度精确匹配对照.csv')
    df.to_csv(p, index=False, encoding='utf-8-sig')

    # 判读
    d1 = df[df['cond'].str.contains('k=1')].set_index('arm')
    dk = df[df['cond'].str.contains('精确匹配')].set_index('arm')
    print('\n' + '=' * 88)
    print('判读（两条件 RMS %.2f 与 %.2f μV，仅差 %.1f%%）：'
          % (dk['rms'].iloc[0], r_sw['rms'], abs(dk['rms'].iloc[0] - r_sw['rms']) / r_sw['rms'] * 100))
    for arm in ARMS:
        print('  %-14s 放大匹配 n_det=%4d → 慢波 n_det=%4d   %s'
              % (CN[arm], int(dk.loc[arm, 'n_det']), int(d_sw_n(df, arm)),
                 '幅度无关 ✓' if int(dk.loc[arm, 'n_det']) == int(d1.loc[arm, 'n_det']) else '幅度有影响 ⚠'))
    print('结果 -> %s' % p)


def d_sw_n(df, arm):
    return df[(df['cond'] == '真实+纺锤+1×慢波') & (df['arm'] == arm)]['n_det'].iloc[0]


if __name__ == '__main__':
    main()
