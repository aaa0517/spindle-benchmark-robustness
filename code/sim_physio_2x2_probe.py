# -*- coding: utf-8 -*-
"""sim_physio_2x2_probe.py —— 密度 × 幅度 的 2×2 析因：把「修好生成器会怎样」变成实测

## 动机
剂量-反应已确认「慢波密度」是抑制源，但慢波被同时改动了两个属性：
    ① 密度 = 46.9 个/min（真实 0.7 个/min，超 68 倍）
    ② 幅度 = U(40,110) μV，均值 75 μV（真实慢波均值 44.8 μV，超 1.67 倍）
单靠密度扫描无法判断二者的相对贡献。这里做 2×2 析因，四项：

                 幅度 100%（U40–110，均值 75）   幅度 60%（U24–66，均值 45≈真实 44.8）
    密度 46.9/min      原条件（1×，已算）                    P3
    密度 0.7/min       P1                                    P2

外加 0×（无慢波）作基线。

## 设计要点
· 位置共用：P1/P2 的 21 个慢波 = 1× 的 1375 个按 `i % 65 == 0` 取的**嵌套子集**，
  故 P1 与 1× 的慢波位置严格包含，密度是唯一差异。
· 幅度共用：A_low = A_high × 0.6，同一批事件只缩放幅度，
  相位/周期/位置全不变，幅度是唯一差异。
  （0.6 的依据：75 × 0.6 = 45 μV，对齐真实慢波幅度均值 44.8 μV）
· 纺锤与其他一切照旧（55 个注入纺锤，truth.json 原参数）。

若 P2（双生理）回到基线水平 → 修好生成器后抑制消失；
若 P3（仅降幅度）仍崩 → 密度是主因、幅度次要；反之亦然。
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
import sim_generator as G           # noqa: E402
from run_sim_eval import match, MIN_OVERLAP   # noqa: E402
from sim_sw_dose_response import (load_bg, build_slow_series, make_spindles,  # noqa: E402
                                  sig_stats, SW_LO, SW_HI, SEED)

RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
ARMS = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']
CN = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler', 'B4_SUMO': 'SUMO',
      'B5_OSPN': 'OpenSpindleNet'}
AMP_K = 0.6
D_LOW_STEP = 65      # 1375/65 ≈ 21 个 → 21/29.33 min = 0.72/min ≈ 真实 0.7/min


def rescale(evs, k):
    """只缩放慢波幅度，位置/周期/相位保持不变。"""
    out = []
    for e in evs:
        out.append(G.slow_osc(e['start'], e['dur'], A_so=e['A'] * k,
                              f_so=e['f0'], phi_so=e.get('phi', 0.0)))
    return out


def main():
    bg, fs = load_bg()
    dur = len(bg) / fs
    sp = make_spindles()
    sp_wave = G.render(sp, fs, dur)[0]
    ref = np.array([[e['start'], e['end']] for e in sp], dtype='float64')
    slow_all = build_slow_series(SW_LO, SW_HI, SEED)
    slow_low = [e for i, e in enumerate(slow_all) if i % D_LOW_STEP == 0]

    mins = (SW_HI - SW_LO) / 60.0
    print('背景 %s 1800 s ｜ 慢波母集 %d（%.1f/min）｜ 稀疏子集 %d（%.2f/min）'
          % ('patient1', len(slow_all), len(slow_all) / mins,
             len(slow_low), len(slow_low) / mins))
    print('幅度：A=100%% → U(40,110) 均值 75 μV；A=%.0f%% → 均值 %.0f μV（真实慢波均值 44.8）'
          % (AMP_K * 100, 75 * AMP_K))
    print('=' * 92)

    conds = [
        ('0 无慢波（基线）', []),
        ('P1 密度生理/幅度原样', rescale(slow_low, 1.0)),
        ('P2 密度生理/幅度生理', rescale(slow_low, AMP_K)),
        ('P3 密度原样/幅度生理', rescale(slow_all, AMP_K)),
        ('D 密度原样/幅度原样（1×）', slow_all),
    ]

    rows = []
    for tag, sw in conds:
        w = G.render(sw, fs, dur)[0] if sw else np.zeros_like(bg)
        x = bg + sp_wave + w
        st = sig_stats(x, fs)
        rate = len(sw) / mins if sw else 0.0
        print('\n[%s] 慢波 %4d 个 = %5.1f/min  RMS %6.2f μV  慢波带功率 %7.1f μV²'
              % (tag, len(sw), rate, st['rms'], st['sw_pow']))
        for arm in ARMS:
            det = SD.run(arm, x, fs)
            pairs = match(det, ref, fs, MIN_OVERLAP)
            n_det, n_tp = len(det), len(pairs)
            prec = n_tp / n_det if n_det else 0.0
            rec = n_tp / len(ref)
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            rows.append(dict(cond=tag, arm=arm, n_slow=len(sw), sw_per_min=rate,
                             n_det=n_det, n_tp=n_tp, n_fp=n_det - n_tp,
                             prec=prec, rec=rec, f1=f1, **st))
            print('   %-14s n_det=%4d  TP=%3d  rec=%.3f  prec=%.3f  F1=%.3f'
                  % (CN[arm], n_det, n_tp, rec, prec, f1))

    df = pd.DataFrame(rows)
    p = os.path.join(RES, 'SIM_慢波2x2析因_密度x幅度.csv')
    df.to_csv(p, index=False, encoding='utf-8-sig')
    print('\n结果 -> %s' % p)

    # 判读表：以 F1 为响应变量
    piv = df.pivot_table(index='cond', columns='arm', values='f1')
    order = [c[0] for c in conds]
    piv = piv.reindex([o for o in order if o in piv.index])
    print('\n' + '=' * 92)
    print('F1 矩阵：')
    print('%-28s %8s %8s %8s %8s' % ('条件', *[CN[a] for a in ARMS]))
    for c in piv.index:
        print('%-28s %8.3f %8.3f %8.3f %8.3f'
              % (c, *[float(piv.loc[c, a]) for a in ARMS]))

    base = piv.loc['0 无慢波（基线）']
    print('\n相对基线的 ΔF1：')
    for c in piv.index:
        if c.startswith('0'):
            continue
        print('  %-26s %s' % (c, '  '.join('%s %+.3f' % (CN[a], piv.loc[c, a] - base[a])
                                           for a in ARMS)))


if __name__ == '__main__':
    main()
