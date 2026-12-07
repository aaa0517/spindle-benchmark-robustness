#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_b2_fixed_params.py —— 补 2×2 消融的第四格：真实臂 × 固定默认参数

背景（豆包/GPT 双审意见 + §5.10.1 两点限定一）：
  §5.10.1 的 2×2 消融缺「真实臂 × 固定参数」格。本脚本在 8 段 DREAMS
  真实信号上以固定 N=0.13 / T=0.20（与仿真臂完全相同的固定值）重跑
  Spindler 检测，用主表完全同款的评估协议（vis1 参考、(0,1000) s 窗、
  Hit 任意重叠一对多匹配、all 口径）打分，与逐段自选版 0.586 对照。

口径与主表严格一致：
  - 信号与 MP：复用 run_b2_spindler.bandpass / get_mp（磁盘缓存）
  - 匹配：spindler.match_events（Hit，one_to_many）
  - 检出：spindler.detect_from_recon（经 run_b2_spindler.detect_at）

输出：03_输出结果/03_结果表与图表/B2_真实臂固定参数.json / .csv
"""
import os
import sys
import json
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import spindler as SP                    # noqa: E402
import load_dreams_spindle as LD         # noqa: E402
import run_b2_spindler as B2             # noqa: E402

WORK = os.path.normpath(os.path.join(HERE, '..'))
RESDIR = os.path.join(WORK, '03_输出结果', '03_结果表与图表')

N_FIXED, T_FIXED = 0.13, 0.20   # 与仿真臂固定的参数完全相同（sim_detectors.B2_N/B2_T）


def main():
    t_all = time.time()
    rows = []
    for i in range(1, LD.N_EXCERPT + 1):
        L = LD.load_excerpt(i)
        x, fs = L['x'], L['fs']
        dur = x.size / fs
        lead = L['lead']
        t0 = time.time()
        xb = B2.bandpass(x, fs)
        n_atoms = int(round(B2.N_ATOMS_PER_SEC * dur))
        mp = B2.get_mp(i, xb, fs, n_atoms, verbose=True)
        ev = B2.detect_at(mp, fs, N_FIXED, T_FIXED,
                          B2.WINDOWS['vis1'], include_mask=None)   # all 口径
        ref = B2.win_filter(np.asarray(L['events']['vis1'], dtype=np.float64),
                            *B2.WINDOWS['vis1'])
        mm = SP.match_events(ev, ref)
        rows.append(dict(i=i, lead=lead, dur_s=round(dur, 1),
                         N=N_FIXED, T=T_FIXED,
                         n_det=int(mm['n_det']), n_ref=int(mm['n_ref']),
                         tp_det=int(mm['tp_det']), tp_ref=int(mm['tp_ref']),
                         precision=round(mm['precision'], 4),
                         recall=round(mm['recall'], 4),
                         f1=round(mm['f1'], 4),
                         mp_s=round(time.time() - t0, 1)))
        print('excerpt %d (%s): n_det=%d n_ref=%d tp_ref=%d P=%.3f R=%.3f F1=%.3f'
              % (i, lead, mm['n_det'], mm['n_ref'], mm['tp_ref'],
                 mm['precision'], mm['recall'], mm['f1']), flush=True)

    nd = sum(r['n_det'] for r in rows)
    h = sum(r['tp_ref'] for r in rows)
    nr = sum(r['n_ref'] for r in rows)
    p = h / nd if nd else 0.0
    rc = h / nr if nr else 0.0
    f1 = 2 * p * rc / (p + rc) if (p + rc) else 0.0
    pooled = dict(N=N_FIXED, T=T_FIXED, n_det=nd, n_ref=nr, hits=h,
                  precision=round(p, 4), recall=round(rc, 4), f1=round(f1, 4))
    print('\n===== POOLED（真实臂 × 固定 N=%.2f T=%.2f）=====' % (N_FIXED, T_FIXED))
    print('n_det=%d  hits=%d  n_ref=%d  P=%.3f  R=%.3f  F1=%.3f'
          % (nd, h, nr, p, rc, f1))
    print('对照：逐段自选版 pooled F1 = 0.586（主表第 2）；固定参数版 = %.3f' % f1)
    print('用时 %.1f 分钟' % ((time.time() - t_all) / 60))

    os.makedirs(RESDIR, exist_ok=True)
    out = dict(protocol='vis1 ref, (0,1000)s window, Hit any-overlap one-to-many, all include',
               pooled=pooled, per_excerpt=rows)
    with open(os.path.join(RESDIR, 'B2_真实臂固定参数.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    import csv
    with open(os.path.join(RESDIR, 'B2_真实臂固定参数.csv'), 'w', newline='',
              encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('已写出 B2_真实臂固定参数.{json,csv}')


if __name__ == '__main__':
    main()
