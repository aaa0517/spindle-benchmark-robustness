# -*- coding: utf-8 -*-
"""Sleep-EDF 独立数据集：慢波对四臂检出率的**无真值**机制验证。

## 设计定位
Sleep-EDF 的真实 N2 段本身含大量真实纺锤（8/8 段被 YASA+SUMO 双筛拒绝），
故不能做「注入合成纺锤 + 算 F1」的真值实验。但**纯背景检出数**不需要真值：
若「慢波抬高自适应阈值 → 误报被清除」这一机制成立，则在独立数据集上应复现：
  · Spindler / OpenSpindleNet 的检出数随注入密度显著下降；
  · YASA / SUMO 的检出数不降甚至上升（不是靠压低误报换 F1）。
这是对机制的**跨数据集外部验证**，不产出 F1，也不与主表比绝对值。

## 协议
  · 每人 1 段 1800 s 连续 N2（Fpz-Cz，30 s 分期由 npz 提供）
  · 慢波母集与阶梯规则同 DREAMS 多段实验（GRID_SEED + i*1000，严格嵌套）
  · 四臂同 sim_detectors 统一接口；检出数 = 全段检出事件数
  · 只报「相对 0× 的检出数比值」，跨段可比较，绝对值不可与 DREAMS 横比

用法：python sim_sw_gradient_sleepedf_bg.py --workers 4
"""
import os
import sys
import io
import json
import time
import argparse
import multiprocessing as mp

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)

import sim_detectors as SD                           # noqa: E402
from sim_sw_dense_gradient import build_series, GRID_SEED  # noqa: E402
from sim_sw_gradient_multiseg import dense_subset    # noqa: E402
from sim_sw_gradient_sleepedf import plan_segments, load_seg  # noqa: E402
from sim_sw_dose_response import sig_stats           # noqa: E402

REAL_RATE = 0.7
ARMS = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']
ARM_SHORT = {a: a.split('_', 1)[1] for a in ARMS}
MULTS = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]


def run_one(task):
    si, c = task['si'], task['c']
    x, fs = load_seg(c)
    dur = len(x) / fs
    dur_min = dur / 60.0
    evs = build_series(GRID_SEED + si * 1000)
    n_top = int(round(REAL_RATE * 64.0 * dur_min))
    N_MAX = min(1 << int(n_top).bit_length(), len(evs))
    # ⚠️ 母集必须用全部事件：dense_subset(evs, 1) 只剩 1–2 个事件，
    #    会让所有密度档实际注入量相同（2026-12-04 实测踩坑，44 分钟白跑）。
    slow_full = list(evs)[:N_MAX]

    rows = []
    for mult in MULTS:
        if mult <= 0:
            sw = []
        else:
            sw = dense_subset(slow_full, max(1, int(round(
                REAL_RATE * mult * dur_min))))
        x1 = x + (G_render(sw, fs, dur) if sw else 0.0)
        st = sig_stats(x1, fs)
        for arm in ARMS:
            det = SD.run(arm, x1, fs)
            rows.append(dict(seg=c['rec'], si=si, t0=c['t0'], arm=arm,
                             arm_short=ARM_SHORT[arm], x_real=mult,
                             n_slow=len(sw), n_det=len(det),
                             det_per_h=len(det) / (dur / 3600.0), **st))
    ns = sorted({r['n_slow'] for r in rows})
    assert len(ns) >= 5, '注入未生效：n_slow 档位只有 %s' % ns
    print('  [%d/%d] %-12s 完成，慢波档 %d–%d' %
          (si, task['total'], c['rec'], min(ns), max(ns)))
    return rows


def G_render(sw, fs, dur):
    import sim_generator as G
    return G.render(sw, fs, dur)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--n-subj', type=int, default=8)
    args = ap.parse_args()

    segs = plan_segments(args.n_subj)
    print('Sleep-EDF 独立背景 %d 段（每段 1800 s，Fpz-Cz）' % len(segs))
    tasks = [dict(si=i, c=c, total=len(segs)) for i, c in enumerate(segs, 1)]
    t0 = time.time()
    if args.workers > 1:
        with mp.Pool(processes=args.workers) as pool:
            chunks = pool.map(run_one, tasks)
    else:
        chunks = [run_one(t) for t in tasks]
    rows = [r for c in chunks for r in c]
    print('完成，耗时 %.1f min，%d 行' % ((time.time() - t0) / 60, len(rows)))

    df = pd.DataFrame(rows)
    pc = os.path.join(RES, 'SIM_密集梯度_SleepEDF纯背景_逐条件.csv')
    df.to_csv(pc, index=False, encoding='utf-8-sig')

    # 相对 0× 的检出数比（每段各自归一 → 跨段可比）
    p = df.pivot_table(index=['seg', 'x_real'], columns='arm_short',
                       values='det_per_h')
    rel = p.copy()
    for t in p.index.get_level_values(0).unique():
        b = p.loc[(t, 0.0)]
        for a in b.index:
            rel.loc[(t, slice(None)), a] = p.loc[(t, slice(None)), a] / b[a]
    rel.to_csv(os.path.join(RES, 'SIM_密集梯度_SleepEDF纯背景_相对0x.csv'),
               encoding='utf-8-sig')

    print('\n' + '=' * 88)
    print('相对 0× 的检出数比（1.0 = 不变，<1 = 被慢波清除）')
    print('=' * 88)
    for m in MULTS:
        sub = rel.xs(m, level='x_real')
        print('  %5.1f×  %s' % (m, '  '.join(
            '%s=%.2f±%.2f' % (a, sub[a].mean(), sub[a].std())
            for a in ['YASA', 'Spindler', 'SUMO', 'OSPN'])))
    print('\n结果 -> %s' % pc)


if __name__ == '__main__':
    main()