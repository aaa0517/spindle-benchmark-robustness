# -*- coding: utf-8 -*-
"""sim_sw_gradient_realref.py —— 慢波污染对**真实专家标注**排序的影响（关键验证）。

## 为什么要换验证设计
原先的密集梯度在「无纺锤背景 + 合成注入纺锤」上做，真值是合成的。
Sleep-EDF 虽是独立数据集，但其真实 N2 段内本就含大量真实纺锤
（实测 49–190 个/30 min，8/8 段被 YASA+SUMO 双筛拒绝），无法充当空白背景。
本脚本改用更强的设计：

  **真值 = DREAMS 专家 vis1 标注（前 1000 s），背景 = 真实 N2 信号，
     唯一变量 = 额外注入的合成慢波密度。**

这样 0× 档就是「真实数据臂原样」，各档 F1 与真实臂可直接比较；
若 0× 档排名与主表一致，则注入慢波后何时翻转就是「真实数据臂对污染的敏感性」，
不再依赖任何合成纺锤假设。

## 严格口径
  · 检测全段 1800 s，指标只在 vis1 有效窗口（前 1000 s）内算 —— 与主表一致。
  · 匹配 = Hit（任意重叠、一对多），precision 用 tp_det、recall 用 tp_ref（两者可不等）。
  · pooled = 先加总再算，与论文主表 pooled_f1 同式。
  · 8 段按导联分层：C3-A1（excerpt 1/3）与 CZ-A1（2/4/5/6/7/8）不可合并。

用法：
  python sim_sw_gradient_realref.py --smoke
  python sim_sw_gradient_realref.py --workers 4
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
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', line_buffering=True)

import sim_detectors as SD                           # noqa: E402
import sim_generator as G                            # noqa: E402
import preprocess as PP                              # noqa: E402
import spindler                                      # noqa: E402
import load_dreams_spindle as LDS                    # noqa: E402
from sim_sw_dense_gradient import build_series, GRID_SEED  # noqa: E402
from sim_sw_gradient_multiseg import dense_subset    # noqa: E402
from sim_sw_dose_response import sig_stats           # noqa: E402

REAL_RATE = 0.7
ARMS = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']
ARM_SHORT = {a: a.split('_', 1)[1] for a in ARMS}
MULTS = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
N_EXCERPT = 8
WIN_SEC = LDS.VIS1_VALID_SEC     # 1000 s，专家1 截断处


def window_events(arr, t0=0.0, t1=WIN_SEC):
    return np.asarray([e for e in arr if e[0] < t1 and e[1] > t0],
                      dtype='float64').reshape(-1, 2)


def run_one(task):
    i, mults = task['i'], task['mults']
    x, fs, lead, ref = task['x'], task['fs'], task['lead'], task['ref']
    dur = len(x) / fs
    dur_min = dur / 60.0

    # 慢波母集：与多段实验同种子规则，严格嵌套
    evs = build_series(GRID_SEED + i * 1000)
    n_top = int(round(REAL_RATE * 64.0 * dur_min))
    N_MAX = min(1 << int(n_top).bit_length(), len(evs))
    # ⚠️ 母集必须用全部事件：dense_subset(evs, 1) 会按 step=2^floor(log2(L))
    #    抽稀到只剩 1–2 个事件 → 所有密度档实际注入量相同，实验静默失效。
    slow_full = list(evs)[:N_MAX]

    rows = []
    for mult in mults:
        if mult <= 0:
            sw = []
        else:
            n = int(round(REAL_RATE * mult * dur_min))
            sw = dense_subset(slow_full, max(1, n))
        x1 = x + (G.render(sw, fs, dur)[0] if sw else 0.0)
        st = sig_stats(x1, fs)
        for arm in ARMS:
            det = SD.run(arm, x1, fs)
            detw = window_events(det)
            r = spindler.match_events(detw, ref)
            r.update(dict(excerpt=i, lead=lead, arm=arm, arm_short=ARM_SHORT[arm],
                          x_real=mult, n_slow=len(sw), n_ref=len(ref),
                          fs=fs, dur_s=dur, win_sec=WIN_SEC, **st))
            rows.append(r)
    # 硬校验：注入必须真的随密度变化，否则整段实验静默失效（已踩坑一次）
    ns = sorted({r['n_slow'] for r in rows})
    assert len(ns) >= 5, '注入未生效：n_slow 档位只有 %s' % ns
    print('  [%d/%d] excerpt%d (%s) 完成，慢波档 %d–%d' %
          (i, task['total'], i, lead, min(ns), max(ns)))
    return rows


def pooled(g, arm):
    """逐段 TP/检出/参考加总后算 P、R、F1（真实臂一对多口径）。"""
    s = g[g.arm == arm]
    ndet = int(s.n_det.sum())
    nref = int(s.n_ref.sum())
    tpd = int(s.tp_det.sum())
    tpr = int(s.tp_ref.sum())
    P = tpd / ndet if ndet else 0.0
    R = tpr / nref if nref else 0.0
    F = 2 * P * R / (P + R) if (P + R) else 0.0
    return dict(f1=F, P=P, R=R, n_det=ndet, n_ref=nref,
                tp_det=tpd, tp_ref=tpr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()

    print('加载 DREAMS 8 段（vis1 前 %.0f s 为参考窗口）' % WIN_SEC)
    tasks = []
    for i in range(1, N_EXCERPT + 1):
        rec = LDS.load_excerpt(i, tmax=None, do_preprocess=True)
        x, fs = rec['x'], rec['fs']
        ref = window_events(rec['events']['vis1'])
        lead = rec['lead']
        tasks.append(dict(i=i, x=x, fs=fs, lead=lead, ref=ref,
                          mults=MULTS, total=N_EXCERPT))
        print('  excerpt%d  %-6s  %.0f Hz  %d s  n_ref=%d' %
              (i, lead, fs, len(x) / fs, len(ref)))

    if args.smoke:
        tasks = tasks[:1]
        ARMS[:] = ['B1_YASA', 'B4_SUMO']
        print('SMOKE：1 段 × 全档 × 2 臂')

    t0 = time.time()
    if args.workers > 1:
        with mp.Pool(processes=args.workers) as pool:
            chunks = pool.map(run_one, tasks)
    else:
        chunks = [run_one(t) for t in tasks]
    rows = [r for c in chunks for r in c]
    print('完成，耗时 %.1f min，%d 行' % ((time.time() - t0) / 60, len(rows)))
    df = pd.DataFrame(rows)
    suffix = '_smoke' if args.smoke else ''
    pc = os.path.join(RES, 'SIM_密集梯度_真实标注_逐条件%s.csv' % suffix)
    df.to_csv(pc, index=False, encoding='utf-8-sig')

    # ── 汇总：整体 + 按导联，各档的 pooled F1 与排名 ──
    TRUE0 = ['SUMO', 'Spindler', 'OSPN', 'YASA']
    summary = {}
    for scope, sub in [('ALL', df)] + [(ld, df[df.lead == ld])
                                      for ld in ('C3-A1', 'CZ-A1')]:
        curves = {}
        for m in sorted(sub.x_real.unique()):
            g = sub[np.isclose(sub.x_real, m)]
            curves[float(m)] = {a: pooled(g, a) for a in ARMS}
        order = {}
        for m, v in curves.items():
            order['%.2f' % m] = sorted(v, key=lambda a: -v[a]['f1'])
        base = order.get('0.00', [])
        first = None
        for m in sorted(curves):
            if m <= 0:
                continue
            o = order['%.2f' % m]
            if o != base:
                first = m
                break
        # SUMO vs Spindler 过零（线性内插）；smoke 只跑两臂时跳过
        ms = sorted(curves)
        zc = None
        if 'B4_SUMO' in ARMS and 'B2_Spindler' in ARMS:
            d = [curves[m]['B4_SUMO']['f1'] - curves[m]['B2_Spindler']['f1']
                 for m in ms]
            for j in range(len(d) - 1):
                if d[j] > 0 >= d[j + 1]:
                    zc = ms[j] + (d[j] / (d[j] - d[j + 1])) * (ms[j + 1] - ms[j])
                    break
        summary[scope] = dict(
            curves={str(k): {ARM_SHORT[a]: round(v['f1'], 4)
                             for a, v in val.items()} for k, val in curves.items()},
            orders=order, order_at_0x=base, first_flip=first,
            sumo_spindler_zero_cross=zc,
            n_excerpt=int(sub.excerpt.nunique()))

    pj = os.path.join(RES, 'SIM_密集梯度_真实标注_汇总%s.json' % suffix)
    with open(pj, 'w', encoding='utf-8') as f:
        json.dump(dict(meta=dict(dataset='DREAMS vis1 / first 1000 s',
                                 n_excerpt=N_EXCERPT, win_sec=WIN_SEC,
                                 real_rate_per_min=REAL_RATE,
                                 matching='Hit one-to-many, tp_det for P / tp_ref for R',
                                 caveat='0× 与真实臂略异：四臂均用 sim_detectors 统一接口，'
                                        'Spindler 用固定参数而非逐段自选；'
                                        '故绝对 F1 只作本实验内部基线，翻转点才是结论。'),
                       summary=summary), f, ensure_ascii=False, indent=1)

    print('\n' + '=' * 88)
    print('真实专家标注 + 注入慢波：pooled F1 与名次')
    print('=' * 88)
    for scope in ('ALL', 'C3-A1', 'CZ-A1'):
        s = summary[scope]
        print('\n[%s]  n=%d  0×序=%s  首次翻转=%s  过零=%.2f×' %
              (scope, s['n_excerpt'], '>'.join(s['order_at_0x']),
               '-' if s['first_flip'] is None else '%.2f×' % s['first_flip'],
               s['sumo_spindler_zero_cross'] or float('nan')))
        cur = s['curves']
        present = [k for k in TRUE0 if k in next(iter(cur.values()))]
        for m in sorted(cur, key=float):
            v = cur[m]
            print('   %5s×  %s' % (m, '  '.join('%s=%.3f' % (k, v[k]) for k in present)))
    print('\n结果 -> %s\n     -> %s' % (pc, pj))


if __name__ == '__main__':
    main()