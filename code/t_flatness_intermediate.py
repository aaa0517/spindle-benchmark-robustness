#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""t_flatness_intermediate.py —— ⭐ v36 新增：T 维平坦的中间输出核实

【背景】
  5.10 节报告参数扫描的 T 剖面几乎完全平坦（F1 0.817→0.817，随 T 几乎不变）。
  豆包 [9] 建议导出中间输出（掩码、合并前碎片数、最小时长过滤数、合并后事件集合），
  以区分「平坦来自最终事件集合完全相同」与「网格或后处理偶然」。

【做法】
  取主分析第一段（run_sim_param_scan.py 同款：sim_edf 第一段），
  固定 N = N_REF=0.13（扫描脚本在 N_GRID 含 0.13 —— 即「T 维平坦」报的 N 剖面），
  遍历全部 16 个 T 值；对每个 T 复现 detect_from_recon 的中间环节：
    1. mask = |recon|/p95 > T 的采样点数（掩码格数）
    2. runs = 合并前连续片段数（碎片数）
    3. merged = 按 min_sep 合并后的片段数
    4. filt = 长度筛（< min_len 或 > max_len）剔除的片段数
    5. ev = 最终事件集合（起止秒）
  再算每个 T 的 F1（与主扫描同一 match 口径）。
  若 16 个 T 的最终 ev 集合完全相同 → 平坦的直接解释是「最终事件集合不变」。

【产物】
  03_输出结果/03_结果表与图表/SIM_参数扫描_T维中间输出.csv
  + 打印每 T 的中间量
"""
import os
import sys
import json

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
SIMD = os.path.join(WORK, '03_输出结果', '02_完整性清单', 'sim_edf')
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')

sys.path.insert(0, HERE)
import edf_writer as EW       # noqa: E402
import spindler as SP         # noqa: E402
import run_b2_spindler as B2  # noqa: E402
from run_sim_eval import match   # noqa: E402
from sim_detectors import _cache_tag  # noqa: E402

N_REF = 0.13
N_T_PROFILE = 0.12   # ⭐ 论文 5.10 表 5-13「T 剖面取 N = 0.12」（网格中最接近默认 0.13 的点）
T_GRID = np.round(0.20 + np.arange(-3, 13) * 0.05, 3)   # 0.05..0.80，16 个，含自选参 0.20
MIN_LEN = SP.MIN_LENGTH
MAX_LEN = SP.MAX_LENGTH
MIN_SEP = SP.MIN_SEPARATION


def detect_intermediate(recon, fs, T):
    """复现 detect_from_recon 并返回中间量。返回 (ev, 中间dict)。"""
    v = np.abs(np.asarray(recon, dtype=np.float64))
    p95 = np.percentile(v, 95) if v.size else 0.0
    if p95 > 0:
        v = v / p95
    mask = v > T
    n_mask = int(mask.sum())

    runs = SP._runs(mask)                       # 合并前碎片
    n_runs = len(runs)

    # 合并（≤ min_sep）
    merged = [list(runs[0])] if runs else []
    for s, e in runs[1:]:
        if (s - merged[-1][1]) / fs <= MIN_SEP:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    n_merged = len(merged)

    # 长度筛
    ev = []
    n_filt = 0
    for s, e in merged:
        dur = (e - s) / fs
        if MIN_LEN <= dur <= MAX_LEN:
            ev.append((s / fs, e / fs))
        else:
            n_filt += 1
    return np.asarray(ev, dtype=np.float64).reshape(-1, 2), dict(
        n_mask=n_mask, n_runs=n_runs, n_merged=n_merged, n_filt=n_filt)


def main():
    os.makedirs(RES, exist_ok=True)
    man = json.load(open(os.path.join(SIMD, 'manifest.json'), 'r', encoding='utf-8'))
    m = man[0]
    f_ = m['file']
    x, fs = EW.read_back(os.path.join(SIMD, f_), 'CZ-A1')
    tr = json.load(open(os.path.join(SIMD, f_.replace('.edf', '_truth.json')),
                        'r', encoding='utf-8'))
    SK = ('spindle', 'qps_spindle')
    ref = np.array([[e['true_start'], e['true_end']] for e in tr['events']
                    if e['kind'] in SK], dtype='float64').reshape(-1, 2)
    n_ref = len(ref)
    dur = len(x) / fs
    n_atoms = max(8, int(round(B2.N_ATOMS_PER_SEC * dur)))
    tag = _cache_tag(np.asarray(x, dtype='float64'))
    mp = B2.get_mp(tag, np.asarray(x, dtype='float64'), fs,
                   n_atoms, force=False, verbose=False)

    # 固定 N = N_T_PROFILE（论文 5.10 的 T 剖面取 N=0.12）
    k = min(int(round(N_T_PROFILE * dur)), len(mp['amp']))
    recon = SP.reconstruct(mp, k, mp['n'])

    rows = []
    sets = {}
    for T in T_GRID:
        ev, mid = detect_intermediate(recon, fs, float(T))
        pairs = match(ev, ref, fs)
        tp = len(pairs)
        fp = len(ev) - tp
        fn = n_ref - tp
        P = tp / len(ev) if len(ev) else 0.0
        R = tp / n_ref if n_ref else 0.0
        F = 2 * P * R / (P + R) if (P + R) else 0.0
        # 事件集合签名（起止四舍五入到 0.01 s）
        sig = tuple((round(float(a), 2), round(float(b), 2)) for a, b in ev)
        sets.setdefault(sig, []).append(float(T))
        rows.append(dict(T=float(T), n_mask=mid['n_mask'], n_runs=mid['n_runs'],
                         n_merged=mid['n_merged'], n_filt=mid['n_filt'],
                         n_det=len(ev), tp=tp, fp=fp, fn=fn,
                         P=round(P, 4), R=round(R, 4), F1=round(F, 4)))
        print('T=%5.2f  mask格=%6d  碎片=%3d  合并后=%3d  长度筛掉=%3d  '
              '事件=%3d  F1=%.3f' % (T, mid['n_mask'], mid['n_runs'],
                                     mid['n_merged'], mid['n_filt'], len(ev), F))

    df = pd.DataFrame(rows)
    p = os.path.join(RES, 'SIM_参数扫描_T维中间输出.csv')
    df.to_csv(p, index=False, encoding='utf-8-sig')
    print('\n-> %s' % p)

    # 结论：最终事件集合是否完全相同
    print('\n=== 最终事件集合签名去重 ===')
    print('不同事件集合个数: %d（T 网格共 %d 个）' % (len(sets), len(T_GRID)))
    for sig, ts in sets.items():
        print('  事件数=%2d  T=%s' % (len(sig), ', '.join('%.2f' % t for t in ts)))

    same = len(sets) == 1
    print('\n→ 平坦的直接解释：最终事件集合%s完全相同' % ('**完全**' if same else '并非'))
    out = dict(rows=rows, n_distinct_event_sets=len(sets),
               sets=[dict(n_events=len(sig), T=ts) for sig, ts in sets.items()],
               N=N_REF, T_GRID=list(map(float, T_GRID)),
               config=dict(note='固定 N=%.2f（论文 5.10 T 剖面口径），遍历 16 个 T；中间输出复现 detect_from_recon 流程'
                                % N_T_PROFILE))
    pj = os.path.join(RES, 'SIM_参数扫描_T维中间输出.json')
    with open(pj, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print('-> %s' % pj)


if __name__ == '__main__':
    main()