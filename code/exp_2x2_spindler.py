# -*- coding: utf-8 -*-
"""exp_2x2_spindler.py —— 2×2 消融：仿真臂 Spindler「逐段自选参数」对照（DeepSeek2/豆包C1）

设计：与现有仿真臂固定参数版（N=0.13/T=0.20，F1=0.818）完全同条件，
唯一差异 = 参数策略（逐段自选 label-free 稳定性准则）。
输入：7 段 gauss 混合 EDF（与 run_sim_eval 同一目录，同一批真值）。
流程与 expert_same_condition_rerun.py 的 detect_spindler 一致：
  get_mp → full_scan(真值) → scan_surface → select_parameters → detect_at(N*, T*)
注意：与 sim_detectors.run_spindler 相同，对仿真信号【不做】B2.bandpass
（混合信号已是统一预处理后写入的），保证与固定参数版唯一差异是参数来源。

产出：SIM_2x2_spindler_selfsel.{json,csv} + 与固定参数版的逐段对照
"""
import os, sys, io, json, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
SIMD = os.path.join(WORK, '03_输出结果', '02_完整性清单', 'sim_edf')
sys.path.insert(0, HERE)
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import edf_lib as E
import run_b2_spindler as B2
import spindler as SP
from run_sim_eval import match

MIN_OVERLAP = 0.2


def read_sim_edf(path):
    h = E.read_header(path)
    lab = h['labels'][0]
    sig, fsl = E.read_signals(path, h)
    x = E.digital_to_physical(sig[lab], h['phys_mins'][0], h['phys_maxs'][0],
                              h['dig_mins'][0], h['dig_maxs'][0])
    return np.asarray(x, dtype='float64'), float(fsl[0])


def load_truth(path):
    d = json.load(io.open(path, encoding='utf-8'))
    ref = [(e['true_start'], e['true_end']) for e in d['events']
           if e.get('kind') == 'spindle']
    return sorted(ref)


def main():
    edfs = sorted(glob.glob(os.path.join(SIMD, 'sim_*_t*.edf')))
    edfs = [f for f in edfs if '_truth' not in f]
    print('混合信号段数:', len(edfs))
    rows, pooled_tp, pooled_fp, pooled_ref, pooled_det = [], 0, 0, 0, 0
    for k, f in enumerate(edfs, 1):
        base = os.path.basename(f)
        tf = f.replace('.edf', '_truth.json')
        ref = load_truth(tf)
        x, fs = read_sim_edf(f)
        dur = len(x) / fs
        n_atoms = max(8, int(round(B2.N_ATOMS_PER_SEC * dur)))
        tag = 95000000 + k  # 仿真段专用缓存号
        print('[%d/%d] %s get_mp (n_atoms=%d)...' % (k, len(edfs), base, n_atoms))
        mp = B2.get_mp(tag, x, fs, n_atoms, force=False, verbose=False)
        sc = B2.full_scan(mp, fs, ref, (0.0, dur), include_mask=None, verbose=False)
        surf = B2.scan_surface(sc)
        sel = SP.select_parameters(surf, verbose=False)
        ev = B2.detect_at(mp, fs, sel['N_star'], sel['T_star'], (0.0, dur), include_mask=None)
        det = np.asarray(ev, dtype='float64').reshape(-1, 2)
        pairs = match(det, np.asarray(ref, dtype='float64'), fs, MIN_OVERLAP)
        tp = len(set(j for _, j, _ in pairs))
        fp = len(det) - tp
        fn = len(ref) - len(set(i for i, _, _ in pairs))
        P = tp / (tp + fp) if tp + fp else 0.0
        R = tp / len(ref)
        F = 2 * P * R / (P + R) if P + R else 0.0
        pooled_tp += tp; pooled_fp += fp; pooled_ref += len(ref); pooled_det += len(det)
        rows.append(dict(seg=base, n_sel=tuple(round(v, 3) for v in (sel['N_star'], sel['T_star'])),
                         n_det=len(det), tp=tp, fp=fp, f1=round(F, 4)))
        print('    N*=%.3f T*=%.3f | det=%d tp=%d fp=%d | F1=%.3f' % (
            sel['N_star'], sel['T_star'], len(det), tp, fp, F))

    Pt = pooled_tp / pooled_det if pooled_det else 0.0
    Pr = pooled_tp / pooled_ref
    Pf = 2 * Pt * Pr / (Pt + Pr) if Pt + Pr else 0.0
    print('\n== 逐段自选（仿真臂）pooled: det=%d tp=%d fp=%d | P=%.3f R=%.3f F1=%.3f' % (
        pooled_det, pooled_tp, pooled_fp, Pt, Pr, Pf))
    print('== 对照 固定参数版（SIM_汇总.json）: F1=0.818（Spindler>OSPN>SUMO>YASA）')
    d = json.load(io.open(os.path.join(RES, 'SIM_汇总.json'), encoding='utf-8'))['B2_Spindler']
    rows.append(dict(seg='__fixed_param_ref__', n_sel=(0.13, 0.2), n_det=d['n_det'],
                     tp=d['tp'], fp=d['fp'], f1=d['f1']))
    out_c = os.path.join(RES, 'SIM_2x2_spindler_selfsel.csv')
    import csv
    with io.open(out_c, 'w', encoding='utf-8-sig', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print('写出', out_c)


if __name__ == '__main__':
    main()
