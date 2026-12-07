# -*- coding: utf-8 -*-
"""
v23.1 同条件重算：专家参考敏感性（回应 GPT 对表 3-6 的混淆批评）

设计：同一组检测结果、两套参考分别打分——
  1. 四臂在 excerpt 1-6 各检测一次（include=all 口径，无 N2 掩码，与主表一致）；
  2. 统一评估窗 [0, 1000) s（受 vis1 官方截断限制）；
  3. 同一匹配规则：onset 一对一贪心，τ = 0.5 s；
  4. 参考仅二选一：vis1 起点集 vs vis2 起点集。
两列间唯一差异 = 参考标注者。Spindler 参数为逐段自选（label-free 稳定性准则），
每段只选一次、两套参考共用同一组检测事件。

输出：
  03_输出结果/03_结果表与图表/EXPERT_同条件重算_逐段.csv
  03_输出结果/03_结果表与图表/EXPERT_同条件重算_汇总.json
  02_代码/_运行日志/_samecond_det_ex{ i }_{arm}.npy   （原始检测，供复核）
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(HERE))
RESULTS = WORK / "03_输出结果" / "03_结果表与图表"
LOGDIR = HERE / "_运行日志"
LOGDIR.mkdir(exist_ok=True)

EXCERPTS = [1, 2, 3, 4, 5, 6]
WIN = (0.0, 1000.0)
TAU = 0.5

import load_dreams_spindle as LD                     # noqa: E402
import spindler as SP                                # noqa: E402


def greedy_onset_match(on_ref, on_det, tau):
    ref = np.asarray(on_ref, float)
    det = np.asarray(on_det, float)
    cand = []
    for i, a in enumerate(ref):
        for j, b in enumerate(det):
            d = abs(a - b)
            if d <= tau:
                cand.append((d, i, j))
    cand.sort()
    ui, uj = set(), set()
    pairs = []
    for d, i, j in cand:
        if i in ui or j in uj:
            continue
        ui.add(i); uj.add(j)
        pairs.append(i)
    return pairs  # 被匹配的 ref 索引


def score(on_ref, on_det, tau=TAU):
    n_ref, n_det = len(on_ref), len(on_det)
    matched = len(greedy_onset_match(on_ref, on_det, tau))
    p = matched / n_det if n_det else 0.0
    r = matched / n_ref if n_ref else 0.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return dict(n_ref=n_ref, n_det=n_det, matched=matched,
                precision=round(p, 4), recall=round(r, 4), f1=round(f, 4))


def detect_yasa(i):
    import run_b1_yasa_spindle as B1
    l = LD.load_excerpt(i)
    ev = B1.detect(l, include=(1, 2, 3), pkw=None)
    return ev, l['fs']


def detect_sumo(i):
    import run_b4_sumo as B4
    L = LD.load_excerpt(i, do_preprocess=False)
    x100, fs = B4.sumo_preprocess(L['x_raw'], L['fs_raw'])
    sv = B4.sumo_detect_at_100(x100, whole=False, verbose=False)
    return B4.vec_to_events(sv, fs), fs


def detect_ospn(i):
    import run_b5_ospn as B5
    L = LD.load_excerpt(i, do_preprocess=False)
    x250 = B5.to_250(L['x_raw'], L['fs_raw'])
    return B5.ospn_detect(x250, verbose=False), B5.FS_OSPN


def detect_spindler(i):
    import run_b2_spindler as B2
    L = LD.load_excerpt(i)
    x, fs = L['x'], L['fs']
    xb = B2.bandpass(x, fs)
    n_atoms = int(round(B2.N_ATOMS_PER_SEC * (x.size / fs)))
    mp = B2.get_mp(i, xb, fs, n_atoms, force=False, verbose=False)
    # 自选参数（label-free 稳定性准则）：扫描面只在构建时用到 ref，选择不看 F1
    sc = B2.full_scan(mp, fs, L['events']['vis1'], WIN, include_mask=None, verbose=False)
    surf = B2.scan_surface(sc)
    sel = SP.select_parameters(surf, verbose=False)
    ev = B2.detect_at(mp, fs, sel['N_star'], sel['T_star'], WIN, include_mask=None)
    return ev, fs, (sel['N_star'], sel['T_star'])


ARMS = {
    'YASA': detect_yasa,
    'Spindler': detect_spindler,
    'SUMO': detect_sumo,
    'OpenSpindleNet': detect_ospn,
}


def main():
    rows = []
    store = {}
    for i in EXCERPTS:
        L = LD.load_excerpt(i, do_preprocess=False)
        ev1 = np.asarray(L['events']['vis1'], float)
        ev2 = np.asarray(L['events']['vis2'], float)
        on1 = ev1[(ev1[:, 0] >= WIN[0]) & (ev1[:, 1] <= WIN[1])][:, 0].tolist()
        on2 = ev2[(ev2[:, 0] >= WIN[0]) & (ev2[:, 0] < WIN[1])][:, 0].tolist()
        for arm, fn in ARMS.items():
            t0 = time.time()
            ev, fs, *extra = fn(i)
            np.save(LOGDIR / f'_samecond_det_ex{i}_{arm}.npy', ev)
            on_d = [float(s) for s in ev[:, 0] if WIN[0] <= s < WIN[1]]
            r1 = score(on1, on_d)
            r2 = score(on2, on_d)
            rows.append(dict(excerpt=i, arm=arm, n_param=(extra[0] if extra else None),
                             run_sec=round(time.time() - t0, 1),
                             vis1_f1=r1['f1'], vis1_recall=r1['recall'], vis1_precision=r1['precision'],
                             vis1_matched=r1['matched'], vis1_nref=r1['n_ref'], vis1_ndet=r1['n_det'],
                             vis2_f1=r2['f1'], vis2_recall=r2['recall'], vis2_precision=r2['precision'],
                             vis2_matched=r2['matched'], vis2_nref=r2['n_ref'], vis2_ndet=r2['n_det']))
            store.setdefault(arm, {}).setdefault('vis1', []).append(r1)
            store.setdefault(arm, {}).setdefault('vis2', []).append(r2)
            print(f'ex{i} {arm:15s} vis1 F1={r1["f1"]:.3f} (m={r1["matched"]}/{r1["n_ref"]})  '
                  f'vis2 F1={r2["f1"]:.3f} (m={r2["matched"]}/{r2["n_ref"]})  '
                  f'[{time.time()-t0:.0f}s]')

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / 'EXPERT_同条件重算_逐段.csv', index=False, encoding='utf-8-sig')

    summary = {'design': ('四臂同一组检测事件（excerpt 1-6，include=all），统一评估窗 [0,1000)s，'
                          'onset 一对一贪心匹配 τ=0.5s；两列唯一差异=参考标注者（vis1/vis2）'),
               'tau': TAU, 'window': list(WIN), 'excerpts': EXCERPTS, 'pooled': {}, 'per_excerpt': {}}
    for arm, d in store.items():
        for ref in ['vis1', 'vis2']:
            rs = d[ref]
            n_ref = sum(r['n_ref'] for r in rs)
            n_det = sum(r['n_det'] for r in rs)
            m = sum(r['matched'] for r in rs)
            p = m / n_det if n_det else 0.0
            r_ = m / n_ref if n_ref else 0.0
            f = 2 * p * r_ / (p + r_) if (p + r_) > 0 else 0.0
            summary['pooled'].setdefault(arm, {})[ref] = dict(
                n_ref=n_ref, n_det=n_det, matched=m,
                precision=round(p, 4), recall=round(r_, 4), f1=round(f, 4))
        f1s1 = [r['f1'] for r in store[arm]['vis1']]
        f1s2 = [r['f1'] for r in store[arm]['vis2']]
        summary['per_excerpt'][arm] = dict(
            vis1_mean=round(float(np.mean(f1s1)), 4), vis1_sd=round(float(np.std(f1s1, ddof=1)), 4),
            vis2_mean=round(float(np.mean(f1s2)), 4), vis2_sd=round(float(np.std(f1s2, ddof=1)), 4))

    with open(RESULTS / 'EXPERT_同条件重算_汇总.json', 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print('\n== pooled（同条件）==')
    for arm in ARMS:
        a = summary['pooled'][arm]
        print(f'{arm:15s} vis1 {a["vis1"]["f1"]:.3f}  |  vis2 {a["vis2"]["f1"]:.3f}')


if __name__ == '__main__':
    main()
