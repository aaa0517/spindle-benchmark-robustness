# -*- coding: utf-8 -*-
"""归因实验：注入内容中，究竟是「慢波」还是「纺锤」抑制了背景误报。

四个条件，同一段真实背景（patient1, t0=16671.5, 1800 s, CZ-A1）：
  A  纯背景
  B1 纯背景 + 1297 个慢振荡（振幅 40–110 μV，周期 0.9–1.4 s）
  B2 纯背景 + 55 个注入纺锤（取自 truth.json 的真实参数）
  B3 纯背景 + 慢波 + 纺锤（即仿真 EDF 的主体，不含 k-complex）

对每个条件跑 Spindler / OSPN / SUMO，看背景误报是否被抑制。
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)

import edf_lib as E
import preprocess as PP
import sim_detectors as SD
import sim_generator as G

SIMD = os.path.join(WORK, '03_输出结果', '02_完整性清单', 'sim_edf')
PDIR = os.path.join(WORK, '01_数据集', 'dreams', 'extracted', 'patients')
REC, T0, T1 = 'patient1', 16671.5, 18471.5
TRUTH = os.path.join(SIMD, 'sim_patient1_2003-10-26_t16671_truth.json')


def load_bg():
    p = os.path.join(PDIR, REC + '.edf')
    h = E.read_header(p)
    sig, fsl = E.read_signals(p, h)
    ch = next(c for c in h['labels'] if 'CZ' in c.upper())
    j = h['labels'].index(ch)
    phys = E.digital_to_physical(sig[ch], h['phys_mins'][j], h['phys_maxs'][j],
                                 h['dig_mins'][j], h['dig_maxs'][j])
    x, fs = PP.preprocess(np.asarray(phys, dtype='float64'), float(fsl[j]))
    a, b = int(round(T0 * fs)), int(round(T1 * fs))
    return x[a:b], fs


def make_slow(fs, dur_total, rng):
    evs = []
    t = 0.0
    while t < dur_total:
        per = rng.uniform(0.9, 1.4)
        d = per * rng.uniform(0.92, 1.08)
        evs.append(G.slow_osc(t, d, A_so=rng.uniform(40, 110),
                              f_so=1.0 / per, phi_so=rng.uniform(0, 2 * np.pi)))
        t += d
    return evs


def make_spindles(fs):
    d = json.load(open(TRUTH, encoding='utf-8'))
    evs = d if isinstance(d, list) else d.get('events', [])
    out = []
    for e in evs:
        if e.get('kind') != 'spindle':
            continue
        out.append(G.spindle(float(e['start']), float(e['dur']),
                             A=float(e['A']), f0=float(e['f0']),
                             beta=float(e.get('beta', 1.2)),
                             sigma=float(e.get('sigma', e['dur'] / 2)),
                             phi=float(e.get('phi', 0))))
    return out


def run_all(x, fs, tag):
    res = {}
    for arm, cn in [('B2_Spindler', 'Spindler'), ('B5_OSPN', 'OSPN'), ('B4_SUMO', 'SUMO')]:
        try:
            res[cn] = len(SD.run(arm, x, fs))
        except Exception as e:
            res[cn] = 'ERR:%s' % str(e)[:24]
    print('%-22s RMS %6.2f | %s' % (tag, float(np.sqrt(np.mean(x ** 2))), res))
    return res


def main():
    bg, fs = load_bg()
    dur = len(bg) / fs
    print('背景 %s t=%.0f 时长 %.0f s，通道 CZ-A1' % (REC, T0, dur))
    print('=' * 78)
    rng = np.random.default_rng(20261105)

    slow = make_slow(fs, dur, rng)
    sp = make_spindles(fs)
    print('构造：慢波 %d 个（A 40–110 μV, 周期 0.9–1.4 s）；纺锤 %d 个（取 truth.json 真实参数）'
          % (len(slow), len(sp)))
    print()

    conds = [('A 纯背景', bg)]
    if slow:
        conds.append(('B1 背景+慢波', bg + G.render(slow, fs, dur)[0]))
    if sp:
        conds.append(('B2 背景+纺锤', bg + G.render(sp, fs, dur)[0]))
    if slow and sp:
        conds.append(('B3 背景+慢波+纺锤', bg + G.render(slow + sp, fs, dur)[0]))

    out = {}
    for tag, x in conds:
        out[tag] = run_all(x, fs, tag)

    print()
    print('=' * 78)
    print('归因判读：若 B1 的 Spindler 接近 A → 纺锤才是抑制因素；若接近 B3 → 慢波是主因')
    print('=' * 78)
    out['meta'] = dict(rec=REC, t0=T0, n_slow=len(slow), n_spindle=len(sp))
    p = os.path.join(WORK, '03_输出结果', '03_结果表与图表', 'SIM_注入内容归因_单段.csv')
    import pandas as pd
    rows = []
    for tag in out:
        if tag == 'meta':
            continue
        for arm, v in out[tag].items():
            rows.append(dict(cond=tag, arm=arm, n_det=v if isinstance(v, int) else -1,
                             raw=str(v)))
    pd.DataFrame(rows).to_csv(p, index=False, encoding='utf-8-sig')
    print('\n结果 -> %s' % p)


if __name__ == '__main__':
    main()
