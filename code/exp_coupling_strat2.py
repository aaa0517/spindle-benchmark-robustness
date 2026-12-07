# -*- coding: utf-8 -*-
"""exp_coupling_strat2.py —— 耦合分层·重放版（精确标记）

按 truth json 里的 seed 重放 sim_generator.build_trial（逐 rng 消耗一致），
拿每个注入纺锤的 coupled 标志；先比对重放 true_start 序列与 truth 完全一致才采用。
"""
import os, sys, io, json, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
CHECK = os.path.join(WORK, '03_输出结果', '02_完整性清单', 'sim_edf')
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
sys.path.insert(0, HERE)
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import sim_generator as SG

ARMS = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']
ARM_CN = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler', 'B4_SUMO': 'SUMO', 'B5_OSPN': 'OpenSpindleNet'}


def replay(seed, t_lim, n_target, model):
    """逐消耗复制 build_trial，返回 [(kind, true_start, coupled)] 与重放 spindle true_start 序列。"""
    rng = np.random.default_rng(seed)
    lo, hi = t_lim
    evs, blocked, marks = [], [], []
    so_period = rng.uniform(0.9, 1.4)
    t = lo; ups = []
    while t < hi:
        d = so_period * rng.uniform(0.92, 1.08)
        ups.append(t)
        evs.append(SG.slow_osc(t, d, A_so=rng.uniform(40, 110),
                               f_so=1.0 / so_period, phi_so=rng.uniform(0, 2 * np.pi)))
        t += d
    c_lo, c_hi = SG.PARAMS['coupling']
    for _ in range(n_target):
        d = rng.uniform(*SG.PARAMS['dur'])
        coupled = False
        if rng.random() < 0.5 and ups:
            coupled = True
            u = ups[rng.integers(len(ups))]
            t0 = u + rng.uniform(c_lo, c_hi)
        else:
            t0 = rng.uniform(lo, hi - d)
        t0 = max(lo, min(t0, hi - d - 0.1))
        beta = rng.uniform(0.2, SG.PARAMS['beta'][1]) if rng.random() < 0.5 else 0.0
        A_ = rng.uniform(*SG.PARAMS['A'])
        f_ = rng.uniform(*SG.PARAMS['f0'])
        if model == 'qps':
            e = SG.qps_spindle(t0, d, A=A_, f0=f_, beta=beta,
                               asym=float(rng.uniform(-0.7, 0.7)))
        else:
            e = SG.spindle(t0, d, A=A_, f0=f_, beta=beta, sigma=d / rng.uniform(2.2, 3.0))
        if any(not (e['end'] < bs or e['start'] > be) for bs, be in blocked):
            continue
        blocked.append((e['start'], e['end']))
        evs.append(e)
        marks.append(('spindle', e['start'], coupled))
    for _ in range(max(3, n_target // 10)):
        d = rng.uniform(0.5, 1.1)
        t0 = rng.uniform(lo, hi - d)
        evs.append(SG.k_complex(t0, A=rng.uniform(35, 90)))
    for _ in range(max(3, n_target // 12)):
        d = rng.uniform(*SG.PARAMS['dur'])
        t0 = rng.uniform(lo, hi - d)
        A_ = rng.uniform(*SG.PARAMS['A']) * 0.30
        f_ = rng.uniform(*SG.PARAMS['f0'])
        if model == 'qps':
            evs.append(SG.qps_spindle(t0, d, A=A_, f0=f_, beta=rng.uniform(0.0, 1.0),
                                      asym=float(rng.uniform(-0.7, 0.7))))
        else:
            evs.append(SG.spindle(t0, d, A=A_, f0=f_, beta=rng.uniform(0.0, 1.0)))
    return marks


def hit(det, ref, min_overlap=0.2):
    for ds, de in det:
        ov = min(de, ref[1]) - max(ds, ref[0])
        if ov > 0 and ov / (ref[1] - ref[0]) >= min_overlap:
            return True
    return False


def main():
    dets_raw = json.load(io.open(os.path.join(RES, 'SIM_原始检出_gauss.json'), encoding='utf-8'))
    truths = sorted(glob.glob(os.path.join(CHECK, '*_truth.json')))
    rows, all_ok = [], True
    for tf in truths:
        d = json.load(io.open(tf, encoding='utf-8'))
        seg = os.path.basename(tf).replace('_truth.json', '.edf')
        sp_truth = [e for e in d['events'] if e['kind'] == 'spindle']
        marks = replay(d['seed'], (20.0, d['seg']['dur_s'] - 20.0), d['seg']['n_target'], 'gauss')
        rep_starts = [round(m[1], 2) for m in marks]
        tru_starts = [round(e['true_start'], 2) for e in sp_truth]
        ok = rep_starts == tru_starts
        all_ok &= ok
        print('%s 重放%s（%d 纺锤，耦合 %d）' % (
            seg[:32], '一致 ✓' if ok else '不一致 ✗', len(marks), sum(1 for m in marks if m[2])))
        if not ok:
            continue
        for (_, ts, cp), te in zip(marks, tru_starts):
            ref = (ts, ts + next(e['dur'] for e in sp_truth if abs(e['true_start'] - ts) < 1e-6))
            row = dict(seg=seg, coupled=int(cp), true_start=ts)
            for arm in ARMS:
                det = dets_raw.get('%s|%s' % (seg, arm))
                det = [tuple(x[:2]) for x in det] if det else []
                row[arm] = int(hit(det, ref))
            rows.append(row)
    print('\n重放总体:', '全部一致，采用重放标记' if all_ok else '存在不一致段！')
    if not rows:
        print('无可用行'); return
    import csv
    with io.open(os.path.join(RES, 'SIM_耦合分层_逐事件_重放.csv'), 'w', encoding='utf-8-sig', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    lines = ['# 耦合/非耦合分层（重放标记，高斯窗档，n=%d）' % len(rows), '',
             '| 分组 | n | ' + ' | '.join(ARM_CN[a] for a in ARMS) + ' |', '|---|---|' + '---|' * 4]
    for g, gname in ((1, '耦合 up-state'), (0, '非耦合')):
        sub = [r for r in rows if r['coupled'] == g]
        cells = []
        for arm in ARMS:
            cells.append('%.3f' % (sum(r[arm] for r in sub) / len(sub)))
        lines.append('| %s | %d | %s |' % (gname, len(sub), ' | '.join(cells)))
    io.open(os.path.join(RES, 'SIM_耦合分层_重放.md'), 'w', encoding='utf-8').write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
