# -*- coding: utf-8 -*-
"""exp_coupling_strat.py —— 耦合/非耦合分层（DeepSeek 15）

50% 注入纺锤耦合到慢振荡 up-state（start = up 起点 + Δ, Δ∈[-0.25, 0.25] s）。
truth 未存耦合标记 → 几何重建：纺锤 true_start 与某 slow_osc 的 start 差 ≤ 0.25 s 即判耦合。
产出：耦合/非耦合 × 四臂命中率（SIM_耦合分层.{csv,md}）。
"""
import os, sys, io, json, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
CHECK = os.path.join(WORK, '03_输出结果', '02_完整性清单', 'sim_edf')
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
sys.path.insert(0, HERE)
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

COUP_WIN = 0.25
ARMS = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']
ARM_CN = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler', 'B4_SUMO': 'SUMO', 'B5_OSPN': 'OpenSpindleNet'}


def hit(det, ref, fs=100.0, min_overlap=0.2):
    """参考事件 ref 是否被任一检出以 >=min_overlap 覆盖（一对多）。"""
    for ds, de in det:
        ov = min(de, ref[1]) - max(ds, ref[0])
        if ov > 0 and ov / (ref[1] - ref[0]) >= min_overlap:
            return True
    return False


def main():
    dets_raw = json.load(io.open(os.path.join(RES, 'SIM_原始检出_gauss.json'), encoding='utf-8'))
    truths = sorted(glob.glob(os.path.join(CHECK, '*_truth.json')))
    rows = []
    for tf in truths:
        d = json.load(io.open(tf, encoding='utf-8'))
        seg_name = os.path.basename(tf).replace('_truth.json', '.edf')
        ups = [e['start'] for e in d['events'] if e['kind'] == 'slow_osc']
        sp = [e for e in d['events'] if e['kind'] == 'spindle']
        for e in sp:
            coupled = any(abs(e['true_start'] - u) <= COUP_WIN for u in ups)
            row = dict(seg=seg_name, coupled=int(coupled),
                       true_start=e['true_start'], A=round(e['A'], 1), dur=e['dur'])
            for arm in ARMS:
                det = dets_raw.get('%s|%s' % (seg_name, arm))
                det = [tuple(x[:2]) for x in det] if det else []
                row[arm] = int(hit(det, (e['true_start'], e['true_end'])))
            rows.append(row)
    import csv
    out_c = os.path.join(RES, 'SIM_耦合分层_逐事件.csv')
    with io.open(out_c, 'w', encoding='utf-8-sig', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    # 汇总
    lines = ['# 耦合/非耦合分层（高斯窗档，%d 个注入纺锤）' % len(rows), '',
             '| 分组 | n | ' + ' | '.join(ARM_CN[a] for a in ARMS) + ' |', '|---|---|' + '---|' * 4]
    summary = {}
    for g in (1, 0):
        sub = [r for r in rows if r['coupled'] == g]
        cells = []
        for arm in ARMS:
            n_hit = sum(r[arm] for r in sub)
            rate = n_hit / len(sub) if sub else 0.0
            cells.append('%.3f' % rate)
            summary.setdefault(arm, {})[g] = (n_hit, len(sub), rate)
        lines.append('| %s | %d | %s |' % ('耦合 up-state' if g else '非耦合', len(sub), ' | '.join(cells)))
    out_m = os.path.join(RES, 'SIM_耦合分层.md')
    io.open(out_m, 'w', encoding='utf-8').write('\n'.join(lines))
    print('\n'.join(lines))
    print('\n写出', out_m)
    json.dump(summary, io.open(os.path.join(RES, 'SIM_耦合分层_汇总.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
