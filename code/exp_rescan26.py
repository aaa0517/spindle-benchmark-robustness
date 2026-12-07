# -*- coding: utf-8 -*-
"""exp_rescan26.py —— 26 段「干净背景」补 Spindler/OSPN 实测（只测不剔）

背景：筛选仅用 YASA→SUMO 两阶段，Spindler/OSPN 未参与；
对 26 段逐段实测这两臂的观察性输出，作为透明度数据
（检出计为「候选残留事件」，不剔段、不改既有结果）。
参数与 run_sim_bg_only 完全一致（sim_detectors 固定参数）。
"""
import os, sys, io, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
LOGD = os.path.join(HERE, '_运行日志')
sys.path.insert(0, HERE)
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import sim_detectors as SD
import build_sim_edf as BSE

ARMS = ['B2_Spindler', 'B5_OSPN']


def main():
    v = json.load(io.open(os.path.join(LOGD, 'sim_background_verified.json'), encoding='utf-8'))
    clean = v['clean']
    print('干净段数:', len(clean))
    rows = []
    for k, c in enumerate(clean, 1):
        rec, t0, t1 = c['rec'], c['t0'], c['t1']
        try:
            bg, fs = BSE.read_bg(rec, t0, t1)
        except Exception as e:
            print('[%d] %s 读失败 %s' % (k, rec, e)); continue
        dur = len(bg) / fs
        for arm in ARMS:
            try:
                ev = SD.run(arm, bg, fs)
                n = len(ev)
            except Exception as e:
                n, err = 0, str(e)[:80]
                rows.append(dict(rec=rec, t0=t0, arm=arm, n=n, per_h=0.0, err=err)); continue
            rows.append(dict(rec=rec, t0=t0, arm=arm, n=n,
                             per_h=round(3600.0 * n / dur, 1), err=''))
            print('[%2d/%d] %-11s %8.1fs  %-13s 检出 %3d（%.1f /h）' % (
                k, len(clean), rec, t0, arm, n, 3600.0 * n / dur))
    import csv
    out = os.path.join(RES, 'SIM_26段_Spindler_OSPN_复测.csv')
    with io.open(out, 'w', encoding='utf-8-sig', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    tot = {}
    for r in rows: tot[r['arm']] = tot.get(r['arm'], 0) + r['n']
    print('\n== 合计 ==', tot, '| 段数', len(clean))
    print('写出', out)


if __name__ == '__main__':
    main()
