# -*- coding: utf-8 -*-
"""_chk_cache_anchor.py —— 一次性核对：_detcache + 窗口过滤能否复现主表

目的：在写 τ 敏感性脚本前先确认数据源。若复现不了，就必须重跑检测，
      不能拿一份「看起来像」的缓存去算敏感性。
"""
import os
import sys
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import spindler as SP
import load_dreams_spindle as LD

WIN = (0.0, 1000.0)
CACHE = os.path.join(HERE, '_运行日志', '_detcache')
RES = os.path.normpath(os.path.join(HERE, '..', '03_输出结果', '03_结果表与图表'))

ARMS = [('B1_default', 'B1_YASA', 'YASA'),
        ('B2_self', 'B2_Spindler', 'Spindler'),
        ('B4_sumo', 'B4_SUMO', 'SUMO'),
        ('B5_ospn', 'B5_OSPN', 'OSPN')]

# 主表权威值（跨导联合计 / 全时段）
AUTH = {'B1_YASA': dict(n_det=93, tp=86.0, f1=0.383929),
        'B2_Spindler': dict(n_det=431, tp=230.0, f1=0.586388),
        'B4_SUMO': dict(n_det=273, tp=206.0, f1=0.654247),
        'B5_OSPN': dict(n_det=864, tp=328.0, f1=0.534256)}

refs = {}
for i in range(1, 9):
    L = LD.load_excerpt(i, tmax=WIN[1])
    ev = L['events'].get('vis1')
    refs[i] = None if ev is None else LD.in_window(ev, WIN[0], WIN[1])
print('n_ref =', sum(0 if r is None else len(r) for r in refs.values()))

for key, arm_id, alg in ARMS:
    z = np.load(os.path.join(CACHE, '%s.npz' % key))
    nd = tp_d = tp_r = fp = fn = 0
    for i in range(1, 9):
        if refs[i] is None:
            continue
        ev = z['ex%d' % i]
        ev = ev[(ev[:, 0] >= WIN[0]) & (ev[:, 1] <= WIN[1])]
        m = SP.match_events(ev, refs[i])
        nd += m['n_det']; tp_d += m['tp_det']; tp_r += m['tp_ref']
        fp += m['fp']; fn += m['fn']
    R = tp_r / (tp_r + fn)
    P = tp_d / (tp_d + fp) if (tp_d + fp) else 0.0
    F = 2 * R * P / (R + P) if (R + P) else 0.0
    a = AUTH[arm_id]
    ok = 'OK' if (nd == a['n_det'] and abs(F - a['f1']) < 0.002) else '✗ 不符'
    print('%-14s cache n_det=%4d tp=%4d F1=%.4f | auth n_det=%4d tp=%.0f F1=%.4f  %s'
          % (alg, nd, tp_d, F, a['n_det'], a['tp'], a['f1'], ok))