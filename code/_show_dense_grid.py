# -*- coding: utf-8 -*-
"""临时查看：把密集梯度按密度升序整理成表，并算拐点（不写产物）。"""
import os
import numpy as np
import pandas as pd

RES = r'../03_输出结果/03_结果表与图表'
d = pd.read_csv(os.path.join(RES, 'SIM_慢波密集梯度_逐条件.csv'), encoding='utf-8-sig')
ARMS = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']
CN = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler', 'B4_SUMO': 'SUMO', 'B5_OSPN': 'OSPN'}
BASE = '0 无慢波（基线）'
REAL = 0.7

sp = d[d.cond_kind == 'bg+sp'].copy()
base = sp[sp.cond == BASE].set_index('arm')['f1']

# 按密度排序（排除基线；REF 单独看）
g = sp[(sp.cond != BASE) & (~sp.cond.str.startswith('REF'))].copy()
piv = g.pivot_table(index='sw_per_min', columns='arm', values='f1').sort_index()

print('=== F1（按密度升序）===')
hdr = '%8s %7s  ' % ('个/min', '×真实') + '  '.join('%8s' % CN[a] for a in ARMS)
print(hdr)
print('-' * len(hdr))
print('%8s %7s  ' % ('0', '0.0') + '  '.join('%8.3f' % base[a] for a in ARMS))
for r, row in piv.iterrows():
    print('%8.3f %7.1f  ' % (r, r / REAL) + '  '.join('%8.3f' % row[a] for a in ARMS))

print()
print('=== ΔF1（相对无慢波基线）===')
print(hdr)
print('-' * len(hdr))
for r, row in piv.iterrows():
    cells = []
    for a in ARMS:
        v = row[a] - base[a]
        cells.append('%+8.3f' % v)
    print('%8.3f %7.1f  ' % (r, r / REAL) + '  '.join(cells))

print()
print('=== 拐点：首次 |ΔF1| ≥ 0.02（按密度升序扫）===')
for a in ARMS:
    hit = None
    for r, row in piv.iterrows():
        if abs(row[a] - base[a]) >= 0.02:
            hit = (r, r / REAL, row[a] - base[a])
            break
    print('  %-10s %s' % (CN[a], '首次 @ %.3f 个/min (%.1f×)  Δ=%+.3f'
                          % hit if hit else '全部档位 < 0.02'))

print()
print('=== 幅度轴：本次实验幅度固定为生成器原样，密度是唯一变量 ===')
print('  sw_pow（慢波带功率）从 %.1f 到 %.1f μV²，随密度单调增'
      % (piv.index.map(lambda r: d[(d.cond_kind == 'bg+sp') & (d.sw_per_min == r)]
                       ['sw_pow'].iloc[0]).min(),
         piv.index.map(lambda r: d[(d.cond_kind == 'bg+sp') & (d.sw_per_min == r)]
                       ['sw_pow'].iloc[0]).max()))

print()
print('=== 纯背景误报率（个/h）===')
gb = d[d.cond_kind == 'bg']
pivb = gb[gb.cond != BASE].pivot_table(index='sw_per_min', columns='arm', values='fa_per_h').sort_index()
fa0 = gb[gb.cond == BASE].set_index('arm')['fa_per_h']
print(hdr)
print('-' * len(hdr))
print('%8s %7s  ' % ('0', '0.0') + '  '.join('%8.1f' % fa0[a] for a in ARMS))
for r, row in pivb.iterrows():
    print('%8.3f %7.1f  ' % (r, r / REAL) + '  '.join('%8.1f' % row[a] for a in ARMS))

print()
print('=== REF 锚点（原 1375 母集，46.875 个/min）vs 阶梯最高档（1344，45.818）===')
ref = sp[sp.cond.str.startswith('REF')].set_index('arm')
top = piv.loc[piv.index.max()]
for a in ARMS:
    print('  %-10s REF %.3f   最高档 %.3f   差 %+.3f'
          % (CN[a], ref.loc[a, 'f1'], top[a], top[a] - ref.loc[a, 'f1']))
