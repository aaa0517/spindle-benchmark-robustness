# -*- coding: utf-8 -*-
"""_verify_dense_gradient.py —— 密集梯度报告的数字锚点硬校验

## 为什么必须写这个
本项目已三次因「口径选错不报错、只静默偏移」而把错数字写进报告
（P3 YASA −0.317 实为 −0.316；标题写 0/3 实为 2/3；母集 1375 实为 1297/1373）。
因此凡是报告要引用的数字，一律在此断言，跑通才可写入。

## 校验的锚点
① 基线四臂 F1
② 生理密度（0.716）四臂 F1 与 ΔF1
③ 最高档（45.818）与 REF（46.875）四臂 F1
④ 四臂「首次 |ΔF1| ≥ 0.02」的密度（按升序扫，不是字典序）
⑤ Spindler 峰值位置与峰值 F1；OSPN 误报最低点
⑥ YASA 的 log-线性斜率（每十倍密度下降多少）
⑦ 三条母集的排序一致性与跨母集极差

用法：python _verify_dense_gradient.py
"""
import os
import json

import numpy as np
import pandas as pd

RES = r'../03_输出结果/03_结果表与图表'
ARMS = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']
CN = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler', 'B4_SUMO': 'SUMO', 'B5_OSPN': 'OSPN'}
BASE = '0 无慢波（基线）'
REAL = 0.7
TOL = 0.02

d = pd.read_csv(os.path.join(RES, 'SIM_慢波密集梯度_逐条件.csv'), encoding='utf-8-sig')
sp = d[d.cond_kind == 'bg+sp']
gb = d[d.cond_kind == 'bg']
base = sp[sp.cond == BASE].set_index('arm')['f1']
fa0 = gb[gb.cond == BASE].set_index('arm')['fa_per_h']

g = sp[(sp.cond != BASE) & (~sp.cond.str.startswith('REF'))]
piv = g.pivot_table(index='sw_per_min', columns='arm', values='f1').sort_index()
pivb = gb[(gb.cond != BASE) & (~gb.cond.str.startswith('REF'))].pivot_table(
    index='sw_per_min', columns='arm', values='fa_per_h').sort_index()


def near(df, x, tol=2e-3):
    """按最近邻取行 —— 密度是 21/29.3333 这类循环小数，不能直接 .loc[0.716]（已踩 KeyError）。"""
    i = int(np.argmin(np.abs(df.index.values - x)))
    assert abs(df.index.values[i] - x) < tol, '最近邻 %.6f 与目标 %.4f 差太远' \
        % (df.index.values[i], x)
    return df.iloc[i]

print('=' * 88)
print('【① 基线 F1】')
exp = {'B1_YASA': 0.675, 'B2_Spindler': 0.797, 'B4_SUMO': 0.935, 'B5_OSPN': 0.767}
for a in ARMS:
    assert abs(base[a] - exp[a]) < 5e-4, '%s 基线漂移：%.4f ≠ %.4f' % (a, base[a], exp[a])
    print('  %-6s %.4f  ✓' % (CN[a], base[a]))

print()
print('【② 真实密度档 0.716 个/min（1.0×）】')
r1 = 0.716
exp1 = {'B1_YASA': 0.642, 'B2_Spindler': 0.809, 'B4_SUMO': 0.943, 'B5_OSPN': 0.773}
for a in ARMS:
    v = float(near(piv, r1)[a])
    dv = v - base[a]
    assert abs(v - exp1[a]) < 5e-4, '%s@1x 漂移：%.4f ≠ %.4f' % (a, v, exp1[a])
    print('  %-6s %.4f   Δ=%+.4f' % (CN[a], v, dv))

print()
print('【③ 最高档 45.818 与 REF 46.875】')
top = piv.loc[piv.index.max()]
assert abs(piv.index.max() - 45.818) < 1e-3, '最高档密度不符：%.4f' % piv.index.max()
expt = {'B1_YASA': 0.103, 'B2_Spindler': 0.830, 'B4_SUMO': 0.514, 'B5_OSPN': 0.736}
ref = sp[sp.cond.str.startswith('REF')].set_index('arm')
expr = {'B1_YASA': 0.036, 'B2_Spindler': 0.804, 'B4_SUMO': 0.406, 'B5_OSPN': 0.740}
for a in ARMS:
    assert abs(top[a] - expt[a]) < 5e-4, '%s@top 漂移：%.4f' % (a, top[a])
    assert abs(ref.loc[a, 'f1'] - expr[a]) < 5e-4, '%s@REF 漂移：%.4f' % (a, ref.loc[a, 'f1'])
    print('  %-6s 最高档 %.4f (Δ=%+.4f)   REF %.4f (Δ=%+.4f)   两者差 %+.4f'
          % (CN[a], top[a], top[a] - base[a], ref.loc[a, 'f1'],
             ref.loc[a, 'f1'] - base[a], top[a] - ref.loc[a, 'f1']))

print()
print('【④ 首次 |ΔF1| ≥ 0.02（按密度升序）】')
exp4 = {'B1_YASA': 0.716, 'B2_Spindler': 1.432, 'B4_SUMO': 2.864, 'B5_OSPN': 5.727}
for a in ARMS:
    hit = next((r for r in piv.index if abs(piv.loc[r, a] - base[a]) >= TOL), None)
    assert hit is not None and abs(hit - exp4[a]) < 1e-3, \
        '%s 拐点漂移：%s ≠ %.3f' % (a, hit, exp4[a])
    print('  %-6s @ %.3f 个/min = %.1f× 真实   Δ=%+.4f'
          % (CN[a], hit, hit / REAL, near(piv, hit)[a] - base[a]))

print()
print('【⑤ Spindler 峰值 / OSPN 误报最低点】')
yS = piv['B2_Spindler'].values
jS = int(np.argmax(yS))
assert abs(yS[jS] - 0.925) < 5e-4 and abs(piv.index[jS] - 11.455) < 1e-3, \
    'Spindler 峰值漂移：%.4f @ %.3f' % (yS[jS], piv.index[jS])
print('  Spindler 峰值 F1 %.4f @ %.3f 个/min (%.1f×)  Δ=%+.4f'
      % (yS[jS], piv.index[jS], piv.index[jS] / REAL, yS[jS] - base['B2_Spindler']))
yO = pivb['B5_OSPN'].values
jO = int(np.argmin(yO))
assert abs(yO[jO] - 32.0) < 1e-6 and abs(pivb.index[jO] - 22.909) < 1e-3, \
    'OSPN 误报最低点漂移：%.1f @ %.3f' % (yO[jO], pivb.index[jO])
print('  OSPN 误报最低 %.1f/h @ %.3f 个/min，末档回升至 %.1f/h'
      % (yO[jO], pivb.index[jO], yO[-1]))
print('  Spindler 误报 %.1f/h → %.1f/h（起点 → 最高档）'
      % (fa0['B2_Spindler'], pivb['B2_Spindler'].iloc[-1]))

print()
print('【⑥ YASA 的 log-线性斜率】')
x = piv.index.values
v = (piv['B1_YASA'] - base['B1_YASA']).values
k = np.polyfit(np.log10(x), v, 1)
pred = np.polyval(k, np.log10(x))
r2 = 1 - np.sum((v - pred) ** 2) / np.sum((v - v.mean()) ** 2)
print('  平均斜率 ΔF1 = %.3f × log10(密度) + %.3f   R²=%.4f'
      % (k[0], k[1], r2))
print('  从 %.2f 到 %.2f 共 %.2f 个十倍程' % (x[0], x[-1], np.log10(x[-1] / x[0])))
# ⚠️ R² 只有 0.92 → **不得**称「log-线性」。只能报「全程单调下降 + 平均每十倍程 −0.27」
assert r2 < 0.97, 'R²=%.3f 已足够高，可改称 log-线性；请复核本断言的措辞' % r2
print('  → R²=%.3f 不足以称 log-线性：报告只写「全程单调下降」，斜率仅作平均量级' % r2)
# 单调性必须硬保证（这才是真正要断言的）
dv = np.diff(v)
assert np.all(dv < 0), 'YASA 并非严格单调下降：%s' % np.round(dv, 4)

print()
print('【⑦ 三母集一致性】')
lg = pd.read_csv(os.path.join(RES, 'SIM_母集谱系一致性.csv'), encoding='utf-8-sig')
lp = lg[lg.cond_kind == 'bg+sp'].pivot_table(index='series', columns='arm', values='f1')
rng_ = lp[ARMS].max() - lp[ARMS].min()
orders = {s: tuple(sorted(ARMS, key=lambda a: -lp.loc[s, a])) for s in lp.index}
assert len(set(orders.values())) == 1, '三母集排序不一致：%s' % orders
print('  三母集排序 = %s（一致 ✓）' % ' > '.join(CN[a] for a in orders[list(orders)[0]]))
for a in ARMS:
    print('  %-6s 跨母集极差 %.4f' % (CN[a], rng_[a]))
assert abs(rng_['B4_SUMO'] - 0.108) < 1e-3, 'SUMO 极差漂移：%.4f' % rng_['B4_SUMO']

print()
print('【⑧ 报告引用：1× 处 YASA 少检出几个纺锤】')
nb = float(sp[(sp.cond == BASE) & (sp.arm == 'B1_YASA')]['n_det'].iloc[0])
n1 = float(sp[(np.abs(sp.sw_per_min - 0.716) < 5e-3) & (sp.arm == 'B1_YASA')
              & (sp.cond != BASE)]['n_det'].iloc[0])
print('  基线 n_det=%.0f → 1× n_det=%.0f，少 %.0f 个（参考共 55 个）' % (nb, n1, nb - n1))
assert nb - n1 == 2, '报告写「少检出 2 个」与实测不符：%.0f' % (nb - n1)

print()
print('【⑨ 报告引用：1× 处除 YASA 外三臂 |ΔF1| 上限】')
rest = max(abs(near(piv, 0.716)[a] - base[a]) for a in ARMS if a != 'B1_YASA')
print('  除 YASA 外最大 |ΔF1| = %.4f' % rest)
assert abs(rest - 0.0122) < 5e-4, '与报告写的上限不符：%.4f' % rest
if rest > 0.012:
    print('  ⚠️ 报告写「≤0.012」不成立（实测 %.4f）→ 必须改成 ≤0.013' % rest)

print()
print('【⑩ 报告引用：REF 是否精确复现剂量-反应的 1× 端点】')
dose = pd.read_csv(os.path.join(RES, 'SIM_慢波剂量反应_逐条件.csv'), encoding='utf-8-sig')
d1 = dose[(np.abs(dose.density - 1.0) < 1e-9) & (dose.cond == 'bg+sp')].set_index('arm')
for a in ARMS:
    assert abs(d1.loc[a, 'f1'] - ref.loc[a, 'f1']) < 5e-4, \
        '%s REF 与剂量 1× 不一致：%.4f vs %.4f' % (a, ref.loc[a, 'f1'], d1.loc[a, 'f1'])
    print('  %-6s REF %.4f = 剂量 1× %.4f  ✓' % (CN[a], ref.loc[a, 'f1'], d1.loc[a, 'f1']))

print()
print('【⑪ 报告引用：Spindler 峰值与 8.2× 处的 ΔF1】')
assert abs((near(piv, 5.727)['B2_Spindler'] - base['B2_Spindler']) - 0.1148) < 5e-4
print('  8.2× 处 Spindler Δ=%+.4f（报告写 +0.115）'
      % (near(piv, 5.727)['B2_Spindler'] - base['B2_Spindler']))

print()
print('=' * 88)
print('全部锚点校验通过 ✓')
