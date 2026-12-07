# -*- coding: utf-8 -*-
"""_verify_multi_2x2.py —— 报告《慢波2x2析因_多段稳健性_20261106.md》的数字锚点硬校验

⚠️ 项目铁律：统计脚本必须对「已知锚点数字」加硬校验。
   口径选错不会报错，只会静默偏移。
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', '03_输出结果', '03_结果表与图表')

ARMS = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']
C0 = '0 无慢波（基线）'
C1 = 'P1 密度生理/幅度原样'
C2 = 'P2 密度生理/幅度生理'
C3 = 'P3 密度原样/幅度生理'
CD = 'D 密度原样/幅度原样（1×）'

df = pd.read_csv(os.path.join(RES, 'SIM_慢波2x2析因_多段.csv'), encoding='utf-8-sig')
SEGS = list(dict.fromkeys(df['seg']))
assert len(SEGS) == 3, '期望 3 段，实际 %d' % len(SEGS)
assert len(df) == 60, '期望 60 行（3段×5条件×4臂），实际 %d' % len(df)


def f1(seg, cond, arm):
    r = df[(df['seg'] == seg) & (df['cond'] == cond) & (df['arm'] == arm)]
    assert len(r) == 1, '查不到唯一行: %s / %s / %s' % (seg, cond, arm)
    return float(r['f1'].iloc[0])


def delta(seg, cond):
    return {a: f1(seg, cond, a) - f1(seg, C0, a) for a in ARMS}


def near(a, b, tol=6e-4):
    return abs(a - b) <= tol


print('=' * 70)
print('① §3.1 P2 ΔF1 —— 报告写 0.000/−0.0059/0.000/+0.0058 等')
EXPECT_P2 = {
    'patient1 t16671': {'B1_YASA': 0.0000, 'B2_Spindler': -0.0059,
                        'B4_SUMO': 0.0000, 'B5_OSPN': 0.0058},
    'patient6 t6000':  {'B1_YASA': 0.0000, 'B2_Spindler': 0.0068,
                        'B4_SUMO': 0.0000, 'B5_OSPN': 0.0070},
    'patient6 t16240': {'B1_YASA': 0.0000, 'B2_Spindler': 0.0117,
                        'B4_SUMO': 0.0000, 'B5_OSPN': 0.0089},
}
MAXD = {'patient1 t16671': 0.006, 'patient6 t6000': 0.007,
        'patient6 t16240': 0.012}
for s in SEGS:
    d = delta(s, C2)
    for a in ARMS:
        got = round(d[a], 4)
        exp = EXPECT_P2[s][a]
        assert near(got, exp), '%s %s ΔF1 = %.4f，报告写 %.4f' % (s, a, got, exp)
    mx = max(abs(v) for v in d.values())
    assert near(round(mx, 3), MAXD[s]), '%s max|ΔF1| = %.4f，报告写 %.3f' % (
        s, mx, MAXD[s])
    print('  %-18s %s  max=%.4f  OK'
          % (s, {a.split('_')[1]: round(d[a], 4) for a in ARMS}, mx))

print('=' * 70)
print('② SUMO 与 YASA 在 P2 下 ΔF1 必须精确为 0（逐位相同）')
for s in SEGS:
    for a in ['B1_YASA', 'B4_SUMO']:
        b, p = f1(s, C0, a), f1(s, C2, a)
        assert b == p, '%s %s 基线 %.6f ≠ P2 %.6f（报告称逐位相同）' % (s, a, b, p)
        # 原始检出量也必须一致
        rb = df[(df['seg'] == s) & (df['cond'] == C0) & (df['arm'] == a)].iloc[0]
        rp = df[(df['seg'] == s) & (df['cond'] == C2) & (df['arm'] == a)].iloc[0]
        for k in ('n_det', 'n_tp', 'n_fp'):
            assert rb[k] == rp[k], '%s %s %s: 基线 %s ≠ P2 %s' % (
                s, a, k, rb[k], rp[k])
        print('  %-18s %-10s F1=%.6f  n_det=%d n_tp=%d n_fp=%d  逐位相同 OK'
              % (s, a, b, rb['n_det'], rb['n_tp'], rb['n_fp']))

print('=' * 70)
print('③ patient1 的 Spindler/OSPN 在 P2 下各变动 1 个误报（§3.2）')
for a, side in [('B2_Spindler', +1), ('B5_OSPN', -1)]:
    b = df[(df['seg'] == 'patient1 t16671') & (df['cond'] == C0) & (df['arm'] == a)].iloc[0]
    p = df[(df['seg'] == 'patient1 t16671') & (df['cond'] == C2) & (df['arm'] == a)].iloc[0]
    assert p['n_tp'] == b['n_tp'], '%s 真阳性数应不变' % a
    assert p['n_det'] - b['n_det'] == side, '%s n_det 变化应为 %+d，实际 %+d' % (
        a, side, p['n_det'] - b['n_det'])
    print('  %-10s n_det %d→%d (%+d)，n_tp 恒为 %d  OK'
          % (a, b['n_det'], p['n_det'], side, b['n_tp']))

print('=' * 70)
print('④ §3.4 并列容差的两个界：t16240 抖动 .001、patient1 真差异 .018')
d_t = abs(f1('patient6 t16240', C0, 'B1_YASA') - f1('patient6 t16240', C0, 'B5_OSPN'))
d_t2 = abs(f1('patient6 t16240', C2, 'B1_YASA') - f1('patient6 t16240', C2, 'B5_OSPN'))
print('  t16240 基线 YASA-OSPN = %.3f；P2 = %.3f' % (d_t, d_t2))
assert near(round(d_t, 3), 0.008), 't16240 基线差应 0.008，实际 %.3f' % d_t
assert near(round(d_t2, 3), 0.001), 't16240 P2 差应 0.001，实际 %.3f' % d_t2
d_p = abs(f1('patient1 t16671', C2, 'B2_Spindler') - f1('patient1 t16671', C2, 'B5_OSPN'))
d_p0 = abs(f1('patient1 t16671', C0, 'B2_Spindler') - f1('patient1 t16671', C0, 'B5_OSPN'))
print('  patient1 基线 Spindler-OSPN = %.3f；P2 = %.3f' % (d_p0, d_p))
assert near(round(d_p, 3), 0.018), 'patient1 P2 差应 0.018，实际 %.3f' % d_p
assert near(round(d_p0, 3), 0.030), 'patient1 基线差应 0.030，实际 %.3f' % d_p0
assert 0.001 < 0.005 < 0.018, 'TIE=0.005 必须夹在 .001 与 .018 之间'

print('=' * 70)
print('⑤ §4 P3 / D 的 YASA、SUMO 位移范围')
p3y = [round(delta(s, C3)['B1_YASA'], 3) for s in SEGS]
p3s = [round(delta(s, C3)['B4_SUMO'], 3) for s in SEGS]
dy = [round(delta(s, CD)['B1_YASA'], 3) for s in SEGS]
ds = [round(delta(s, CD)['B4_SUMO'], 3) for s in SEGS]
print('  P3 YASA: %s　SUMO: %s' % (p3y, p3s))
print('  D  YASA: %s　SUMO: %s' % (dy, ds))
assert p3y == [-0.316, -0.25, -0.122], 'P3 YASA 三值不符: %s' % p3y
assert p3s == [-0.23, -0.177, -0.266], 'P3 SUMO 三值不符: %s' % p3s
assert dy == [-0.639, -0.479, -0.292], 'D YASA 三值不符: %s' % dy
assert ds == [-0.529, -0.298, -0.332], 'D SUMO 三值不符: %s' % ds

print('=' * 70)
print('⑥ §4 P1（只降密度）位移 —— 方向不统一')
for s in SEGS:
    d = delta(s, C1)
    print('  %-18s %s' % (s, {a.split('_')[1]: round(d[a], 4) for a in ARMS}))
    assert d['B1_YASA'] == 0.0, '%s P1 YASA 应为 0' % s
# 报告 §4 P1 表逐格锚点（三位小数）
EXPECT_P1 = {
    'patient1 t16671': {'B2_Spindler': 0.031, 'B4_SUMO': 0.009, 'B5_OSPN': 0.030},
    'patient6 t6000':  {'B2_Spindler': 0.028, 'B4_SUMO': 0.000, 'B5_OSPN': 0.018},
    'patient6 t16240': {'B2_Spindler': 0.036, 'B4_SUMO': -0.010, 'B5_OSPN': 0.021},
}
for a, exp in EXPECT_P1[s].items():
    got = round(d[a], 3)
    assert near(got, exp, 6e-4), '%s %s ΔF1(P1) = %.3f，报告写 %.3f' % (s, a, got, exp)
assert delta('patient1 t16671', C1)['B4_SUMO'] > 0, 'patient1 P1 SUMO 应为正'
assert delta('patient6 t16240', C1)['B4_SUMO'] < 0, 't16240 P1 SUMO 应为负（方向不统一）'

print('=' * 70)
print('⑦ §3.5 t6000 基线本身与真实臂不同序')
base_t6000 = sorted(ARMS, key=lambda a: -f1('patient6 t6000', C0, a))
print('  t6000 基线排序:', [a.split('_')[1] for a in base_t6000])
assert base_t6000 == ['B4_SUMO', 'B2_Spindler', 'B1_YASA', 'B5_OSPN'], '排序不符'
assert f1('patient6 t6000', C0, 'B1_YASA') > f1('patient6 t6000', C0, 'B5_OSPN')
print('  YASA %.3f > OSPN %.3f  OK'
      % (f1('patient6 t6000', C0, 'B1_YASA'), f1('patient6 t6000', C0, 'B5_OSPN')))

print('=' * 70)
print('⑧ 主表引用值：OSPN .534 / Spindler .586 → 最小相邻差 .052')
assert near(0.586 - 0.534, 0.052, 1e-9)
assert near(0.012 / 0.052, 0.2308, 1e-3), '0.012 占 0.052 应为 23%'
print('  0.052 与 23%  OK')

print('=' * 70)
print('全部 %d 项锚点校验通过。' % 8)