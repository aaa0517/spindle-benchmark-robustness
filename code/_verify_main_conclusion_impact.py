# -*- coding: utf-8 -*-
"""
主结论受影响面核对（2026-11-06）

背景：安静梯度实验（GRID 母集）完成后，需回答「这些新发现有没有动摇主结论」。
本脚本把「主结论」拆成 6 条可核对的断言，逐条用已落盘产物验证，并写出影响面表。

主结论（待核对）
  M1 真实臂主表排序 = SUMO > Spindler > OSPN > YASA，相邻最小差 0.052
  M2 已发布仿真臂把 Spindler 排第一（≠ 真实臂第一）
  M3 「仿真臂与真实臂不同序」在三套独立母集上都成立
  M4 名次翻转阈值存在且位于生成器实际密度之下（生成器在危险区）
  M5 修正到生理参数后排序恢复（2×2 P2）
  M6 低密度处的偏离量级 < 真实臂相邻最小差

用法：python _verify_main_conclusion_impact.py
产出：../03_输出结果/03_结果表与图表/DECIDE_主结论影响面核对.csv
"""
import os
import json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')

ARMS = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']
CN = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler',
      'B4_SUMO': 'SUMO', 'B5_OSPN': 'OpenSpindleNet'}

# 真实臂主表（DREAMS，8 段 / 8 人，pooled，τ=0.5；全时段口径 YASA=N1N2N3 其余=all）
REAL_F1 = {'B4_SUMO': 0.654, 'B2_Spindler': 0.586,
           'B5_OSPN': 0.534, 'B1_YASA': 0.384}
REAL_ORDER = ['B4_SUMO', 'B2_Spindler', 'B5_OSPN', 'B1_YASA']
GAP_MIN = REAL_F1['B2_Spindler'] - REAL_F1['B5_OSPN']   # 0.052

ZERO = '0 无慢波（基线）'
P1 = 'P1 密度生理/幅度原样'
P2 = 'P2 密度生理/幅度生理'


def near(df, x, tol=2e-3):
    """按最近邻取行 —— 密度是 21/29.3333 这类循环小数，
    直接 .loc[0.716] 会 KeyError（本项目已踩两次）。"""
    i = int(np.argmin(np.abs(df.index.values - x)))
    assert abs(df.index.values[i] - x) < tol, \
        '最近邻 %.6f 与目标 %.4f 差太远' % (df.index.values[i], x)
    return df.iloc[i]


def order_of(f1d):
    return sorted(ARMS, key=lambda a: -f1d[a])


def main():
    rows = []

    def rec(mid, claim, verdict, note):
        rows.append(dict(id=mid, claim=claim, verdict=verdict, note=note))

    print('=' * 92)
    print('主结论受影响面核对 （2026-11-06 安静梯度实验后）')
    print('=' * 92)

    # ── M1 真实臂主表 ────────────────────────────────────────────────
    assert order_of(REAL_F1) == REAL_ORDER
    assert abs(GAP_MIN - 0.052) < 5e-4, '相邻最小差应为 0.052，实为 %.4f' % GAP_MIN
    print('\n[M1] 真实臂主表  %s' % ' > '.join(
        '%s %.3f' % (CN[a], REAL_F1[a]) for a in REAL_ORDER))
    print('     相邻最小差 %.3f —— 本次所有实验均为仿真臂，未触及此表' % GAP_MIN)
    rec('M1', '真实臂主表排序与相邻最小差',
        '未受影响', '全部新实验都在仿真臂，真实臂数据与口径未变')

    # ── M2 已发布仿真臂：Spindler 第一 ───────────────────────────────
    PUB_F1 = {'B2_Spindler': 0.818, 'B4_SUMO': 0.740,
              'B5_OSPN': 0.536, 'B1_YASA': 0.178}
    assert order_of(PUB_F1)[0] == 'B2_Spindler'
    assert order_of(PUB_F1) != REAL_ORDER
    print('\n[M2] 已发布仿真臂  %s' % ' > '.join(
        '%s %.3f' % (CN[a], PUB_F1[a]) for a in order_of(PUB_F1)))
    print('     第一名为 Spindler，真实臂为 SUMO → 不同序')
    rec('M2', '已发布仿真臂把 Spindler 排第一', '未受影响',
        '7 段池化结果不在本次实验范围内')

    # ── M3 三套独立母集都复现「不同序」 ──────────────────────────────
    lin = pd.read_csv(os.path.join(RES, 'SIM_母集谱系一致性.csv'), encoding='utf-8-sig')
    lin = lin[lin.cond_kind == 'bg+sp']
    # ⚠️ series 列的值是「PUB 已发布仿真臂」这类组合串，不是裸代号 → 用前缀匹配
    assert lin.series.str.split().str[0].nunique() == 3, \
        'series 应含三条谱系，实为 %s' % list(lin.series.unique())
    SERIES = ['PUB', 'DOSE', 'GRID']
    print('\n[M3] 三套母集（同背景同纺锤，只换慢波序列）')
    m3_orders = {}
    for ser in SERIES:
        s = lin[lin.series.str.startswith(ser + ' ')]
        assert len(s) == 4, '%s 应有 4 臂，实为 %d' % (ser, len(s))
        f1d = dict(zip(s.arm, s.f1.astype(float)))
        o = order_of(f1d)
        m3_orders[ser] = o
        print('     %-5s n_slow=%4d  %.3f 个/min  %s  %s'
              % (ser, int(s.n_slow.iloc[0]), float(s.sw_per_min.iloc[0]),
                 ' > '.join(CN[a] for a in o),
                 '不同序 ✗' if o != REAL_ORDER else '同序 ✓'))
        assert o[0] == 'B2_Spindler', '%s 的第一名应为 Spindler' % ser
        assert o != REAL_ORDER, '%s 竟与真实臂同序' % ser
    assert len({tuple(o) for o in m3_orders.values()}) == 1, \
        '三套母集排序不一致：%s' % m3_orders
    f1_spread = {}
    for a in ARMS:
        v = [float(lin[lin.series.str.startswith(t + ' ') & (lin.arm == a)].f1.iloc[0])
             for t in SERIES]
        f1_spread[CN[a]] = max(v) - min(v)
    print('     排序三套全同；绝对值极差：' +
          '  '.join('%s %.3f' % (k, v) for k, v in f1_spread.items()))
    assert abs(f1_spread['SUMO'] - 0.108) < 5e-4, \
        'SUMO 极差应为 0.108，实为 %.4f' % f1_spread['SUMO']
    rec('M3', '「仿真臂与真实臂不同序」跨母集稳健', '被加强',
        '三套独立母集排序全同；绝对值极差 SUMO 达 0.108 → 只可报排序不可报数值')

    # ── M3b 「错成第几名」依赖池化 ──────────────────────────────────
    sumo_pub = order_of(PUB_F1).index('B4_SUMO') + 1
    sumo_single = m3_orders['PUB'].index('B4_SUMO') + 1
    print('\n[M3b] SUMO 在仿真臂的位次：已发布 7 段池化=第%d，单段核对=第%d'
          % (sumo_pub, sumo_single))
    assert sumo_pub == 2 and sumo_single == 3
    print('      → 只有「Spindler 仿真第一 / SUMO 真实第一」是稳定事实；具体位次不可写')
    rec('M3b', '「仿真臂把 SUMO 错排到第几名」', '需收窄表述',
        '7 段池化第 2、单段第 3；只可写「Spindler 仿真第一」与「不同序」')

    # ── M4 翻转阈值 vs 生成器实际密度 ───────────────────────────────
    dg = pd.read_csv(os.path.join(RES, 'SIM_慢波密集梯度_逐条件.csv'), encoding='utf-8-sig')
    sp = dg[dg.cond_kind == 'bg+sp']
    piv = sp.pivot_table(index='sw_per_min', columns='arm', values='f1').sort_index()
    print('\n[M4] 逐档排序（按密度升序）')
    first_flip = None
    for r in piv.index:
        f1d = {a: float(piv.loc[r, a]) for a in ARMS}
        o = order_of(f1d)
        same = o == REAL_ORDER
        if not same and first_flip is None:
            first_flip = r
        print('     %7.3f 个/min (%5.1f×)  %-46s %s'
              % (r, r / 0.7, ' > '.join(CN[a] for a in o), '同序' if same else '不同 ✗'))
    assert first_flip is not None and abs(first_flip - 5.727) < 5e-3, \
        '首次翻转应在 5.727 个/min，实为 %s' % first_flip
    print('     → 首次翻转 %.3f 个/min = %.1f× 真实；生成器实际 44.2–63.4 个/min = 63–90×'
          % (first_flip, first_flip / 0.7))
    rec('M4', '翻转阈值 %.1f× 且生成器在危险区' % (first_flip / 0.7), '被加强',
        '原为「68 倍太夸张」的定性说法，现为可复用定量判据')

    # ── M5 修正后排序恢复 ────────────────────────────────────────────
    # ⚠️ 口径核准（2026-11-06 复核，推翻旧表述）：
    #   「与真实臂同序」2/3（patient1、t16240）
    #   「与自身基线同序」严格 2/3（patient1、t6000）、容差 2/3（同样如此）
    #   → **不存在「3/3 与自身基线同序」**。旧报告曾如此写，是把
    #     order_tied 的「两臂是否并列」误当成「排序未变」；实际上
    #     t16240 的 YASA/OSPN 基线档位为 3/4、P2 为 3/3，序列不同。
    #   真正 3/3 的只有「前两名」（SUMO 第1、Spindler 第2，三段全同）。
    TIE = 0.005

    def order_tied(f1d, tie=TIE):
        srt = sorted(ARMS, key=lambda a: -f1d[a])
        out, rank, anchor = {}, 1, f1d[srt[0]]
        for a in srt:
            if (anchor - f1d[a]) >= tie:
                rank += 1
                anchor = f1d[a]
            out[a] = rank
        return out

    gd2 = pd.read_csv(os.path.join(RES, 'SIM_慢波2x2析因_多段.csv'), encoding='utf-8-sig')
    print('\n[M5] 2×2 P2 双生理：三段排序（严格 / 容差 %.3f）' % TIE)
    n_real, n_base_strict, n_base_tied, n_top2 = 0, 0, 0, 0
    for seg in dict.fromkeys(gd2.seg):
        s = gd2[(gd2.seg == seg) & (gd2.cond == P2)]
        b = gd2[(gd2.seg == seg) & (gd2.cond == ZERO)]
        assert len(s) == 4 and len(b) == 4
        fs = dict(zip(s.arm, s.f1.astype(float)))
        fb = dict(zip(b.arm, b.f1.astype(float)))
        o, ob = order_of(fs), order_of(fb)
        same_real = o == REAL_ORDER
        same_base = o == ob
        t_s, t_b = order_tied(fs), order_tied(fb)
        same_base_tied = all(t_s[a] == t_b[a] for a in ARMS)
        top2 = o[:2] == REAL_ORDER[:2] == ob[:2]
        n_real += same_real
        n_base_strict += same_base
        n_base_tied += same_base_tied
        n_top2 += top2
        print('     %-18s %-46s 真实臂:%s 自身基线:%s(容差%s) 前两名:%s'
              % (seg, ' > '.join(CN[a] for a in o),
                 '✓' if same_real else '✗',
                 '✓' if same_base else '✗',
                 '✓' if same_base_tied else '✗',
                 '✓' if top2 else '✗'))
    print('     合计：与真实臂同序 %d/3；与自身基线 严格 %d/3、容差 %d/3；前两名 %d/3'
          % (n_real, n_base_strict, n_base_tied, n_top2))
    assert n_real == 2, '与真实臂同序应为 2/3，实为 %d/3' % n_real
    assert n_base_strict == 2, '与自身基线严格同序应为 2/3，实为 %d/3' % n_base_strict
    assert n_base_tied == 2, ('容差口径也应为 2/3（t16240 的 YASA/OSPN 档位序列'
                              '1×3/4 vs 2×3/3 不同），实为 %d/3' % n_base_tied)
    assert n_top2 == 3, '前两名应 3/3 稳定，实为 %d/3' % n_top2
    print('     → 主命题：前两名 3/3 稳定；完整四位两个参照系各 2/3（两处例外成因不同）')
    rec('M5', '修正到生理参数后排序恢复', '未受影响（旧表述有错，已纠正）',
        '前两名 3/3；与真实臂 2/3、与自身基线 2/3；旧报告「3/3 与基线同序」为错')

    # ── M6 低密度偏离量级 & 位置敏感性 ──────────────────────────────
    print('\n[M6] 低密度处偏离：位置敏感性核对（同一背景，只换慢波序列）')
    base_dg = sp[sp.cond == ZERO]
    assert len(base_dg) == 4
    g1 = sp[(np.abs(sp.sw_per_min - 0.716) < 5e-3) & (sp.cond != ZERO)]
    assert len(g1) == 4
    p1 = gd2[(gd2.seg == 'patient1 t16671') & (gd2.cond == P1)]
    assert len(p1) == 4
    b2 = gd2[(gd2.seg == 'patient1 t16671') & (gd2.cond == ZERO)]
    assert len(b2) == 4

    # 基线必须逐位相同，否则「只换慢波序列」的前提不成立
    for a in ARMS:
        vb = float(base_dg[base_dg.arm == a].f1.iloc[0])
        v2 = float(b2[b2.arm == a].f1.iloc[0])
        assert abs(vb - v2) < 1e-9, '%s 两实验基线不等：%.6f vs %.6f' % (CN[a], vb, v2)
    print('     基线四臂逐位相同（YASA .675 / Spindler .797 / SUMO .935 / OSPN .767）✓')

    delta_tbl = {}
    print('     %-14s %8s %8s | %8s %8s' % ('臂', '梯度1×(21)', '2×2 P1(22)', 'Δn_det1', 'Δn_det2'))
    for a in ARMS:
        x1 = g1[g1.arm == a].iloc[0]
        y1 = p1[p1.arm == a].iloc[0]
        d1 = float(x1.f1) - float(base_dg[base_dg.arm == a].f1.iloc[0])
        d2 = float(y1.f1) - float(b2[b2.arm == a].f1.iloc[0])
        delta_tbl[CN[a]] = (round(d1, 4), round(d2, 4))
        print('     %-14s %+8.3f %+8.3f | %+8.0f %+8.0f'
              % (CN[a], d1, d2,
                 float(x1.n_det) - float(base_dg[base_dg.arm == a].n_det.iloc[0]),
                 float(y1.n_det) - float(b2[b2.arm == a].n_det.iloc[0])))
    # YASA 是唯一在两次抽样间显著摆动的臂
    assert abs(delta_tbl['YASA'][0] - (-0.033)) < 5e-4
    assert abs(delta_tbl['YASA'][1]) < 1e-9
    assert abs(delta_tbl['SUMO'][0] - delta_tbl['SUMO'][1]) < 5e-4
    max_low = max(abs(v[0]) for v in delta_tbl.values())
    print('     1× 档最大 |ΔF1| = %.3f（YASA），仅为真实臂相邻最小差 %.3f 的 %.0f%%'
          % (max_low, GAP_MIN, 100 * max_low / GAP_MIN))
    assert max_low < GAP_MIN
    print('     ⚠️ YASA 在两次独立抽样间从 −0.033 摆到 0.000 → 位置敏感的偶然漏检，非系统偏差')
    rec('M6', '低密度偏离量级 < 相邻最小差', '需补边界',
        'YASA 1× 处 −0.033 与 2×2 P1 的 0.000 摆动 → 只可写「≤0.033 且位置敏感」')

    # ── 写出影响面表 ────────────────────────────────────────────────
    out = pd.DataFrame(rows)
    p = os.path.join(RES, 'DECIDE_主结论影响面核对.csv')
    out.to_csv(p, index=False, encoding='utf-8-sig')
    print('\n' + '=' * 92)
    print(out.to_string(index=False))
    print('\n影响面表 -> %s' % p)
    print('\n结论：主结论未被动摇；2 条需收窄表述（M3b、M6），2 条被加强（M3、M4），2 条未受影响（M1、M5）')


if __name__ == '__main__':
    main()
