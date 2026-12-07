# -*- coding: utf-8 -*-
"""sim_sw_dense_gradient.py —— 慢波密度的**密集**剂量-反应（真实密度附近加密）

## 为什么需要它
原 `sim_sw_dose_response.py` 只有 4 档：0 / 11.7 / 23.5 / 46.9 个/min。
**最低的非零档（11.7）已是真实值（0.7）的 17 倍** —— 真实世界落在 0–17 倍这一段，
而这一段一格数据都没有。审稿人必问：「真实密度附近到底有没有影响？」

## 硬约束：严格嵌套
降密度**不能重新抽样**。若每档位置都不同，「密度效应」与「相位效应」完全混杂，
曲线不可解释（原脚本注释已明确警告）。唯一既严格嵌套又均匀铺满的做法是
按 `i % step == 0` 取子集，而这要求档位之间成**整数倍**关系。

→ 于是只能选「母集规模 N 能被多个整数整除」的种子。

## 母集选择（本脚本的核心设计）
扫种得 **N = 1344，seed = 20264683**（1344 = 2^6 × 3 × 7，能被 128 整除）。
档位取 ×2 阶梯 → 1×, 2×, 4×, 8×, 16×, 32×, 64× 真实密度，另有 0.5×。

| step | 慢波数 | 个/min | 相对真实 0.70 |
|---|---|---|---|
| 128 |  11 |  0.358 | 0.5× |
|  64 |  21 |  0.716 | **1.0×（生理锚点）** |
|  32 |  42 |  1.432 | 2.0× |
|  16 |  84 |  2.864 | 4.1× |
|   8 | 168 |  5.727 | 8.2× |
|   4 | 336 | 11.455 | 16.4× |
|   2 | 672 | 22.909 | 32.7× |
|   1 | 1344 | 45.818 | 65.5× |

## 另加一个「锚点校验」条件
原 4 档脚本用 SEED=20261105 造出 1375 个慢波（密度 46.875）。
本脚本的 1× 是 1344 个（45.818），**规模不同**（2.3% 差）。
故额外跑一条「原 1375 母集 ×1.0」作为 REF：若 REF 与新母集 step=1 的 F1 接近，
说明换母集不改变结论，新阶梯可与旧结果互相对照。

⚠️ **一处必须如实记录的事实**：`sim_edf` 里落地的 truth.json 只有 **1297** 个
`slow_osc`（用 `SG.build_trial` + SEED=20261010 生成），与剂量脚本的 1375 **不同源**。
即：剂量-反应的「1×」并**不严格等于**已发布仿真臂的条件。
本脚本不掩盖这一点，两条母集都跑、都在表里标注。

## 唯一变量
固定：背景（patient1 t=16671.5–18471.5，CZ-A1，1800 s）、
      注入纺锤（truth.json 的 55 个，参数原封不动）、
      四臂参数与匹配口径（重叠 ≥20%、一对一贪心，同 `run_sim_eval.match`）。
变化：只有慢波密度。

## 输出
  03_结果表与图表/SIM_慢波密集梯度_逐条件.csv
  03_结果表与图表/SIM_慢波密集梯度_汇总.json

用法：
    python sim_sw_dense_gradient.py                # 全跑（约 25–30 min）
    python sim_sw_dense_gradient.py --smoke        # 2 档 × 2 臂，计时用
"""
import os
import sys
import json
import time
import argparse

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)

import sim_detectors as SD                    # noqa: E402
import sim_generator as G                     # noqa: E402
import sim_sw_dose_response as DOSE           # noqa: E402  复用 load_bg/make_spindles/eval_cond/sig_stats

RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
SW_LO, SW_HI = DOSE.SW_LO, DOSE.SW_HI        # 20.0, 1780.0
DUR_MIN = (SW_HI - SW_LO) / 60.0
REAL_RATE = 0.7                               # 真实 N2 背景实测（≥40 μV 判据）

GRID_SEED = 20264683                          # ⭐ 扫种选出：N=1344（64 的整数倍）
N_EXPECT = 1344
STEPS = [128, 64, 32, 16, 8, 4, 2, 1]         # ×2 阶梯，严格嵌套
REF_SEED = DOSE.SEED                          # 原母集 1375，作锚点校验
ARMS_ALL = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']


def build_series(seed):
    """按 `slow_osc` 实参求值顺序抽随机数（A_so 在前、phi_so 在后）。

    ⚠️ 顺序错一位，后续整个随机流都会偏 —— 上一版探测脚本就是漏了 phi_so 这次抽样，
       把母集算成 1373（真值 1375）。这里与 `sim_sw_dose_response.build_slow_series`
       保持逐行一致，并在 main() 里用 assert 交叉核对。
    """
    rng = np.random.default_rng(seed)
    so_period = rng.uniform(0.9, 1.4)
    t, evs = SW_LO, []
    while t < SW_HI:
        d = so_period * rng.uniform(0.92, 1.08)
        evs.append(G.slow_osc(t, d, A_so=rng.uniform(40, 110),
                              f_so=1.0 / so_period,
                              phi_so=rng.uniform(0, 2 * np.pi)))
        t += d
    return evs


def pick_nested(evs, step):
    """严格嵌套子集：step 大者必为 step 小者的子集（均匀铺满，不是半段）。"""
    if step <= 1:
        return list(evs)
    return [e for i, e in enumerate(evs) if i % step == 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='*', default=None)
    ap.add_argument('--smoke', action='store_true', help='只跑 2 档 × 2 臂，计时')
    args = ap.parse_args()
    arms_explicit = args.arms is not None
    arms = ARMS_ALL if args.arms is None else args.arms
    steps = STEPS
    do_ref = True
    if args.smoke:
        if not arms_explicit:
            arms = ['B1_YASA', 'B5_OSPN']
        steps = [64, 1]
        do_ref = False

    print('检测臂可用性：')
    for k, v in SD.available().items():
        print('  %-14s %s' % (k, 'OK' if v is True else v))
    print()

    bg, fs = DOSE.load_bg()
    dur = len(bg) / fs
    print('背景 %s  t=%.1f–%.1f s  时长 %.0f s  fs=%.0f Hz  通道 CZ-A1'
          % (DOSE.REC, DOSE.T0, DOSE.T1, dur, fs))

    # ── 母集①：新密集梯度母集 ──
    slow_grid = build_series(GRID_SEED)
    assert len(slow_grid) == N_EXPECT, \
        '密集梯度母集规模不对：%d（期望 %d）→ 阶梯密度会整体偏移' % (len(slow_grid), N_EXPECT)
    rate_grid = len(slow_grid) / DUR_MIN
    print('密集梯度母集 %d 个（seed=%d）  1× = %.3f 个/min = %.2f× 真实'
          % (len(slow_grid), GRID_SEED, rate_grid, rate_grid / REAL_RATE))

    # ── 母集②：原母集（锚点校验）──
    slow_ref = DOSE.build_slow_series(SW_LO, SW_HI, REF_SEED)
    n_ref_full = len(slow_ref)
    assert n_ref_full == 1375, '原母集应 1375 个，实得 %d' % n_ref_full
    print('原母集（锚点）%d 个（seed=%d）  1× = %.3f 个/min = %.2f× 真实'
          % (n_ref_full, REF_SEED, n_ref_full / DUR_MIN, n_ref_full / DUR_MIN / REAL_RATE))

    sp = DOSE.make_spindles()
    ref_arr = np.array([[e['start'], e['end']] for e in sp], dtype='float64')
    sp_wave = G.render(sp, fs, dur)[0]
    print('注入纺锤 %d 个（truth.json 原参数）' % len(sp))
    print('=' * 100)

    # ── 条件表：基线 + ×2 阶梯 + 锚点 ──
    conds = [('0 无慢波（基线）', [], 0.0)]
    for s in steps:
        sw = pick_nested(slow_grid, s)
        conds.append(('G step=%-3d' % s, sw, float(len(sw)) / DUR_MIN))
    if do_ref:
        conds.append(('REF 原母集 1×', list(slow_ref), float(n_ref_full) / DUR_MIN))

    # 嵌套性硬校验：step 大者必须被 step 小者包含
    idx_sets = {s: {i for i in range(len(slow_grid)) if s <= 1 or i % s == 0} for s in steps}
    for a, b in zip(steps, steps[1:]):        # steps 为降序：a 更稀、b 更密
        assert idx_sets[a] <= idx_sets[b], '嵌套性破坏：step=%d 不是 step=%d 的子集' % (a, b)
    print('✓ 嵌套性校验通过（%d 档 ×2 阶梯严格包含）' % len(steps))
    print('✓ 密度阶梯：%s 个/min'
          % ' / '.join('%.2f' % r for _, _, r in conds if r > 0))
    print('=' * 100)

    rows = []
    meta = dict(bg_rec=DOSE.REC, t0=DOSE.T0, t1=DOSE.T1, dur_s=dur, fs=fs,
                n_spindle=len(sp), min_overlap=DOSE.MIN_OVERLAP,
                grid_seed=GRID_SEED, n_slow_grid=len(slow_grid), rate_grid_1x=rate_grid,
                ref_seed=REF_SEED, n_slow_ref=n_ref_full,
                steps=steps, real_rate_per_min=REAL_RATE,
                sw_range=[SW_LO, SW_HI])

    # MP 缓存键唯一性：全长哈希后理论不会撞，但历史上撞过一次且是静默污染
    seen_tag = {}

    for cname, sw, rate in conds:
        sw_wave = G.render(sw, fs, dur)[0] if sw else np.zeros_like(bg)
        for has_sp, tag in [(False, 'bg'), (True, 'bg+sp')]:
            x = bg + sw_wave + (sp_wave if has_sp else 0.0)
            tk = SD._cache_tag(x)
            if tk in seen_tag and seen_tag[tk] != (cname, tag):
                raise AssertionError('MP 缓存键碰撞：%r 与 %r 同为 %d'
                                     % ((cname, tag), seen_tag[tk], tk))
            seen_tag[tk] = (cname, tag)

            st = DOSE.sig_stats(x, fs)
            ref = ref_arr if has_sp else np.zeros((0, 2))
            print('\n[%-18s | %-5s] 慢波 %4d 个 = %6.3f 个/min (%5.1f× 真实)  '
                  'RMS %6.2f μV  慢波带功率 %9.1f μV²  纺锤带功率 %6.2f μV²'
                  % (cname, tag, len(sw), rate, rate / REAL_RATE if rate else 0.0,
                     st['rms'], st['sw_pow'], st['sa_pow']))
            for arm in arms:
                m, _ = DOSE.eval_cond(x, fs, ref, arm)
                m.update(dict(cond=cname, cond_kind=tag, arm=arm,
                              n_slow=len(sw), sw_per_min=rate,
                              x_real=(rate / REAL_RATE if rate else 0.0), **st))
                rows.append(m)
                if has_sp:
                    print('   %-14s n_det=%4d  TP=%3d  FP=%4d  rec=%.3f  prec=%.3f  '
                          'F1=%.3f  (%.1fs)'
                          % (arm, m['n_det'], m['n_tp'], m['n_fp'],
                             m['rec'], m['prec'], m['f1'], m['sec']))
                else:
                    print('   %-14s n_det=%4d  背景误报 %6.1f /h  (%.1fs)'
                          % (arm, m['n_det'], m['n_det'] / (dur / 3600.0), m['sec']))

    df = pd.DataFrame(rows)
    df['fa_per_h'] = np.where((df['cond_kind'] == 'bg'),
                              df['n_det'] / (dur / 3600.0), np.nan)
    os.makedirs(RES, exist_ok=True)
    suffix = '_smoke' if args.smoke else ''
    pc = os.path.join(RES, 'SIM_慢波密集梯度_逐条件%s.csv' % suffix)
    df.to_csv(pc, index=False, encoding='utf-8-sig')
    pj = os.path.join(RES, 'SIM_慢波密集梯度_汇总%s.json' % suffix)
    json.dump(dict(meta=meta, rows=rows), open(pj, 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)

    print('\n' + '=' * 100)
    print('结果 -> %s' % pc)
    print('     -> %s' % pj)

    # 即时看点：F1 随密度的走势 + 「首次偏离基线」的拐点
    piv = df[df['cond_kind'] == 'bg+sp'].pivot_table(index='cond', columns='arm', values='f1')
    base = piv.loc['0 无慢波（基线）']
    rate_of = {c: r for c, _, r in conds}
    print('\n【F1 走势】')
    for c in piv.index:
        print('  %-18s %s' % (c, '  '.join(
            '%s=%.3f(%+.3f)' % (a.split('_')[1][:6], piv.loc[c, a], piv.loc[c, a] - base[a])
            for a in arms)))
    print('\n【首次偏离基线 ≥0.02 的密度】')
    # ⚠️ 必须按密度升序扫，不能直接迭代 piv.index —— pandas 的 index 是**字典序**，
    #    'G step=1' 会排在 'G step=128' 前面，导致四臂全报成最大密度（已踩）。
    order = sorted([(rate_of[c], c) for c in piv.index if not c.startswith('0 ')], key=lambda t: t[0])
    for a in arms:
        hit = None
        for r_, c in order:
            if abs(piv.loc[c, a] - base[a]) >= 0.02:
                hit = (c, r_, piv.loc[c, a] - base[a])
                break
        if hit:
            print('  %-14s 首次 |ΔF1|≥0.02 @ %.3f 个/min (%.1f× 真实)  ΔF1=%+.3f'
                  % (a, hit[1], hit[1] / REAL_RATE, hit[2]))
        else:
            print('  %-14s 全部档位 |ΔF1| < 0.02' % a)


if __name__ == '__main__':
    main()
