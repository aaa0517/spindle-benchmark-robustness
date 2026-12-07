# -*- coding: utf-8 -*-
"""_verify_lineage_1297.py —— 核对「两条慢波母集」是否给同一结论

## 为什么必须查
项目里存在两条互不相干的慢波母集：

| 母集 | 来源 | 个数 | 密度 | 用在哪 |
|---|---|---|---|---|
| **已发布仿真臂** | `SG.build_trial` + SEED=20261010 → `sim_edf/*_truth.json` | **1297** | 44.2 个/min | 三版本对照、生理版修正（build_sim_edf_physio） |
| **机制实验** | `sim_sw_dose_response.build_slow_series` + SEED=20261105 | **1375** | 46.9 个/min | 剂量-反应、2×2 析因（单段 + 多段） |
| **密集梯度** | `build_series` + SEED=20264683 | **1344** | 45.8 个/min | sim_sw_dense_gradient.py |

密度只差 4–6%，量级相同。但**实现不同**，所以：
① 机制实验的「1×」并不严格等于已发布仿真臂的条件；
② 论文里若把「1×」写成「原仿真条件」，属于不实表述。

## 本脚本做什么
在同一背景（patient1 t16671，CZ-A1）、同一批纺锤（55 个）、同一口径下，
分别用三条母集各自的 1× 跑四臂，比较 F1 是否一致：
   若三者结论一致（排序相同、ΔF1 小）→ 说明换母集不改变结论，只需在方法里如实标注；
   若不一致 → 说明「1×」这个锚点本身不成立，机制实验的剂量轴要重标。

## 输出
  03_结果表与图表/SIM_母集谱系一致性.csv
  03_结果表与图表/SIM_母集谱系一致性_汇总.json
"""
import os
import sys
import json

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)

import sim_detectors as SD              # noqa: E402
import sim_generator as G               # noqa: E402
import sim_sw_dose_response as DOSE     # noqa: E402
import sim_sw_dense_gradient as DG      # noqa: E402

RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
TRUTH = DOSE.TRUTH
SW_LO, SW_HI = DOSE.SW_LO, DOSE.SW_HI
DUR_MIN = (SW_HI - SW_LO) / 60.0
REAL_RATE = 0.7
ARMS = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']


def series_from_truth():
    """已发布仿真臂的真实慢波：直接读 truth.json 的 slow_osc。"""
    d = json.load(open(TRUTH, encoding='utf-8'))
    evs = d if isinstance(d, list) else d.get('events', [])
    out = []
    for e in evs:
        if e.get('kind') != 'slow_osc':
            continue
        out.append(G.slow_osc(float(e['start']), float(e['dur']),
                              A_so=float(e['A']), f_so=float(e['f0']),
                              phi_so=float(e.get('phi', 0.0))))
    return out


def main():
    bg, fs = DOSE.load_bg()
    dur = len(bg) / fs
    sp = DOSE.make_spindles()
    ref_arr = np.array([[e['start'], e['end']] for e in sp], dtype='float64')
    sp_wave = G.render(sp, fs, dur)[0]

    s_1297 = series_from_truth()
    s_1375 = DOSE.build_slow_series(SW_LO, SW_HI, DOSE.SEED)
    s_1344 = DG.build_series(DG.GRID_SEED)

    sets = [('PUB 已发布仿真臂', s_1297),
            ('DOSE 剂量/2x2', s_1375),
            ('GRID 密集梯度', s_1344)]

    print('背景 %s t=%.1f–%.1f  %.0f s  fs=%.0f  纺锤 %d 个'
          % (DOSE.REC, DOSE.T0, DOSE.T1, dur, fs, len(sp)))
    print('=' * 92)
    for nm, s in sets:
        r = len(s) / DUR_MIN
        print('%-18s %4d 个  %6.3f 个/min  (%.2f× 真实)  幅度均值 %.1f μV'
              % (nm, len(s), r, r / REAL_RATE, np.mean([e['A'] for e in s])))
    print('=' * 92)

    rows = []
    for nm, s in sets:
        sw_wave = G.render(s, fs, dur)[0]
        for has_sp, tag in [(False, 'bg'), (True, 'bg+sp')]:
            x = bg + sw_wave + (sp_wave if has_sp else 0.0)
            st = DOSE.sig_stats(x, fs)
            ref = ref_arr if has_sp else np.zeros((0, 2))
            print('\n[%-18s | %-5s] RMS %6.2f μV  慢波带功率 %8.1f μV²'
                  % (nm, tag, st['rms'], st['sw_pow']))
            for arm in ARMS:
                m, _ = DOSE.eval_cond(x, fs, ref, arm)
                m.update(dict(series=nm, cond_kind=tag, arm=arm,
                              n_slow=len(s), sw_per_min=len(s) / DUR_MIN, **st))
                rows.append(m)
                if has_sp:
                    print('   %-14s n_det=%4d TP=%3d FP=%4d rec=%.3f prec=%.3f F1=%.3f'
                          % (arm, m['n_det'], m['n_tp'], m['n_fp'], m['rec'], m['prec'], m['f1']))
                else:
                    print('   %-14s n_det=%4d  误报 %6.1f /h'
                          % (arm, m['n_det'], m['n_det'] / (dur / 3600.0)))

    df = pd.DataFrame(rows)
    os.makedirs(RES, exist_ok=True)
    pc = os.path.join(RES, 'SIM_母集谱系一致性.csv')
    df.to_csv(pc, index=False, encoding='utf-8-sig')

    piv = df[df.cond_kind == 'bg+sp'].pivot_table(index='series', columns='arm', values='f1')
    print('\n' + '=' * 92)
    print('【F1 对照】')
    print(piv[ARMS].round(3).to_string())
    print('\n【跨母集极差（同一臂在三条母集上的 max-min）】')
    rng_ = (piv[ARMS].max() - piv[ARMS].min())
    for a in ARMS:
        print('  %-14s %.3f' % (a, rng_[a]))
    print('\n【排序是否一致】')
    orders = {}
    for nm in piv.index:
        orders[nm] = sorted(ARMS, key=lambda a: -piv.loc[nm, a])
        print('  %-18s %s' % (nm, ' > '.join(a.split('_')[1] for a in orders[nm])))
    allsame = len({tuple(v) for v in orders.values()}) == 1
    print('  三母集排序完全相同 =', allsame)
    print('  最大跨母集极差 = %.3f' % rng_.max())

    json.dump(dict(meta=dict(n=[len(s) for _, s in sets],
                             rate=[len(s) / DUR_MIN for _, s in sets],
                             names=[nm for nm, _ in sets],
                             real_rate=REAL_RATE),
                   f1={nm: {a: float(piv.loc[nm, a]) for a in ARMS} for nm in piv.index},
                   same_order=bool(allsame),
                   max_range=float(rng_.max())),
              open(os.path.join(RES, 'SIM_母集谱系一致性_汇总.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print('\n结果 -> %s' % pc)


if __name__ == '__main__':
    main()
