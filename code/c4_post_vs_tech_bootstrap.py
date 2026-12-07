# -*- coding: utf-8 -*-
"""
v34 补算②（回应 DeepSeek v33 意见 #5）：C4（cal_post）与 pos_tech 的
配对 bootstrap 置信区间

问题：§4.4 用「差值 0.006 < 段级变异 IQR 0.15-0.18」论证「不做修复成功的
      定量断言」——IQR 与均值差的比较不是标准等价性检验，需要差值本身的 CI。

口径：正文 0.536 / 0.542 为 7 个臂配置（B1_default / B1_widefreq / B1_loose /
      B2_self / B2_oracle / B4_sumo / B5_ospn）在 vis1 参考上的宏平均
      （已用 C4_后验阈值校准_汇总.json summary 反算核对）。

两套重采样单位（互补，都报告）：
  (i) 臂配置级：7 个配置各贡献一个配对差值，对配置整体重采样；
  (ii) 片段级嵌套：对 8 个 excerpt 重采样 → 逐臂 pooled F1 → 再对 7 臂取宏平均
      （匹配数由逐段 recall × n_ref 还原，池化与宏平均顺序与汇总口径一致）。

输出：
  03_输出结果/03_结果表与图表/C4_等价性_bootstrap.csv
  03_输出结果/03_结果表与图表/C4_等价性_bootstrap.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
RESULTS = WORK / "03_输出结果" / "03_结果表与图表"

B = 10000
SEED = 20261015
REF = 'vis1'
L_A, L_B = 'cal_post', 'pos_tech'      # A = C4 联合条件，B = 技师条件


def pooled(matched, n_det, n_ref):
    p = matched / n_det if n_det else 0.0
    r = matched / n_ref if n_ref else 0.0
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def main():
    rng = np.random.default_rng(SEED)

    summ = json.load(open(RESULTS / 'C4_后验阈值校准_汇总.json', encoding='utf-8'))
    rows = pd.DataFrame(summ['rows'])
    r1 = rows[rows.ref == REF]

    # ---------- (i) 臂配置级配对 bootstrap ----------
    arms = sorted(r1.arm.unique())
    fa = np.array([r1[(r1.arm == a) & (r1.level == L_A)].f1.iloc[0] for a in arms])
    fb = np.array([r1[(r1.arm == a) & (r1.level == L_B)].f1.iloc[0] for a in arms])
    d = fa - fb
    idx = rng.integers(0, len(arms), size=(B, len(arms)))
    boot_arm = d[idx].mean(axis=1)
    ci_arm = np.percentile(boot_arm, [2.5, 97.5])

    # ---------- (ii) 片段级嵌套 bootstrap ----------
    seg = pd.read_csv(RESULTS / 'C4_逐段.csv')
    seg = seg[seg.ref == REF].copy()
    seg['matched'] = (seg.recall * seg.n_ref).round().astype(int)
    excerpts = sorted(seg.excerpt.unique())
    # 每臂 × 水平 × 片段 的 (matched, n_det, n_ref)
    grid = {}
    for a in arms:
        for lv in (L_A, L_B):
            g = seg[(seg.arm == a) & (seg.level == lv)].set_index('excerpt')
            grid[(a, lv)] = (g.loc[excerpts, 'matched'].to_numpy(float),
                             g.loc[excerpts, 'n_det'].to_numpy(float),
                             g.loc[excerpts, 'n_ref'].to_numpy(float))
    boot_seg = np.empty(B)
    for rep in range(B):
        pick = rng.integers(0, len(excerpts), size=len(excerpts))
        ma, mb = [], []
        for a in arms:
            (mA, dA, rA) = grid[(a, L_A)]
            (mB, dB, rB) = grid[(a, L_B)]
            ma.append(pooled(mA[pick].sum(), dA[pick].sum(), rA[pick].sum()))
            mb.append(pooled(mB[pick].sum(), dB[pick].sum(), rB[pick].sum()))
        boot_seg[rep] = np.mean(ma) - np.mean(mb)
    ci_seg = np.percentile(boot_seg, [2.5, 97.5])

    # ---------- 汇总 ----------
    out = pd.DataFrame([
        dict(unit='臂配置级（n=7 配置）', mean_diff=round(float(d.mean()), 4),
             ci_lo=round(float(ci_arm[0]), 4), ci_hi=round(float(ci_arm[1]), 4),
             crosses_zero=bool(ci_arm[0] <= 0 <= ci_arm[1])),
        dict(unit='片段级嵌套（n=8 片段）', mean_diff=round(float(boot_seg.mean()), 4),
             ci_lo=round(float(ci_seg[0]), 4), ci_hi=round(float(ci_seg[1]), 4),
             crosses_zero=bool(ci_seg[0] <= 0 <= ci_seg[1])),
    ])
    out.to_csv(RESULTS / 'C4_等价性_bootstrap.csv', index=False, encoding='utf-8-sig')

    meta = dict(
        design=('C4（cal_post：先验总量 + 按 P(N2) 降序取格）与 pos_tech（技师 N2 位置天花板）'
                '在 vis1 参考上的配对差值；两套重采样单位：臂配置级（7 配置整体重采样）与'
                '片段级嵌套（8 excerpt 重采样 → 逐臂 pooled → 7 臂宏平均）'),
        B=B, seed=SEED, ref=REF, levels=[L_A, L_B],
        anchor=dict(pos_tech_macro=round(float(fb.mean()), 4),
                    cal_post_macro=round(float(fa.mean()), 4),
                    diff=round(float(fa.mean() - fb.mean()), 4)),
        per_arm_diff={a: round(float(x), 4) for a, x in zip(arms, d)},
        max_abs_per_arm_diff=round(float(np.abs(d).max()), 4),
        arm_level=dict(ci=[round(float(ci_arm[0]), 4), round(float(ci_arm[1]), 4)],
                       crosses_zero=bool(ci_arm[0] <= 0 <= ci_arm[1])),
        segment_level=dict(ci=[round(float(ci_seg[0]), 4), round(float(ci_seg[1]), 4)],
                           crosses_zero=bool(ci_seg[0] <= 0 <= ci_seg[1])),
    )
    with open(RESULTS / 'C4_等价性_bootstrap.json', 'w', encoding='utf-8') as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)

    print(f'== C4 vs pos_tech 配对 bootstrap（B = {B}，vis1）==')
    print(f'锚点：pos_tech 宏平均 = {fb.mean():.4f}，cal_post 宏平均 = {fa.mean():.4f}，'
          f'差值 = {fa.mean() - fb.mean():+.4f}')
    print(f'逐配置差值：{ {a: round(float(x), 4) for a, x in zip(arms, d)} }')
    print(f'逐配置 |差值| 上限 = {np.abs(d).max():.4f}')
    print(out.to_string(index=False))


if __name__ == '__main__':
    main()
