# -*- coding: utf-8 -*-
"""
仿真臂排名反转的机制检验 —— 按真实幅值分布反事实重加权
=========================================================
背景：
  第 5 章观察到「仿真臂排名与真实臂完全相反」——
    真实臂：SUMO .654 > Spindler .585 > OSPN .534 > YASA .384
    仿真臂：Spindler .818 > OSPN .740 >> SUMO .536 >> YASA .178
  此前的解释是「真实臂答谁贴近标注、仿真臂答谁接近真相」，属定性表述。

本脚本检验一个可量化的竞争解释：
  **反转是否由生成器的幅值抽样区间造成？**

已知事实（本脚本自检）：
  · DREAMS 真实纺锤（vis1, n=355）峰值幅值中位 30.72 μV，A < 17.2 μV 仅占 7.3%
  · 生成器幅值均匀抽样 8–45 μV，且有意注入近阈值事件，A < 17.2 μV 占 33%
  · 低幅桶（A < 17.2）内 SUMO 召回 0.000、Spindler 0.085；高幅桶内 SUMO 0.94
  => 若生成器把 1/3 事件压到低幅区，SUMO/Spindler 的总体召回被系统性拉低。

方法：
  按幅值分箱，用「真实分布各箱占比 / 仿真分布各箱占比」作为权重，
  重算各臂的加权召回率，比较加权前后的排序。
  这是标准的反事实重加权（reweighting），不是重新生成数据。

必须声明的局限：
  1. 只重加权了幅值一个维度，时长/频率/波形形式未调整
  2. 加权后有效样本量下降，方差增大；结果仅作探索性证据
  3. 真实幅值用「峰值法」实测，仿真用生成参数 A，两者口径不完全等同
  4. 真实幅值有 10% 超过 47 μV，超出生成器上限 45 μV，故顶箱做截断合并

输出：
  03_输出结果/03_结果表与图表/SIM_幅值重加权_反事实检验.csv
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from sim_mechanism_probe import (  # noqa: E402
    ARMS, RESULTS, load_truth, mark_hits, wilson,
)

REAL_CSV = os.path.join(RESULTS, "SIM_生成器参数对照真实分布_逐事件.csv")

# 分箱边界（μV）：覆盖生成器区间上限 45，并对真实 >45 做顶箱合并
EDGES = [0.0, 17.234, 24.0, 30.235, 37.0, 45.0, 1e9]
LABELS = ["<17.2", "17.2-24", "24-30.2", "30.2-37", "37-45", ">45"]


def load_real_amp():
    df = pd.read_csv(REAL_CSV, encoding="utf-8-sig")
    return df["amp_uv"].to_numpy()


def bin_counts(vals):
    idx = np.digitize(vals, EDGES[1:-1], right=False)
    c = np.bincount(idx, minlength=len(LABELS))
    return c.astype(float)


def reweight_report(tag, csv_name, dir_name, prefix, kind):
    truth = load_truth(dir_name, prefix, kind)
    truth = mark_hits(truth, os.path.join(RESULTS, csv_name))
    real_amp = load_real_amp()

    sim_c = bin_counts(truth["A"].to_numpy())
    real_c = bin_counts(real_amp)
    sim_p = sim_c / sim_c.sum()
    real_p = real_c / real_c.sum()

    # 权重：真实占比 / 仿真占比（仿真为空但真实非空的箱，无法加权，记 0 并标记）
    w_bin = np.where(sim_p > 0, real_p / np.maximum(sim_p, 1e-12), 0.0)
    idx = np.digitize(truth["A"].to_numpy(), EDGES[1:-1], right=False)
    w = w_bin[idx]

    rows = []
    for arm, disp in ARMS.items():
        h = truth["hit_" + arm].to_numpy().astype(float)
        raw = h.mean()
        wsum = w.sum()
        wr = (h * w).sum() / wsum if wsum > 0 else np.nan
        # 加权后的有效样本量（Kish）
        neff = (wsum ** 2) / ((w ** 2).sum()) if (w ** 2).sum() > 0 else 0
        rows.append(dict(tag=tag, arm=disp, recall_raw=round(float(raw), 4),
                         recall_reweighted=round(float(wr), 4),
                         delta=round(float(wr - raw), 4),
                         n_raw=int(len(truth)), n_eff=round(float(neff), 1)))

    df = pd.DataFrame(rows)
    return df, dict(sim_p=sim_p, real_p=real_p, w_bin=w_bin,
                    n_real=len(real_amp), n_sim=len(truth))


def main():
    real_amp = load_real_amp()
    print("=" * 84)
    print("真实纺锤幅值（DREAMS vis1, n=%d）：中位 %.2f μV | IQR %.2f–%.2f"
          % (len(real_amp), np.median(real_amp),
             np.percentile(real_amp, 25), np.percentile(real_amp, 75)))
    print()

    configs = [
        ("参数化仿真", "SIM_逐事件.csv", "sim_edf", "sim", "spindle"),
        ("QPS 仿真", "QPS_SIM_逐事件.csv", "sim_edf_qps", "simqps", "qps_spindle"),
    ]
    all_df = []
    for tag, csv, d, pfx, kind in configs:
        try:
            df, meta = reweight_report(tag, csv, d, pfx, kind)
        except Exception as e:
            print("【%s】失败：%s" % (tag, str(e)[:120]))
            continue
        all_df.append(df)

        print("-" * 84)
        print("【%s】" % tag)
        print("  幅值分布对照（占比 %%）：")
        print("     %-10s %8s %8s %8s" % ("箱(μV)", "真实", "仿真", "权重"))
        for i, lab in enumerate(LABELS):
            print("     %-10s %7.1f%% %7.1f%% %8.2f"
                  % (lab, 100 * meta["real_p"][i], 100 * meta["sim_p"][i],
                     meta["w_bin"][i]))
        print()
        print("  召回率：原始 vs 按真实幅值分布重加权")
        print("     %-12s %9s %9s %9s %8s" % ("臂", "原始", "重加权", "Δ", "n_eff"))
        for _, r in df.iterrows():
            print("     %-12s %9.4f %9.4f %+9.4f %8.1f"
                  % (r["arm"], r["recall_raw"], r["recall_reweighted"],
                     r["delta"], r["n_eff"]))
        o_raw = " > ".join(df.sort_values("recall_raw", ascending=False)["arm"])
        o_w = " > ".join(df.sort_values("recall_reweighted", ascending=False)["arm"])
        print()
        print("     原始排序  ：%s" % o_raw)
        print("     重加权排序：%s" % o_w)
        print()

    if all_df:
        out = pd.concat(all_df, ignore_index=True)
        out.to_csv(os.path.join(RESULTS, "SIM_幅值重加权_反事实检验.csv"),
                   index=False, encoding="utf-8-sig")
        print("已写出：SIM_幅值重加权_反事实检验.csv")
        print()
        print("=" * 84)
        print("对照：真实臂（DREAMS 8 人）排序 = SUMO .654 > Spindler .585 > OSPN .534 > YASA .384")


if __name__ == "__main__":
    main()