# -*- coding: utf-8 -*-
"""
sim_low_amp_cluster_bootstrap.py — 回应 DeepSeek 第 2 轮「新建议 7」：
低幅值桶（幅值 A 三分位最低桶）各臂命中率的 cluster bootstrap 区间（以段为整体重采样）。

设计
----
- 数据：GPT二审_材料包/2_结果表/SIM_耦合分层_逐事件.csv（400 事件、7 段，含 seg / A / 各臂命中）。
- 桶定义：按 SIM_难度分层_汇总.json 的「参数化_幅值A(uV)_三分位边界」最低桶（≤ 17.23 μV，n=134）。
  与论文表 5-12 的「低幅桶」同口径（A 三分位最低桶）。
- 重采样：以「段（seg）」为整体重采样单位（B = 10000，7 段有放回），段内事件全保留，
  段内相关（同段共享背景、检测器状态）被保留；每桶重采样后算各臂命中率（命中数/事件数）。
- 输出：各臂低幅桶命中率的 95% 百分位 cluster 区间，与现有事件级 Wilson 区间并列。
- 定位：探索性描述证据；cluster 区间比事件级区间更保守（考虑段内聚类）。

产物（03_输出结果/03_结果表与图表/）：
  SIM_低幅桶_cluster_bootstrap.{csv,json}
"""
import os
import io
import csv
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
OUT = os.path.join(WORK, "03_输出结果", "03_结果表与图表")
SRC = os.path.join(WORK, "03_输出结果", "GPT二审_材料包", "2_结果表", "SIM_耦合分层_逐事件.csv")
CSV_OUT = os.path.join(OUT, "SIM_低幅桶_cluster_bootstrap.csv")
JSON_OUT = os.path.join(OUT, "SIM_低幅桶_cluster_bootstrap.json")

RNG = np.random.default_rng(20261015)
B = 10000
AMPS = ["B1_YASA", "B2_Spindler", "B4_SUMO", "B5_OSPN"]
ARM_LABEL = {"B1_YASA": "YASA", "B2_Spindler": "Spindler", "B4_SUMO": "SUMO", "B5_OSPN": "OpenSpindleNet"}
LOW_CUT = 17.23  # 参数化幅值三分位最低桶上界（SIM_难度分层_汇总.json）


def load():
    rows = []
    with open(SRC, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append(r)
    return rows


def main():
    rows = load()
    # 低幅桶（A ≤ LOW_CUT）
    low = [r for r in rows if float(r["A"]) <= LOW_CUT]
    segs = sorted({r["seg"] for r in low})
    print("低幅桶事件数:", len(low), "| 段数:", len(segs))
    by_seg = {s: [r for r in low if r["seg"] == s] for s in segs}

    obs = {}
    for a in AMPS:
        hits = sum(int(r[a]) for r in low)
        obs[a] = hits / len(low)

    dist = {a: np.empty(B) for a in AMPS}
    for b in range(B):
        idx = RNG.integers(0, len(segs), size=len(segs))
        evs = []
        for i in idx:
            evs.extend(by_seg[segs[i]])
        n = len(evs)
        for a in AMPS:
            dist[a][b] = sum(int(r[a]) for r in evs) / n

    out_rows = []
    summary = {"低幅桶定义": "幅值 A ≤ %.2f μV（参数化三分位最低桶）" % LOW_CUT,
               "N_events": len(low), "N_segs": len(segs),
               "重采样": "以段为整体有放回重采样 B=%d" % B, "种子": 20261015,
               "rows": []}
    print("\n臂        观测命中率   cluster 95% CI")
    for a in AMPS:
        lo = float(np.percentile(dist[a], 2.5))
        hi = float(np.percentile(dist[a], 97.5))
        print("%-10s %.4f      [%.4f, %.4f]" % (ARM_LABEL[a], obs[a], lo, hi))
        out_rows.append({"arm": ARM_LABEL[a], "obs_hit_rate": round(obs[a], 4),
                         "cluster_ci_lo": round(lo, 4), "cluster_ci_hi": round(hi, 4)})
        summary["rows"].append(out_rows[-1])
    # 臂间差异（以段为单位配对重采样）
    print("\n臂间命中率差（cluster，95% CI）：")
    pair_key = [("Spindler", "OpenSpindleNet"), ("SUMO", "OpenSpindleNet"), ("YASA", "OpenSpindleNet")]
    for a1, a2 in pair_key:
        k1, k2 = {v: k for k, v in ARM_LABEL.items()}[a1], {v: k for k, v in ARM_LABEL.items()}[a2]
        d = dist[k1] - dist[k2]
        lo, hi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
        print("%-12s %.4f [%.4f, %.4f] %s" % (a1 + "−" + a2, obs[k1] - obs[k2], lo, hi,
                                               "跨零" if lo <= 0 <= hi else "不跨零"))
    summary["pair_diffs"] = [
        {"pair": "%s-%s" % (a1, a2), "obs_diff": round(obs[{v: k for k, v in ARM_LABEL.items()}[a1]] -
                                                       obs[{v: k for k, v in ARM_LABEL.items()}[a2]], 4),
         "ci_lo": round(float(np.percentile(dist[{v: k for k, v in ARM_LABEL.items()}[a1]] -
                                            dist[{v: k for k, v in ARM_LABEL.items()}[a2]], 2.5)), 4),
         "ci_hi": round(float(np.percentile(dist[{v: k for k, v in ARM_LABEL.items()}[a1]] -
                                            dist[{v: k for k, v in ARM_LABEL.items()}[a2]], 97.5)), 4)}
        for a1, a2 in pair_key]
    summary["note"] = ("段级 cluster bootstrap 的 95% 百分位区间；以段为整体重采样以保留段内相关。"
                       "与表 5-12 事件级 Wilson 区间并列解读：若 cluster 区间仍不重叠，则"
                       "「臂间差异集中在低幅值桶」得到考虑段级聚类后的支持；若重叠则降级为描述性观察。"
                       "该区间为探索性描述证据，不替代校正后检验。")
    os.makedirs(OUT, exist_ok=True)
    with io.open(JSON_OUT, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with io.open(CSV_OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "obs_hit_rate", "cluster_ci_lo", "cluster_ci_hi"])
        for r in out_rows:
            w.writerow([r["arm"], r["obs_hit_rate"], r["cluster_ci_lo"], r["cluster_ci_hi"]])
    print("\n写入:", JSON_OUT, CSV_OUT)


if __name__ == "__main__":
    main()