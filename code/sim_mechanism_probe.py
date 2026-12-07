# -*- coding: utf-8 -*-
"""
仿真臂机制分解 —— 验证性分析
=============================
目的：检验「四检测器的召回排序是否随事件特征（时长 × 幅值）出现交叉」。

这个问题决定后续方向是否成立：
  · 若存在桶间排序交叉  -> 「算法分歧的机制分解」方向成立，值得投入
  · 若所有桶排序一致    -> 交叉不成立，只说明是整体灵敏度差异，放弃该方向

设计要点（均为避免自欺）：
  1. 二维联合分桶（dur 三分位 × A 三分位 = 9 桶），而非单轴分层。
     单轴分层无法区分「时长效应」与「幅值效应」的混淆。
  2. 每桶 recall 附 Wilson 95% 置信区间。**只有 CI 不重叠时才认作真交叉**，
     否则视为采样噪声。
  3. 三套仿真档并跑（参数化 / 真实切片 / QPS）。三档同型 -> 结论稳健；
     不同型 -> 说明机制依赖于生成方式，本身也是信息。
  4. 命中口径与既有 sim_difficulty_stratification.py 完全一致
     （真事件起点 ±0.5 s 内存在该臂匹配记录），并先做自检：
     用 truth 重算总体 recall，与既有汇总对照。

输出：
  03_输出结果/03_结果表与图表/SIM_机制分解_二维分桶.csv
  03_输出结果/03_结果表与图表/SIM_机制分解_汇总.json
"""
import glob
import json
import math
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
CHECK = os.path.join(WORK, "03_输出结果", "02_完整性清单")
RESULTS = os.path.join(WORK, "03_输出结果", "03_结果表与图表")

ARMS = {"B1_YASA": "YASA", "B2_Spindler": "Spindler",
        "B4_SUMO": "SUMO", "B5_OSPN": "OSPN"}

TAU = 0.5  # 命中容差（秒），与既有分层脚本一致


# --------------------------------------------------------------------------
def load_truth(dir_name, prefix, kind):
    """从 truth.json 取指定 kind 的真事件，含生成参数 A / dur / f0。"""
    recs = []
    for f in sorted(glob.glob(os.path.join(CHECK, dir_name, "*_truth.json"))):
        d = json.load(open(f, encoding="utf-8"))
        seg = d["seg"]
        fname = "%s_%s_%s_t%d.edf" % (prefix, seg["rec"], seg["date"], int(seg["t0"]))
        for e in d["events"]:
            if e.get("kind") == kind:
                recs.append(dict(file=fname, true_start=e["true_start"],
                                 A=e["A"], dur=e["dur"],
                                 f0=e.get("f0"), sigma=e.get("sigma")))
    return pd.DataFrame(recs)


def mark_hits(truth, csv_path):
    """为每个真事件标记各臂是否命中。口径与既有脚本一致。"""
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    truth = truth.copy()
    for arm in ARMS:
        sub = df[df["arm"] == arm]
        hits = np.zeros(len(truth), dtype=bool)
        starts = truth["true_start"].to_numpy()
        files = truth["file"].to_numpy()
        for fname, g in sub.groupby("file"):
            idx = np.where(files == fname)[0]
            if len(idx) == 0 or len(g) == 0:
                continue
            det = g["true_start"].to_numpy()
            for i in idx:
                if np.min(np.abs(det - starts[i])) <= TAU:
                    hits[i] = True
        truth["hit_" + arm] = hits
    return truth


def wilson(k, n, z=1.96):
    """Wilson 95% 置信区间，小样本比正态近似稳。"""
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / float(n)
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (p, max(0.0, (c - h) / d), min(1.0, (c + h) / d))


def two_way_bins(truth, q=3):
    """dur × A 联合三分位分桶，返回 (labels, edges_dur, edges_A)。"""
    def qcut_labels(s):
        try:
            return pd.qcut(s, q=q, labels=False, duplicates="drop")
        except Exception:
            return pd.qcut(s.rank(method="first"), q=q, labels=False)

    bd = qcut_labels(truth["dur"])
    ba = qcut_labels(truth["A"])
    dur_edges = [round(float(truth["dur"].quantile(i / q)), 3) for i in range(q + 1)]
    amp_edges = [round(float(truth["A"].quantile(i / q)), 3) for i in range(q + 1)]
    labels = ["d%d_a%d" % (int(x) + 1, int(y) + 1) for x, y in zip(bd, ba)]
    return labels, dur_edges, amp_edges


def analyze(tag, csv_name, dir_name, prefix, kind, expect_n=None):
    truth = load_truth(dir_name, prefix, kind)
    truth = mark_hits(truth, os.path.join(RESULTS, csv_name))

    # ---- 自检：总体 recall ----
    overall = {}
    for arm, disp in ARMS.items():
        k = int(truth["hit_" + arm].sum())
        p, lo, hi = wilson(k, len(truth))
        overall[disp] = dict(n_hit=k, n_total=len(truth), recall=round(p, 4),
                             ci=[round(lo, 4), round(hi, 4)])

    # ---- 二维分桶 ----
    labels, dur_edges, amp_edges = two_way_bins(truth)
    truth = truth.assign(bin=labels)
    rows = []
    for b in sorted(truth["bin"].unique()):
        sub = truth[truth["bin"] == b]
        row = dict(tag=tag, bin=b, n=len(sub),
                   dur_lo=dur_edges[int(b[1]) - 1], dur_hi=dur_edges[int(b[1])],
                   A_lo=amp_edges[int(b[4]) - 1], A_hi=amp_edges[int(b[4])])
        for arm, disp in ARMS.items():
            k = int(sub["hit_" + arm].sum())
            p, lo, hi = wilson(k, len(sub))
            row[disp] = round(p, 4)
            row[disp + "_lo"] = round(lo, 4)
            row[disp + "_hi"] = round(hi, 4)
        rows.append(row)
    bins_df = pd.DataFrame(rows)

    # ---- 排序交叉检验 ----
    disps = list(ARMS.values())
    orders = []
    for _, r in bins_df.iterrows():
        order = tuple(sorted(disps, key=lambda d: -r[d]))
        orders.append(order)
    n_distinct = len(set(orders))

    # 逐桶的第一名
    winners = [o[0] for o in orders]

    # 明确分离 CI 的臂对（判定「真交叉」用）
    crossed_pairs = []
    for i in range(len(bins_df)):
        for j in range(i + 1, len(bins_df)):
            for a in range(len(disps)):
                for b2 in range(a + 1, len(disps)):
                    d1, d2 = disps[a], disps[b2]
                    ri, rj = bins_df.iloc[i], bins_df.iloc[j]
                    # 桶 i 中 d1 显著优于 d2，桶 j 中 d2 显著优于 d1
                    sig_i = ri[d1 + "_lo"] > ri[d2 + "_hi"]
                    sig_j = rj[d2 + "_lo"] > rj[d1 + "_hi"]
                    if sig_i and sig_j:
                        crossed_pairs.append((ri["bin"], rj["bin"], d1, d2))

    return dict(tag=tag, n_events=len(truth), overall=overall,
                dur_edges=dur_edges, amp_edges=amp_edges,
                bins=bins_df, orders=orders, winners=winners,
                n_distinct_orders=n_distinct,
                crossed_pairs=crossed_pairs)


def print_report(res):
    tag = res["tag"]
    print("=" * 78)
    print("【%s】真事件 %d 个 | dur 三分位 %s | A 三分位 %s"
          % (tag, res["n_events"], res["dur_edges"], res["amp_edges"]))
    print()
    print("总体 recall（自检）：")
    for d, v in res["overall"].items():
        print("   %-10s %5.3f  [%.3f, %.3f]  (%d/%d)"
              % (d, v["recall"], v["ci"][0], v["ci"][1], v["n_hit"], v["n_total"]))
    print()
    b = res["bins"]
    print("二维分桶 recall（括号为 n）：")
    hdr = "%-8s %5s %11s %11s" % ("bin", "n", "dur范围", "A范围")
    for d in ARMS.values():
        hdr += " %16s" % d
    print(hdr)
    for _, r in b.iterrows():
        line = "%-8s %5d %5.2f-%-5.2f %5.1f-%-5.1f" % (
            r["bin"], r["n"], r["dur_lo"], r["dur_hi"], r["A_lo"], r["A_hi"])
        for d in ARMS.values():
            line += " %6.3f[%.2f,%.2f]" % (r[d], r[d + "_lo"], r[d + "_hi"])
        print(line)
    print()
    print("各桶排序：")
    for (_, r), o in zip(b.iterrows(), res["orders"]):
        print("   %-8s %s" % (r["bin"], " > ".join(o)))
    print()
    print("不同的排序数：%d / %d 桶" % (res["n_distinct_orders"], len(b)))
    print("各桶第一名：%s" % res["winners"])
    print("CI 明确分离的反向臂对：%d 组" % len(res["crossed_pairs"]))
    for x in res["crossed_pairs"][:6]:
        print("   %s: %s 优于 %s ；%s: %s 优于 %s"
              % (x[0], x[2], x[3], x[1], x[3], x[2]))
    print()


def main():
    configs = [
        ("参数化仿真", "SIM_逐事件.csv", "sim_edf", "sim", "spindle", 400),
        ("真实切片仿真", "REAL_SIM_逐事件.csv", "sim_edf_real", "simreal", "spindle", None),
        ("QPS 仿真", "QPS_SIM_逐事件.csv", "sim_edf_qps", "simqps", "qps_spindle", 400),
    ]
    all_res = []
    all_bins = []
    for (tag, csv, d, pfx, kind, expect) in configs:
        try:
            res = analyze(tag, csv, d, pfx, kind, expect)
        except Exception as e:
            print("【%s】失败：%s" % (tag, str(e)[:120]))
            continue
        print_report(res)
        all_res.append(res)
        all_bins.append(res["bins"])

    if all_bins:
        out = pd.concat(all_bins, ignore_index=True)
        out.to_csv(os.path.join(RESULTS, "SIM_机制分解_二维分桶.csv"),
                   index=False, encoding="utf-8-sig")
        summary = {r["tag"]: dict(
            n_events=r["n_events"], dur_edges=r["dur_edges"],
            amp_edges=r["amp_edges"], overall=r["overall"],
            n_distinct_orders=r["n_distinct_orders"],
            winners=r["winners"],
            n_crossed_pairs=len(r["crossed_pairs"]),
            crossed_pairs=[list(x) for x in r["crossed_pairs"][:20]],
        ) for r in all_res}
        summary["_note"] = ("二维 dur×A 联合三分位分桶；recall 附 Wilson 95% CI；"
                            "仅当两桶 CI 不重叠且方向相反时计为「真交叉」；"
                            "命中口径 = 真事件起点 ±%.1f s 内存在该臂匹配记录" % TAU)
        with open(os.path.join(RESULTS, "SIM_机制分解_汇总.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
        print("已写出：SIM_机制分解_二维分桶.csv / SIM_机制分解_汇总.json")


if __name__ == "__main__":
    main()