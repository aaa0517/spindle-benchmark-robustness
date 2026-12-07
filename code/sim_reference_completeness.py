# -*- coding: utf-8 -*-
"""
参考完备性的可控实验 —— 裁剪真值,观察排序如何变化
==================================================
这是本方向最关键的验证,因为它把「参考完备性」从不可观测的潜变量
变成了可控实验变量,从而建立因果而非仅仅相关。

设计：
  仿真臂有穷尽真值（注入事件全部已知）。随机保留其中比例 p 作为「参考」,
  其余视为「未被标注」（在真实数据中即人工漏标）。对每个 p 重算四臂的
  precision / recall / F1,观察排序变化。

  关键: 检测器的检出量 n_det 固定不变。被裁掉的参考事件若被某臂检出,
  该检出即从 TP 转为 FP —— 这正是真实数据中「漏标导致高召回检测器被罚」
  的同一机制。

预期（若完备性机制成立）：
  p = 1.00（参考穷尽）-> 高召回检测器（OSPN）占优
  p 减小（参考不完备）-> 高精度检测器（SUMO / YASA）相对上升
  存在临界 p*,排序发生反转

重复 200 次随机裁剪取中位数,消除抽样噪声。

用法：
  python sim_reference_completeness.py
"""
import os
import sys

import json

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from sim_mechanism_probe import ARMS, RESULTS, load_truth, mark_hits  # noqa: E402

N_REPEAT = 200
PS = [1.00, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20]
RNG = np.random.default_rng(20261105)


def metrics(tp, n_det, n_ref):
    p = tp / n_det if n_det else 0.0
    r = tp / n_ref if n_ref else 0.0
    f = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f


def run_once(truth, keep_mask):
    """在给定保留掩码下计算四臂指标。"""
    n_ref = int(keep_mask.sum())
    out = {}
    for arm, disp in ARMS.items():
        hit = truth["hit_" + arm].to_numpy().astype(bool)
        tp = int((hit & keep_mask).sum())
        n_det = int(truth["n_det_" + arm].iloc[0]) if ("n_det_" + arm) in truth else None
        out[disp] = tp
    return out, n_ref


def main():
    configs = [
        ("参数化仿真", "SIM_逐事件.csv", "sim_edf", "sim", "spindle"),
        ("QPS 仿真", "QPS_SIM_逐事件.csv", "sim_edf_qps", "simqps", "qps_spindle"),
    ]

    all_rows = []
    for tag, csv, d, pfx, kind in configs:
        truth = load_truth(d, pfx, kind)
        truth = mark_hits(truth, os.path.join(RESULTS, csv))
        N = len(truth)

        # 各臂真实检出量 n_det：必须从汇总 JSON 读，不能从逐事件表数行数
        # （逐事件表只含匹配对，用它会低估 n_det、把 precision 算成 1.0）
        summ_file = {"SIM_逐事件.csv": "SIM_汇总.json",
                     "QPS_SIM_逐事件.csv": "QPS_SIM_汇总.json"}[csv]
        summ = json.load(open(os.path.join(RESULTS, summ_file), encoding="utf-8"))
        n_det_map = {ARMS[k]: int(summ[k]["n_det"]) for k in ARMS
                     if k in summ and "n_det" in summ[k]}
        tp_full = {ARMS[k]: int(summ[k]["tp"]) for k in ARMS
                   if k in summ and "tp" in summ[k]}
        fp_full = {ARMS[k]: int(summ[k]["fp"]) for k in ARMS
                   if k in summ and "fp" in summ[k]}

        print("=" * 92)
        print("【%s】真事件 %d | 各臂 n_det: %s" % (tag, N, n_det_map))
        print("        各臂原始 fp: %s" % fp_full)
        print("        原始误报率 fp/n_det: %s"
              % {a: "%.1f%%" % (100.0 * fp_full[a] / n_det_map[a]) for a in n_det_map})
        print()
        print("%-5s %-6s | %s" % ("p", "n_ref", " ".join("%17s" % a for a in ARMS.values())))
        print("-" * 92)

        for p in PS:
            n_keep = max(1, int(round(p * N)))
            acc = {a: [] for a in ARMS.values()}
            for _ in range(N_REPEAT if p < 1.0 else 1):
                idx = RNG.choice(N, size=n_keep, replace=False)
                mask = np.zeros(N, dtype=bool)
                mask[idx] = True
                for arm, disp in ARMS.items():
                    hit = truth["hit_" + arm].to_numpy().astype(bool)
                    tp = int((hit & mask).sum())
                    P, R, F = metrics(tp, n_det_map[disp], n_keep)
                    acc[disp].append((P, R, F))
            cells = []
            for a in ARMS.values():
                arr = np.array(acc[a])
                med = np.median(arr, axis=0)
                cells.append("%.3f/%.3f/%.3f" % (med[0], med[1], med[2]))
            line = "%-5.2f %-6d | %s" % (p, n_keep, " ".join("%17s" % c for c in cells))
            # 标记第一名
            f1s = {a: np.median([x[2] for x in acc[a]]) for a in ARMS.values()}
            top = max(f1s, key=f1s.get)
            line += "  <- %s" % top
            print(line)

            for a in ARMS.values():
                arr = np.array(acc[a])
                med = np.median(arr, axis=0)
                all_rows.append(dict(tag=tag, p=p, n_ref=n_keep, arm=a,
                                     precision=round(med[0], 4),
                                     recall=round(med[1], 4),
                                     f1=round(med[2], 4)))
            print()
        print("（单元格格式：precision / recall / F1，%d 次随机裁剪的中位数）" % N_REPEAT)
        print()

    if all_rows:
        out = pd.DataFrame(all_rows)
        out.to_csv(os.path.join(RESULTS, "SIM_参考完备性_裁剪实验.csv"),
                   index=False, encoding="utf-8-sig")
        print("已写出：SIM_参考完备性_裁剪实验.csv")


if __name__ == "__main__":
    main()