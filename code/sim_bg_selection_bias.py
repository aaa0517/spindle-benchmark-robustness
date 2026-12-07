# -*- coding: utf-8 -*-
"""
背景筛选偏倚的量化验证（V1）
=============================
核心问题：
  仿真臂的背景是从 DREAMS 未用患者中，用四个检测器筛出的「无纺锤」段。
  但核实发现：**入选的 26 段全部来自 patient1 与 patient6**；
  patient16/18/23/24/26/27 六个患者的 48 段**全部被剔除**（YASA 均有检出）。

  这不是"在患者内挑干净段"，而是**整患者被筛掉**——受试者层面的选择偏倚。

本脚本的验证：
  在「被剔除患者」（patient23，20 段全部含纺锤）的 N2 段上跑四臂，
  与既有「入选背景」（patient1/6，7 段，已测）对照，比较每小时检出率。

预期（若选择偏倚成立）：
  · 被剔除段的四臂检出率显著高于入选段
  · 且差异不只出现在 YASA（筛选判据），而应同时出现在 SUMO / Spindler / OSPN
    —— 因为若只有 YASA 高，则说明只是检测器偏好，不是背景更「脏」

⚠️ 关键方法学要点：
  YASA 是被剔除判据本身，其差异是循环的、不可作证据。
  **判据之外的三个臂（SUMO / Spindler / OSPN）才是有效对照。**

用法：
  python sim_bg_selection_bias.py --probe          # 1 段试跑，测耗时
  python sim_bg_selection_bias.py --n 8            # 跑 8 段
"""
import argparse
import io
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
LOGD = os.path.join(HERE, "_运行日志")
RES = os.path.join(WORK, "03_输出结果", "03_结果表与图表")
sys.path.insert(0, HERE)

import sim_detectors as SD       # noqa: E402
import build_sim_edf as BSE      # noqa: E402


def pick_segments(n, seed=20261105):
    """从 has_detect 中分层抽取 patient23 的段：覆盖低/中/高 YASA 检出。"""
    d = json.load(io.open(os.path.join(LOGD, "sim_background_verified.json"),
                          "r", encoding="utf-8"))
    hd = [x for x in d["has_detect"] if x["rec"] == "patient23"]
    hd.sort(key=lambda y: y.get("n_yasa") or 0)
    if n >= len(hd):
        return hd
    # 分层：按 YASA 检出量排序后等距抽取，保证覆盖全范围
    idx = np.linspace(0, len(hd) - 1, n).round().astype(int)
    return [hd[i] for i in sorted(set(idx.tolist()))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="只跑 1 段测耗时")
    ap.add_argument("--n", type=int, default=8, help="跑多少段")
    ap.add_argument("--out", default="SIM_背景选择偏倚_被剔除段.csv")
    args = ap.parse_args()

    segs = pick_segments(1 if args.probe else args.n)
    print("待测段（patient23，全部含纺锤、曾入选前被剔除）：%d 段" % len(segs))
    for s in segs:
        print("   t0=%8.0f  YASA 检出 %s" % (s["t0"], s.get("n_yasa")))
    print()

    rows = []
    t_all = time.time()
    for i, m in enumerate(segs, 1):
        t0 = time.time()
        try:
            bg, fs = BSE.read_bg(m["rec"], m["t0"], m["t1"])
        except Exception as e:
            print("  [%d/%d] 读背景失败 %s" % (i, len(segs), str(e)[:80]))
            continue
        dur = len(bg) / float(fs)
        print("  [%d/%d] t0=%.0f  读到 %.1f s @ %.0f Hz"
              % (i, len(segs), m["t0"], dur, fs))
        for arm in SD.ARMS:
            ta = time.time()
            try:
                ev = SD.run(arm, bg, fs)
                err = None
            except Exception as e:
                ev = np.zeros((0, 2))
                err = str(e)[:100]
            n = len(ev)
            rows.append(dict(rec=m["rec"], date=m["date"], t0=m["t0"],
                             dur_s=round(dur, 1), arm=arm, arm_cn=SD.ARM_CN[arm],
                             n_det=n, rate_per_h=round(3600.0 * n / dur, 2),
                             sec=round(time.time() - ta, 1), error=err))
            print("        %-12s 检出 %3d 个 (%.1f/h)  用时 %.1fs%s"
                  % (SD.ARM_CN[arm], n, 3600.0 * n / dur,
                     time.time() - ta, ("  ERR:" + err) if err else ""))
        print("        本段总耗时 %.1fs" % (time.time() - t0))

    if not rows:
        print("无结果")
        return 1

    df = pd.DataFrame(rows)
    p = os.path.join(RES, args.out)
    df.to_csv(p, index=False, encoding="utf-8-sig")
    print("\n已写出：%s" % p)
    print("总耗时 %.1f min" % ((time.time() - t_all) / 60.0))
    return 0


if __name__ == "__main__":
    sys.exit(main())