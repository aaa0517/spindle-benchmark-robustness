# -*- coding: utf-8 -*-
"""
v23-② 仿真难度分层（事后分桶口径）：

利用 truth.json 里每个注入纺锤的生成参数（幅值 A、时长 dur），把 400 个真事件按
参数三分位分桶，统计四臂在各桶内的命中率（Hit rate）。命中判定 = 该真事件起点
±0.5 s 内出现在对应臂的逐事件匹配表中（SIM_逐事件.csv / QPS_SIM_逐事件.csv，
两表只含匹配对 → 不在表中即漏检）。FP 无逐事件清单，不做 FP 分桶。

口径声明（写进 JSON 备注与正文）：这是**事后观察性分桶**，注入参数非受控操纵，
只能作探索性分层证据；单因素受控重生成留作后续工作。

输出：
  03_输出结果/03_结果表与图表/SIM_难度分层_参数化.csv
  03_输出结果/03_结果表与图表/SIM_难度分层_QPS.csv
  03_输出结果/03_结果表与图表/SIM_难度分层_汇总.json
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
RESULTS = WORK / "03_输出结果" / "03_结果表与图表"
CHECK = WORK / "03_输出结果" / "02_完整性清单"

ARMS = {"B1_YASA": "YASA", "B2_Spindler": "Spindler", "B4_SUMO": "SUMO", "B5_OSPN": "OpenSpindleNet"}


def load_truth_spindles(dir_name="sim_edf", prefix="sim", kind="spindle"):
    """收集指定仿真档真值中的全部 spindle 事件（含生成参数）。"""
    recs = []
    for f in sorted(glob.glob(str(CHECK / dir_name / "*_truth.json"))):
        d = json.load(open(f, encoding="utf-8"))
        seg = d["seg"]
        fname = f"{prefix}_{seg['rec']}_{seg['date']}_t{int(seg['t0'])}.edf"
        for e in d["events"]:
            if e.get("kind") == kind:
                recs.append({"file": fname, "true_start": e["true_start"],
                             "A": e["A"], "dur": e["dur"]})
    return pd.DataFrame(recs)


def mark_hits(truth, per_event_csv):
    """对每个真事件标记各臂是否命中（±0.5 s 内有匹配记录）。返回追加了 hit_{arm} 列的表。"""
    df = pd.read_csv(per_event_csv, encoding="utf-8-sig")
    truth = truth.copy()
    for arm in ARMS:
        sub = df[df["arm"] == arm]
        hits = np.zeros(len(truth), dtype=bool)
        starts = truth["true_start"].to_numpy()
        for fname, g in sub.groupby("file"):
            idx = np.where(truth["file"].to_numpy() == fname)[0]
            if len(idx) == 0 or len(g) == 0:
                continue
            det_starts = g["true_start"].to_numpy()
            for i in idx:
                if np.min(np.abs(det_starts - starts[i])) <= 0.5:
                    hits[i] = True
        truth[f"hit_{arm}"] = hits
    return truth


def stratify(truth, value_col, label, q=3):
    """按 value_col 三分位分桶，统计每臂命中率。"""
    qs = pd.qcut(truth[value_col], q=q, duplicates="drop")
    edges = sorted(set(round(v.left, 3) for v in qs.cat.categories) |
                   {round(truth[value_col].max(), 3)})
    rows = []
    for iv in qs.cat.categories:
        m = qs == iv
        row = {"stratify": label, "bin": f"{iv.left:.2f}–{iv.right:.2f}", "n": int(m.sum())}
        for arm, disp in ARMS.items():
            sub = truth[m]
            row[f"hit_{disp}"] = round(float(sub[f"hit_{arm}"].mean()), 4)
        rows.append(row)
    return rows, edges


def main():
    out = {"note": ("事后观察性分桶（注入参数非受控操纵），探索性证据；"
                    "命中 = 真事件起点 ±0.5 s 内有该臂匹配记录（逐事件匹配表只含匹配对）")}
    configs = [("参数化", "SIM_逐事件.csv", "sim_edf", "sim", "spindle"),
               ("QPS", "QPS_SIM_逐事件.csv", "sim_edf_qps", "simqps", "qps_spindle")]
    for tag, csv_name, tdir, pfx, kind in configs:
        truth = load_truth_spindles(tdir, pfx, kind)
        assert len(truth) == 400, f"{tag} 纺锤应为 400，实得 {len(truth)}"
        out[f"{tag}_n_events"] = len(truth)
        t = mark_hits(truth, RESULTS / csv_name)
        rows_all = []
        for col, label in [("A", "幅值A(uV)"), ("dur", "时长dur(s)")]:
            rows, edges = stratify(t, col, label)
            out[f"{tag}_{label}_三分位边界"] = [round(x, 2) for x in edges]
            rows_all.extend(rows)
        # 总体命中率（校验与 SIM_汇总.json recall 一致）
        overall = {disp: round(float(t[f"hit_{arm}"].mean()), 4) for arm, disp in ARMS.items()}
        out[f"{tag}_总体命中率"] = overall
        df = pd.DataFrame(rows_all)
        df.to_csv(RESULTS / f"SIM_难度分层_{tag}.csv", index=False, encoding="utf-8-sig")
        out[f"{tag}_分层表"] = rows_all
        print(f"== {tag} 总体命中率:", overall)
        print(df.to_string())

    with open(RESULTS / "SIM_难度分层_汇总.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
