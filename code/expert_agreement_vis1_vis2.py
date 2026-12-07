# -*- coding: utf-8 -*-
"""
v23-① 专家间变异性分析：DREAMS vis1 vs vis2（excerpt 1-6）

口径（与 GPT 计划对齐）：
- vis1 标注在 ~1000 s 截断 → 两者统一在 [0, 1000 s] 观察窗内比较（事件按起止与窗有交集过滤）。
- vis2 时长全为 1.00 s（只标起点）→ 只做 onset 匹配，不做完整事件重叠/κ。
- 匹配 = onset 一对一贪心最近邻（按 onset 差升序配对，先配先占），容差 τ ∈ {0.3, 0.5, 1.0} s，
  主口径 τ=0.5 s。
- vis2 视为「检测」、vis1 视为「参考」：precision = vis2 中被匹配比例，recall = vis1 中被匹配比例。

第二部分：四臂 × {vis1, vis2} 敏感性排序对照。
  数据源 = B1/B2/B4/B5 逐 excerpt CSV（include=all）。
  B1/B4/B5 直接汇总 tp/fp/tp_ref/n_ref；B2（Spindler）无计数列，
  由 recall_self*n_ref 反推 tp（四舍五入，误差 ≤ 每段 ±0.5 事件，不影响排序量级）。

输出：
  03_输出结果/03_结果表与图表/EXPERT_专家一致性_逐段.csv
  03_输出结果/03_结果表与图表/EXPERT_专家一致性_汇总.json
  03_输出结果/03_结果表与图表/EXPERT_四臂_vis1vis2敏感性.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(HERE))
from load_dreams_spindle import load_excerpt, in_window  # noqa: E402

RESULTS = WORK / "03_输出结果" / "03_结果表与图表"

VIS1_WIN = (0.0, 1000.0)
TAUS = [0.3, 0.5, 1.0]
TAU_MAIN = 0.5
EXCERPTS = [1, 2, 3, 4, 5, 6]  # vis2 仅覆盖 1-6


def greedy_onset_match(onsets_ref, onsets_det, tau):
    """一对一贪心最近邻：全部 (i,j,onset差) 按差升序，依次配对未占用者，差<=tau 才收。"""
    ref = np.asarray(onsets_ref, dtype=float)
    det = np.asarray(onsets_det, dtype=float)
    pairs = []
    if len(ref) == 0 or len(det) == 0:
        return pairs
    cand = []
    for i, a in enumerate(ref):
        for j, b in enumerate(det):
            d = abs(a - b)
            if d <= tau:
                cand.append((d, i, j))
    cand.sort()
    used_i, used_j = set(), set()
    for d, i, j in cand:
        if i in used_i or j in used_j:
            continue
        used_i.add(i)
        used_j.add(j)
        pairs.append((i, j, ref[i] - det[j]))  # 差 = vis1 onset - vis2 onset
    return pairs


def prf(n_ref, n_det, n_match):
    p = n_match / n_det if n_det else 0.0
    r = n_match / n_ref if n_ref else 0.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f


# ---------- Part A：专家间一致性 ----------
rows = []
pooled_diffs = []  # 主口径 τ=0.5 的配对 onset 差
for ex in EXCERPTS:
    data = load_excerpt(ex)
    ev1 = np.asarray(data["events"]["vis1"], dtype=float)
    ev2 = np.asarray(data["events"]["vis2"], dtype=float)
    on1 = ev1[(ev1[:, 0] >= VIS1_WIN[0]) & (ev1[:, 1] <= VIS1_WIN[1])][:, 0].tolist() if len(ev1) else []
    on2 = ev2[(ev2[:, 0] >= VIS1_WIN[0]) & (ev2[:, 0] < VIS1_WIN[1])][:, 0].tolist() if len(ev2) else []
    row = {"excerpt": ex, "lead": data.get("channel", ""), "n_vis1": len(on1), "n_vis2": len(on2)}
    for tau in TAUS:
        pairs = greedy_onset_match(on1, on2, tau)
        p, r, f = prf(len(on1), len(on2), len(pairs))
        row[f"match_t{tau}"] = len(pairs)
        row[f"precision_t{tau}"] = round(p, 4)
        row[f"recall_t{tau}"] = round(r, 4)
        row[f"f1_t{tau}"] = round(f, 4)
        if tau == TAU_MAIN:
            diffs = [d for _, _, d in pairs]
            pooled_diffs.extend(diffs)
            if diffs:
                row["diff_median"] = round(float(np.median(diffs)), 3)
                row["diff_iqr"] = (
                    round(float(np.percentile(diffs, 25)), 3),
                    round(float(np.percentile(diffs, 75)), 3),
                )
                row["abs_diff_median"] = round(float(np.median(np.abs(diffs))), 3)
                row["abs_diff_p95"] = round(float(np.percentile(np.abs(diffs), 95)), 3)
    rows.append(row)

df_seg = pd.DataFrame(rows)

# 汇总（pooled：主口径把 6 段 onset 池到一起统计；另附逐段平均±SD）
tot1 = int(df_seg["n_vis1"].sum())
tot2 = int(df_seg["n_vis2"].sum())
summary = {"window": VIS1_WIN, "excerpts": EXCERPTS, "n_vis1_total": tot1, "n_vis2_total": tot2}
for tau in TAUS:
    col = f"match_t{tau}"
    matched = int(df_seg[col].sum())
    p, r, f = prf(tot1, tot2, matched)
    summary[f"tau={tau}"] = {
        "matched": matched,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f, 4),
    }
d = np.abs(np.array(pooled_diffs)) if pooled_diffs else np.array([])
summary["tau=0.5_onset_diff_abs"] = {
    "n_pairs": len(d),
    "median": round(float(np.median(d)), 3) if len(d) else None,
    "mean": round(float(np.mean(d)), 3) if len(d) else None,
    "p75": round(float(np.percentile(d, 75)), 3) if len(d) else None,
    "p95": round(float(np.percentile(d, 95)), 3) if len(d) else None,
    "max": round(float(np.max(d)), 3) if len(d) else None,
}
# 逐段平均 ± SD（主口径 F1）
summary["per_excerpt_f1_t0.5_mean_sd"] = {
    "mean": round(float(df_seg["f1_t0.5"].mean()), 4),
    "sd": round(float(df_seg["f1_t0.5"].std(ddof=1)), 4),
}

# ---------- Part B：四臂 × {vis1, vis2} 敏感性 ----------
# 数字一律从各臂官方汇总 JSON 现取（pooled all 口径），不逐段重算，保证与正文主表一致。
b_rows = []

def _add(arm, ref, a):
    b_rows.append({"arm": arm, "ref": ref,
                   "n_ref": a["n_ref"], "tp": a["tp_det"], "fp": a["fp"],
                   "recall": round(a["recall"], 4), "precision": round(a["precision"], 4),
                   "f1_pooled": round(a["f1"], 4)})

for ref in ["vis1", "vis2"]:
    s = json.load(open(RESULTS / "B4_SUMO_汇总.json", encoding="utf-8"))["summary"]
    _add("SUMO", ref, s[ref]["all"])
    s = json.load(open(RESULTS / "B5_OpenSpindleNet_汇总.json", encoding="utf-8"))["summary"]
    _add("OpenSpindleNet", ref, s[ref]["all"])
    s = json.load(open(RESULTS / "B2_Spindler_汇总.json", encoding="utf-8"))["summary"]
    _add("Spindler", ref, s[ref]["all"]["A_self_selected"])  # 官方默认参数自选阈值口径
    s = json.load(open(RESULTS / "B1_YASA纺锤_汇总.json", encoding="utf-8"))["summary"]
    _add("YASA", ref, s["default|N1N2N3"]["overall"][ref])
df_b = pd.DataFrame(b_rows)
df_b.to_csv(RESULTS / "EXPERT_四臂_vis1vis2敏感性.csv", index=False, encoding="utf-8-sig")

ranks = {}
for ref in ["vis1", "vis2"]:
    sub = df_b[df_b["ref"] == ref].sort_values("f1_pooled", ascending=False)
    ranks[ref] = [(r["arm"], r["f1_pooled"]) for _, r in sub.iterrows()]

summary["four_arm_ranking"] = ranks
summary["four_arm_note"] = (
    "pooled F1 直接取自各臂官方汇总 JSON（include=all，Spindler 为 A_self_selected 自选阈值口径）；"
    "vis1 行 8 段（n_ref=355），vis2 行仅 6 段（n_ref=409，窗口 0-1800 s）。"
    "两列匹配窗口不同，不可逐事件互比，只读排名敏感性。"
)

# ---------- 落盘 ----------
df_seg.to_csv(RESULTS / "EXPERT_专家一致性_逐段.csv", index=False, encoding="utf-8-sig")
with open(RESULTS / "EXPERT_专家一致性_汇总.json", "w", encoding="utf-8") as fh:
    json.dump(summary, fh, ensure_ascii=False, indent=2)

print(json.dumps(summary, ensure_ascii=False, indent=2))
print()
print(df_seg.to_string())
print()
print(df_b.to_string())
