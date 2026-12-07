# -*- coding: utf-8 -*-
"""
nap_joint_permutation.py — 回应 DeepSeek 第 2 轮「新建议 2」：
NAP 四导联联合置换检验（SUMO vs Spindler 的 pooled F1 差值在四个导联上是否一致为正）。

设计
----
- 数据：GPT二审_材料包/2_结果表/NAP_外部验证_逐记录.csv（16 条记录 × 4 导联 × 2 口径 × 4 臂，
  pooled 排除无参考记录 suj12_l2nap_day1? 的机制按 NAP_外部验证_pooled.csv 口径）。
- 同一受试者有多条记录（如 suj11_l2nap_day2/suj11_l5nap_day1），以「受试者」为重采样单位
  （8 名），在其全部记录、四个导联内先汇总事件计数再算 pooled F1。
- 检验：观测统计量 T = 四个导联 pooled F1(SUMO) − pooled F1(Spindler) 的最小值（要求四导联同向为正）。
  零假设 = SUMO 与 Spindler 无系统差异（在受试者层面随机交换两臂标签）。
  置换以受试者为整体进行（8 名受试者的标签整体交换），B = 10000。
- 保守性说明：该检验以受试者为独立单位，但仍保留记录嵌套结构；结果为探索性描述证据，
  不替代任何校正后检验。

产物（写 03_输出结果/03_结果表与图表/）：
  NAP_四导联联合置换检验.{csv,json}
"""
import os
import io
import csv
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
OUT = os.path.join(WORK, "03_输出结果", "03_结果表与图表")
SRC = os.path.join(WORK, "03_输出结果", "GPT二审_材料包", "2_结果表", "NAP_外部验证_逐记录.csv")
CSV_OUT = os.path.join(OUT, "NAP_四导联联合置换检验.csv")
JSON_OUT = os.path.join(OUT, "NAP_四导联联合置换检验.json")

RNG = np.random.default_rng(20261015)
B = 10000
SUBJ = {}  # rec -> 受试者 id（sujXX）
TAU_STR = "onset τ=0.5 s"


def subj_of(rec):
    return rec.split("_")[0]  # 'suj11_l2nap_day2' -> 'suj11'


def pooled_f1(recs, arm, ch, include):
    """在给定 rec 子集、导联、口径下加总命中/漏检后算 pooled F1。"""
    tp = fp = fn = 0
    for r in recs:
        if r["arm"] != arm or r["ch"] != ch or r["include"] != include:
            continue
        tp += int(r["hits"])
        fp += int(r["fp"])
        fn += int(r["fn"])
    if tp + fp == 0 or tp + fn == 0:
        return 0.0
    p = tp / (tp + fp)
    r_ = tp / (tp + fn)
    return 2 * p * r_ / (p + r_) if (p + r_) > 0 else 0.0


def load():
    rows = []
    with open(SRC, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append(r)
    return rows


def main():
    rows = load()
    # 通过 include 全时段（论文 NAP 主口径为 all）计算
    include = "all"
    # pooled 排除 n_ref=0 记录（与 NAP_外部验证_pooled.csv 同口径）
    nref_zero = {r["rec"] for r in rows if int(r["n_ref"]) == 0}
    rows = [r for r in rows if r["rec"] not in nref_zero]
    recs_all = sorted({r["rec"] for r in rows})
    chs = ["C3", "C4", "Cz", "Fz"]
    subj_list = sorted({subj_of(r) for r in recs_all})
    print("纳入记录数:", len(recs_all), "| 受试者数:", len(subj_list), "| 导联:", chs)

    # 观测：四导联 pooled F1 差值
    obs_diff = {}
    for ch in chs:
        f1s = pooled_f1(rows, "sumo", ch, include)
        f1b = pooled_f1(rows, "spindler", ch, include)
        obs_diff[ch] = f1s - f1b
    T_obs = min(obs_diff.values())
    print("观测 pooled F1 差值(SUMO−Spindler):", {k: round(v, 4) for k, v in obs_diff.items()})
    print("观测统计量 T = min(四导联差) = %.4f" % T_obs)

    # 置换：按受试者整体交换 SUMO/Spindler 标签（对同一受试者的全部记录、导联同时交换）
    # 即把该受试者所有记录的 arm 字段在 sumo<->spindler 之间互换
    extreme = 0
    for b in range(B):
        flip = set(s for s in subj_list if RNG.random() < 0.5)
        diffs = []
        for ch in chs:
            f1a = pooled_f1(rows, "sumo", ch, include, flip)
            f1b = pooled_f1(rows, "spindler", ch, include, flip)
            diffs.append(f1a - f1b)
        if min(diffs) >= T_obs:
            extreme += 1
    p = extreme / B
    print("置换检验 p = %d/%d = %.4f" % (extreme, B, p))

    out = {
        "include": include,
        "匹配口径": TAU_STR,
        "重采样单位": "受试者（8 名，记录嵌套于受试者内）",
        "B": B,
        "随机种子": 20261015,
        "观测_差值_SUMO减Spindler": {ch: round(v, 4) for ch, v in obs_diff.items()},
        "观测_统计量_T_min": round(float(T_obs), 4),
        "置换p值": round(float(p), 6),
        "极端次数": extreme,
        "解释限定": "以受试者为独立单位的探索性描述证据；同一受试者多记录共享生理与记录条件，"
                    "未建模受试者内相关；不构成统计检验确认的普遍优势。",
    }
    os.makedirs(OUT, exist_ok=True)
    with io.open(JSON_OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    with io.open(CSV_OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ch", "f1_sumo", "f1_spindler", "diff", "T_min", "p_perm"])
        for ch in chs:
            w.writerow([ch, round(pooled_f1(rows, "sumo", ch, include), 4),
                        round(pooled_f1(rows, "spindler", ch, include), 4),
                        round(obs_diff[ch], 4), round(T_obs, 4), round(p, 6)])
    print("写入:", JSON_OUT, CSV_OUT)


def pooled_f1(rows, arm, ch, include, flip=None):
    """与全局 pooled_f1 相同，但支持置换（flip: 交换 sumo/spindler 的受试者集合）。"""
    tp = fp = fn = 0
    for r in rows:
        if r["ch"] != ch or r["include"] != include:
            continue
        a = r["arm"]
        if flip is not None and subj_of(r["rec"]) in flip:
            if a == "sumo":
                a = "spindler"
            elif a == "spindler":
                a = "sumo"
        if a != arm:
            continue
        tp += int(r["hits"])
        fp += int(r["fp"])
        fn += int(r["fn"])
    if tp + fp == 0 or tp + fn == 0:
        return 0.0
    p = tp / (tp + fp)
    r_ = tp / (tp + fn)
    return 2 * p * r_ / (p + r_) if (p + r_) > 0 else 0.0


if __name__ == "__main__":
    main()