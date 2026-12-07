# -*- coding: utf-8 -*-
"""
MASS-SS2 双专家一致性分析
=========================
只用标注（不需要 PSG 波形）。回答三个问题：

  Q1  两位专家（E1/E2）之间的一致性有多高？
      -> 对称 F1、Cohen's kappa、一对一 onset 匹配的时序误差

  Q2  分歧是"阈值差异"还是"定位差异"？
      -> E1-only / E2-only / 双专家共有 三组的时长与密度特征

  Q3  能否构造"高置信参考"？
      -> 交集（both）作为保守参考、并集（either）作为宽松参考，
         为第 5 章"人工标注 != 真值"提供直接的参考质量梯度

匹配口径（与 Thesis §3.6 同源，便于跨库对照）：
  · 一对一贪心：按 onset 时间排序，两事件 onset 差 <= tau_s
    且时间区间有重叠，则配对；每个事件至多配对一次。
  · 重叠判定用真实区间 [onset, onset+duration)，不用固定窗。

用法：
    python expert_agreement_mass.py            # 全套（15 个双专家受试者）
    python expert_agreement_mass.py --tau 1.0  # 改匹配容差
    python expert_agreement_mass.py --out CSV  # 额外导出逐受试者 CSV
"""
from __future__ import print_function

import argparse
import collections
import csv
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import load_mass_ss2 as M  # noqa: E402


# --------------------------------------------------------------------------
# 匹配
# --------------------------------------------------------------------------
def match_events(A, B, tau_s=0.5):
    """一对一贪心匹配。返回 (pairs, A_only_idx, B_only_idx)。

    A、B 均为 [(onset, dur)]，已按 onset 升序。
    pairs: [(ia, ib, dt)]，dt = A.onset - B.onset
    """
    used_b = set()
    pairs = []
    a_only = []
    j_start = 0
    for ia, (a0, ad) in enumerate(A):
        a1 = a0 + ad
        matched = False
        # 从上次位置起扫，避免 O(n^2)；允许回退一点覆盖重叠事件
        j = max(0, j_start - 3)
        while j < len(B):
            b0, bd = B[j]
            if b0 - a0 > tau_s:      # B 已经超过容差，后面更远
                break
            if j not in used_b and abs(a0 - b0) <= tau_s:
                b1 = b0 + bd
                if not (a1 < b0 or b1 < a0):   # 区间有交
                    used_b.add(j)
                    pairs.append((ia, j, a0 - b0))
                    j_start = j
                    matched = True
                    break
            j += 1
        if not matched:
            a_only.append(ia)
    b_only = [j for j in range(len(B)) if j not in used_b]
    return pairs, a_only, b_only


def f1_from_counts(tp, n_a, n_b):
    """对称 F1：把 A 当参考得 P/R，把 B 当参考再得一次，取平均。

    MASS 的 E1/E2 没有谁是"金标准"，必须用对称口径，
    否则 n 少的一方当作参考时 F1 会被系统性高估。
    """
    if tp == 0 or n_a == 0 or n_b == 0:
        return 0.0
    p_a, r_a = tp / float(n_a), tp / float(n_b)
    f1_a = 2 * p_a * r_a / (p_a + r_a)
    p_b, r_b = tp / float(n_b), tp / float(n_a)
    f1_b = 2 * p_b * r_b / (p_b + r_b)
    return (f1_a + f1_b) / 2.0


def cohen_kappa(A, B, tau_s=0.5, bin_s=20.0):
    """按 20 s 分箱的 Cohen's kappa（事件有无）。

    分箱口径与分期粒度一致，便于与临床判读习惯对照。
    注意：分箱后一个 box 只记 0/1，会压缩事件数的信息，
    因此 kappa 只作补充指标，主指标是事件级对称 F1。
    """
    if not A and not B:
        return None
    end = max(A[-1][0] if A else 0, B[-1][0] if B else 0) + 1
    nb = int(end / bin_s) + 1
    ga = [0] * nb
    gb = [0] * nb
    for o, _d in A:
        ga[min(int(o / bin_s), nb - 1)] = 1
    for o, _d in B:
        gb[min(int(o / bin_s), nb - 1)] = 1
    n = nb
    agree = sum(1 for i in range(n) if ga[i] == gb[i])
    po = agree / float(n)
    pa, pb = sum(ga) / float(n), sum(gb) / float(n)
    pe = pa * pb + (1 - pa) * (1 - pb)
    if pe >= 1.0:
        return None
    return (po - pe) / (1.0 - pe)


# --------------------------------------------------------------------------
# 主分析
# --------------------------------------------------------------------------
def analyze(tau_s=0.5, n2_only=True, verbose=True):
    subs = M.list_subjects()
    dual = [s for s in subs if s not in M.NO_E2]

    rows = []
    all_pairs_dt = []
    for sub in dual:
        r = M.load_subject(sub)
        if n2_only:
            A = r.spindles_in_stage("E1")
            B = r.spindles_in_stage("E2")
        else:
            A = r.spindles("E1")
            B = r.spindles("E2")
        A = sorted(A)
        B = sorted(B)

        pairs, a_only, b_only = match_events(A, B, tau_s)
        tp = len(pairs)
        f1 = f1_from_counts(tp, len(A), len(B))
        kappa = cohen_kappa(A, B)
        dts = [abs(p[2]) for p in pairs]
        all_pairs_dt += [p[2] for p in pairs]

        # 时长特征：共有 / 仅 E1 / 仅 E2
        def dur_stats(idx, src):
            d = [src[i][1] for i in idx]
            return (statistics.median(d), len(d)) if d else (0.0, 0)

        d_both = dur_stats([p[0] for p in pairs], A)
        d_e1only = dur_stats(a_only, A)
        d_e2only = dur_stats(b_only, B)

        rows.append(dict(
            sub=sub, nE1=len(A), nE2=len(B), tp=tp,
            f1=f1, kappa=kappa,
            dt_med=statistics.median(dts) if dts else None,
            dt_p90=(sorted(dts)[int(0.9 * (len(dts) - 1))] if dts else None),
            ratio=len(B) / float(len(A)) if A else 0.0,
            both_med=d_both[0], e1only_med=d_e1only[0],
            e2only_med=d_e2only[0],
            n_e1only=len(a_only), n_e2only=len(b_only),
            stage2_h=r.stage2_seconds() / 3600.0,
        ))

    if verbose:
        print("匹配容差 tau = %.2f s | 口径 = %s | 双专家受试者 %d 人"
              % (tau_s, "N2only" if n2_only else "全时段", len(dual)))
        print()
        print("%-12s %6s %6s %6s %6s %7s %7s %6s"
              % ("subject", "nE1", "nE2", "tp", "F1", "kappa", "|dt|med", "E2/E1"))
        for r in rows:
            print("%-12s %6d %6d %6d %6.3f %7s %7s %6.2f"
                  % (r["sub"], r["nE1"], r["nE2"], r["tp"], r["f1"],
                     "-" if r["kappa"] is None else "%.3f" % r["kappa"],
                     "-" if r["dt_med"] is None else "%.3f" % r["dt_med"],
                     r["ratio"]))
        print()

        F1s = [r["f1"] for r in rows]
        Ks = [r["kappa"] for r in rows if r["kappa"] is not None]
        DTs = [r["dt_med"] for r in rows if r["dt_med"] is not None]
        print("对称 F1   : 中位 %.3f  范围 %.3f–%.3f  (SD %.3f)"
              % (statistics.median(F1s), min(F1s), max(F1s),
                 statistics.pstdev(F1s)))
        if Ks:
            print("Cohen kappa: 中位 %.3f  范围 %.3f–%.3f"
                  % (statistics.median(Ks), min(Ks), max(Ks)))
        if DTs:
            print("|dt| 中位  : 逐人中位的中位 %.3f s  范围 %.3f–%.3f s"
                  % (statistics.median(DTs), min(DTs), max(DTs)))
        print("E2/E1 事件数比: 中位 %.2f  范围 %.2f–%.2f"
              % (statistics.median([r["ratio"] for r in rows]),
                 min(r["ratio"] for r in rows),
                 max(r["ratio"] for r in rows)))
        print()

        # 池化（所有受试者合并，事件级）
        TP = sum(r["tp"] for r in rows)
        NA = sum(r["nE1"] for r in rows)
        NB = sum(r["nE2"] for r in rows)
        print("池化：TP %d | E1 %d | E2 %d | 对称 F1 %.3f"
              % (TP, NA, NB, f1_from_counts(TP, NA, NB)))
        print("      E1 被 E2 覆盖 %.1f%% | E2 被 E1 覆盖 %.1f%%"
              % (100.0 * TP / NA, 100.0 * TP / NB))
        print()

        # 分歧事件的时长特征
        print("分歧事件的时长中位（逐人中位再取中位）：")
        print("  共有  %.3f s" % statistics.median([r["both_med"] for r in rows]))
        print("  仅 E1 %.3f s" % statistics.median([r["e1only_med"] for r in rows if r["n_e1only"]]))
        print("  仅 E2 %.3f s" % statistics.median([r["e2only_med"] for r in rows if r["n_e2only"]]))
        print()

    return rows


def build_confidence_sets(tau_s=0.5):
    """构造三个参考集，供后续检测器评价使用。

    返回 {subject: {'both': [...], 'either': [...], 'E1':[...], 'E2':[...]}}
    其中 both = 双专家都标（保守/高置信）
         either = 任一专家标（宽松/高召回）
    """
    out = {}
    for sub in M.list_subjects():
        r = M.load_subject(sub)
        E1 = sorted(r.spindles_in_stage("E1"))
        has_e2 = r.has_expert("E2")
        if not has_e2:
            out[sub] = dict(E1=E1, E2=None, both=None, either=None)
            continue
        E2 = sorted(r.spindles_in_stage("E2"))
        pairs, a_only, b_only = match_events(E1, E2, tau_s)
        both = [E1[ia] for ia, ib, _ in pairs]
        either = sorted(E1 + [E2[ib] for ib in b_only])
        out[sub] = dict(E1=E1, E2=E2, both=both, either=either)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=0.5,
                    help="onset 匹配容差（秒，默认 0.5）")
    ap.add_argument("--all-stage", action="store_true",
                    help="用全时段口径（默认 N2only）")
    ap.add_argument("--out", default=None, help="导出逐受试者 CSV 路径")
    ap.add_argument("--taus", default=None,
                    help="敏感性：逗号分隔多个 tau，如 0.25,0.5,1.0")
    args = ap.parse_args()

    if args.taus:
        print("=== tau 敏感性（事件级对称 F1）===")
        print("%-8s %8s %8s %8s" % ("tau", "池化F1", "逐人中位", "逐人SD"))
        subs = [s for s in M.list_subjects() if s not in M.NO_E2]
        for t in [float(x) for x in args.taus.split(",")]:
            rows = analyze(tau_s=t, n2_only=not args.all_stage, verbose=False)
            TP = sum(r["tp"] for r in rows)
            NA = sum(r["nE1"] for r in rows)
            NB = sum(r["nE2"] for r in rows)
            F = [r["f1"] for r in rows]
            print("%-8.2f %8.3f %8.3f %8.3f"
                  % (t, f1_from_counts(TP, NA, NB),
                     statistics.median(F), statistics.pstdev(F)))
        print()

    rows = analyze(tau_s=args.tau, n2_only=not args.all_stage)

    # 参考集规模对照
    print("=== 三种参考集的规模（N2only，tau=%.2f）===" % args.tau)
    conf = build_confidence_sets(args.tau)
    n_e1 = n_e2 = n_both = n_either = 0
    for sub, d in sorted(conf.items()):
        if d["E2"] is None:
            n_e1 += len(d["E1"])
            continue
        n_e1 += len(d["E1"]); n_e2 += len(d["E2"])
        n_both += len(d["both"]); n_either += len(d["either"])
    print("  E1 单专家      %6d 事件（19 人）" % n_e1)
    print("  E2 单专家      %6d 事件（15 人）" % n_e2)
    print("  交集 both      %6d 事件（15 人，高置信）" % n_both)
    print("  并集 either    %6d 事件（15 人，高召回）" % n_either)
    print()
    print("  相对 E1 的比例：both %.1f%% | either %.1f%%"
          % (100.0 * n_both / sum(len(conf[s]["E1"]) for s in conf),
             100.0 * n_either / sum(len(conf[s]["E1"]) for s in conf)))

    if args.out:
        keys = ["sub", "nE1", "nE2", "tp", "f1", "kappa", "dt_med", "dt_p90",
                "ratio", "both_med", "e1only_med", "e2only_med",
                "n_e1only", "n_e2only", "stage2_h"]
        with open(args.out, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: r[k] for k in keys})
        print()
        print("逐受试者 CSV 已写入：%s" % args.out)