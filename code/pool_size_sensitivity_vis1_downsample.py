# -*- coding: utf-8 -*-
"""
v34 补算①（回应 DeepSeek v33 意见 #1）：参考事件池规模的敏感性分析

问题：表 3-5 的 ΔF1（换 vis1→vis2）与「参考池规模 289→198」混在一起，
      无法判断读数移动有多少来自分母规模、多少来自标注者判读习惯。

设计（分母对齐的随机反事实）：
  - 固定同一批检测事件（excerpt 1-6、include=all、0-1000 s 窗，与
    expert_same_condition_rerun.py 完全一致，检测直接读存档 npy）；
  - 把 vis1 参考池按片段等比下采样到 198 个事件（largest remainder 精确分配，
    每片目标 n_i' = 198 * n_i / 289，总量恰为 198，与 vis2 池规模相等）；
  - B = 10000 次重复，每次片内无放回随机抽取，用同一 onset 一对一贪心匹配
    （τ = 0.5 s）重算四臂 pooled F1；
  - 对照三个锚点：vis1 原池 F1（289）、vis2 实际 F1（198）、下采样分布。

输出：
  03_输出结果/03_结果表与图表/EXPERT_参考池规模敏感性.csv
  03_输出结果/03_结果表与图表/EXPERT_参考池规模敏感性.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(HERE))
RESULTS = WORK / "03_输出结果" / "03_结果表与图表"
LOGDIR = HERE / "_运行日志"

EXCERPTS = [1, 2, 3, 4, 5, 6]
WIN = (0.0, 1000.0)
TAU = 0.5
B = 10000
SEED = 20261015
TARGET_NREF = 198          # = vis2 池规模
ARMS = ['YASA', 'Spindler', 'SUMO', 'OpenSpindleNet']

import load_dreams_spindle as LD                     # noqa: E402


def pools(i):
    """与 expert_same_condition_rerun.py 逐字一致的参考池窗口过滤。"""
    L = LD.load_excerpt(i, do_preprocess=False)
    ev1 = np.asarray(L['events']['vis1'], float)
    ev2 = np.asarray(L['events']['vis2'], float)
    on1 = ev1[(ev1[:, 0] >= WIN[0]) & (ev1[:, 1] <= WIN[1])][:, 0]
    on2 = ev2[(ev2[:, 0] >= WIN[0]) & (ev2[:, 0] < WIN[1])][:, 0]
    return on1, on2


def det_onsets(i, arm):
    ev = np.load(LOGDIR / f'_samecond_det_ex{i}_{arm}.npy')
    return np.asarray([float(s) for s in ev[:, 0] if WIN[0] <= s < WIN[1]], float)


def cand_sorted(on_ref, on_det, tau=TAU):
    """全部 (距离, ref_i, det_j) 候选，按 (d, i, j) 升序——与原始脚本的
    cand.sort()（元组序）一致，保证滤掉被删参考后的子序列仍是原贪心的顺序。"""
    ref = np.asarray(on_ref, float)
    det = np.asarray(on_det, float)
    d = np.abs(ref[:, None] - det[None, :])
    ii, jj = np.nonzero(d <= tau)
    dd = d[ii, jj]
    order = np.lexsort((jj, ii, dd))
    return ii[order], jj[order]


def greedy_count(cand_i, cand_j, keep):
    """在 keep 掩码（参考事件存活）下按原顺序贪心，返回匹配数。"""
    used_i = bytearray(len(keep))
    used_j = {}
    m = 0
    for a, b in zip(cand_i.tolist(), cand_j.tolist()):
        if not keep[a] or used_i[a] or b in used_j:
            continue
        used_i[a] = 1
        used_j[b] = 1
        m += 1
    return m


def pooled_f1(matched, n_det, n_ref):
    p = matched / n_det if n_det else 0.0
    r = matched / n_ref if n_ref else 0.0
    return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


def largest_remainder(counts, total):
    """把 total 按 counts 比例分配到各元素，和恰为 total。"""
    raw = np.asarray(counts, float) * total / sum(counts)
    base = np.floor(raw).astype(int)
    rem = total - base.sum()
    order = np.argsort(-(raw - base))
    for k in range(rem):
        base[order[k % len(base)]] += 1
    return base


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)

    # ---------- 载入锚点数据 ----------
    data = {}
    n1_tot = 0
    for i in EXCERPTS:
        on1, on2 = pools(i)
        n1_tot += len(on1)
        data[i] = dict(on1=on1, on2=on2, n1=len(on1), n2=len(on2), arms={})
        for arm in ARMS:
            data[i]['arms'][arm] = det_onsets(i, arm)
    assert n1_tot == 289, f'vis1 池应为 289，实得 {n1_tot}'
    n2_tot = sum(data[i]['n2'] for i in EXCERPTS)
    assert n2_tot == 198, f'vis2 池应为 198，实得 {n2_tot}'

    # 每片下采样目标数（固定，跨重复不变）
    alloc = largest_remainder([data[i]['n1'] for i in EXCERPTS], TARGET_NREF)
    print('每片 vis1 事件数 :', {i: data[i]['n1'] for i in EXCERPTS})
    print('每片下采样目标数 :', dict(zip(EXCERPTS, alloc.tolist())), '合计', alloc.sum())

    # ---------- 每个臂 × 片段：预排序候选 + 原池/vis2 锚点 ----------
    for i in EXCERPTS:
        for arm in ARMS:
            d = data[i]['arms'][arm]
            ci, cj = cand_sorted(data[i]['on1'], d)
            # 原池全保留时的匹配数（复算 vis1 锚点）
            m_full = greedy_count(ci, cj, np.ones(len(data[i]['on1']), bool))
            m_vis2 = greedy_count(*cand_sorted(data[i]['on2'], d),
                                  np.ones(len(data[i]['on2']), bool))
            data[i]['arms'][arm] = dict(
                det=d, cand_i=ci, cand_j=cj,
                m_full=m_full, m_vis2=m_vis2,
                n_det=len(d), n1=len(data[i]['on1']))

    # ---------- B 次重复 ----------
    f1_ds = {arm: np.empty(B) for arm in ARMS}
    for rep in range(B):
        # 每片独立抽取存活子集
        keep = {}
        for k, i in enumerate(EXCERPTS):
            on1 = data[i]['on1']
            idx = rng.choice(len(on1), size=int(alloc[k]), replace=False)
            mask = np.zeros(len(on1), bool)
            mask[idx] = True
            keep[i] = mask
        for arm in ARMS:
            m = 0
            nd = 0
            for i in EXCERPTS:
                a = data[i]['arms'][arm]
                m += greedy_count(a['cand_i'], a['cand_j'], keep[i])
                nd += a['n_det']
            f1_ds[arm][rep] = pooled_f1(m, nd, TARGET_NREF)
        if (rep + 1) % 2000 == 0:
            print(f'  replicate {rep + 1}/{B}  ({time.time() - t0:.0f}s)')

    # ---------- 汇总 ----------
    rows = []
    meta = {'design': ('固定同一批检测事件（excerpt 1-6, include=all, 0-1000 s, onset 一对一贪心 τ=0.5 s）；'
                       'vis1 池按片段等比下采样至 198（largest remainder 精确分配），片内无放回随机抽取；'
                       'B = 10000 次重复'),
            'B': B, 'seed': SEED, 'target_nref': TARGET_NREF,
            'alloc': {str(i): int(alloc[k]) for k, i in enumerate(EXCERPTS)},
            'per_arm': {}}
    for arm in ARMS:
        m_full = sum(data[i]['arms'][arm]['m_full'] for i in EXCERPTS)
        m_v2 = sum(data[i]['arms'][arm]['m_vis2'] for i in EXCERPTS)
        nd = sum(data[i]['arms'][arm]['n_det'] for i in EXCERPTS)
        f1_v1 = pooled_f1(m_full, nd, 289)
        f1_v2 = pooled_f1(m_v2, nd, 198)
        ds = f1_ds[arm]
        lo, hi = np.percentile(ds, [2.5, 97.5])
        rows.append(dict(
            arm=arm, n_det=nd,
            f1_vis1_289=round(f1_v1, 4),
            f1_ds198_mean=round(float(ds.mean()), 4),
            f1_ds198_sd=round(float(ds.std(ddof=1)), 4),
            f1_ds198_ci_lo=round(float(lo), 4), f1_ds198_ci_hi=round(float(hi), 4),
            f1_vis2_198=round(f1_v2, 4),
            observed_delta=round(f1_v2 - f1_v1, 4),
            size_effect=round(float(ds.mean()) - f1_v1, 4),
            composition_residual=round(f1_v2 - float(ds.mean()), 4),
            p_vis2_outside=round(float((ds >= f1_v2).mean()), 4),
        ))
        meta['per_arm'][arm] = dict(
            matched_vis1=int(m_full), matched_vis2=int(m_v2), n_det=int(nd),
            f1_vis1=round(f1_v1, 4), f1_vis2=round(f1_v2, 4),
            f1_ds_mean=round(float(ds.mean()), 4), f1_ds_sd=round(float(ds.std(ddof=1)), 4),
            f1_ds_ci=[round(float(lo), 4), round(float(hi), 4)],
            p_vis2_outside=round(float((ds >= f1_v2).mean()), 4))

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / 'EXPERT_参考池规模敏感性.csv', index=False, encoding='utf-8-sig')
    with open(RESULTS / 'EXPERT_参考池规模敏感性.json', 'w', encoding='utf-8') as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)

    print(f'\n== 参考池规模敏感性（B = {B}，{time.time() - t0:.0f}s）==')
    print(df.to_string(index=False))
    print('\n说明：size_effect = 下采样均值 − vis1 原值（纯分母规模的机械效应）；')
    print('      composition_residual = vis2 实际 − 下采样均值（超出规模效应的部分）；')
    print('      p_vis2_outside = 下采样分布中 ≥ vis2 实际值的比例（越小 = vis2 越难用规模解释）。')


if __name__ == '__main__':
    main()
