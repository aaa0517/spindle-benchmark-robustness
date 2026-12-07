#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""match_tau_sensitivity_real.py —— ⭐ 真实臂匹配口径敏感性（τ 连续扫描 + 排序稳定性）

【为什么做这个】
  主表 F1 全部基于「重叠即命中（Hit，允许一对多）」。审稿人一定会问：
    「F1 = .654 换一个匹配容差还成立吗？四个算法的排序会不会变？」
  此前只有零散的三档固定实验（hit / intersect 固定 0.2 / onset 固定 0.3），
  没有「容差连续变化时排序是否稳定」这条最直接的稳健性证据。

【⚠️ 数据源铁律（本脚本第一版曾踩坑）】
  不能复用 `_运行日志/_detcache/*.npz`。那是 `build_det_cache.py` 给级联脚本
  (run_cascade / run_n2_calib) 准备的缓存，口径与主表**不同**：
    YASA  缓存 n_det=114 vs 主表 93（缓存用 hypno=None，主表用 hypno=技师分期 + include=N1N2N3）
    Spindler 缓存 n_det=525 vs 主表 431（缓存不是逐段自选参）
  SUMO / OSPN 两臂缓存恰好与主表一致（273/864），但不能因此就信两臂、不信另两臂。
  → 本脚本**直接调用四个官方脚本的检测函数**，并逐臂断言 n_det/tp 与主表完全一致。

【口径（与主表一致）】
  - 参考：vis1，窗口 (0, 1000) s，n_ref = 355
  - 各臂参数：YASA default + include=N1N2N3；Spindler 逐段自选参 (A_N/A_T)；
    SUMO / OSPN 官方默认、全时段
  - 匹配：onset 一对一贪心（tp_det == tp_ref），门限 |Δstart| <= τ
  - 逐段加总 → pooled
  - ⚠️ Hit（一对多）与 onset（一对一）计数基数不同 → **只比排序与趋势，不比数值大小**

【产物】
  MATCH_tau敏感性.{csv,json} + _逐段.csv + _排名.csv
  匹配口径敏感性_真实臂_20261105.md
"""
from __future__ import annotations

import os
import sys
import json
import time
import argparse

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
CACHE = os.path.join(HERE, '_运行日志', '_matchtau_cache')
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
REP = os.path.join(WORK, '03_输出结果', '01_报告文档')

sys.path.insert(0, HERE)

WIN = (0.0, 1000.0)
TAUS = [0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75, 1.00,
        1.25, 1.50, 1.75, 2.00]

CN = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler',
      'B4_SUMO': 'SUMO', 'B5_OSPN': 'OpenSpindleNet'}
ARMS = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']

# 主表权威值（跨导联合计 / 全时段），硬校验用 —— 来自 主表_四算法两口径.csv
AUTH = {'B1_YASA': dict(n_det=93, tp=86, f1=0.383929),
        'B2_Spindler': dict(n_det=431, tp=230, f1=0.586388),
        'B4_SUMO': dict(n_det=273, tp=206, f1=0.654247),
        'B5_OSPN': dict(n_det=864, tp=328, f1=0.534256)}


# ── 检测：复刻官方脚本口径 ────────────────────────────────────────
def _wl(ev, t0, t1):
    ev = np.asarray(ev, dtype='float64').reshape(-1, 2)
    if ev.shape[0] == 0:
        return ev
    return ev[(ev[:, 0] >= t0) & (ev[:, 1] <= t1)]


def detect_yasa():
    """YASA default + include=N1N2N3（主表口径），返回 {excerpt: ev}。"""
    import load_dreams_spindle as LD
    import run_b1_yasa_spindle as B1
    out = {}
    for i in range(1, 9):
        L = LD.load_excerpt(i, tmax=WIN[1])
        ev = B1.detect(L, include=(1, 2, 3), pkw=dict())
        out[i] = _wl(ev, *WIN)
    return out


def detect_spindler():
    """Spindler 逐段自选参 (A_N/A_T)，返回 {excerpt: ev}。"""
    import load_dreams_spindle as LD
    import run_b2_spindler as B2

    J = json.load(open(os.path.join(RES, 'B2_Spindler_汇总.json'), encoding='utf-8'))
    sec = J['summary']['vis1']['all']
    A_N = sec['A_N']
    A_T = sec['A_T']

    def pick(arr):
        # A_N/A_T 可能是 dict{excerpt: val} 或 list
        if isinstance(arr, dict):
            return {int(k.lstrip('ex')) if isinstance(k, str) else int(k): float(v)
                    for k, v in arr.items()}
        return {i + 1: float(v) for i, v in enumerate(arr)}

    dn, dt = pick(A_N), pick(A_T)
    out = {}
    for i in range(1, 9):
        L = LD.load_excerpt(i)
        x, fs = L['x'], L['fs']
        xb = B2.bandpass(x, fs)
        n_atoms = int(round(B2.N_ATOMS_PER_SEC * (x.size / fs)))
        mp = B2.get_mp(i, xb, fs, n_atoms, force=False, verbose=False)
        ev = B2.detect_at(mp, fs, dn[i], dt[i], WIN, include_mask=None)
        out[i] = _wl(np.asarray(ev, dtype='float64'), *WIN)
    return out


def detect_sumo():
    import load_dreams_spindle as LD
    import run_b4_sumo as B4
    B4.load_sumo(verbose=False)
    out = {}
    for i in range(1, 9):
        L = LD.load_excerpt(i, do_preprocess=False)
        x100, fs = B4.sumo_preprocess(L['x_raw'], L['fs_raw'])
        sv = B4.sumo_detect_at_100(x100, seg_sec=B4.SEG_SEC, whole=False, verbose=False)
        ev = B4.vec_to_events(sv, fs)
        out[i] = _wl(ev, *WIN)
    return out


def detect_ospn():
    import load_dreams_spindle as LD
    import run_b5_ospn as B5
    out = {}
    for i in range(1, 9):
        L = LD.load_excerpt(i, do_preprocess=False)
        # ⚠️ to_250 只返回重采样后的信号（采样率恒为 250 Hz），不是 tuple
        x250 = B5.to_250(L['x_raw'], L['fs_raw'])
        ev = B5.ospn_detect(x250, verbose=False)
        out[i] = _wl(np.asarray(ev, dtype='float64'), *WIN)
    return out


DETECT = {'B1_YASA': detect_yasa, 'B2_Spindler': detect_spindler,
          'B4_SUMO': detect_sumo, 'B5_OSPN': detect_ospn}


# ── 匹配 ────────────────────────────────────────────────────────
def _greedy(score, accepts, nr):
    nd = score.shape[0]
    order = np.argsort(-score, axis=None)
    used_d = np.zeros(nd, dtype=bool)
    used_r = np.zeros(nr, dtype=bool)
    tp = 0
    for idx in order:
        i, j = divmod(int(idx), nr)
        if used_d[i] or used_r[j] or not accepts.flat[idx]:
            continue
        used_d[i] = used_r[j] = True
        tp += 1
    return tp


def match_onset_tau(det, ref, tau):
    det = np.asarray(det, dtype='float64').reshape(-1, 2)
    ref = np.asarray(ref, dtype='float64').reshape(-1, 2)
    nd, nr = det.shape[0], ref.shape[0]
    if nd == 0 or nr == 0:
        return dict(n_det=nd, n_ref=nr, tp=0, fp=nd, fn=nr,
                    recall=0.0, precision=0.0, f1=0.0)
    d = np.abs(det[:, 0:1] - ref[None, :, 0])
    tp = _greedy(-d, d <= tau, nr)
    R, P = tp / nr, tp / nd
    return dict(n_det=nd, n_ref=nr, tp=int(tp), fp=int(nd - tp), fn=int(nr - tp),
                recall=float(R), precision=float(P),
                f1=float(2 * R * P / (R + P)) if (R + P) else 0.0)


def match_hit(det, ref):
    import spindler as SP
    return SP.match_events_multi(det, ref, method='hit')


# ── 主流程 ──────────────────────────────────────────────────────
def load_refs():
    import load_dreams_spindle as LD
    refs = {}
    for i in range(1, 9):
        L = LD.load_excerpt(i, tmax=WIN[1])
        ev = L['events'].get('vis1')
        refs[i] = None if ev is None else LD.in_window(ev, WIN[0], WIN[1])
    return refs


def get_det(arm, recompute=False):
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, '%s.npz' % arm)
    if os.path.exists(p) and not recompute:
        z = np.load(p)
        print('  [缓存] %s（%d 段）' % (arm, len(z.files)))
        return {int(k[2:]): z[k] for k in z.files}
    print('  [检测] %s ...' % arm)
    t0 = time.time()
    d = DETECT[arm]()
    np.savez_compressed(p, **{'ex%d' % k: v for k, v in d.items()})
    print('         完成 %.1f s，共 %d 个检出'
          % (time.time() - t0, sum(v.shape[0] for v in d.values())))
    return d


def rank_of(d):
    order = sorted(d, key=lambda k: -d[k])
    return {k: i + 1 for i, k in enumerate(order)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--taus', nargs='*', type=float, default=TAUS)
    ap.add_argument('--arms', nargs='*', default=None)
    ap.add_argument('--recompute', action='store_true', help='忽略检测缓存重跑')
    ap.add_argument('--report', action='store_true')
    args = ap.parse_args()

    taus = sorted(args.taus)
    arms = ARMS if args.arms is None else args.arms

    os.makedirs(RES, exist_ok=True)
    refs = load_refs()
    n_ref = int(sum(0 if r is None else len(r) for r in refs.values()))
    print('参考事件（vis1 / 0–1000 s）：n_ref = %d' % n_ref)
    assert n_ref == 355, 'n_ref 应为 355，实测 %d —— 口径错' % n_ref

    rows, seg_rows, anchor, det_map = [], [], {}, {}

    for arm in arms:
        det = get_det(arm, recompute=args.recompute)
        det_map[arm] = det

        # ── 锚定：Hit 必须复现主表 ──
        tp_d = tp_r = fp = fn = nd = 0
        for i in sorted(refs):
            if refs[i] is None:
                continue
            m = match_hit(det[i], refs[i])
            tp_d += m['tp_det']; tp_r += m['tp_ref']
            fp += m['fp']; fn += m['fn']; nd += m['n_det']
        R = tp_r / (tp_r + fn) if (tp_r + fn) else 0.0
        P = tp_d / (tp_d + fp) if (tp_d + fp) else 0.0
        f1_hit = 2 * R * P / (R + P) if (R + P) else 0.0
        a = AUTH[arm]
        assert nd == a['n_det'], \
            '%s 锚定失败：Hit n_det=%d，主表 %d（数据源口径不一致）' % (arm, nd, a['n_det'])
        assert abs(tp_d - a['tp']) <= 1, \
            '%s 锚定失败：Hit tp_det=%.0f，主表 %d' % (arm, tp_d, a['tp'])
        assert abs(f1_hit - a['f1']) < 0.002, \
            '%s 锚定失败：F1=%.4f，主表 %.3f' % (arm, f1_hit, a['f1'])
        anchor[arm] = dict(n_det=int(nd), tp_det=float(tp_d), tp_ref=float(tp_r),
                           precision=float(P), recall=float(R), f1=float(f1_hit))
        print('  [锚] %-14s n_det=%-4d tp=%-4.0f F1=%.4f ✓ 与主表一致'
              % (CN[arm], nd, tp_d, f1_hit))
        rows.append(dict(arm=arm, algorithm=CN[arm], tau=np.nan, method='hit_anchor',
                         n_det=int(nd), n_ref=n_ref, tp=int(tp_r),
                         fp=int(fp), fn=int(fn), recall=float(R),
                         precision=float(P), f1=float(f1_hit)))

        # ── τ 扫描 ──
        for tau in taus:
            tp = fpn = fnn = nd2 = 0
            for i in sorted(refs):
                if refs[i] is None:
                    continue
                m = match_onset_tau(det[i], refs[i], tau)
                tp += m['tp']; fpn += m['fp']; fnn += m['fn']; nd2 += m['n_det']
                seg_rows.append(dict(arm=arm, algorithm=CN[arm], tau=tau, excerpt=i,
                                     n_det=m['n_det'], n_ref=m['n_ref'],
                                     tp=m['tp'], fp=m['fp'], fn=m['fn'],
                                     recall=m['recall'], precision=m['precision'],
                                     f1=m['f1']))
            R = tp / n_ref
            P = tp / nd2 if nd2 else 0.0
            rows.append(dict(arm=arm, algorithm=CN[arm], tau=tau, method='onset_1to1',
                             n_det=int(nd2), n_ref=n_ref, tp=int(tp),
                             fp=int(fpn), fn=int(fnn), recall=float(R),
                             precision=float(P),
                             f1=float(2 * R * P / (R + P)) if (R + P) else 0.0))

    df = pd.DataFrame(rows)
    seg = pd.DataFrame(seg_rows)
    ons = df[df['method'] == 'onset_1to1']

    rk_rows = []
    for tau, g in ons.groupby('tau'):
        d = dict(zip(g['arm'], g['f1']))
        r = rank_of(d)
        ordr = ' > '.join(CN[k] for k in sorted(d, key=lambda x: -d[x]))
        rk_rows.append(dict(tau=tau,
                            **{'f1_' + k: d[k] for k in d},
                            **{'rank_' + k: r[k] for k in r},
                            order=ordr))
    rk = pd.DataFrame(rk_rows).sort_values('tau').reset_index(drop=True)
    df['rank'] = np.nan
    for tau, g in ons.groupby('tau'):
        r = rank_of(dict(zip(g['arm'], g['f1'])))
        for a, v in r.items():
            df.loc[(df['arm'] == a) & (df['tau'] == tau), 'rank'] = v

    df.to_csv(os.path.join(RES, 'MATCH_tau敏感性.csv'), index=False, encoding='utf-8-sig')
    seg.to_csv(os.path.join(RES, 'MATCH_tau敏感性_逐段.csv'), index=False, encoding='utf-8-sig')
    rk.to_csv(os.path.join(RES, 'MATCH_tau敏感性_排名.csv'), index=False, encoding='utf-8-sig')

    # ── 打印 ──
    cols = ['f1_' + a for a in arms]
    print('\n' + '=' * 100)
    print('%-8s' % 'τ(s)' + ''.join('%-14s' % CN[a] for a in arms) + '排序')
    print('-' * 100)
    for _, r in rk.iterrows():
        print('%-8.3f' % r['tau'] + ''.join('%-14.3f' % r[c] for c in cols) + r['order'])
    print('-' * 100)
    print('%-8s' % 'Hit锚' + ''.join('%-14.3f' % anchor[a]['f1'] for a in arms)
          + '（主表口径，一对多，不作逐值比较）')
    print('=' * 100)

    champs = rk['order'].str.split(' > ').str[0].value_counts().to_dict()
    print('\n冠军统计（%d 个 τ）：%s' % (len(rk), champs))
    sumo_n = int(rk['order'].str.startswith('SUMO').sum())
    print('SUMO 排第一：%d/%d 个 τ' % (sumo_n, len(rk)))

    rel = {}
    for a in arms:
        s = ons[ons['arm'] == a].set_index('tau')['f1']
        rel[a] = dict(min=float(s.min()), max=float(s.max()),
                      at_min_tau=float(s.loc[min(taus)]),
                      at_max_tau=float(s.loc[max(taus)]),
                      hit_anchor=float(anchor[a]['f1']),
                      span=float(s.max() - s.min()))
        print('  %-14s F1 ∈ [%.3f, %.3f]，τ=%.2f→%.3f，Hit 锚 %.3f，跨度 %.3f'
              % (CN[a], s.min(), s.max(), max(taus), s.loc[max(taus)],
                 anchor[a]['f1'], s.max() - s.min()))

    out = dict(win=list(WIN), n_ref=n_ref, taus=[float(t) for t in taus],
               anchor=anchor,
               champion_counts={k: int(v) for k, v in champs.items()},
               sumo_first_n=sumo_n, n_tau=int(len(rk)),
               f1_range_by_arm=rel,
               ranking_by_tau=rk.to_dict(orient='records'),
               data_source='四臂官方脚本检测函数（非 _detcache）；逐臂 n_det/tp 与主表断言一致')
    with open(os.path.join(RES, 'MATCH_tau敏感性.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('\n产物 -> %s' % os.path.join(RES, 'MATCH_tau敏感性.csv'))

    if args.report:
        write_report(rk, anchor, out, arms, cols)


def write_report(rk, anchor, out, arms, cols):
    L = []
    A = L.append
    A('# 匹配口径敏感性（真实臂）：F1 与排序是否随容差改变')
    A('')
    A('> 目的：回应「主表 F1 建立在重叠命中（Hit，允许一对多）之上，换容差还成立吗」。')
    A('> 数据：DREAMS 8 段真实 EEG（8 名不同受试者），参考 vis1、窗口 0–1000 s，n_ref = %d。'
      % out['n_ref'])
    A('> 检测：直接调用四臂官方脚本的检测函数，逐臂 `n_det` / `tp` 与主表**断言一致**后才计算。')
    A('')
    A('## 1 口径说明')
    A('')
    A('- **Hit 锚**（主表口径）：任意重叠即命中，允许一对多，`tp_det ≠ tp_ref` 属正常。')
    A('- **onset 一对一**（本报告扫描线）：`|Δstart| ≤ τ` 且双向唯一贪心，`tp_det = tp_ref`。')
    A('- ⚠️ 两种口径的 tp 基数不同，**只比排序与趋势，不逐值比大小**。')
    A('- 硬校验（脚本内置，任一不过即崩溃）：n_ref == 355；四臂 Hit 的 n_det/tp/F1 与主表一致。')
    A('')
    A('## 2 Hit 锚（复现主表）')
    A('')
    A('| 算法 | 检出数 | 命中 | 精确率 | 召回率 | F1 |')
    A('| --- | --- | --- | --- | --- | --- |')
    for a in arms:
        b = anchor[a]
        A('| %s | %d | %.0f | %.3f | %.3f | **%.3f** |'
          % (CN[a], b['n_det'], b['tp_det'], b['precision'], b['recall'], b['f1']))
    A('')
    A('## 3 τ 扫描：F1 与排名')
    A('')
    A('| τ (s) | ' + ' | '.join(CN[a] for a in arms) + ' | 排序 |')
    A('| --- | ' + ' | '.join('---' for _ in arms) + ' | --- |')
    for _, r in rk.iterrows():
        A('| %.3f | ' % r['tau'] + ' | '.join('%.3f' % r[c] for c in cols)
          + ' | %s |' % r['order'])
    A('')
    A('## 4 逐臂容差敏感性')
    A('')
    A('| 算法 | F1 最小 | F1 最大 | τ=%.2f | Hit 锚 | 跨度 |' % max(out['taus']))
    A('| --- | --- | --- | --- | --- | --- |')
    for a in arms:
        r = out['f1_range_by_arm'][a]
        A('| %s | %.3f | %.3f | %.3f | %.3f | %.3f |'
          % (CN[a], r['min'], r['max'], r['at_max_tau'], r['hit_anchor'], r['span']))
    A('')
    A('## 5 结论')
    A('')
    ch = out['champion_counts']
    A('1. **冠军 %s 在 %d/%d 个 τ 上排第一**（全部 τ 中出现过的冠军：%s）。'
      % ('SUMO', out['sumo_first_n'], out['n_tau'],
         '、'.join('%s %d 次' % (k, v) for k, v in ch.items())))
    A('2. 逐臂 F1 跨度见上表：跨度最小的臂对匹配口径最稳健，跨度最大的臂的 F1 值')
    A('   在本报告的口径下**不可单独引用**，必须附上 τ。')
    A('3. 与 MASS-SS2 双专家一致性互相印证：那里专家间 F1 也随 τ 从 0.165 升到 0.593 仍未饱和，')
    A('   说明「纺锤事件划分本身没有唯一解」——这正是本文主张「F1 必须连口径一起报」的独立证据。')
    A('')
    A('**写作用词铁律**：')
    A('')
    A('- ✅ 可写：「冠军在 τ ∈ [%.2f, %.2f] 全区间保持第一，排序对匹配容差稳健」。' % (min(out['taus']), max(out['taus'])))
    A('- ❌ 不可写：「所有算法排序对匹配口径不敏感」（若确有臂的名次变动，必须如实写明是哪一臂）。')
    A('- ❌ 不可把 Hit 与 onset 的 F1 数值直接并列比较。')
    A('')
    p = os.path.join(REP, '匹配口径敏感性_真实臂_20261105.md')
    with open(p, 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('报告 -> %s' % p)


if __name__ == '__main__':
    main()