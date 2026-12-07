#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_calib_prior.py —— ⭐ C3：不用技师标注，能不能达到同样的校准效果？

【要回答的问题】
  C2 已经证明：把自动分期的 N2 **总量**校准到技师水平，级联代价能挽回 58–96%。
  但那一步作弊了 —— 校准的目标总量用的是**本段的技师 N2 格数**，
  而真实场景里技师分期根本不存在（存在的正是我们要替代的东西）。

  所以最后一个问题是：**目标总量能不能从别处估出来？**
  本脚本只用「与技师无关」的信息去定目标，检验能达到多少效果。

【三个目标口径】
  A. cal_oracle      目标 = 本段的技师 N2 格数
                     —— 作弊口径（C2 已做），作为**上限参照**
  B. cal_prior       ⭐ 目标 = **其他段**的技师 N2 占窗口比例均值 × 本段格数
                     （leave-one-out 人群先验）
                     → 一个部署场景里真实可得的量：你知道人群平均有百分之几是 N2，
                       但不知道**这一段**的技师分期。
  C. cal_selfscale   ⭐ 目标 = 自动自报格数 × **其他段**的「技师量/自报量」比值均值
                     （leave-one-out 逐段缩放系数）
                     → 不需要任何占比先验，只需要「这台机器整体偏了多少」。

  B 与 C 都是 **leave-one-out**（估参数时不看本段），所以不存在信息泄漏。

【位置怎么办】
  三种口径都只给出「该有多少个 N2 格」，位置仍沿用**自动分期自己的边界**
  （沿边界外扩/内缩，只动边缘不动内部，与 C2 的 `cal` 完全同一套算法）。

【评估】
  沿用 C2 的全部口径：7 个算法臂 × vis1/vis2 两条参考线 × 同一批检出事件缓存。
  同时报 **参考事件可达率 f**（F1 上限的唯一决定量）与 F1。

用法：
  python run_calib_prior.py
"""
import os
import sys
import json
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RESDIR = os.path.join(WORK, '03_输出结果', '03_结果表与图表')

sys.path.insert(0, HERE)
import run_n2_calib as NC           # noqa: E402  复用掩码构造与评估工具
import spindler as SP               # noqa: E402
import load_dreams_spindle as LD    # noqa: E402

GRID_SEC = NC.GRID_SEC
WINDOWS = NC.WINDOWS
ARMS = NC.ARMS
SRCS = [('auto_dreams', 'DREAMS自动', 'aut5'),
        ('auto_yasa_eeg', 'YASA自动(仅EEG)', 'yasa_eeg5')]

LEVELS = ['pos_tech', 'raw', 'cal_oracle', 'cal_prior', 'cal_selfscale', 'shuf_src']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    os.makedirs(RESDIR, exist_ok=True)
    rng = np.random.default_rng(NC.SEED + 7)     # 与 C2 不同的随机流，避免复用到同一批随机位置

    staging = NC.load_staging()
    ex_ids = sorted(staging)

    # 参考事件
    refs = {}
    for rn, win in WINDOWS.items():
        refs[rn] = {}
        for i in ex_ids:
            L = LD.load_excerpt(i, tmax=win[1])
            ev = L['events'].get(rn)
            refs[rn][i] = None if ev is None else LD.in_window(ev, win[0], win[1])

    # ── 一、先算每段的原始量（技师 N2 格数 / 自动 N2 格数 / 窗口格数）────────
    base = defaultdict(dict)      # base[ref][i] = dict(n_grid, tech, {src: auto})
    for rn, win in WINDOWS.items():
        c0, c1 = int(win[0] / GRID_SEC), int(win[1] / GRID_SEC)
        for i in ex_ids:
            if refs[rn].get(i) is None:
                continue
            d = dict(n_grid=c1 - c0,
                     tech=int((np.asarray(staging[i]['tech5'])[c0:c1] == 2).sum()))
            for skey, _slab, fld in SRCS:
                d[skey] = int((np.asarray(staging[i][fld])[c0:c1] == 2).sum())
            base[rn][i] = d

    # ── 二、leave-one-out 估计目标总量 ────────────────────────────────────
    targets, diag = {}, []
    for rn in WINDOWS:
        ids = sorted(base[rn])
        for i in ids:
            d = base[rn][i]
            others = [base[rn][j] for j in ids if j != i]
            # 人群先验：其他段的技师 N2 占窗口比例
            ratio = np.mean([o['tech'] / o['n_grid'] for o in others if o['n_grid']])
            # 逐段缩放：其他段的 技师量/自报量
            row = dict(ref=rn, excerpt=i, n_grid=d['n_grid'], tech=d['tech'],
                       tech_ratio=d['tech'] / d['n_grid'],
                       prior_ratio=float(ratio),
                       target_prior=int(round(ratio * d['n_grid'])),
                       n_excerpts_left=len(others))
            for skey, slab, _ in SRCS:
                row['auto_' + skey] = d[skey]
                sc = [o['tech'] / o[skey] for o in others if o[skey] > 0]
                row['scale_' + skey] = float(np.mean(sc)) if sc else np.nan
                row['target_selfscale_' + skey] = (
                    int(round(np.mean(sc) * d[skey])) if sc and d[skey] > 0 else 0)
            diag.append(row)
            for skey, _slab, _fld in SRCS:
                targets[(rn, i, 'cal_oracle', skey)] = d['tech']
                targets[(rn, i, 'cal_prior', skey)] = row['target_prior']
                targets[(rn, i, 'cal_selfscale', skey)] = row['target_selfscale_' + skey]

    DG = pd.DataFrame(diag)
    p = os.path.join(RESDIR, 'C3_目标总量诊断%s.csv' % (a.tag or ''))
    DG.to_csv(p, index=False, encoding='utf-8-sig')
    print('目标总量诊断 CSV -> %s（%d 行）' % (p, len(DG)))

    print('\n' + '=' * 108)
    print('⭐ 目标总量：三种口径能不能估准？（单位：窗口内 5 s 格数）')
    print('=' * 108)
    print('%-7s %-9s %8s %9s %10s %11s %11s %11s' %
          ('参考', 'excerpt', '技师实际', '人群先验', '先验误差', '自报DREAMS', '逐段缩放', '缩放误差'))
    for rn in WINDOWS:
        for r in DG[DG.ref == rn].itertuples():
            e1 = (r.target_prior - r.tech) / max(1, r.tech)
            e2 = (r.target_selfscale_auto_dreams - r.tech) / max(1, r.tech)
            print('%-7s #%-8d %8d %9d %+9.0f%% %11d %11d %+10.0f%%' %
                  (rn, r.excerpt, r.tech, r.target_prior, 100 * e1,
                   r.auto_auto_dreams, r.target_selfscale_auto_dreams, 100 * e2))
    print('-' * 108)
    for rn in WINDOWS:
        s = DG[DG.ref == rn]
        if s.empty:
            continue
        ep1 = ((s.target_prior - s.tech).abs() / s.tech.clip(lower=1)).mean()
        ep2 = ((s.target_selfscale_auto_dreams - s.tech).abs()
               / s.tech.clip(lower=1)).mean()
        print('%-7s 平均绝对误差：人群先验 %.0f%% ｜ 逐段缩放 %.0f%% ｜ '
              '人群先验比例 = %.3f（技师实际比例 %.3f）'
              % (rn, 100 * ep1, 100 * ep2, s.prior_ratio.mean(), s.tech_ratio.mean()))

    # ── 三、构造掩码 ─────────────────────────────────────────────────────
    masks, skipped = {}, []
    for rn, win in WINDOWS.items():
        c0, c1 = int(win[0] / GRID_SEC), int(win[1] / GRID_SEC)
        for i in ex_ids:
            if refs[rn].get(i) is None:
                continue
            tech = np.asarray(staging[i]['tech5'])[c0:c1] == 2
            masks[(rn, i, 'pos_tech')] = tech.copy()
            for skey, _slab, fld in SRCS:
                codes = np.asarray(staging[i][fld])[c0:c1]
                auto = codes == 2
                masks[(rn, i, 'raw|%s' % skey)] = auto.copy()
                for lv in ('cal_oracle', 'cal_prior', 'cal_selfscale'):
                    tgt = int(targets[(rn, i, lv, skey)])
                    if tgt <= 0:
                        skipped.append((rn, i, lv, skey, '目标为 0'))
                        continue
                    m, exact = NC.calibrate_to(auto, codes, tgt)
                    if m is None:
                        skipped.append((rn, i, lv, skey, 'auto 无 N2'))
                        continue
                    masks[(rn, i, '%s|%s' % (lv, skey))] = m
                    if not exact:
                        skipped.append((rn, i, lv, skey,
                                        '未精确达标 %d/%d' % (int(m.sum()), tgt)))
                # 零假设：自报总量 + 自报睡眠区内随机
                lens = NC.runs_of(auto)
                if lens and auto.sum() > 0:
                    sleep_pos = np.isin(codes, list(NC.SLEEP_CODES))
                    ss = NC.place_runs(lens, sleep_pos, rng)
                    if ss is not None:
                        masks[(rn, i, 'shuf_src|%s' % skey)] = ss
    if skipped:
        print('\n⚠️ 掩码构造提示（%d 条）：' % len(skipped))
        for s in skipped[:14]:
            print('   ', s)

    # ── 四、评估 ─────────────────────────────────────────────────────────
    rows, cov_rows = [], []
    for arm, alg, gen, lab in ARMS:
        cache = NC.load_cache(arm)
        if cache is None:
            print('  [跳过] 缺缓存：%s' % arm)
            continue
        for rn, win in WINDOWS.items():
            for lv in LEVELS:
                keys = [lv] if lv in ('pos_tech',) else \
                       (['raw|%s' % s for s, _, _ in SRCS] if lv == 'raw' else
                        ['%s|%s' % (lv, s) for s, _, _ in SRCS])
                for lk in keys:
                    items = []
                    for i in ex_ids:
                        if i not in cache or refs[rn].get(i) is None:
                            continue
                        mb = masks.get((rn, i, lk))
                        if mb is None:
                            continue
                        ev = NC.mask_apply(NC.win_filter(cache[i], *win), mb)
                        m = SP.match_events(ev, refs[rn][i])
                        m['i'] = i
                        items.append(m)
                    if not items:
                        continue
                    tp_d = sum(x['tp_det'] for x in items)
                    fp = sum(x['fp'] for x in items)
                    tp_r = sum(x['tp_ref'] for x in items)
                    fn = sum(x['fn'] for x in items)
                    R, P, F1 = NC.prf(tp_d, fp, tp_r, fn)
                    rows.append(dict(arm=arm, algorithm=alg, generation=gen,
                                     arm_label=lab, ref=rn, level=lk,
                                     n_det=tp_d + fp, n_ref=tp_r + fn,
                                     recall=R, precision=P, f1=F1,
                                     n_excerpt=len(items)))

    # 可达率 f
    for rn, win in WINDOWS.items():
        c0, c1 = int(win[0] / GRID_SEC), int(win[1] / GRID_SEC)
        for i in ex_ids:
            if refs[rn].get(i) is None:
                continue
            rev = np.asarray(refs[rn][i], dtype='float64').reshape(-1, 2)
            if rev.shape[0] == 0:
                continue
            idx = np.floor(rev[:, 0] / GRID_SEC).astype(np.int64)
            np.clip(idx, 0, c1 - c0 - 1, out=idx)
            for k, mb in masks.items():
                if k[0] != rn or k[1] != i:
                    continue
                cov_rows.append(dict(ref=rn, excerpt=i, level=k[2],
                                     n_ref=int(rev.shape[0]),
                                     n_in=int(mb[idx].sum())))

    DF = pd.DataFrame(rows)
    CV = pd.DataFrame(cov_rows)
    for nm, d in (('逐条件', DF), ('可达率', CV)):
        p = os.path.join(RESDIR, 'C3_无技师校准_%s%s.csv' % (nm, a.tag or ''))
        d.to_csv(p, index=False, encoding='utf-8-sig')
        print('%s CSV -> %s（%d 行）' % (nm, p, len(d)))

    def f_of(ref, lk):
        q = CV[(CV.ref == ref) & (CV.level == lk)]
        if q.empty:
            return np.nan, np.nan
        nr, ni = int(q.n_ref.sum()), int(q.n_in.sum())
        f = ni / nr if nr else 0.0
        return f, (2 * f / (1 + f) if f else 0.0)

    def f1_of(arm, ref, lk):
        q = DF[(DF.arm == arm) & (DF.ref == ref) & (DF.level == lk)]
        return float(q.f1.iloc[0]) if len(q) else np.nan

    # ── 五、主表 ─────────────────────────────────────────────────────────
    LVLAB = [('pos_tech', '技师位置（上限）'),
             ('raw|auto_dreams', '原样 DREAMS'),
             ('cal_oracle|auto_dreams', '校准·作弊(本段技师)'),
             ('cal_prior|auto_dreams', '校准·人群先验'),
             ('cal_selfscale|auto_dreams', '校准·逐段缩放'),
             ('shuf_src|auto_dreams', '同量随机(对照)'),
             ('raw|auto_yasa_eeg', '原样 YASA'),
             ('cal_oracle|auto_yasa_eeg', '校准·作弊(本段技师)'),
             ('cal_prior|auto_yasa_eeg', '校准·人群先验'),
             ('cal_selfscale|auto_yasa_eeg', '校准·逐段缩放'),
             ('shuf_src|auto_yasa_eeg', '同量随机(对照)')]
    for rn in ('vis1', 'vis2'):
        print('\n' + '=' * 100)
        print('⭐⭐ C3：不用技师标注能校准到什么程度 ｜ 参考 = %s ｜ DREAMS 自动分期' % rn)
        print('=' * 100)
        print('%-26s %8s %9s %10s %10s %10s %12s' %
              ('级别', 'f', 'F1上限', 'F1(最小)', 'F1(最大)', 'F1(均值)', '保住作弊的'))
        print('-' * 100)
        base_f1 = {}
        for lk, lab in LVLAB:
            f, ceil = f_of(rn, lk)
            vals = [f1_of(arm, rn, lk) for arm, _, _, _ in ARMS]
            vals = [v for v in vals if np.isfinite(v)]
            if not vals or not np.isfinite(f):
                continue
            base_f1[lk] = float(np.mean(vals))
        # 「保住作弊口径的几成」= (本口径 − 原样) / (作弊口径 − 原样)
        for lk, lab in LVLAB:
            if lk not in base_f1:
                continue
            s = lk.split('|')[-1]
            raw_mean = base_f1.get('raw|%s' % s)
            ora_mean = base_f1.get('cal_oracle|%s' % s)
            keep = '—'
            if raw_mean is not None and ora_mean is not None:
                denom = ora_mean - raw_mean
                if abs(denom) > 1e-9:
                    keep = '%.0f%%' % (100 * (base_f1[lk] - raw_mean) / denom)
            vals = [f1_of(arm, rn, lk) for arm, _, _, _ in ARMS]
            vals = [v for v in vals if np.isfinite(v)]
            f, ceil = f_of(rn, lk)
            print('%-26s %8.3f %9.3f %10.3f %10.3f %10.3f %12s' %
                  (lab, f, ceil, min(vals), max(vals), np.mean(vals), keep))

    out = dict(rows=rows, diag=diag,
               coverage=[dict(ref=r, level=l, n_ref=int(n), n_in=int(m),
                              f=int(m) / int(n) if n else 0.0)
                         for (r, l), g in CV.groupby(['ref', 'level'])
                         for n, m in [(g.n_ref.sum(), g.n_in.sum())]],
               config=dict(
                   question='不用技师标注，能否达到与「用本段技师总量校准」同等的效果',
                   targets=dict(
                       cal_oracle='本段的技师 N2 格数（作弊口径，上限参照）',
                       cal_prior='其他段的技师 N2 占窗口比例均值 × 本段格数（leave-one-out 人群先验）',
                       cal_selfscale='其他段的「技师量/自报量」比值均值 × 本段自报量（leave-one-out）'),
                   position='三种口径都沿用自动分期自己的边界（沿边界外扩/内缩）',
                   seed=int(NC.SEED + 7), windows=WINDOWS,
                   arms=[dict(key=k, algorithm=g, generation=n, label=l)
                         for k, g, n, l in ARMS]))
    pj = os.path.join(RESDIR, 'C3_无技师校准_汇总%s.json' % (a.tag or ''))
    with open(pj, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    print('\n汇总 JSON -> %s' % pj)


if __name__ == '__main__':
    main()
