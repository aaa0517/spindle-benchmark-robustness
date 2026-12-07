#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_post_calib.py —— ⭐ C4：用分期器**自己的后验概率**做 N2 阈值校准

【要回答的问题】
  C3 已经证明：用「人群 N2 占比先验」定目标总量、再沿自动分期自己的边界外扩/内缩，
  就能保住作弊口径 85–98% 的效果，完全不需要本段技师分期。

  但 C3 的位置策略很笨：它**照单全收**自动分期给的 N2 硬边界，只在边缘加减。
  如果自动分期把某个 30 s 判成了 N2 但其实更像 N3，C3 照样把它算作 N2。

  工程上更自然的做法是：**不要硬标签，要用置信度**。
  YASA 的 `SleepStaging` 会给出每个 30 s epoch 属于每一期别的后验概率，
  于是可以「按 P(N2) 从高到低取，取到目标总量为止」——
  这既满足先验总量约束，又让分期器**自己挑它最有把握的那些 epoch**。

【本脚本的对照设计（同一批检出事件、同一批 excerpt、同一参考线）】

    1. pos_tech        技师 N2 位置                       —— 天花板
    2. raw             自动分期原样                        —— 基准
    3. cal_oracle      目标 = 本段技师 N2 格数，沿边界外扩  —— 作弊上限（C2/C3）
    4. cal_prior       目标 = 人群先验，沿边界外扩          —— ⭐ C3 的方案
    5. cal_post        目标 = 人群先验，按 P(N2) 排序取     —— ⭐ C4 新方案（全窗口）
    6. cal_post_sleep  目标 = 人群先验，按 P(N2) 排序取，
                       但只允许落在该来源自报的**睡眠期**内  —— ⭐ C4 新方案（工程版）

  4 与 5 的目标总量**完全相同**（同一条 leave-one-out 人群先验），
  唯一差别是「位置怎么放」：沿硬边界外扩 vs 按置信度重选。
  于是两者的差就是「**用不用后验概率**」的净价值。

【为什么 6 还要再来一个】
  真实系统不会把清醒期叫成 N2。5 在全窗口按 P(N2) 排序，理论上可能把清醒期
  的高置信 epoch 也选进来（若该处的 P(N2) 意外偏高）。6 加上「只在自报睡眠区内挑」
  这条工程约束，若 6 明显差于 5，说明那个风险是真实的。

【评估】
  与 C1/C2/C3 完全同口径：7 个算法臂 × vis1/vis2 两条参考线 × 同一批检测缓存，
  同时报 **参考事件可达率 f**（F1 上限的唯一决定量）与 F1。

用法：
  python run_post_calib.py
"""
import os
import sys
import json
import argparse

import numpy as np
import pandas as pd
import scipy.signal as sps

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RESDIR = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
LOGDIR = os.path.join(HERE, '_运行日志')
PROBACACHE = os.path.join(LOGDIR, '_yasa_proba.npz')

sys.path.insert(0, HERE)
import run_n2_calib as NC           # noqa: E402  复用掩码构造与评估工具
import spindler as SP               # noqa: E402
import load_dreams_spindle as LD    # noqa: E402
import run_a2_yasa_dreams as A2     # noqa: E402  复用读 EDF / 编码映射

GRID_SEC = NC.GRID_SEC
EPOCH_SEC = 30.0
REP = int(round(EPOCH_SEC / GRID_SEC))     # 1 个 30 s epoch = 6 个 5 s 格
WINDOWS = NC.WINDOWS
ARMS = NC.ARMS
SRC = 'auto_yasa_eeg'
SRC_FIELD = 'yasa_eeg5'

LEVELS = ['pos_tech', 'raw', 'cal_oracle', 'cal_prior',
          'cal_post', 'cal_post_sleep']


# ── 一、取 YASA 后验概率 ─────────────────────────────────────────────────
def yasa_proba(i, verbose=False):
    """跑 YASA 分期（**仅 EEG**，与 auto_yasa_eeg 同一配置），返回 P(N2) 逐 30 s epoch。"""
    chans, fs, lead = A2.read_channels(i, ['C3-A1', 'CZ-A1'])
    if fs < 80.0:                                   # YASA 硬约束 assert sf > 80
        n_out = int(round(len(chans[lead]) * A2.YASA_FS / fs))
        chans[lead] = sps.resample(chans[lead], n_out)
        fs = A2.YASA_FS

    import mne
    import yasa
    info = mne.create_info(ch_names=[lead], sfreq=fs, ch_types=['eeg'], verbose='ERROR')
    raw = mne.io.RawArray(chans[lead][None, :], info, verbose='ERROR')
    st = yasa.SleepStaging(raw, eeg_name=lead)
    st.fit()
    hyp = st.predict()

    # ⚠️ 官方建议用 Hypnogram.proba（predict_proba 在 0.8 移除）
    pr = hyp.proba if hasattr(hyp, 'proba') else st.predict_proba()
    cols = list(pr.columns)
    if 'N2' not in cols:
        raise RuntimeError('后验概率里没有 N2 列：%s' % cols)
    p2 = np.asarray(pr['N2'], dtype='float64')
    ints = np.asarray(hyp.as_int()).ravel().astype('int64')   # AASM 整数，30 s

    if verbose:
        print('      excerpt%d: lead=%s fs=%.0f epochs=%d  P(N2) 均值 %.3f 最大 %.3f'
              % (i, lead, fs, p2.size, p2.mean(), p2.max()))
    return p2, ints, lead


def load_proba(ex_ids):
    """带缓存的整体加载。缓存失效条件：excerpt 集合变化。"""
    if os.path.exists(PROBACACHE):
        z = np.load(PROBACACHE, allow_pickle=False)
        cached = set(int(k.split('_')[1]) for k in z.files if k.startswith('p2_'))
        if cached == set(ex_ids):
            print('后验概率缓存命中 -> %s' % PROBACACHE)
            out = {}
            for i in ex_ids:
                out[i] = dict(p2=z['p2_%d' % i], ints=z['ints_%d' % i],
                              lead=str(z['lead_%d' % i]))
            return out
        print('⚠️ 缓存 excerpt 集合不匹配，重跑分期')

    print('跑 YASA 分期取后验概率（%d 段）…' % len(ex_ids))
    out = {}
    for i in ex_ids:
        p2, ints, lead = yasa_proba(i, verbose=True)
        out[i] = dict(p2=p2, ints=ints, lead=lead)
    np.savez_compressed(PROBACACHE, **{
        k: v for i in ex_ids for k, v in
        (('p2_%d' % i, out[i]['p2']), ('ints_%d' % i, out[i]['ints']),
         ('lead_%d' % i, np.array(out[i]['lead'])))})
    print('后验概率缓存 -> %s' % PROBACACHE)
    return out


# ── 二、按后验排序构造掩码 ───────────────────────────────────────────────
def mask_by_posterior(p2, ints, c0, c1, target, allow_codes=None):
    """窗口 [c0,c1) 内按 P(N2) 从高到低取 target 个 5 s 格。

    p2 / ints 是 30 s epoch 级；每个 epoch 映射到 REP 个 5 s 格。
    返回 (掩码, 是否精确达标)。
    """
    n = c1 - c0
    # 每个 5 s 格 -> 所属 30 s epoch 的后验
    gidx = np.arange(c0, c1)
    eidx = gidx // REP
    score = np.zeros(n, dtype='float64')
    ok = eidx < p2.size
    score[ok] = p2[eidx[ok]]

    allowed = np.ones(n, dtype=bool)
    if allow_codes is not None:
        codes = np.asarray(ints)[np.clip(eidx, 0, max(0, ints.size - 1))]
        allowed = np.isin(codes, list(allow_codes))

    cand = np.where(allowed)[0]
    if cand.size == 0 or target <= 0:
        return None, False

    # 稳定排序：先按 score 降序，同分按格序升序（np.lexsort 末键为主键）
    order = cand[np.lexsort((cand, -score[cand]))]
    take = order[:min(target, order.size)]
    m = np.zeros(n, dtype=bool)
    m[take] = True
    return m, bool(m.sum() == target)


# ── 三、主流程 ───────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    os.makedirs(RESDIR, exist_ok=True)
    os.makedirs(LOGDIR, exist_ok=True)

    staging = NC.load_staging()
    ex_ids = sorted(staging)
    proba = load_proba(ex_ids)

    # 参考事件
    refs = {}
    for rn, win in WINDOWS.items():
        refs[rn] = {}
        for i in ex_ids:
            L = LD.load_excerpt(i, tmax=win[1])
            ev = L['events'].get(rn)
            refs[rn][i] = None if ev is None else LD.in_window(ev, win[0], win[1])

    # ── 每段的原始量 + leave-one-out 人群先验目标 ────────────────────────
    base, diag = {}, []
    for rn, win in WINDOWS.items():
        c0, c1 = int(win[0] / GRID_SEC), int(win[1] / GRID_SEC)
        base[rn] = {}
        for i in ex_ids:
            if refs[rn].get(i) is None:
                continue
            base[rn][i] = dict(
                n_grid=c1 - c0,
                tech=int((np.asarray(staging[i]['tech5'])[c0:c1] == 2).sum()),
                auto=int((np.asarray(staging[i][SRC_FIELD])[c0:c1] == 2).sum()))
    for rn in WINDOWS:
        ids = sorted(base[rn])
        for i in ids:
            d = base[rn][i]
            others = [base[rn][j] for j in ids if j != i]
            ratio = float(np.mean([o['tech'] / o['n_grid'] for o in others]))
            tgt = int(round(ratio * d['n_grid']))
            base[rn][i]['prior_ratio'] = ratio
            base[rn][i]['target'] = tgt
            diag.append(dict(ref=rn, excerpt=i, n_grid=d['n_grid'], tech=d['tech'],
                             auto=d['auto'], prior_ratio=ratio, target_prior=tgt,
                             n_sleep=int((np.isin(
                                 np.asarray(staging[i][SRC_FIELD])[
                                     int(WINDOWS[rn][0] / GRID_SEC):
                                     int(WINDOWS[rn][1] / GRID_SEC)],
                                 list(NC.SLEEP_CODES))).sum())))

    # ── 构造掩码 ─────────────────────────────────────────────────────────
    masks, notes = {}, []
    for rn, win in WINDOWS.items():
        c0, c1 = int(win[0] / GRID_SEC), int(win[1] / GRID_SEC)
        for i in ex_ids:
            if refs[rn].get(i) is None:
                continue
            d = base[rn][i]
            codes = np.asarray(staging[i][SRC_FIELD])[c0:c1]
            auto = codes == 2
            tech = np.asarray(staging[i]['tech5'])[c0:c1] == 2

            masks[(rn, i, 'pos_tech')] = tech.copy()
            masks[(rn, i, 'raw')] = auto.copy()

            for lv, tgt in (('cal_oracle', d['tech']), ('cal_prior', d['target'])):
                if tgt <= 0 or auto.sum() == 0:
                    notes.append((rn, i, lv, '目标为 0 或 auto 无 N2'))
                    continue
                m, exact = NC.calibrate_to(auto, codes, int(tgt))
                if m is None:
                    notes.append((rn, i, lv, 'calibrate_to 返回 None'))
                    continue
                masks[(rn, i, lv)] = m
                if not exact:
                    notes.append((rn, i, lv, '未精确达标 %d/%d' % (int(m.sum()), tgt)))

            p2, ints = proba[i]['p2'], proba[i]['ints']
            for lv, allow in (('cal_post', None), ('cal_post_sleep', NC.SLEEP_CODES)):
                m, exact = mask_by_posterior(p2, ints, c0, c1, int(d['target']),
                                            allow_codes=allow)
                if m is None:
                    notes.append((rn, i, lv, '无可选格'))
                    continue
                masks[(rn, i, lv)] = m
                if not exact:
                    notes.append((rn, i, lv,
                                  '候选不足，实得 %d/%d' % (int(m.sum()), d['target'])))

    print('\n掩码构造提示（%d 条）：' % len(notes))
    for s in notes[:16]:
        print('   ', s)

    # ── 评估 ─────────────────────────────────────────────────────────────
    rows, cov_rows, seg_rows = [], [], []
    for arm, alg, gen, lab in ARMS:
        cache = NC.load_cache(arm)
        if cache is None:
            print('  [跳过] 缺缓存：%s' % arm)
            continue
        for rn, win in WINDOWS.items():
            for lv in LEVELS:
                items = []
                for i in ex_ids:
                    if i not in cache or refs[rn].get(i) is None:
                        continue
                    mb = masks.get((rn, i, lv))
                    if mb is None:
                        continue
                    ev = NC.mask_apply(NC.win_filter(cache[i], *win), mb)
                    m = SP.match_events(ev, refs[rn][i])
                    m['i'] = i
                    items.append(m)
                if not items:
                    continue
                for x in items:                      # 逐段留痕（可行子集分析要用）
                    R1, P1, F1_ = NC.prf(x['tp_det'], x['fp'], x['tp_ref'], x['fn'])
                    seg_rows.append(dict(arm=arm, ref=rn, level=lv, excerpt=x['i'],
                                         n_det=x['tp_det'] + x['fp'],
                                         n_ref=x['tp_ref'] + x['fn'],
                                         recall=R1, precision=P1, f1=F1_))
                tp_d = sum(x['tp_det'] for x in items)
                fp = sum(x['fp'] for x in items)
                tp_r = sum(x['tp_ref'] for x in items)
                fn = sum(x['fn'] for x in items)
                R, P, F1 = NC.prf(tp_d, fp, tp_r, fn)
                rows.append(dict(arm=arm, algorithm=alg, generation=gen,
                                 arm_label=lab, ref=rn, level=lv,
                                 n_det=tp_d + fp, n_ref=tp_r + fn,
                                 recall=R, precision=P, f1=F1,
                                 n_excerpt=len(items)))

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
            for lv in LEVELS:
                mb = masks.get((rn, i, lv))
                if mb is None:
                    continue
                cov_rows.append(dict(ref=rn, excerpt=i, level=lv,
                                     n_ref=int(rev.shape[0]),
                                     n_in=int(mb[idx].sum())))

    # 后验概率明细（论文附录 / 复核用）
    pr_rows = []
    for i in ex_ids:
        p2 = proba[i]['p2']
        for k in range(p2.size):
            pr_rows.append(dict(excerpt=i, epoch30=k, t_start=k * EPOCH_SEC,
                                p_n2=float(p2[k]), yasa_int=int(proba[i]['ints'][k])))
    PR = pd.DataFrame(pr_rows)

    DF = pd.DataFrame(rows)
    CV = pd.DataFrame(cov_rows)
    DG = pd.DataFrame(diag)
    SG = pd.DataFrame(seg_rows)
    for nm, d in (('逐条件', DF), ('逐段', SG), ('可达率', CV),
                  ('目标总量诊断', DG), ('YASA后验概率', PR)):
        p = os.path.join(RESDIR, 'C4_%s%s.csv' % (nm, a.tag or ''))
        d.to_csv(p, index=False, encoding='utf-8-sig')
        print('%s CSV -> %s（%d 行）' % (nm, p, len(d)))

    def f_of(ref, lv):
        q = CV[(CV.ref == ref) & (CV.level == lv)]
        if q.empty:
            return np.nan
        nr, ni = int(q.n_ref.sum()), int(q.n_in.sum())
        return (ni / nr) if nr else 0.0

    def f1_mean(ref, lv):
        q = DF[(DF.ref == ref) & (DF.level == lv)]
        vals = [float(v) for v in q.f1 if np.isfinite(v)]
        return float(np.mean(vals)) if vals else np.nan

    # ── 主表 ─────────────────────────────────────────────────────────────
    LAB = [('pos_tech', '技师位置（天花板）'),
           ('raw', '原样自动分期'),
           ('cal_oracle', '校准·作弊(本段技师总量)'),
           ('cal_prior', 'C3 方案：先验总量 + 沿边界外扩'),
           ('cal_post', 'C4 方案：先验总量 + 按 P(N2) 排序'),
           ('cal_post_sleep', 'C4 方案：按 P(N2) 排序 + 限睡眠区')]
    summary = []
    for rn in ('vis1', 'vis2'):
        print('\n' + '=' * 104)
        print('⭐⭐ C4：用分期器自己的后验概率选位置 ｜ 参考 = %s ｜ 来源 = YASA(仅EEG)' % rn)
        print('=' * 104)
        print('%-34s %8s %9s %10s %10s %12s %12s' %
              ('级别', 'f', 'F1上限', 'F1(均值)', 'n_det均值', '保住作弊的', '相对C3'))
        print('-' * 104)
        raw_f1 = f1_mean(rn, 'raw')
        ora_f1 = f1_mean(rn, 'cal_oracle')
        denom = ora_f1 - raw_f1
        prior_f1 = f1_mean(rn, 'cal_prior')
        for lv, lab in LAB:
            f = f_of(rn, lv)
            mf1 = f1_mean(rn, lv)
            if not np.isfinite(mf1):
                continue
            ceil = 2 * f / (1 + f) if f else 0.0
            keep = ('%.0f%%' % (100 * (mf1 - raw_f1) / denom)) if abs(denom) > 1e-9 else '—'
            rel = ('%+.3f' % (mf1 - prior_f1)) if np.isfinite(prior_f1) else '—'
            nd = DF[(DF.ref == rn) & (DF.level == lv)]
            ndm = float(nd.n_det.mean()) if len(nd) else np.nan
            print('%-34s %8.3f %9.3f %10.3f %10.1f %12s %12s' %
                  (lab, f, ceil, mf1, ndm, keep, rel))
            summary.append(dict(ref=rn, level=lv, label=lab, f=f, f1=mf1,
                                cap=ceil, keep_vs_oracle=(
                                    (mf1 - raw_f1) / denom if abs(denom) > 1e-9 else None),
                                delta_vs_cal_prior=(mf1 - prior_f1
                                                    if np.isfinite(prior_f1) else None)))

    # ── 逐臂对照：C3 方案 vs C4 方案 ─────────────────────────────────────
    print('\n' + '=' * 104)
    print('逐臂对照：同一目标总量下，「沿边界外扩」与「按 P(N2) 排序」谁更好')
    print('=' * 104)
    print('%-22s %-6s %9s %9s %9s %9s' %
          ('臂', '参考', '沿边界外扩', '按后验排序', '排序-外扩', '排序+限睡眠'))
    print('-' * 104)
    for arm, _alg, _gen, lab in ARMS:
        for rn in ('vis1', 'vis2'):
            def g(lv):
                q = DF[(DF.arm == arm) & (DF.ref == rn) & (DF.level == lv)]
                return float(q.f1.iloc[0]) if len(q) else np.nan
            a_, b_, c_ = g('cal_prior'), g('cal_post'), g('cal_post_sleep')
            if not (np.isfinite(a_) and np.isfinite(b_)):
                continue
            print('%-22s %-6s %9.3f %9.3f %+9.3f %9.3f' % (lab, rn, a_, b_, b_ - a_, c_))

    # ── 可行子集对照：把「限睡眠」被约束卡住的段剔掉再比 ─────────────────
    feas = {}
    for rn in WINDOWS:
        feas[rn] = set(r.excerpt for r in DG[DG.ref == rn].itertuples()
                       if r.target_prior <= r.n_sleep)
    print('\n' + '=' * 104)
    print('⚠️ 「限睡眠」那一档的可行性：人群先验目标总量放得进自报睡眠区吗？')
    print('=' * 104)
    for rn in WINDOWS:
        s = DG[DG.ref == rn]
        bad = s[s.target_prior > s.n_sleep]
        print('%-6s 可行 %d/%d 段；技师 N2 格数 > 自报睡眠格数的有 %d 段'
              '（技师N2 / 自报睡眠 = %.2f）'
              % (rn, len(feas[rn]), len(s),
                 int((s.tech > s.n_sleep).sum()), float((s.tech / s.n_sleep).mean())))
        if len(bad):
            print('       不可行的段：%s'
                  % ', '.join('#%d(差%d格)'
                              % (r.excerpt, r.target_prior - r.n_sleep)
                              for r in bad.itertuples()))
    print('\n仅在可行子集上对照（同一批段，去掉被约束卡住的）：')
    print('%-6s %-22s %8s %9s %6s' % ('参考', '级别', 'f', 'F1(均值)', 'n段'))
    print('-' * 104)
    feas_rows = []
    for rn in WINDOWS:
        fs = feas[rn]
        for lv in ('cal_prior', 'cal_post', 'cal_post_sleep'):
            g = SG[(SG.ref == rn) & (SG.level == lv) & (SG.excerpt.isin(fs))]
            if g.empty:
                continue
            q = CV[(CV.ref == rn) & (CV.level == lv) & (CV.excerpt.isin(fs))]
            f = (float(q.n_in.sum() / q.n_ref.sum())
                 if len(q) and q.n_ref.sum() else np.nan)
            print('%-6s %-22s %8.3f %9.3f %6d'
                  % (rn, lv, f, float(g.f1.mean()), int(g.excerpt.nunique())))
            feas_rows.append(dict(ref=rn, level=lv, f=f,
                                  f1=float(g.f1.mean()),
                                  n_seg=int(g.excerpt.nunique())))
        print()

    out = dict(rows=rows, diag=diag, summary=summary, feasible=feas_rows,
               config=dict(
                   question='用分期器自身的后验概率选 N2 位置，是否优于「沿硬边界外扩」',
                   source='auto_yasa_eeg（YASA SleepStaging，仅 EEG，后验取 Hypnogram.proba 的 N2 列）',
                   target='与 C3 的 cal_prior 完全相同（leave-one-out 人群 N2 占比先验）',
                   levels=dict(
                       cal_prior='沿自动分期的硬边界外扩/内缩到目标总量（C3 方案）',
                       cal_post='按 P(N2) 降序取前 target 个 5 s 格（全窗口）',
                       cal_post_sleep='同上，但只允许落在该来源自报的睡眠期内'),
                   seed=int(NC.SEED), windows=WINDOWS,
                   epoch_sec=EPOCH_SEC,
                   arms=[dict(key=k, algorithm=g, generation=n, label=l)
                         for k, g, n, l in ARMS]))
    pj = os.path.join(RESDIR, 'C4_后验阈值校准_汇总%s.json' % (a.tag or ''))
    with open(pj, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    print('\n汇总 JSON -> %s' % pj)


if __name__ == '__main__':
    main()
