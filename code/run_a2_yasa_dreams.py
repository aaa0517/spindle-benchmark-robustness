#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_a2_yasa_dreams.py —— A2 臂：在 DREAMS 上跑自动分期，为「级联误差」造自变量

【为什么需要这一臂】
  论文一的核心研究问题 = **N2 期边界由「技师标注」还是「自动分期」给出，纺锤检测差多少**。
  要回答它，必须先有「自动分期」这个自变量。本臂提供两种自动分期：
    1. DREAMS 数据集**自带**的 hypnogram_aut（与 event_pneumo / event_pneumo_aut 的命名约定平行，
       即专家版 vs 自动版）—— 代表「实验室里已有商用系统自动分期」的现实场景；
    2. **YASA** 自动分期（本臂实跑）—— 代表「研究者手上只有开源工具」的现实场景。
  加上技师视觉分期（= 上限/oracle）与「完全不用分期」（= 下限），构成四级阶梯。

【⭐ 编码陷阱（本臂最容易静默出错的地方）】
  DREAMS 用 R&K 编码：  5=W 4=REM 3=N1 2=N2 1=N3 0=N4 -1=MT -2/-3=UNS
  YASA  用 AASM 编码：  0=WAKE 1=N1 2=N2 3=N3 4=REM -1=ART -2=UNS
  两套编码**只有 N2=2 恰好相同**，其余全部错位。若直接比较，
  会把「W(5)」当成未知、把「N4(0)」当成 WAKE —— 结论全错且不报错。
  本臂统一转成 CANON（= AASM 编码）后再做任何事。

【⭐ 官方文档已确认的事实（2026-10-06 查到 Zenodo 上 DREAMS 文档）】
  * 编码：5=wake 4=REM 3=S1 2=S2 1=S3 0=S4 -1=movement -2/-3=unknown
    （本项此前是「反推」，现已有文献依据，无需再请刘珊老师向数据方确认）
  * 分期真实粒度 = **20 s**（R&K 标准）；.txt 的 5 s 只是存放网格
    —— 实测全库各期时长在 5 s 网格上都是 4 的倍数，已证实。
  * 专家 1 的纺锤标注在 1000 s 被截断 —— 数据方自己写明（原文大写提示）。
  * 纺锤标注者对分期**盲**（"no note of these stages quotations was given to the scorers"）
    —— 意味着 N2only 是本项目的**事后**分析口径，不是专家当时的判定条件，论文须写明。

【YASA 用在本数据上的三条硬约束（实测）】
  1. `assert sf > 80` —— excerpt3 是 50 Hz，必须先升采样到 100 Hz，否则直接抛错。
  2. `eeg_name` 必须在 raw.ch_names 里；YASA 文档推荐中央区（C4-M1/C3-M2）→ C3-A1/CZ-A1 可用。
  3. **不能预先滤波**（"Do NOT transform or filter the signal before running"）
     —— 故本臂从原始物理量出发，不走统一预处理管线。这与 B4/B5 是同一类「不可通约性」。

⚠️ 30 min 片段是 YASA 的域外输入（模型在整夜 Fpz-Cz/Pz-Oz 上训练）。
   本臂的目的是「拿到一个真实的自动分期结果」，不是评估 YASA 的分期性能上限。

用法：
  python run_a2_yasa_dreams.py            全量 8 段（EEG-only + EEG+EOG+EMG 两个变体）
  python run_a2_yasa_dreams.py --limit 1  只跑第 1 段
"""

import os
import sys
import json
import time
import argparse

import numpy as np
import scipy.signal as sps

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RESDIR = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
LOGDIR = os.path.join(HERE, '_运行日志')

sys.path.insert(0, HERE)
import edf_lib as E                # noqa: E402
import load_dreams_spindle as LD   # noqa: E402

SDIR = os.path.join(WORK, '01_数据集', 'dreams', 'extracted', 'spindles')

# ── 统一内部编码（CANON = AASM 整数编码）─────────────────────────────────
# DREAMS(R&K) -> CANON；N4 并入 N3（AASM 口径）
DREAMS2CANON = {5: 0, 3: 1, 2: 2, 1: 3, 0: 3, 4: 4, -1: -1, -2: -2, -3: -2}
CANON_NAME = {0: 'WAKE', 1: 'N1', 2: 'N2', 3: 'N3', 4: 'REM', -1: 'MT/ART', -2: 'UNS'}
CANON_SHORT = {0: 'W', 1: 'N1', 2: 'N2', 3: 'N3', 4: 'REM', -1: 'MT', -2: '?'}
GRID_SEC = 5.0                     # 分析网格（与 load_dreams_spindle 一致）
N_GRID = 360                       # 1800 s / 5 s
WIN_PRIMARY = (0.0, 1000.0)        # 论文主口径窗口（vis1 截断所致）
WIN_FULL = (0.0, 1800.0)
YASA_FS = 100.0                    # YASA 内部会把数据重采样到 100 Hz


# ── 读 EDF ───────────────────────────────────────────────────────────────
def read_channels(i, want):
    """读一个 excerpt 指定通道的物理量 + 采样率。返回 ({ch: arr}, fs, lead)。"""
    p = os.path.join(SDIR, 'excerpt%d.edf' % i)
    h = E.read_header(p)
    labs = h['labels']
    sigs, fsl = E.read_signals(p, h)
    out = {}
    for ch in want:
        if ch not in labs:
            continue
        j = labs.index(ch)
        out[ch] = E.digital_to_physical(sigs[ch].astype('float64'),
                                        h['phys_mins'][j], h['phys_maxs'][j],
                                        h['dig_mins'][j], h['dig_maxs'][j])
    lead = 'C3-A1' if 'C3-A1' in labs else 'CZ-A1'
    j = labs.index(lead)
    return out, float(fsl[j]), lead


def stage_from_edf(i, ch='hypnogram_aut'):
    """读 EDF 内嵌分期通道 -> CANON 编码的 5 s 网格（360 个）。"""
    p = os.path.join(SDIR, 'excerpt%d.edf' % i)
    h = E.read_header(p)
    labs = h['labels']
    if ch not in labs:
        return None
    sigs, _ = E.read_signals(p, h)
    j = labs.index(ch)
    ph = E.digital_to_physical(sigs[ch].astype('float64'),
                               h['phys_mins'][j], h['phys_maxs'][j],
                               h['dig_mins'][j], h['dig_maxs'][j])
    code = np.rint(ph).astype('int64')            # R&K 编码，1 Hz
    code5 = code[:1800][::int(round(1800 / N_GRID))][:N_GRID]   # 降到 5 s 网格
    return np.array([DREAMS2CANON.get(int(c), -2) for c in code5], dtype='int64')


def stage_tech(i):
    """技师视觉分期（Hypnogram_excerptN.txt）-> CANON 5 s 网格。"""
    v = LD.read_hypno(os.path.join(SDIR, 'Hypnogram_excerpt%d.txt' % i))
    v = v[:N_GRID]
    return np.array([DREAMS2CANON.get(int(c), -2) for c in v], dtype='int64')


# ── YASA 分期 ────────────────────────────────────────────────────────────
def yasa_stage(i, use_eog_emg=True, verbose=True):
    """在 excerpt i 上跑 YASA 自动分期，返回 CANON 5 s 网格 + 元信息。"""
    want = ['C3-A1', 'CZ-A1', 'EOG1-A1', 'EOG2-A1', 'EMG1']
    chans, fs, lead = read_channels(i, want)

    # ① 50 Hz 硬约束：YASA assert sf > 80，先补到 100 Hz
    upsampled = False
    if fs < 80.0:
        n_out = int(round(len(chans[lead]) * YASA_FS / fs))
        for k in list(chans):
            chans[k] = sps.resample(chans[k], n_out)
        fs = YASA_FS
        upsampled = True

    # ② 组 MNE Raw（YASA 要求 mne.io.BaseRaw）
    import mne
    import yasa

    names = [lead]
    types = ['eeg']
    data = [chans[lead]]
    eog_name = emg_name = None
    if use_eog_emg:
        for cand in ('EOG1-A1', 'EOG2-A1'):
            if cand in chans:
                eog_name = cand
                break
        if 'EMG1' in chans:
            emg_name = 'EMG1'
        if eog_name:
            names.append(eog_name)
            types.append('eog')
            data.append(chans[eog_name])
        if emg_name:
            names.append(emg_name)
            types.append('emg')
            data.append(chans[emg_name])

    info = mne.create_info(ch_names=names, sfreq=fs, ch_types=types, verbose='ERROR')
    raw = mne.io.RawArray(np.vstack(data), info, verbose='ERROR')

    # ③ 跑分期
    kw = dict(eeg_name=lead)
    if eog_name:
        kw['eog_name'] = eog_name
    if emg_name:
        kw['emg_name'] = emg_name
    st = yasa.SleepStaging(raw, **kw)
    st.fit()
    hyp = st.predict()

    # ⚠️ 必须走 as_int()：summary 里记过，直接 np.asarray(Hypnogram) 会逐元素
    #    触发 __getitem__ 假死。as_int() 返回真实 pandas Series，可安全转 ndarray。
    ints = np.asarray(hyp.as_int()).ravel().astype('int64')   # AASM 编码，30 s
    labels = np.asarray(hyp.hypno.astype(str).values) if hasattr(hyp, 'hypno') else None

    # ④ 30 s -> 5 s 网格（1 个 30 s epoch = 6 个 5 s 格）
    rep = int(round(30.0 / GRID_SEC))
    g5 = np.repeat(ints, rep)
    if len(g5) < N_GRID:
        g5 = np.concatenate([g5, np.full(N_GRID - len(g5), -2, dtype='int64')])
    g5 = g5[:N_GRID]

    if verbose:
        from collections import Counter
        cnt = Counter(ints.tolist())
        print('      YASA(%s) 30 s epoch: %s'
              % ('eeg+eog+emg' if use_eog_emg else 'eeg-only',
                 {CANON_NAME.get(k, k): v for k, v in sorted(cnt.items(), reverse=True)}))

    return g5, dict(lead=lead, fs_raw=float(fsl_safe(i)), upsampled=upsampled,
                    montage='+'.join(names), n_epoch30=int(ints.size),
                    labels=(labels.tolist() if labels is not None else None))


def fsl_safe(i):
    p = os.path.join(SDIR, 'excerpt%d.edf' % i)
    h = E.read_header(p)
    j = h['labels'].index('C3-A1' if 'C3-A1' in h['labels'] else 'CZ-A1')
    return h['n_samples_per_record'][j] / h['record_duration']


# ── 一致性指标 ───────────────────────────────────────────────────────────
def agreement(est5, ref5, t0, t1):
    """在 [t0,t1) 窗口内算分期一致性（5 s 网格）。

    返回：准确率、Cohen κ、逐期 recall/precision、N2 二分类的
    交/并/Jaccard/一致率、以及 N2 掩码的时长。
    """
    a0 = int(round(t0 / GRID_SEC))
    a1 = int(round(t1 / GRID_SEC))
    e = np.asarray(est5, dtype='int64')[a0:a1]
    r = np.asarray(ref5, dtype='int64')[a0:a1]

    # 未知/运动段不入混淆矩阵（但保留在掩码统计里，因为它们会让检出被压制）
    valid = (r >= 0) & (e >= 0)
    ev, rv = e[valid], r[valid]
    acc = float((ev == rv).mean()) if ev.size else 0.0

    # Cohen κ（自己实现，避免依赖 sklearn 的版本差异）
    def kappa(x, y):
        if x.size == 0:
            return 0.0
        labs = np.unique(np.concatenate([x, y]))
        po = float((x == y).mean())
        pe = sum(float((x == c).mean()) * float((y == c).mean()) for c in labs)
        return (po - pe) / (1 - pe) if pe < 1 else 0.0

    kap = kappa(ev, rv)

    per = {}
    for c in sorted(set(np.unique(ev).tolist()) | set(np.unique(rv).tolist())):
        if c < 0:
            continue
        tp = int(((ev == c) & (rv == c)).sum())
        fp = int(((ev == c) & (rv != c)).sum())
        fn = int(((ev != c) & (rv == c)).sum())
        per[CANON_NAME.get(c, str(c))] = dict(
            n_ref=int((rv == c).sum()), n_est=int((ev == c).sum()),
            tp=tp, fp=fp, fn=fn,
            recall=tp / (tp + fn) if (tp + fn) else 0.0,
            precision=tp / (tp + fp) if (tp + fp) else 0.0,
            f1=(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0)

    # N2 二分类（★ 级联误差的直接自变量）
    er, rr = (e == 2), (r == 2)
    inter = int((er & rr).sum())
    union = int((er | rr).sum())
    n2 = dict(
        ref_sec=int(rr.sum()) * GRID_SEC, est_sec=int(er.sum()) * GRID_SEC,
        inter_sec=inter * GRID_SEC, union_sec=union * GRID_SEC,
        jaccard=inter / union if union else 0.0,
        agree=float((er == rr).mean()),
        # 自动说 N2、技师说不是 N2 -> 这些时段会把误报「放行」
        est_only_sec=int((er & ~rr).sum()) * GRID_SEC,
        # 技师说 N2、自动说不是 -> 这些时段的真检出会被压制
        ref_only_sec=int((rr & ~er).sum()) * GRID_SEC)

    return dict(acc=acc, kappa=kap, n_valid=int(valid.sum()),
                n_total=int(e.size), per_stage=per, n2=n2)


# ── 主流程 ───────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=None)
    a = ap.parse_args()

    os.makedirs(RESDIR, exist_ok=True)
    os.makedirs(LOGDIR, exist_ok=True)
    idxs = list(range(1, LD.N_EXCERPT + 1))
    if a.limit:
        idxs = idxs[:a.limit]

    print('A2 · DREAMS 自动分期（E2 = 数据集自带 / E3 = YASA 实跑）')
    print('=' * 78)

    rows = []
    for i in idxs:
        t0 = time.time()
        print('\nexcerpt %d' % i)
        try:
            tech = stage_tech(i)
            aut = stage_from_edf(i, 'hypnogram_aut')
            y_eeg, m_eeg = yasa_stage(i, use_eog_emg=False)
            y_full, m_full = yasa_stage(i, use_eog_emg=True)
            rows.append(dict(
                i=i, lead=m_full['lead'], fs_raw=m_full['fs_raw'],
                yasa_upsampled=m_full['upsampled'],
                montage_eeg=m_eeg['montage'], montage_full=m_full['montage'],
                tech5=tech.tolist(), aut5=None if aut is None else aut.tolist(),
                yasa_eeg5=y_eeg.tolist(), yasa_full5=y_full.tolist(),
                labels30=m_full['labels'],
                sec=time.time() - t0))
            print('      用时 %.1f s' % (time.time() - t0))
        except Exception as ex:
            import traceback
            print('  [ERROR] excerpt %d: %s' % (i, ex))
            traceback.print_exc()
            rows.append(dict(i=i, err=str(ex)))

    ok = [r for r in rows if not r.get('err')]
    print('\n完成 %d/%d 段' % (len(ok), len(rows)))

    # ---- 一致性 ----
    SOURCES = [('dreams_aut', 'aut5', 'DREAMS 自带自动分期'),
               ('yasa_eeg', 'yasa_eeg5', 'YASA（仅 EEG）'),
               ('yasa_full', 'yasa_full5', 'YASA（EEG+EOG+EMG）')]

    agree = {}
    for win_name, (t0, t1) in (('win1000', WIN_PRIMARY), ('full1800', WIN_FULL)):
        agree[win_name] = {}
        for key, fld, label in SOURCES:
            items = [r for r in ok if r.get(fld) is not None]
            if not items:
                continue
            # pooled：把 8 段的混淆计数加总后再算（与纺锤臂的 pooled 口径一致）
            accs, kaps = [], []
            agg = {}
            tt = dict(ref_sec=0, est_sec=0, inter_sec=0, union_sec=0,
                      est_only_sec=0, ref_only_sec=0)
            n_ag = n_tot = 0
            for r in items:
                g = agreement(np.array(r[fld]), np.array(r['tech5']), t0, t1)
                accs.append(g['acc'])
                kaps.append(g['kappa'])
                n_ag += int(round(g['acc'] * g['n_valid']))
                n_tot += g['n_valid']
                for k2 in tt:
                    tt[k2] += g['n2'][k2]
                for sname, d in g['per_stage'].items():
                    slot = agg.setdefault(sname, dict(n_ref=0, n_est=0, tp=0, fp=0, fn=0))
                    for k2 in ('n_ref', 'n_est', 'tp', 'fp', 'fn'):
                        slot[k2] += d[k2]
            for sname, d in agg.items():
                tp, fp, fn = d['tp'], d['fp'], d['fn']
                d['recall'] = tp / (tp + fn) if (tp + fn) else 0.0
                d['precision'] = tp / (tp + fp) if (tp + fp) else 0.0
                d['f1'] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
            n2 = dict(tt)
            n2['jaccard'] = tt['inter_sec'] / tt['union_sec'] if tt['union_sec'] else 0.0
            agree[win_name][key] = dict(
                label=label, n_excerpt=len(items),
                acc_pooled=n_ag / n_tot if n_tot else 0.0,
                acc_mean=float(np.mean(accs)), acc_std=float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
                kappa_mean=float(np.mean(kaps)),
                kappa_std=float(np.std(kaps, ddof=1)) if len(kaps) > 1 else 0.0,
                per_stage=agg, n2=n2)

    config = dict(
        purpose='论文一核心研究问题的自变量：把 N2 边界从技师标注换成自动分期',
        canon_coding='CANON = AASM 整数编码 {0:WAKE,1:N1,2:N2,3:N3,4:REM,-1:MT/ART,-2:UNS}',
        coding_note='⚠️ DREAMS 用 R&K（5=W 4=REM 3=N1 2=N2 1=N3 0=N4）；YASA 用 AASM（0=W 1=N1 2=N2 3=N3 4=REM）。'
                    '两套只有 N2=2 相同，其余全错位。本臂统一转 CANON 后再比较。',
        dreams_doc='Zenodo 10.5281/zenodo.2650142 官方文档：编码 5=wake 4=REM 3=S1 2=S2 1=S3 0=S4 '
                   '-1=movement -2/-3=unknown；分期真实粒度 20 s；专家1 纺锤计数在 1000 s 被截断；'
                   '纺锤标注者对分期盲。',
        stage_granularity='20 s（R&K 标准）。.txt 的 5 s 只是存放网格 —— 实测各期时长在 5 s 网格上均为 4 的倍数。',
        yasa_note='YASA 0.7.0 SleepStaging，公开分类器（clf_eeg_lgb_0.5.0 / clf_eeg+eog+emg_lgb_0.5.0）。'
                  '⚠️ 不能预先滤波（官方明确要求）；50 Hz（excerpt3）须先升到 100 Hz（assert sf>80）。'
                  '⚠️ 30 min 片段属域外输入（模型整夜 Fpz-Cz/Pz-Oz 训练），本臂旨在提供真实自动分期结果，'
                  '不是评估 YASA 的分期性能上限。',
        grid_sec=GRID_SEC, n_grid=N_GRID,
        windows={'win1000': list(WIN_PRIMARY), 'full1800': list(WIN_FULL)},
        agg='pooled（先加总混淆计数再算）；另报逐段 acc/κ 均值±SD')

    out = dict(rows=rows, agreement=agree, config=config)
    pj = os.path.join(RESDIR, 'A2_DREAMS分期_汇总.json')
    with open(pj, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    print('\n汇总 -> %s' % pj)

    # ---- 控制台 ----
    print('\n' + '=' * 78)
    print('分期一致性（前 1000 s 窗口，5 s 网格，pooled）')
    print('=' * 78)
    print('%-22s %8s %8s %8s %9s %9s' % ('来源', 'acc', 'κ(均值)', 'N2 Jaccard',
                                          '自动多出', '技师多出'))
    for key, fld, label in SOURCES:
        if key not in agree['win1000']:
            continue
        g = agree['win1000'][key]
        print('%-22s %8.3f %8.3f %8.3f %8.0fs %8.0fs' % (
            g['label'], g['acc_pooled'], g['kappa_mean'], g['n2']['jaccard'],
            g['n2']['est_only_sec'], g['n2']['ref_only_sec']))
    print('\nN2 期 recall（自动分期 vs 技师）：')
    for key, fld, label in SOURCES:
        if key not in agree['win1000']:
            continue
        d = agree['win1000'][key]['per_stage'].get('N2')
        if d:
            print('  %-22s R=%.3f P=%.3f F1=%.3f' % (label, d['recall'], d['precision'], d['f1']))


if __name__ == '__main__':
    main()
