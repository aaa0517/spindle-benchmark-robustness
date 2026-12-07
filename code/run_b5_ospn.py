#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_b5_ospn.py —— B5 臂：OpenSpindleNet（第三代 / DL，2025 最新）纺锤检测

【为什么在 SUMO 之后补这一棒】
  用户拍板「第三代机器学习必须要有，核心比较第三代的」。
  但只跑一个 SUMO 就等于「第三代」只有一个样本 —— 无法回答
  「第三代内部差异有多大」这个与代际差异同样重要的问题。
  OpenSpindleNet（Sejak et al. 2025, Comput Biol Med 197:110854）是当前
  最合适补齐的一棒，理由三条：
    1. **官方打包为 pip 包**（openspindlenet 0.1.1，MIT），内含训练好的 ONNX 模型
       —— 与 SUMO 一样可零样本推理，方法论层面可比。
    2. **它是唯一做过 DREAMS 全方法横评（11 个方法）的模型**，
       它的 Table 4/5 是本项目最重要的外部锚点。跑出我们自己的数字，
       就能验证「口径差异怎样左右跨研究比较」。
    3. **原生同时输出 detection 与 segmentation 两种口径**
       —— 正好对上第三代特有的双口径问题。

【⚠️ 输入口径第三次改变（重要发现，论文要写）】
  SUMO 要 100 Hz / 0.3-30 Hz；本项目统一管线是 100 Hz / 0.3-35 Hz。
  OpenSpindleNet 要 **250 Hz + 30 s 窗口（7500 样本，硬约束）**，
  且它内部用 CWT（Morlet 类 shan6-13 小波）算时频图，
  **与原始信号一起构成双输入**（raw_signal [B,1,7500] + spectrogram [B,15,7500]）。
  → 三个算法要三种不同的采样率。这本身就是「跨代不可通约性」的最强证据。

用法：
  python run_b5_ospn.py               全量 8 段
  python run_b5_ospn.py --limit 1     只跑第 1 段（调试）
"""

import os
import sys
import json
import time
import argparse

import numpy as np
import pandas as pd
import scipy.signal as sps

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RESDIR = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
LOGDIR = os.path.join(HERE, '_运行日志')

FS_OSPN = 250.0                     # OpenSpindleNet 要求 250 Hz
WIN_OSPN = 7500                     # 硬约束：250 Hz × 30 s
SEG_SEC = 30.0

sys.path.insert(0, HERE)
import spindler as SP               # noqa: E402  复用 match_events / match_events_multi
import load_dreams_spindle as LD    # noqa: E402

WINDOWS = {'vis1': (0.0, 1000.0), 'vis2': (0.0, 1800.0)}
INCLUDES = [('all', None), ('N2only', 2)]


# ---------------------------------------------------------------------------
def to_250(x_raw, fs_raw):
    """把任意原生采样率的信号重采样到 250 Hz（OpenSpindleNet 的硬性要求）。

    ⚠️ 50 Hz 输入（excerpt3）升采样比是 5×，插值会显得「平」，
    但这是满足模型接口的最低代价；不做的后果是 8 段丢 1 段。
    这一点与 SUMO 遇到的是同一类问题，论文里可以合并成一句：
    「第三代方法普遍对输入采样率有硬性要求，前两代没有」。
    """
    x = np.asarray(x_raw, dtype=np.float64)
    if abs(fs_raw - FS_OSPN) < 1e-9:
        return x.copy()
    n_out = int(round(x.size * FS_OSPN / float(fs_raw)))
    return sps.resample(x, n_out)


def ospn_detect(x250, verbose=False):
    """在 250 Hz 信号上跑 OpenSpindleNet，返回 (n,2) 的 [起, 止] 秒数组。

    按 30 s（7500 样本）无重叠切段 —— 这是模型的硬约束，
    不足一段的尾段用 reflect 补齐后裁回，避免丢样本。
    """
    from openspindlenet import detect as ospn_detect_one

    n = x250.size
    nseg = int(np.ceil(n / WIN_OSPN))
    ev = []
    for k in range(nseg):
        a = k * WIN_OSPN
        b = min(a + WIN_OSPN, n)
        chunk = x250[a:b]
        if chunk.size < WIN_OSPN:
            pad = WIN_OSPN - chunk.size
            chunk = np.pad(chunk, (0, pad), mode='reflect')
        try:
            r = ospn_detect_one(chunk, model_type='eeg')
        except Exception as e:
            if verbose:
                print('    [WARN] 段 %d 推理失败：%s' % (k, e))
            continue
        off = a / FS_OSPN
        for iv in r.get('detection_intervals', []):
            arr = np.asarray(iv).ravel()
            # interval 形如 [start_sample, end_sample, confidence]（首元素是样本索引）
            if arr.size < 3:
                continue
            s, e = float(arr[0]) / FS_OSPN, float(arr[1]) / FS_OSPN
            if e > s:
                ev.append((s + off, e + off))
    if verbose:
        print('    分段 %d 段 × %.0f s' % (nseg, SEG_SEC))
    return np.array(ev, dtype=np.float64).reshape(-1, 2)


def n2_of(L, n_target, fs_target):
    """样本级 N2 掩码（从 5 s 分辨率分期重采样到目标网格）。

    与 run_b4_sumo.n2_of 同一套写法（B4 踩过的坑：不能用 L['hypno_s']，
    本臂 do_preprocess=False 时它在原生采样率上）。
    """
    up = LD.hypno_upsample(np.asarray(L['hypno'], dtype='int64'), n_target, fs_target)
    return up == 2


def win_filter(ev, t0, t1):
    """只保留**完全落在** [t0, t1) 内的事件 —— 与 B1/B2/B4 口径一致。"""
    ev = np.asarray(ev, dtype=np.float64).reshape(-1, 2)
    if not ev.shape[0]:
        return ev
    m = (ev[:, 0] >= t0) & (ev[:, 1] <= t1)
    return ev[m]


# ---------------------------------------------------------------------------
def run_one(i, verbose=True):
    L = LD.load_excerpt(i, do_preprocess=False)
    x_raw, fs_raw = L['x_raw'], L['fs_raw']
    dur = x_raw.size / fs_raw
    lead = L['lead']
    if verbose:
        print('excerpt %d  %s  %.1f s @ %.0f Hz' % (i, lead, dur, fs_raw))

    x250 = to_250(x_raw, fs_raw)
    t0 = time.time()
    ev_all = ospn_detect(x250, verbose=verbose)
    dt = time.time() - t0
    if verbose:
        print('  推理 %.2f s ｜原始检出 %d 个 ｜密度 %.1f /小时'
              % (dt, ev_all.shape[0], ev_all.shape[0] / (dur / 3600.0)))

    mask_n2 = n2_of(L, x250.size, FS_OSPN)
    rec = dict(i=i, lead=lead, fs_raw=fs_raw, dur=dur, fs_used=FS_OSPN,
               n_det_raw=int(ev_all.shape[0]), infer_sec=dt,
               upsampled=(abs(fs_raw - FS_OSPN) > 1e-9))

    for ref_name, win in WINDOWS.items():
        ev_ref_src = L['events'].get(ref_name)
        if ev_ref_src is None or len(ev_ref_src) == 0:
            continue
        rec[ref_name] = {}
        ref_w = win_filter(ev_ref_src, *win)
        for inc_name, inc_code in INCLUDES:
            ev = win_filter(ev_all, *win)
            if inc_code is not None and ev.shape[0]:
                s = np.rint(ev[:, 0] * FS_OSPN).astype(np.int64)
                np.clip(s, 0, mask_n2.size - 1, out=s)
                ev = ev[mask_n2[s]]
            mm = SP.match_events(ev, ref_w)
            mm['include'] = [inc_code] if inc_code is not None else None
            mm['det_per_hour'] = ev.shape[0] / ((win[1] - win[0]) / 3600.0)
            mm['ref_per_hour'] = ref_w.shape[0] / ((win[1] - win[0]) / 3600.0)
            mm3 = {m: SP.match_events_multi(ev, ref_w, m) for m in SP.MATCH_METHODS}
            f1s = [mm3[m]['f1'] for m in SP.MATCH_METHODS]
            rec[ref_name][inc_name] = dict(
                metrics=mm, match_methods=mm3,
                f1_span=float(max(f1s) - min(f1s)))
            if verbose:
                print('  参考 %s ｜口径 %-7s｜ F1=%.3f R=%.3f P=%.3f  n_det=%-4d n_ref=%-4d ｜检出 %.0f/h'
                      % (ref_name, inc_name, mm['f1'], mm['recall'], mm['precision'],
                         mm['n_det'], mm['n_ref'], mm['det_per_hour']))
    return rec


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()

    os.makedirs(RESDIR, exist_ok=True)
    idxs = list(range(1, LD.N_EXCERPT + 1))
    if a.limit:
        idxs = idxs[:a.limit]

    print('B5 OpenSpindleNet（第三代 / DL / 2025 最新）· %d 段 · 250 Hz · %.0f s 窗口'
          % (len(idxs), SEG_SEC))
    rows, t_all = [], time.time()
    for i in idxs:
        try:
            rows.append(run_one(i))
        except Exception as e:
            import traceback
            print('  [ERROR] excerpt %d: %s' % (i, e))
            traceback.print_exc()
            rows.append(dict(i=i, err=str(e)))
        print()
    ok = [r for r in rows if not r.get('err')]
    print('完成：%d/%d 段，用时 %.1f 分钟' % (len(ok), len(rows), (time.time() - t_all) / 60))

    def pooled(items):
        tot_det = sum(x['n_det'] for x in items)
        tot_ref = sum(x['n_ref'] for x in items)
        tp_det = sum(x['tp_det'] for x in items)
        tp_ref = sum(x['tp_ref'] for x in items)
        R = tp_ref / tot_ref if tot_ref else 0.0
        P = tp_det / tot_det if tot_det else 0.0
        F1 = 2 * R * P / (R + P) if (R + P) else 0.0
        return dict(n_det=tot_det, n_ref=tot_ref, tp_det=tp_det, tp_ref=tp_ref,
                    recall=R, precision=P, f1=F1, fp=tot_det - tp_det, fn=tot_ref - tp_ref)

    summary = {}
    for ref_name in ('vis1', 'vis2'):
        recs = [r for r in ok if ref_name in r]
        if not recs:
            continue
        summary[ref_name] = {}
        for inc_name, _ in INCLUDES:
            items = [r[ref_name][inc_name]['metrics'] for r in recs]
            ps = pooled(items)
            f1s = np.array([it['f1'] for it in items], dtype='float64')
            ps['per_excerpt'] = dict(
                f1_mean=float(f1s.mean()),
                f1_std=float(f1s.std(ddof=1)) if f1s.size > 1 else 0.0,
                n=int(f1s.size),
                recall_mean=float(np.mean([it['recall'] for it in items])),
                precision_mean=float(np.mean([it['precision'] for it in items])))
            summary[ref_name][inc_name] = ps

    lead_strat = {}
    for lname in ('C3-A1', 'CZ-A1'):
        sub = [r for r in ok if r['lead'] == lname]
        if not sub:
            continue
        for ref_name in ('vis1', 'vis2'):
            recs = [r for r in sub if ref_name in r]
            if not recs:
                continue
            for inc_name, _ in INCLUDES:
                lead_strat.setdefault(lname, {}).setdefault(ref_name, {})[inc_name] = \
                    pooled([r[ref_name][inc_name]['metrics'] for r in recs])

    config = dict(
        algorithm='OpenSpindleNet (Sejak et al. 2025, Comput Biol Med 197:110854) —— pip 包内建 ONNX 权重零样本推理',
        package='openspindlenet 0.1.1 (MIT)',
        model='spindle-detector-eeg.onnx（2.82 MB）',
        input='raw_signal [B,1,7500] + CWT 时频图 spectrogram [B,15,7500] 双输入',
        requirement='⚠️ 硬约束：250 Hz + 30 s 窗口（7500 样本）。本项目从原生采样率重采样到 250 Hz',
        preprocessing_note='⚠️ 输入口径第三次改变：SUMO 要 100 Hz/0.3-30 Hz；统一管线是 100 Hz/0.3-35 Hz；'
                           'OpenSpindleNet 要 250 Hz 且自带 CWT。三个算法三种采样率要求 —— '
                           '这是跨代不可通约性最强的证据，必须写进论文。',
        match='重叠匹配（论文 §2.2.2 的 Hit 方法），允许一对多；与 B1/B2/B4 同口径',
        windows=WINDOWS,
        includes={'all': '原生工作方式：全时段检测，不使用分期信息',
                  'N2only': '只在 N2 期报告（按事件起点筛），与 B1/B2/B4 同口径'},
        lead_note='导联不统一（excerpt1/3=C3-A1，其余=CZ-A1），分层报告，不合并',
    )

    out = dict(rows=rows, summary=summary, lead_strat=lead_strat, config=config)
    pj = os.path.join(RESDIR, 'B5_OpenSpindleNet_汇总%s.json' % (a.tag or ''))
    with open(pj, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    print('\n汇总 JSON -> %s' % pj)

    recs = []
    for r in ok:
        for ref_name in ('vis1', 'vis2'):
            if ref_name not in r:
                continue
            for inc_name, _ in INCLUDES:
                d = r[ref_name][inc_name]
                m = d['metrics']
                recs.append(dict(excerpt=r['i'], lead=r['lead'], fs_raw=r['fs_raw'],
                                 ref=ref_name, include=inc_name,
                                 n_det=m['n_det'], n_ref=m['n_ref'],
                                 tp_det=m['tp_det'], tp_ref=m['tp_ref'],
                                 recall=m['recall'], precision=m['precision'], f1=m['f1'],
                                 det_per_hour=m['det_per_hour'], ref_per_hour=m['ref_per_hour'],
                                 f1_onset=d['match_methods']['onset']['f1']))
    df = pd.DataFrame(recs)
    pc = os.path.join(RESDIR, 'B5_OpenSpindleNet_逐excerpt%s.csv' % (a.tag or ''))
    df.to_csv(pc, index=False, encoding='utf-8-sig')
    print('逐段 CSV -> %s' % pc)

    print('\n' + '=' * 78)
    print('B5 OpenSpindleNet 汇总（与 B1/B2/B4 同口径：Hit 匹配）')
    print('=' * 78)
    print('%-6s %-8s %6s %6s %6s %8s %8s' % ('参考', '口径', 'R', 'P', 'F1', '检出/h', '参考/h'))
    for ref_name in ('vis1', 'vis2'):
        if ref_name not in summary:
            continue
        n_used = len([r for r in ok if ref_name in r])
        hours = n_used * (WINDOWS[ref_name][1] - WINDOWS[ref_name][0]) / 3600.0
        for inc_name, _ in INCLUDES:
            s = summary[ref_name][inc_name]
            print('%-6s %-8s %6.3f %6.3f %6.3f %8.1f %8.1f'
                  % (ref_name, inc_name, s['recall'], s['precision'], s['f1'],
                     s['n_det'] / hours, s['n_ref'] / hours))
    if 'vis1' in summary:
        pe = summary['vis1']['N2only']['per_excerpt']
        print('\n逐段平均±标准差（vis1 / N2only）：F1 = %.3f ± %.3f (n=%d)'
              % (pe['f1_mean'], pe['f1_std'], pe['n']))
    print('\n导联分层：')
    for lname, d in lead_strat.items():
        for ref_name, d2 in d.items():
            for inc_name, s in d2.items():
                print('  %-6s %-6s %-7s F1=%.3f R=%.3f P=%.3f'
                      % (lname, ref_name, inc_name, s['f1'], s['recall'], s['precision']))


if __name__ == '__main__':
    main()
