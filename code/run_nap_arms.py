#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_nap_arms.py —— NAP 外部验证：四臂 × C3/C4 × all/N2only

【数据】NAP（Ellmore/Mei, OSF chav7）：22 人午睡高密度 EEG（actiCHamp 64 导，
1000 Hz，~30 min/条），人工标注 = 分期 Markon/Markoff 对（w/1/2）+ 纺锤/k-complex
**onset-only** 行（无时长）。信号子节点 yb6ft，标注子节点 h68a3。

【与主实验（DREAMS）的口径差异，必须在 §3.7 写清】
1. NAP 标注只有纺锤起点 → 事件级指标改用 **onset 一对一匹配 τ=0.5 s**
   （与 §3.6 专家间一致性同一套口径；重叠 Hit 在 onset-only 参考上不可定义）。
2. 导联：DREAMS 是 C3-A1 / CZ-A1（乳突参考），NAP 是高密度原生参考（未公开重参考
   信息）→ 我们取 C3、C4 两导**按原始参考**分别分析，不与 DREAMS 数字直接比较，
   只做**同一数据集内四臂横向排序**的外部验证。
3. Spindler 官方流程需要带时长的参考事件来铺 F1 网格（自选参数 A 条件本身
   不看标签）→ 内部铺网格用伪时长 [onset, onset+1.5 s]，**报告指标一律用
   真实 onset 做 onset 匹配**，两者角色分离并在代码里写死。
4. include 口径：N2 = 分期标记 '2' 的区间；检测全段跑，
   N2only = 检出与参考 onset 都限制在 N2 区间内（与主实验「检测全段跑、
   指标只在窗口内算」同精神）。

【输出】
  03_输出结果/03_结果表与图表/NAP_外部验证/nap_results.json   逐记录明细
  03_输出结果/03_结果表与图表/NAP_外部验证/nap_summary.csv    汇总表
"""
import os
import re
import sys
import json
import time
import glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
sys.path.insert(0, HERE)

NAP = r'D:\NAP_ext'
RAW = os.path.join(NAP, 'raw')
ANN = os.path.join(NAP, 'annotations')
OUT = os.path.join(WORK, '03_输出结果', '03_结果表与图表', 'NAP_外部验证')
os.makedirs(OUT, exist_ok=True)

VENV_HINT = 'run with: C:/Users/63898/.workbuddy/binaries/python/envs/default/Scripts/python.exe'

TAU = 0.5          # onset 一对一匹配窗口（s），与 §3.6 一致
SPINDLE_PSEUDO_DUR = 1.5   # Spindler 内部铺网格用伪时长（s）
N_ATOMS_PER_SEC = 0.4      # 与 run_b2 一致
CHANNELS = ['C3', 'C4']

# ────────────────────────── 标注解析 ──────────────────────────

def parse_annotation(path):
    """解析 NAP 编辑标注 txt（BrainVision marker 风格 CSV）。

    返回 dict(stage=[(t0,t1,label)], spindle_onset=[...], kc_onset=[...])
    Markon/Markoff 成对出现构成分期段；spindle / k-complex 是独立行。
    """
    stages, sp, kc = [], [], []
    open_mark = None  # (label, t_on)
    with open(path, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('Onset'):
                continue
            parts = [p.strip() for p in line.split(',')]
            if len(parts) < 3:
                continue
            try:
                t = float(parts[0].lstrip('+'))
            except ValueError:
                continue
            note = parts[2]
            m = re.match(r'Marker:\s*Mark(on|off):\s*(\S+)', note)
            if m:
                kind, lab = m.group(1), m.group(2)
                if kind == 'on':
                    open_mark = (lab, t)
                else:
                    if open_mark is not None and open_mark[0] == lab:
                        stages.append((open_mark[1], t, lab))
                        open_mark = None
                continue
            if note == 'spindle':
                sp.append(t)
            elif note == 'k-complex':
                kc.append(t)
    return dict(stage=stages, spindle_onset=sp, kc_onset=kc)


def n2_intervals(stages):
    return [(a, b) for a, b, lab in stages if lab == '2']


def in_intervals(t, ivs):
    return any(a <= t < b for a, b in ivs)


# ────────────────────────── 统一预处理（前两代口径） ──────────────────────────

def prep100(x, fs):
    """0.3–35 Hz 带通 + 50 Hz 陷波 + 重采样到 100 Hz（µV 物理量）。"""
    from scipy import signal as sps
    x = np.asarray(x, dtype=np.float64)
    b, a = sps.butter(4, [0.3, 35.0], btype='band', fs=fs)
    x = sps.filtfilt(b, a, x)
    if fs > 60:
        b2, a2 = sps.iirnotch(50.0 / (fs / 2.0), 30.0)
        x = sps.filtfilt(b2, a2, x)
    if abs(fs - 100.0) > 1e-9:
        from fractions import Fraction
        fr = Fraction(100, int(fs)).limit_denominator(1000)  # 目标/源，1000->100 即 1/10
        x = sps.resample_poly(x, fr.numerator, fr.denominator)
    return x, 100.0


# ────────────────────────── 四臂检测 ──────────────────────────

def detect_yasa(x100, fs=100.0):
    import yasa
    sp = yasa.spindles_detect(x100, sf=fs, verbose=False)
    if sp is None:
        return np.zeros((0, 2))
    df = sp.summary()
    if df is None or len(df) == 0:
        return np.zeros((0, 2))
    return np.column_stack([df['Start'].to_numpy(float), df['End'].to_numpy(float)])


def spindler_mp_cached(x100, cache_key):
    """官方流程第一步：11–17 带通 → MP（按 记录_导联 磁盘缓存）。"""
    import spindler as SP
    from run_b2_spindler import bandpass
    cpath = os.path.join(HERE, '_nap_mp_cache', cache_key + '.npz')
    n_atoms = int(round(N_ATOMS_PER_SEC * (x100.size / 100.0)))
    if os.path.exists(cpath):
        z = np.load(cpath)
        mp = dict(amp=z['amp'], fidx=z['fidx'], ctr=z['ctr'],
                  resid0=float(z['resid0']), resid_end=float(z['resid_end']),
                  energy=z['energy'], n=int(z['n']), fs=float(z['fs']))
        mp['table'] = SP.build_dictionary(100.0)
        return mp, n_atoms, True
    os.makedirs(os.path.dirname(cpath), exist_ok=True)
    xb = bandpass(x100, 100.0)
    t0 = time.time()
    mp = SP.matching_pursuit(xb, 100.0, n_atoms, verbose=False)
    np.savez_compressed(cpath, amp=mp['amp'], fidx=mp['fidx'], ctr=mp['ctr'],
                        resid0=mp['resid0'], resid_end=mp['resid_end'],
                        energy=mp['energy'], n=mp['n'], fs=mp['fs'])
    print('  MP %.1f s (%d atoms)' % (time.time() - t0, n_atoms), flush=True)
    return mp, n_atoms, False


# ────────────────────────── onset 匹配 ──────────────────────────

def onset_match(det_onsets, ref_onsets, tau=TAU):
    """贪心一对一：ref 按时间序，各找最近未匹配 det，|Δ|<=tau。"""
    det = sorted(float(t) for t in det_onsets)
    used = np.zeros(len(det), dtype=bool)
    hits = 0
    for r in sorted(float(t) for t in ref_onsets):
        best, bestd = -1, tau + 1e-9
        for i, d in enumerate(det):
            if used[i]:
                continue
            dd = abs(d - r)
            if dd <= bestd:
                best, bestd = i, dd
        if best >= 0:
            used[best] = True
            hits += 1
    n_d, n_r = len(det), len(ref_onsets)
    fp, fn = n_d - hits, n_r - hits
    prec = hits / n_d if n_d else float('nan')
    rec = hits / n_r if n_r else float('nan')
    f1 = (2 * prec * rec / (prec + rec)) if (prec and rec and (prec + rec)) else 0.0
    return dict(n_det=n_d, n_ref=int(n_r), hits=int(hits), fp=int(fp), fn=int(fn),
                precision=float(prec), recall=float(rec), f1=float(f1))


def filter_det_by_onset(ev, ivs):
    """检出事件按**起点**落在区间内筛选（NAP N2only 口径）。"""
    if ev.size == 0:
        return ev
    m = np.array([in_intervals(s, ivs) for s, e in ev])
    return ev[m]


# ────────────────────────── 主流程 ──────────────────────────

def available_records():
    """扫描 raw/ 里完整的三件套（.eeg 无 .part 残留），映射标注文件。"""
    recs = []
    for vhdr in sorted(glob.glob(os.path.join(RAW, '*.vhdr'))):
        stem = os.path.basename(vhdr)[:-5]
        eeg = vhdr[:-5] + '.eeg'
        if not os.path.exists(eeg):
            continue
        if os.path.exists(eeg + '.part'):
            continue
        m = re.match(r'(suj\d+)_l(\d)nap_day(\d)', stem)
        if not m:
            continue
        sj, day = m.group(1), m.group(3)
        # 标注文件名：sujX_nap_dayY_edited_annotations.txt
        cand = [p for p in glob.glob(os.path.join(ANN, '%s_nap_day%s*' % (sj, day)))
                if p.endswith('.txt')]
        if not cand:
            print('  [skip] %s 无标注' % stem)
            continue
        recs.append(dict(stem=stem, vhdr=vhdr, ann=cand[0], sj=sj, day=day))
    return recs


def load_signal(vhdr, ch):
    """读 BrainVision → 平均重参考（仅 61 个皮层 EEG 通道）→ 返回目标导联。

    ⭐ 为什么必须 CAR（2026-10-14 诊断）：
      NAP 原始数据带一个巨大的公共参考分量（C3 RMS 400 µV、Cz 2580 µV，
      正常睡眠 EEG 应为几十 µV），纺锤（sigma RMS ~2 µV）被完全淹没，
      YASA/SUMO/OSPN/Spindler 在 native 信号上全线失效（F1 0.02-0.18）。
      CAR 后各导联 RMS 回到 ~74 µV，且标注纺锤时刻 sigma 增益中位数
      C3 1.19 / Fz 1.23（native 下 C3 1.31 但被参考噪声掩盖）。
      高密度 EEG 标准做法，§3.7 里如实写明。
      平均只取皮层通道：排除 LOc/ROc（眼电）与 Aux1（辅助）。
    """
    import mne
    mne.set_log_level('ERROR')
    raw = mne.io.read_raw_brainvision(vhdr, preload=True)
    exclude = {'LOc', 'ROc', 'Aux1'}
    eeg_names = [c for c in raw.ch_names if c not in exclude]
    X = raw.get_data(picks=eeg_names) * 1e6  # V -> µV
    car = X - X.mean(axis=0, keepdims=True)
    xi = eeg_names.index(ch)
    return car[xi], float(raw.info['sfreq'])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', default='yasa,sumo,ospn,spindler')
    ap.add_argument('--channels', default=','.join(CHANNELS))
    args = ap.parse_args()
    arms = args.arms.split(',')
    chans = args.channels.split(',')
    print('venv check:', sys.executable)
    if 'envs' not in sys.executable:
        print('[WARN]', VENV_HINT)

    import mne
    mne.set_log_level('ERROR')
    import yasa
    import run_b4_sumo as B4
    import run_b5_ospn as B5
    import spindler as SP
    from run_b2_spindler import full_scan, scan_surface, detect_at

    recs = available_records()
    print('可用记录 %d 条：' % len(recs), [r['stem'] for r in recs], flush=True)
    all_rows = []
    t_start = time.time()

    for r in recs:
        ann = parse_annotation(r['ann'])
        n2iv = n2_intervals(ann['stage'])
        sp_on_all = sorted(ann['spindle_onset'])
        sp_on_n2 = [t for t in sp_on_all if in_intervals(t, n2iv)]
        print('\n== %s 纺锤 %d（N2 内 %d）N2 时长 %.1f min ==' %
              (r['stem'], len(sp_on_all), len(sp_on_n2),
               sum(b - a for a, b in n2iv) / 60), flush=True)
        for ch in chans:
            out_json = os.path.join(OUT, '_det_%s_%s.json' % (r['stem'], ch))
            need_arms = [a for a in ('yasa', 'sumo', 'ospn', 'spindler') if a in arms]
            if os.path.exists(out_json):
                with open(out_json, 'r', encoding='utf-8') as f:
                    dets = json.load(f)
                print('  [%s] 命中缓存 %s' % (ch, out_json), flush=True)
            else:
                dets = {}
            missing = [a for a in need_arms if a not in dets]
            if missing:
                x, fs = load_signal(r['vhdr'], ch)
                dur = x.size / fs
                dets['_dur_s'] = dur
                x100, _ = prep100(x, fs)
                if 'yasa' in missing:
                    ev = detect_yasa(x100)
                    dets['yasa'] = ev.tolist()
                    print('  [%s] yasa %d' % (ch, len(ev)), flush=True)
                if 'sumo' in missing:
                    xraw_s, _ = B4.sumo_preprocess(x, fs)
                    sv = B4.sumo_detect_at_100(xraw_s)
                    ev = B4.vec_to_events(sv, 100.0)
                    dets['sumo'] = ev.tolist()
                    print('  [%s] sumo %d' % (ch, len(ev)), flush=True)
                if 'ospn' in missing:
                    x250 = B5.to_250(x, fs)
                    ev = B5.ospn_detect(x250)
                    dets['ospn'] = ev.tolist()
                    print('  [%s] ospn %d' % (ch, len(ev)), flush=True)
                if 'spindler' in missing:
                    mp, n_atoms, hit = spindler_mp_cached(x100, '%s_%s' % (r['stem'], ch))
                    if hit:
                        print('  [%s] MP 命中缓存' % ch, flush=True)
                    # 伪参考铺网格（仅内部）；A 条件 = 稳定性自选（label-free）
                    pseudo = np.column_stack([np.asarray(sp_on_all, float),
                                              np.asarray(sp_on_all, float) + SPINDLE_PSEUDO_DUR])
                    sc = full_scan(mp, 100.0, pseudo, (0.0, dur), include_mask=None,
                                   verbose=False)
                    sel = SP.select_parameters(scan_surface(sc), verbose=False)
                    ev = detect_at(mp, 100.0, sel['N_star'], sel['T_star'],
                                   (0.0, dur), None)
                    dets['spindler'] = ev.tolist()
                    dets['_spindler_params'] = dict(N_star=float(sel['N_star']),
                                                    T_star=float(sel['T_star']))
                    print('  [%s] spindler %d (N*=%.2f T*=%.3f)' %
                          (ch, len(ev), sel['N_star'], sel['T_star']), flush=True)
                with open(out_json, 'w', encoding='utf-8') as f:
                    json.dump(dets, f)
            # 指标（缓存命中也重算，快）
            dur = float(dets.get('_dur_s', 0.0))
            for arm, ev in dets.items():
                if arm.startswith('_'):
                    continue
                ev = np.asarray(ev, dtype=np.float64).reshape(-1, 2)
                for inc in ('all', 'N2only'):
                    ivs = None if inc == 'all' else n2iv
                    d_on = ev[:, 0] if ivs is None else np.array(
                        [s for s, e in ev if in_intervals(s, ivs)])
                    r_on = sp_on_all if inc == 'all' else sp_on_n2
                    mm = onset_match(d_on, r_on)
                    all_rows.append(dict(rec=r['stem'], ch=ch, arm=arm, include=inc,
                                         dur_min=round(dur / 60, 1), **mm))

    # 汇总
    import pandas as pd
    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(OUT, 'nap_summary.csv'), index=False, encoding='utf-8-sig')
    # pooled：同一 arm×ch×include 合并所有记录的计数
    # ⭐ 排除无参考标注的记录（如 suj12_l2nap_day1 标注纺锤=0）：
    #    其检出全是纯 FP，会把 precision 无意义地拖低；正文注明排除口径。
    ok_recs = set(df[df.n_ref > 0]['rec'].unique())
    df_ok = df[df.rec.isin(ok_recs)]
    g = df_ok.groupby(['arm', 'ch', 'include'])[['n_det', 'n_ref', 'hits', 'fp', 'fn']].sum()
    g['precision'] = g['hits'] / g['n_det']
    g['recall'] = g['hits'] / g['n_ref']
    g['f1'] = 2 * g['precision'] * g['recall'] / (g['precision'] + g['recall'])
    g.to_csv(os.path.join(OUT, 'nap_pooled.csv'), encoding='utf-8-sig')
    print('\n===== POOLED =====')
    print(g[['hits', 'n_det', 'n_ref', 'precision', 'recall', 'f1']].round(3).to_string())
    print('总用时 %.1f min' % ((time.time() - t_start) / 60))


if __name__ == '__main__':
    main()
