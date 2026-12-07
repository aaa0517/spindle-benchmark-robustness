# -*- coding: utf-8 -*-
"""sim_sw_gradient_sleepedf.py —— 慢波密度梯度的**独立数据集外部验证**。

## 为什么必须做
多段复测只用了 DREAMS 的 26 段 clean 背景，其中 patient1 5 段、patient6 21 段，
且按 300 s 步长滑动、彼此高度重叠；去重叠后实际只有 2 位受试者、6 段。
「翻转阈值」若只在这 2 人上测过，无法排除「这段背景的偶然」。
本脚本换用 **Sleep-EDF Expanded**（完全不同受试者、导联 Fpz-Cz、设备），
在 8 位受试者各自 1800 s 的 N2 背景上重跑同一密度梯度。

## 与 DREAMS 多段实验完全一致的协议
  · 预处理 100 Hz / 0.3–35 Hz / 50 Hz 陷波（PP.preprocess）
  · 慢波母集 build_series(GRID_SEED + i*1000)，dense_subset 严格嵌套
  · 注入纺锤用 truth.json 的 55 个 spindle（参数不改，段内相对时刻）
  · 四臂参数 + 匹配口径（重叠 ≥20%、一对一贪心）完全复用 run_sim_eval.match
  · 阶梯按 N_MAX（2 的幂）反推实际密度

## 关键差异（必须如实写进论文局限）
  · 导联 Fpz-Cz 而非 C3-A1 / Cz-A1 → **绝对 F1 不可与 DREAMS 横比**
  · Sleep-EDF 无纺锤标注 → 背景「无纺锤」只能靠 YASA + SUMO 双筛（不是专家判读）
  · 因只用 bg+sp 条件（省一半算力），不报纯背景误报率

用法：
  python sim_sw_gradient_sleepedf.py --plan      # 只列选段
  python sim_sw_gradient_sleepedf.py --smoke     # 2 段 × 3 档 × 2 臂
  python sim_sw_gradient_sleepedf.py             # 全跑（8 段 × 9 档 × 4 臂）
"""
import os
import sys
import io
import json
import time
import argparse
import multiprocessing as mp

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
NPZD = os.path.join(WORK, '01_数据集', 'sleep-edf', '_npz', 'sleep-cassette')
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)

import preprocess as PP                              # noqa: E402
import sim_detectors as SD                           # noqa: E402
import sim_generator as G                            # noqa: E402
import sim_sw_dose_response as DOSE                  # noqa: E402
from sim_sw_dense_gradient import build_series, GRID_SEED  # noqa: E402
from sim_sw_gradient_multiseg import dense_subset, shift_spindles  # noqa: E402
from run_sim_eval import MIN_OVERLAP                 # noqa: E402

REAL_RATE = 0.7
ARMS = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']
ARM_SHORT = {a: a.split('_', 1)[1] for a in ARMS}
MAX_MULT = 64.0
N_SUBJ = 8
DUR_S = 1800.0
CHANNEL = 'sig__EEG_Fpz-Cz'


# ── 选段 ────────────────────────────────────────────────────
def _phys_from_npz(d, key, idx=0):
    """npz 的 int16 → μV（严格按 EDF 的 dig/phys 线性映射）。"""
    raw = np.asarray(d[key], dtype='float64')
    lo, hi = float(d['dig_min'][idx]), float(d['dig_max'][idx])
    plo, phi = float(d['phys_min'][idx]), float(d['phys_max'][idx])
    return (raw - lo) / (hi - lo) * (phi - plo) + plo


def find_n2_runs(codes, epoch_sec=30.0, n_epoch=60):
    """找连续 n_epoch 个 N2（code=2）的起点（秒）。"""
    hits = []
    run = 0
    for i, c in enumerate(codes):
        run = run + 1 if int(c) == 2 else 0
        if run >= n_epoch:
            hits.append((i - n_epoch + 1) * epoch_sec)
    return hits


def plan_segments(n_subj=N_SUBJ):
    """每位受试者取 1 段 1800 s 的连续 N2；返回候选清单（未做纺锤快筛）。"""
    files = sorted(f for f in os.listdir(NPZD) if f.endswith('.npz'))
    picked = []
    for fn in files:
        if len(picked) >= n_subj * 3:       # 多找几段备用（快筛会淘汰）
            break
        p = os.path.join(NPZD, fn)
        with np.load(p, allow_pickle=True) as d:
            codes = np.asarray(d['stage_codes'])
            runs = find_n2_runs(codes)
            fs = float(np.asarray(d['fs'])[0])
            n_samp = len(d[CHANNEL])
            patient = str(np.asarray(d['patient_id'])) if 'patient_id' in d.files else ''
        if not runs:
            continue
        # 在记录中段取，避开开场/结尾的伪迹多发区
        mid = n_samp / fs / 2.0
        t0 = min(runs, key=lambda t: abs(t - mid))
        picked.append(dict(file=fn, rec=fn[:-4], t0=t0, t1=t0 + DUR_S,
                           patient=patient))
    # 每位受试者（SC4001/SC4002 属同一人时按前 4 位 + 性别粗略分组）只留 1 段
    by_person = {}
    out = []
    for c in picked:
        key = c['rec'][:5]                  # SC400 / SC401 / SC402 ...（近似个体）
        if key in by_person:
            continue
        by_person[key] = True
        out.append(c)
        if len(out) >= n_subj:
            break
    return out


def load_seg(c):
    p = os.path.join(NPZD, c['file'])
    with np.load(p, allow_pickle=True) as d:
        keys = list(d.keys())
        idx = keys.index(CHANNEL)
        phys = _phys_from_npz(d, CHANNEL, idx)
        fs0 = float(np.asarray(d['fs'])[idx])
        a, b = int(round(c['t0'] * fs0)), int(round(c['t1'] * fs0))
        y = phys[a:b]
    x, fs = PP.preprocess(y, fs0)
    return x, float(fs)


def is_clean(x, fs):
    """YASA + SUMO 双筛：两者都零检出才算可作为空白背景。"""
    d1 = SD.run_yasa(x, fs)
    if len(d1):
        return False, int(len(d1)), int(len(d1))
    d2 = SD.run_sumo(x, fs)
    if len(d2):
        return False, 0, int(len(d2))
    return True, 0, 0


# ── 单段任务（子进程执行）───────────────────────────────────
def run_one(task):
    si, c = task['si'], task['c']
    tag = c['rec']
    x, fs = load_seg(c)
    dur = len(x) / fs
    dur_min = dur / 60.0

    evs_full = build_series(GRID_SEED + si * 1000)
    mult_cap = min(MAX_MULT, (len(evs_full) / dur_min) / REAL_RATE)
    n_top = int(round(REAL_RATE * min(MAX_MULT, mult_cap) * dur_min))
    N_MAX = min(1 << int(n_top).bit_length(), len(evs_full))
    slow_full = list(evs_full)[:N_MAX]   # 母集必须全量；dense_subset(evs,1) 只剩 1–2 个
    k_max = int(np.log2(N_MAX))

    seg_mults = []
    for j in range(k_max + 1):
        n = N_MAX >> j
        mult = (n / dur_min) / REAL_RATE
        if mult < 0.45:
            break
        seg_mults.append(round(mult, 3))
    seg_mults = sorted(set(seg_mults))

    def take(mult):
        n = int(round(REAL_RATE * mult * dur_min))
        return dense_subset(slow_full, max(1, n))

    sp = shift_spindles(DOSE.make_spindles(), dur, offset=0.0)
    ref = np.array([[e['start'], e['end']] for e in sp], dtype='float64')
    sp_wave = G.render(sp, fs, dur)[0]

    rows = []
    for mult in seg_mults:
        sw = take(mult)
        if not sw:
            continue
        x1 = x + G.render(sw, fs, dur)[0] + sp_wave
        st = DOSE.sig_stats(x1, fs)
        for arm in ARMS:
            m, _ = DOSE.eval_cond(x1, fs, ref, arm)
            m.update(dict(seg=tag, rec=c['rec'], file=c['file'], t0=c['t0'],
                          seg_idx=si, dur_s=dur, arm=arm, arm_short=ARM_SHORT[arm],
                          cond='%gx' % mult, cond_kind='bg+sp', n_slow=len(sw),
                          sw_per_min=len(sw) / dur_min,
                          x_real=len(sw) / dur_min / REAL_RATE,
                          n_ref=len(ref), min_overlap=MIN_OVERLAP, **st))
            rows.append(m)
    # 0 基线（无慢波、有纺锤）
    st = DOSE.sig_stats(x + sp_wave, fs)
    for arm in ARMS:
        m, _ = DOSE.eval_cond(x + sp_wave, fs, ref, arm)
        m.update(dict(seg=tag, rec=c['rec'], file=c['file'], t0=c['t0'],
                      seg_idx=si, dur_s=dur, arm=arm, arm_short=ARM_SHORT[arm],
                      cond='0 baseline', cond_kind='bg+sp', n_slow=0,
                      sw_per_min=0.0, x_real=0.0, n_ref=len(ref),
                      min_overlap=MIN_OVERLAP, **st))
        rows.append(m)

    print('  [%d/%d] %-12s %.0f–%.0f s  %d 档 × %d 臂 完成' %
          (si, task['total'], tag, c['t0'], c['t1'], len(seg_mults), len(ARMS)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--n-subj', type=int, default=N_SUBJ)
    args = ap.parse_args()

    cand = plan_segments(args.n_subj)
    print('候选 N2 段 %d 个（每人 1 段）' % len(cand))
    for c in cand:
        print('  %-14s %.0f–%.0f s' % (c['rec'], c['t0'], c['t1']))
    if args.plan:
        return

    print('\n双筛清洗（YASA + SUMO 均零检出）：')
    clean = []
    for c in cand:
        x, fs = load_seg(c)
        ok, n1, n2 = is_clean(x, fs)
        print('  %-14s %s  (YASA=%d, SUMO=%d)' %
              (c['rec'], 'CLEAN' if ok else 'REJECT', n1, n2))
        if ok:
            clean.append(c)
        if len(clean) >= args.n_subj:
            break
    print('可用 %d 段' % len(clean))
    if len(clean) < 3:
        raise RuntimeError('可用段不足 3，无法做外部验证')

    if args.smoke:
        clean = clean[:2]
        ARMS[:] = ['B1_YASA', 'B4_SUMO']
        print('SMOKE：%d 段 × 全档 × 2 臂' % len(clean))

    tasks = [dict(si=i, c=c, total=len(clean)) for i, c in enumerate(clean, 1)]
    t_start = time.time()
    if args.workers > 1:
        with mp.Pool(processes=args.workers) as pool:
            chunks = pool.map(run_one, tasks)
    else:
        chunks = [run_one(t) for t in tasks]
    rows = [m for chunk in chunks for m in chunk]
    print('全部完成，耗时 %.1f min，共 %d 行' % ((time.time() - t_start) / 60, len(rows)))

    df = pd.DataFrame(rows)
    suffix = '_smoke' if args.smoke else ''
    pc = os.path.join(RES, 'SIM_密集梯度_外部SleepEDF_逐条件%s.csv' % suffix)
    df.to_csv(pc, index=False, encoding='utf-8-sig')

    # 逐段翻转阈值
    flip = {}
    TRUE = ['SUMO', 'Spindler', 'OSPN', 'YASA']
    for t, g in df.groupby('seg'):
        p = g.pivot_table(index='x_real', columns='arm_short', values='f1').sort_index()
        o1 = p.loc[p.index[np.argmin(np.abs(p.index - 1))]].sort_values(
            ascending=False).index.tolist()
        xs = p.index.values
        first = None
        for x in xs:
            if x < 0.45:
                continue
            o = p.loc[x].sort_values(ascending=False).index.tolist()
            if o != o1:
                first = float(x)
                break
        first_truth = None
        for x in xs:
            if x < 0.45:
                continue
            o = p.loc[x].sort_values(ascending=False).index.tolist()
            if o != TRUE:
                first_truth = float(x)
                break
        flip[t] = dict(n_seg=len(xs), order_at_1x=o1,
                       first_dev_vs_1x=first,
                       first_dev_vs_truth=first_truth,
                       f1_at_1x={k: float(p.loc[p.index[np.argmin(
                           np.abs(p.index - 1))], k]) for k in TRUE})

    meta = dict(dataset='Sleep-EDF Expanded (sleep-cassette)',
                channel=CHANNEL, n_seg=len(clean), segs=clean,
                real_rate_per_min=REAL_RATE, min_overlap=MIN_OVERLAP,
                arms=ARMS, n_rows=len(rows),
                caveat='Fpz-Cz 导联、背景仅靠 YASA+SUMO 双筛；绝对 F1 不可与 DREAMS 横比。')
    pj = os.path.join(RES, 'SIM_密集梯度_外部SleepEDF_汇总%s.json' % suffix)
    with open(pj, 'w', encoding='utf-8') as f:
        json.dump(dict(meta=meta, flip=flip), f, ensure_ascii=False, indent=1)
    print('\n结果 -> %s\n     -> %s' % (pc, pj))
    print('\n【逐段翻转阈值】')
    for t, v in flip.items():
        print('  %-14s 偏离自身1×=%s  偏离真值序=%s  1×序=%s' %
              (t, '-' if v['first_dev_vs_1x'] is None else '%.2f×' % v['first_dev_vs_1x'],
               '-' if v['first_dev_vs_truth'] is None else '%.2f×' % v['first_dev_vs_truth'],
               '>'.join(v['order_at_1x'])))


if __name__ == '__main__':
    main()