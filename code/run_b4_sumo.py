#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_b4_sumo.py —— B4 臂：SUMO（第三代 / 深度学习）纺锤检测 + 事件级评估

【B4 在论文一里的地位】
  截至 2026-10-03，本项目跑过的两个臂都是「前深度学习」的：
    B1 = YASA 内置纺锤模块（工具内置，参数人定）
    B2 = Spindler（第二代，用信号结构先验自选参数）
  用户 2026-10-06 拍板：**第三代（深度学习）必须要有，且作为核心比较对象**。
  B4 就是这一代的第一棒。

【为什么 SUMO 排第一棒】
  1. 权重公开 —— 仓库 output/final.ckpt（318 KB）即论文训练好的模型，
     可直接零样本推理，与 B1 的 YASA「出厂参数零样本」在同一方法论层面对照。
  2. 零样本路径自带预处理 —— scripts/predict_plain_data.py 明确写着
     「The necessary preprocessing steps (downsampling, passband Butterworth
     filtering and z-transformation) are included」。
  3. 模型极轻（slim），本机 CPU 实测 0.1 s / 30 min 信号，无需 GPU。

【⚠️ 与 B1/B2 的预处理口径冲突，必须写进论文】
  统一口径（preprocess.py）是 100 Hz / 0.3-35 Hz / 50 Hz 陷波。
  但 SUMO 官方零样本路径内部固定做 0.3-30 Hz 带通 + 降采样到 100 Hz + z 标准化。
  我们不能把「已带通到 35 Hz」的信号再交给它当 30 Hz 用（会改变输入），
  所以本臂的做法是：**从原始物理量出发**（x_raw），交给 SUMO 自己的预处理。
  → 这正是论文里要点明的「跨代方法的预处理不可通约性」：
    前两代吃统一预处理后的信号，第三代要求自己的预处理。两条路都要报出来。

【⭐ 双口径问题（第三代独有）】
  U-Net 系把检测当**分割**（seg）：输出与输入等长的 0/1 向量。
  文献报道既可用分割口径（逐样本重叠）也可用检测口径（事件级重叠）。
  本项目主线与 B1/B2 一致，用**事件级 Hit 匹配**（spindler.match_events），
  保证横向可比；同时另存逐样本分割指标（Dice / IoU）作敏感性检验。
  ⚠️ OpenSpindleNet(2025) 的 DREAMS 横评里 SUMO 检测口径 F1=0.55、分割口径=0.42，
     两个数差 13 pp —— 报哪一个必须写明，否则与文献对不上。

【参考 / 窗口 / include 口径】与 B1、B2 严格一致：
  参考 = vis1（前 1000 s）/ vis2（全段 1800 s）
  include = all（全时段检测，SUMO 原生工作方式）/ N2only（只在 N2 期报告）

【分段策略】
  SUMO 论文用 115 s 段；仓库 predict_plain_data.py 对整条信号直接前向。
  我们按 115 s **无重叠**切段后拼接（段长取 115 s 与官方一致，
  reflect-pad 边缘效应被限制在段边界，且不影响事件级指标 —— 已在报告中说明）。
  另提供 --whole 开关可整条前向，用于验证分段是否影响结论。

用法：
  python run_b4_sumo.py                全量 8 段（分段模式）
  python run_b4_sumo.py --whole        全量 8 段（整条前向）
  python run_b4_sumo.py --limit 1      只跑第 1 段（调试）
"""

import os
import sys
import json
import time
import argparse

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RESDIR = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
LOGDIR = os.path.join(HERE, '_运行日志')

# SUMO 官方仓库（本地副本，含训练好的 final.ckpt）
# ⚠️ 2026-11-05 修复：原路径指向 %TEMP%\spdl\dl\sumo-main，被系统清理后 SUMO 全线失效。
#    现改为仓库内 _deps/sumo（由 git clone dslaborg/sumo 获得，final.ckpt 在仓库内），
#    并改为基于本文件位置推导，避免绝对路径再次失效。
SUMO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_deps', 'sumo')
SUMO_CKPT = os.path.join(SUMO_ROOT, 'output', 'final.ckpt')
SEG_SEC = 115.0                     # SUMO 论文用的段长

sys.path.insert(0, HERE)
import spindler as SP               # noqa: E402  复用 match_events / match_events_multi
import load_dreams_spindle as LD    # noqa: E402  统一数据入口


# ---------------------------------------------------------------------------
# SUMO 推理
# ---------------------------------------------------------------------------
_G = {}


def load_sumo(verbose=True):
    """加载 SUMO 权重（只做一次，缓存在模块级 _G）。"""
    if 'model' in _G:
        return _G['model']
    sys.path.insert(0, SUMO_ROOT)
    import torch
    from sumo.config import Config
    from sumo.model import SUMO

    if not os.path.exists(SUMO_CKPT):
        raise FileNotFoundError('SUMO 权重缺失：%s' % SUMO_CKPT)

    cfg = Config('predict', create_dirs=False)
    model = SUMO(cfg)
    sd = torch.load(SUMO_CKPT, map_location='cpu')
    missing, unexpected = model.load_state_dict(sd['state_dict'], strict=False)
    if missing or unexpected:
        raise RuntimeError('权重不匹配 missing=%s unexpected=%s' % (missing, unexpected))
    model.eval()
    _G['model'] = model
    _G['torch'] = torch
    if verbose:
        print('  SUMO 权重已加载：%s (%.0f KB)'
              % (os.path.relpath(SUMO_CKPT, SUMO_ROOT), os.path.getsize(SUMO_CKPT) / 1024))
    return model


def sumo_preprocess(x_raw, fs_raw):
    """SUMO 官方零样本预处理：0.3-30 Hz 带通 -> 降采样 100 Hz -> z 标准化。

    直接调用仓库自带的 scripts/a7/butter_filter.py，刻意不自己重写 ——
    用上游原实现才是「按它设计的方式使用它」，
    也避免我们的实现差异被误读成模型差异。

    ⚠️⚠️ 50 Hz 输入必须先升采样（2026-10-06 实测踩到的硬约束）
      SUMO 固定要求 0.3-30 Hz 带通，而 50 Hz 数据的 Nyquist 是 25 Hz，
      该滤波在数学上不可能实施 —— 上游直接抛
      "Digital filter critical frequencies must be 0 < Wn < fs/2 (fs=50.0 -> fs/2=25.0)"。
      即：**SUMO 的官方零样本路径根本无法直接处理 50 Hz 信号。**
      DREAMS excerpt3 恰是 50 Hz，若不处理就 8 段丢 1 段。

      处理方式：先 50 -> 100 Hz 升采样（scipy 多相重采样，不引入任何新信息，
      只是满足模型接口的最低要求），再走官方预处理。
      论文里必须写明这一处 —— 它本身就是「跨代方法对输入口径更敏感」的证据：
      前两代（YASA / Spindler）直接吃 50 Hz 没问题，第三代不能。
    """
    sys.path.insert(0, os.path.join(SUMO_ROOT, 'scripts'))
    from a7.butter_filter import butter_bandpass_filter, downsample

    x = np.asarray(x_raw, dtype=np.float64)
    fs = float(fs_raw)
    upsampled = False
    if fs < 60.0:
        # Nyquist(fs) < 30 Hz，官方 0.3-30 Hz 带通无法实施 -> 先插值升到 100 Hz
        import scipy.signal as sps
        n_out = int(round(x.size * 100.0 / fs))
        x = sps.resample(x, n_out)
        fs = 100.0
        upsampled = True

    y = butter_bandpass_filter(x, 0.3, 30.0, fs, 10)
    y = downsample(y, fs, 100.0)
    _G['upsampled'] = upsampled
    return np.asarray(y, dtype=np.float64), 100.0


def sumo_detect_at_100(x100, seg_sec=SEG_SEC, whole=False, verbose=False):
    """在 100 Hz 信号上跑 SUMO，返回样本级 0/1 向量（长度 == len(x100)）。"""
    model = load_sumo()
    torch = _G['torch']
    n = len(x100)

    def _run(chunk):
        z = (chunk - chunk.mean()) / (chunk.std() + 1e-12)      # z 标准化（官方 SimpleDataset 口径）
        t = torch.from_numpy(z).float().unsqueeze(0)
        with torch.no_grad():
            logits = model(t)
        return logits.softmax(dim=1).argmax(dim=1).squeeze(0).numpy().astype('int8')

    if whole:
        return _run(x100)

    L = int(round(seg_sec * 100.0))
    out = np.zeros(n, dtype='int8')
    nseg = int(np.ceil(n / L))
    for k in range(nseg):
        a, b = k * L, min((k + 1) * L, n)
        if b - a < 100:                 # 残段太短不给模型（不足 1 s）
            continue
        out[a:b] = _run(x100[a:b])
    if verbose:
        print('    分段 %d 段 × %.0f s' % (nseg, seg_sec))
    return out


def vec_to_events(sv, fs):
    """样本级 0/1 向量 -> (n,2) 的 [起, 止] 秒数组。复用仓库的官方实现。"""
    sys.path.insert(0, SUMO_ROOT)
    from sumo.data import spindle_vect_to_indices
    idx = np.asarray(spindle_vect_to_indices(np.asarray(sv, dtype='int64')))
    if idx.size == 0:
        return np.zeros((0, 2), dtype='float64')
    return idx.astype('float64') / fs


def seg_metrics(sv_det, sv_ref, fs):
    """分割口径：逐样本 Dice / IoU / 准确率（第三代特有的报告方式）。"""
    a = np.asarray(sv_det, dtype=bool)
    b = np.asarray(sv_ref, dtype=bool)
    n = min(a.size, b.size)
    a, b = a[:n], b[:n]
    tp = int(np.logical_and(a, b).sum())
    fp = int(np.logical_and(a, ~b).sum())
    fn = int(np.logical_and(~a, b).sum())
    dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 0.0
    return dict(seg_tp=tp, seg_fp=fp, seg_fn=fn, dice=dice, iou=iou,
                acc=float((a == b).mean()))


def ref_to_vec(ref_ev, n, fs, t0=0.0, t1=None):
    """把参考事件 (n,2)[秒] 转成样本级 0/1 向量（供分割口径用）。"""
    v = np.zeros(n, dtype=bool)
    if ref_ev is None or len(ref_ev) == 0:
        return v
    for s, e in np.asarray(ref_ev, dtype='float64').reshape(-1, 2):
        if t1 is not None and (s < t0 or e > t1):
            continue
        a = max(0, int(round(s * fs)))
        b = min(n, int(round(e * fs)))
        if b > a:
            v[a:b] = True
    return v


def n2_of(L, n_target, fs_target):
    """样本级布尔掩码：该样本是否落在 N2 期（YASA 编码 2）。

    ⚠️ 必须按**目标采样率重算**，不能直接用 L['hypno_s']：
    本臂为了走 SUMO 自己的预处理，用 do_preprocess=False 装载，
    此时信号停在原生采样率（excerpt5-8 是 200 Hz），
    于是 L['hypno_s'] 也是 200 Hz 长度（360000），
    而 SUMO 输出在 100 Hz（180000）—— 直接相减会 broadcast 报错。
    这里统一从 5 s 分辨率的 DREAMS 原始分期重采样到目标长度。
    """
    up = LD.hypno_upsample(np.asarray(L['hypno'], dtype='int64'),
                           n_target, fs_target)
    return up == 2


def win_filter(ev, t0, t1):
    """只保留**完全落在** [t0, t1) 内的事件 —— 与 B1/B2 的 in_window 口径一致。"""
    ev = np.asarray(ev, dtype=np.float64).reshape(-1, 2)
    if not ev.shape[0]:
        return ev
    m = (ev[:, 0] >= t0) & (ev[:, 1] <= t1)
    return ev[m]


WINDOWS = {'vis1': (0.0, 1000.0), 'vis2': (0.0, 1800.0)}
INCLUDES = [('all', None), ('N2only', 2)]


# ---------------------------------------------------------------------------
def run_one(i, whole=False, verbose=True):
    L = LD.load_excerpt(i, do_preprocess=False)     # 刻意不预滤波，走 SUMO 自己的预处理
    x_raw, fs_raw = L['x_raw'], L['fs_raw']
    dur = x_raw.size / fs_raw
    lead = L['lead']
    if verbose:
        print('excerpt %d  %s  %.1f s @ %.0f Hz' % (i, lead, dur, fs_raw))

    # ---- SUMO 官方预处理 + 推理 ----
    x100, fs = sumo_preprocess(x_raw, fs_raw)
    if verbose:
        print('  SUMO 预处理后：%.1f s @ %.0f Hz（原生 %.0f Hz）' % (x100.size / fs, fs, fs_raw))
    t0 = time.time()
    sv = sumo_detect_at_100(x100, whole=whole, verbose=verbose)
    dt = time.time() - t0
    ev_all = vec_to_events(sv, fs)
    if verbose:
        print('  推理 %.2f s ｜原始检出 %d 个 ｜密度 %.1f /小时'
              % (dt, ev_all.shape[0], ev_all.shape[0] / (dur / 3600.0)))

    mask_n2 = n2_of(L, sv.size, fs)
    rec = dict(i=i, lead=lead, fs_raw=fs_raw, dur=dur,
               n_det_raw=int(ev_all.shape[0]), infer_sec=dt,
               upsampled_50_to_100=bool(_G.get('upsampled')),
               seg_sec=None if whole else SEG_SEC)

    for ref_name, win in WINDOWS.items():
        ev_ref = L['events'].get(ref_name)
        if ev_ref is None or len(ev_ref) == 0:
            continue
        rec[ref_name] = {}
        ref_w = win_filter(ev_ref, *win)
        for inc_name, inc_code in INCLUDES:
            ev = win_filter(ev_all, *win)
            if inc_code is not None and ev.shape[0]:
                s = np.rint(ev[:, 0] * fs).astype(np.int64)
                np.clip(s, 0, mask_n2.size - 1, out=s)
                ev = ev[mask_n2[s]]
            mm = SP.match_events(ev, ref_w)
            mm['include'] = [inc_code] if inc_code is not None else None
            mm['det_per_hour'] = ev.shape[0] / ((win[1] - win[0]) / 3600.0)
            mm['ref_per_hour'] = ref_w.shape[0] / ((win[1] - win[0]) / 3600.0)
            # 匹配方法敏感性（与 B2 同口径）
            mm3 = {m: SP.match_events_multi(ev, ref_w, m) for m in SP.MATCH_METHODS}
            f1s = [mm3[m]['f1'] for m in SP.MATCH_METHODS]
            # 分割口径（三代特有）
            sv_ref = ref_to_vec(ev_ref, sv.size, fs, *win)
            sv_det = sv.copy()
            if inc_code is not None:
                sv_det = np.where(mask_n2, sv_det, 0)
            # 检测范围也要按窗口裁（分割口径必须在同一时间窗内比）
            a, b = int(round(win[0] * fs)), min(int(round(win[1] * fs)), sv.size)
            sm = seg_metrics(sv_det[a:b], sv_ref[a:b], fs)
            rec[ref_name][inc_name] = dict(
                metrics=mm, match_methods=mm3,
                f1_span=float(max(f1s) - min(f1s)), seg=sm)
            if verbose:
                print('  参考 %s ｜口径 %-7s｜ F1=%.3f R=%.3f P=%.3f  n_det=%-4d n_ref=%-4d '
                      '｜检出 %.0f/h ｜ Dice=%.3f'
                      % (ref_name, inc_name, mm['f1'], mm['recall'], mm['precision'],
                         mm['n_det'], mm['n_ref'], mm['det_per_hour'], sm['dice']))
    return rec


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--whole', action='store_true', help='整条前向（不切 115 s 段）')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()

    os.makedirs(RESDIR, exist_ok=True)
    os.makedirs(LOGDIR, exist_ok=True)
    idxs = list(range(1, LD.N_EXCERPT + 1))
    if a.limit:
        idxs = idxs[:a.limit]

    print('B4 SUMO（第三代 / DL）· %d 段 · %s'
          % (len(idxs), '整条前向' if a.whole else '分段 %.0f s' % SEG_SEC))
    rows, t_all = [], time.time()
    for i in idxs:
        try:
            rows.append(run_one(i, whole=a.whole))
        except Exception as e:
            import traceback
            print('  [ERROR] excerpt %d: %s' % (i, e))
            traceback.print_exc()
            rows.append(dict(i=i, err=str(e)))
        print()
    ok = [r for r in rows if not r.get('err')]
    print('完成：%d/%d 段，用时 %.1f 分钟' % (len(ok), len(rows), (time.time() - t_all) / 60))

    # ---- 汇总 ----
    def pooled(items):
        """pooled 合并：先加总检出/命中数再算指标 —— 与 B1/B2 一致。"""
        tot_det = sum(x['n_det'] for x in items)
        tot_ref = sum(x['n_ref'] for x in items)
        tp_det = sum(x['tp_det'] for x in items)
        tp_ref = sum(x['tp_ref'] for x in items)
        R = tp_ref / tot_ref if tot_ref else 0.0
        P = tp_det / tot_det if tot_det else 0.0
        F1 = 2 * R * P / (R + P) if (R + P) else 0.0
        return dict(n_det=tot_det, n_ref=tot_ref, tp_det=tp_det, tp_ref=tp_ref,
                    recall=R, precision=P, f1=F1,
                    fp=tot_det - tp_det, fn=tot_ref - tp_ref)

    def pooled_seg(items):
        """分割口径的 pooled：同样是加总 tp/fp/fn 后算 Dice（不是均值）。"""
        tp = sum(x['seg_tp'] for x in items)
        fp = sum(x['seg_fp'] for x in items)
        fn = sum(x['seg_fn'] for x in items)
        return dict(seg_tp=tp, seg_fp=fp, seg_fn=fn,
                    dice=2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0,
                    iou=tp / (tp + fp + fn) if (tp + fp + fn) else 0.0)

    summary = {}
    for ref_name in ('vis1', 'vis2'):
        recs = [r for r in ok if ref_name in r]
        if not recs:
            continue
        summary[ref_name] = {}
        for inc_name, _ in INCLUDES:
            items = [r[ref_name][inc_name]['metrics'] for r in recs]
            ps = pooled(items)
            ps['seg'] = pooled_seg([r[ref_name][inc_name]['seg'] for r in recs])
            # 逐段平均（论文 Table 口径）
            f1s = np.array([it['f1'] for it in items], dtype='float64')
            ps['per_excerpt'] = dict(
                f1_mean=float(f1s.mean()), f1_std=float(f1s.std(ddof=1)) if f1s.size > 1 else 0.0,
                n=int(f1s.size),
                recall_mean=float(np.mean([it['recall'] for it in items])),
                precision_mean=float(np.mean([it['precision'] for it in items])))
            summary[ref_name][inc_name] = ps

    # ---- 导联分层（C3-A1 vs CZ-A1，不能合并报） ----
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
                items = [r[ref_name][inc_name]['metrics'] for r in recs]
                lead_strat.setdefault(lname, {}).setdefault(ref_name, {})[inc_name] = \
                    pooled(items)

    config = dict(
        algorithm='SUMO (Kaulen et al. 2022, Sci Rep 12:7686) —— 官方公开权重零样本推理',
        checkpoint=SUMO_CKPT,
        weight_kb=round(os.path.getsize(SUMO_CKPT) / 1024, 1),
        mode='整条前向' if a.whole else '按 %.0f s 无重叠切段后拼接（SUMU 论文段长）' % SEG_SEC,
        preprocessing='SUMO 官方预处理：0.3-30 Hz 带通 -> 降采样 100 Hz -> z 标准化（调用上游 a7/butter_filter.py）',
        preprocessing_note='⚠️ 与前两代不对称：B1/B2 吃统一预处理（100 Hz/0.3-35 Hz/50 Hz 陷波）后的信号；'
                           'SUMO 要求自己的预处理，故本臂从原始物理量出发。这是跨代方法不可通约性的直接证据，论文必须写明。',
        match='重叠匹配（论文 §2.2.2 的 Hit 方法），允许一对多；与 B1/B2 同口径',
        seg_metric='另报逐样本 Dice / IoU（三代特有的分割口径），与检测口径区分',
        windows=WINDOWS,
        includes={'all': 'SUMO 原生工作方式：全时段检测，不使用任何分期信息',
                  'N2only': '只在 N2 期报告（按事件起点筛），与 B1/B2 的 N2only 同口径'},
        lead_note='导联不统一（excerpt1/3=C3-A1，其余=CZ-A1），分层报告，不合并',
    )

    out = dict(rows=[{k: v for k, v in r.items()} for r in rows],
               summary=summary, lead_strat=lead_strat, config=config)
    suffix = ('_整条' if a.whole else '') + (a.tag or '')
    pj = os.path.join(RESDIR, 'B4_SUMO_汇总%s.json' % suffix)
    with open(pj, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    print('\n汇总 JSON -> %s' % pj)

    # ---- 逐段 CSV ----
    recs = []
    for r in ok:
        for ref_name in ('vis1', 'vis2'):
            if ref_name not in r:
                continue
            for inc_name, _ in INCLUDES:
                d = r[ref_name][inc_name]
                m = d['metrics']
                row = dict(excerpt=r['i'], lead=r['lead'], fs_raw=r['fs_raw'],
                           ref=ref_name, include=inc_name,
                           n_det=m['n_det'], n_ref=m['n_ref'],
                           tp_det=m['tp_det'], tp_ref=m['tp_ref'],
                           recall=m['recall'], precision=m['precision'], f1=m['f1'],
                           det_per_hour=m['det_per_hour'], ref_per_hour=m['ref_per_hour'],
                           dice=d['seg']['dice'], iou=d['seg']['iou'],
                           f1_onset=d['match_methods']['onset']['f1'])
                recs.append(row)
    df = pd.DataFrame(recs)
    pc = os.path.join(RESDIR, 'B4_SUMO_逐excerpt%s.csv' % suffix)
    df.to_csv(pc, index=False, encoding='utf-8-sig')
    print('逐段 CSV -> %s' % pc)

    # ---- 控制台总表 ----
    print('\n' + '=' * 78)
    print('B4 SUMO 汇总（与 B1/B2 同口径：Hit 匹配）')
    print('=' * 78)
    print('%-6s %-8s %6s %6s %6s %6s %8s %8s' %
          ('参考', '口径', 'R', 'P', 'F1', 'Dice', '检出/h', '参考/h'))
    for ref_name in ('vis1', 'vis2'):
        if ref_name not in summary:
            continue
        # pooled 小时数 = 段数 × 该参考源的窗口长度（不是单段窗口！）
        n_used = len([r for r in ok if ref_name in r])
        hours = n_used * (WINDOWS[ref_name][1] - WINDOWS[ref_name][0]) / 3600.0
        for inc_name, _ in INCLUDES:
            s = summary[ref_name][inc_name]
            print('%-6s %-8s %6.3f %6.3f %6.3f %6.3f %8.1f %8.1f'
                  % (ref_name, inc_name, s['recall'], s['precision'], s['f1'],
                     s['seg']['dice'], s['n_det'] / hours, s['n_ref'] / hours))
    print('\n逐段平均±标准差（论文 Table 口径，vis1 / N2only）：')
    if 'vis1' in summary:
        pe = summary['vis1']['N2only']['per_excerpt']
        print('  F1 = %.3f ± %.3f  (n=%d)' % (pe['f1_mean'], pe['f1_std'], pe['n']))
    print('\n导联分层：')
    for lname, d in lead_strat.items():
        for ref_name, d2 in d.items():
            for inc_name, s in d2.items():
                print('  %-6s %-6s %-7s F1=%.3f R=%.3f P=%.3f'
                      % (lname, ref_name, inc_name, s['f1'], s['recall'], s['precision']))


if __name__ == '__main__':
    main()
