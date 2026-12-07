# -*- coding: utf-8 -*-
"""
run_b2_spindler.py —— B2 臂：Spindler 纺锤检测 + 事件级评估

【B2 与 B1 的关系】
  B1（YASA）只能做「固定参数 vs 固定参数」的比较 —— YASA 的旋钮是人定的。
  Spindler 不同：它**自己选参数**，依据是属性曲面的几何**稳定性**，
  而**不是**拟合专家标签（这正是 LaRocco 2018 的核心主张）。

  于是 B2 能回答一个 B1 根本回答不了的问题：
      「按稳定性自动选出来的参数，和按专家标签穷举出来的最优参数，差多少？」

    A 条件 = Spindler 自选 (N*, T*)     —— 无监督，完全不看专家标签
    B 条件 = 网格上 F1 最高的 (N, T)     —— oracle，看了专家标签
    两者之差 = 「拿标签去调参」究竟能多拿多少分

  论文原话（§1）："Parameters selected to optimize one performance metric or
  matching method are not optimized for others." —— 本脚本给出这句话的定量版本。

【口径】重叠匹配（论文 §2.2.2 的 Hit 方法）与 B1 一致；
        vis1 参考取前 1000 s（专家 1 的标注在此处截断）、vis2 取全段。

        ⚠️ include 维度**必须**补，这是第一轮全量跑完才发现的坑：
        B1 的 `N2only` 并不是筛参考事件（六个口径的 n_ref 恒为 355，
        参考一直是全部专家标注），它筛的是「YASA 报告哪些 epoch 的纺锤」。
        而 Spindler 原生全时段检测、不接受分期输入 —— 两者直接并列，
        等于让 YASA 白吃一份技师分期信息再去比分数，对照不成立。
        故每个参考源都跑两遍：
          all    = 全时段检测（Spindler 的原生工作方式）
          N2only = 只在 N2 期报告（按事件起点筛），与 B1 的 N2only 严格同口径
        属性曲面（RATE/FRAC/LEN）恒按全时段统计，不随 include 变 ——
        它们是 Spindler 的选参依据，必须忠实于算法原生行为。

用法：
  python run_b2_spindler.py               全量 8 段
  python run_b2_spindler.py --limit 1     只跑第 1 段（调试）
  python run_b2_spindler.py --force-mp    强制重算匹配追踪（忽略缓存）
"""

import os
import sys
import json
import time
import argparse

import numpy as np
import pandas as pd
import scipy.signal as sps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spindler as SP                      # noqa: E402
import load_dreams_spindle as LD           # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RESDIR = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
LOGDIR = os.path.join(HERE, '_运行日志')
MPCACHE = os.path.join(LOGDIR, '_b2_mpcache_v2')   # v2：官方等价滤波后的缓存
                                                   # （旧 _b2_mpcache 是 Butterworth
                                                   #  管线的产物，算法已变，勿复用）

WINDOWS = {'vis1': (0.0, 1000.0), 'vis2': (0.0, 1800.0)}
N_ATOMS_PER_SEC = 0.4                     # 论文的 N 网格上界

# 报告口径（与 B1 的 include 维度对齐）：
#   all    —— Spindler 的原生工作方式：全时段检测。需要与 B1 对照时**不可直接用**。
#   N2only —— 把检测范围限定在 N2 期，与 B1 的 `N2only` 严格同口径。
INCLUDES = [('all', None), ('N2only', 2)]


# ---------------------------------------------------------------------------
def bandpass(x, fs, lo=SP.FREQ_RANGE[0], hi=SP.FREQ_RANGE[1], order=None):
    """论文 §2.1.1：分解前先在 11–17 Hz 带通。
    这是 Spindler 自身 pipeline 的一部分，不属于"各写各的预处理"，
    但横评中要如实记录为一条算法间差异。

    ⭐ 2026-10-12 改为官方等价滤波（EEGLAB pop_eegfiltnew 的 firls FIR +
      filtfilt 零相位）。旧版用 4 阶 Butterworth IIR，与官方 MATLAB 版逐格
      比对差异达 −35%~−67%；对齐后收敛到 ±1% 以内（_vendor/compare_final.log）。"""
    return SP.eegfilt_bandpass(x, fs, lo, hi)


def get_mp(i, xb, fs, n_atoms, force=False, verbose=True):
    """跑匹配追踪，带磁盘缓存（一次约 1 分钟，值得缓存）。"""
    os.makedirs(MPCACHE, exist_ok=True)
    p = os.path.join(MPCACHE, 'ex%d_n%d.npz' % (i, n_atoms))
    if os.path.exists(p) and not force:
        z = np.load(p)
        mp = dict(amp=z['amp'], fidx=z['fidx'], ctr=z['ctr'],
                  resid0=float(z['resid0']), resid_end=float(z['resid_end']),
                  energy=z['energy'], n=int(z['n']), fs=float(z['fs']))
        mp['table'] = SP.build_dictionary(fs)
        if verbose:
            print('  MP 命中缓存')
        return mp
    t0 = time.time()
    mp = SP.matching_pursuit(xb, fs, n_atoms, verbose=False)
    dt = time.time() - t0
    np.savez_compressed(p, amp=mp['amp'], fidx=mp['fidx'], ctr=mp['ctr'],
                        resid0=mp['resid0'], resid_end=mp['resid_end'],
                        energy=mp['energy'], n=mp['n'], fs=mp['fs'])
    if verbose:
        print('  MP 用时 %.1f s（%d 原子，%.0f ms/原子）'
              % (dt, n_atoms, 1000 * dt / n_atoms))
    return mp


def win_filter(ev, t0, t1):
    """只保留**完全落在** [t0, t1) 内的事件 —— 与 B1 的 in_window 口径一致。"""
    ev = np.asarray(ev, dtype=np.float64).reshape(-1, 2)
    if not ev.shape[0]:
        return ev
    m = (ev[:, 0] >= t0) & (ev[:, 1] <= t1)
    return ev[m]


def full_scan(mp, fs, ref_ev, win, include_mask=None,
              n_grid=None, t_grid=None, verbose=True):
    """在 (N_s, T_b) 网格上同时算两类东西：

      · 三个属性曲面（rate / frac / length）→ 供 Spindler 的选参流程
      · 与参考的对齐指标（F1 / recall / precision）→ 供 oracle 对照与稳健性分析

    一次遍历同时得到，不重复跑检测。

    include_mask : 样本级布尔数组 | None
        **只在掩码为 True 的区间内报告纺锤**，等价于 B1 里 YASA 的
        `include=(2,)`（把检测范围限定在 N2 期）。

        ⚠️ 为什么必须有这个开关：B1 的 `N2only` 口径**不筛参考事件**
        （六个口径的 n_ref 全是 355，参考恒为全部专家标注），它筛的是
        **算法自己报告哪些纺锤**。而 Spindler 原生是**全时段检测**、
        不接受分期输入。若直接拿「B1 N2only」与「B2 全时段」并列，
        等于让 YASA 白吃一份技师分期信息还去比分数 —— 对照不成立。
        补上这个口径后，两侧才严格同口径。

    属性曲面（RATE/FRAC/LEN）**始终按全时段统计**，不随 include_mask 变 ——
    它们是 Spindler 选参依据，必须忠实于算法的原生工作方式。
    """
    n_grid = SP.N_GRID if n_grid is None else n_grid
    t_grid = SP.T_GRID if t_grid is None else t_grid
    n, dur = mp['n'], mp['n'] / fs
    t0, t1 = win
    ref = win_filter(ref_ev, t0, t1)
    hours = (t1 - t0) / 3600.0

    shp = (len(n_grid), len(t_grid))
    F1 = np.full(shp, np.nan)
    R = np.full(shp, np.nan)
    P = np.full(shp, np.nan)
    RATE = np.full(shp, np.nan)
    FRAC = np.full(shp, np.nan)
    LEN = np.full(shp, np.nan)
    NDET = np.zeros(shp, dtype=np.int64)
    NREF = np.zeros(shp, dtype=np.int64)

    t_start = time.time()
    for i, Ns in enumerate(n_grid):
        k = min(int(round(Ns * dur)), len(mp['amp']))
        if k < 1:
            continue
        recon = SP.reconstruct(mp, k, n)
        for j, T in enumerate(t_grid):
            ev_all = SP.detect_from_recon(recon, fs, T)
            m_all = ev_all.shape[0]
            RATE[i, j] = m_all / (dur / 3600.0)
            if m_all:
                d = ev_all[:, 1] - ev_all[:, 0]
                FRAC[i, j] = float(d.sum()) / dur
                LEN[i, j] = float(d.mean())
            else:
                FRAC[i, j] = 0.0
            ev = win_filter(ev_all, t0, t1)
            if include_mask is not None and ev.shape[0]:
                # 按**事件起点**是否落在允许的期别内来筛（B1 的 YASA 是 30 s
                # epoch 级 include，实现上略有差异，属同类口径，报告中已注明）
                s = np.rint(ev[:, 0] * fs).astype(np.int64)
                np.clip(s, 0, include_mask.size - 1, out=s)
                ev = ev[include_mask[s]]
            NDET[i, j] = ev.shape[0]
            NREF[i, j] = ref.shape[0]
            mm = SP.match_events(ev, ref)
            F1[i, j] = mm['f1']
            R[i, j] = mm['recall']
            P[i, j] = mm['precision']
        if verbose and (i + 1) % 10 == 0:
            print('    扫描 %d/%d 个 N（%.0f s）'
                  % (i + 1, len(n_grid), time.time() - t_start))

    return dict(F1=F1, R=R, P=P, RATE=RATE, FRAC=FRAC, LEN=LEN,
                NDET=NDET, NREF=NREF, hours=hours, n_dur=dur,
                n_grid=np.asarray(n_grid), t_grid=np.asarray(t_grid))


def scan_surface(sc):
    """把扫描结果包装成 select_parameters 需要的曲面结构。"""
    return dict(rate=sc['RATE'], frac=sc['FRAC'], length=sc['LEN'],
                nev=sc['NDET'], n_grid=sc['n_grid'], t_grid=sc['t_grid'])


def detect_at(mp, fs, N, T, win, include_mask=None):
    """在给定 (N, T) 下检测并裁到评估窗口。"""
    dur = mp['n'] / fs
    k = min(int(round(N * dur)), len(mp['amp']))
    recon = SP.reconstruct(mp, k, mp['n'])
    ev = SP.detect_from_recon(recon, fs, T)
    if include_mask is not None and ev.shape[0]:
        s = np.rint(ev[:, 0] * fs).astype(np.int64)
        np.clip(s, 0, include_mask.size - 1, out=s)
        ev = ev[include_mask[s]]
    return win_filter(ev, win[0], win[1])


def n2_of(L):
    """取 N2 期的**样本级**掩码（长度 = 信号长度，与 fs 对齐）。

    ⚠️ 必须用 hypno_s 而不是 hypno5：后者是 5 s 一格（长度 360），
    而事件起点是样本索引（长度 ~180000）。两者混用不会报错，
    只会把每个事件都 clip 到最后一格上 —— 静默给出错误结果。
    分期来源是 DREAMS 自带的 5 s 技师标注，已映射到 AASM（N2 == 2）。
    """
    return np.asarray(L['hypno_s']) == 2


# ---------------------------------------------------------------------------
def _scan_one_condition(mp, fs, ev_ref, win, imask, verbose=False):
    """在一个「参考源 × include 口径」组合下跑网格扫描，返回全套指标。

    返回 (rec_a, rec_b, sc)：
      rec_a = Spindler 按稳定性自选的 (N*, T*)（不看专家标签）
      rec_b = 网格上 F1 最高的 (N, T)（oracle，看了标签）
      sc    = 原始扫描结果（供存 npz）
    """
    t0s = time.time()
    sc = full_scan(mp, fs, ev_ref, win, include_mask=imask, verbose=False)
    if verbose:
        print('    网格扫描 %.1f s' % (time.time() - t0s))

    surf = scan_surface(sc)
    sel = SP.select_parameters(surf, verbose=False)

    # A 条件：Spindler 自选参数（不看标签）
    A = dict(N_star=sel['N_star'], T_star=sel['T_star'],
             N_lo=sel['N_lo'], N_hi=sel['N_hi'], N_sat=sel['N_sat'])
    ia = int(np.argmin(np.abs(sc['n_grid'] - sel['N_star'])))
    ja = int(np.argmin(np.abs(sc['t_grid'] - sel['T_star'])))
    A.update(f1=float(sc['F1'][ia, ja]), recall=float(sc['R'][ia, ja]),
             precision=float(sc['P'][ia, ja]), n_det=int(sc['NDET'][ia, ja]),
             n_ref=int(sc['NREF'][ia, ja]), rate=float(sc['RATE'][ia, ja]),
             tp_det=int(round(sc['P'][ia, ja] * sc['NDET'][ia, ja])),
             tp_ref=int(round(sc['R'][ia, ja] * sc['NREF'][ia, ja])))
    # 用「卷起来」的 (N*, T*) 真跑一次，得到事件表（网格索引处已是同一组参数）
    ev_A = detect_at(mp, fs, A['N_star'], A['T_star'], win, imask)
    A['n_events_used'] = int(ev_A.shape[0])
    # 自选参数落在整张网格的什么位置 —— 衡量「按稳定性选参」离最优差多远
    _f1 = sc['F1'][~np.isnan(sc['F1'])]
    A['f1_pct_rank'] = float((_f1 <= A['f1']).mean())
    A['f1_gap_to_oracle'] = float(sc['F1'].max() - A['f1'])

    # B 条件：oracle（网格上 F1 最大）
    f1 = np.where(np.isnan(sc['F1']), -1.0, sc['F1'])
    ib, jb = np.unravel_index(int(np.argmax(f1)), f1.shape)
    Bc = dict(N=float(sc['n_grid'][ib]), T=float(sc['t_grid'][jb]),
              f1=float(sc['F1'][ib, jb]), recall=float(sc['R'][ib, jb]),
              precision=float(sc['P'][ib, jb]), n_det=int(sc['NDET'][ib, jb]),
              n_ref=int(sc['NREF'][ib, jb]), rate=float(sc['RATE'][ib, jb]),
              tp_det=int(round(sc['P'][ib, jb] * sc['NDET'][ib, jb])),
              tp_ref=int(round(sc['R'][ib, jb] * sc['NREF'][ib, jb])))

    # ---- 匹配方法敏感性：同一批检测结果，换匹配规则看指标差多少 ----
    # 论文原话："The method for determining agreement between two sets of
    # spindle ratings can significantly influence the performance results."
    # 论文自己推荐 Intersect / Time，并警告 Hit 在类不平衡时会被刷分。
    # 我们主线用 Hit（与 B1 可比），这里另报三种作为敏感性检验。
    ref_win = win_filter(ev_ref, win[0], win[1])
    mm = {}
    for meth in SP.MATCH_METHODS:
        r_ = SP.match_events_multi(ev_A, ref_win, meth)
        mm[meth] = dict(f1=float(r_['f1']), recall=float(r_['recall']),
                        precision=float(r_['precision']), tp=int(r_['tp_det']))
    match_sens = dict(methods=mm,
                      f1_span=float(max(v['f1'] for v in mm.values())
                                    - min(v['f1'] for v in mm.values())))

    # 稳健性：F1 在整个网格上的分布
    f1v = sc['F1'][~np.isnan(sc['F1'])]
    stab = dict(f1_min=float(f1v.min()), f1_max=float(f1v.max()),
                f1_median=float(np.median(f1v)),
                f1_spread=float(f1v.max() - f1v.min()),
                rate_min=float(np.nanmin(sc['RATE'])),
                rate_max=float(np.nanmax(sc['RATE'])),
                n_cells=int(f1v.size))

    # 固定 T=T* 扫 N、固定 N=N* 扫 T（稳健性剖面）
    prof_N = dict(N=[float(v) for v in sc['n_grid']],
                  f1=[float(v) for v in sc['F1'][:, ja]],
                  rate=[float(v) for v in sc['RATE'][:, ja]])
    prof_T = dict(T=[float(v) for v in sc['t_grid']],
                  f1=[float(v) for v in sc['F1'][ia, :]],
                  rate=[float(v) for v in sc['RATE'][ia, :]])

    return dict(window=list(win), n_ref=int(sc['NREF'][ia, ja]),
                A_self_selected=A, B_oracle=Bc,
                stability=stab, profile_N=prof_N, profile_T=prof_T,
                match_sensitivity=match_sens), sc


# ---------------------------------------------------------------------------
def run_one(i, force_mp=False, verbose=True):
    L = LD.load_excerpt(i)
    x, fs = L['x'], L['fs']
    dur = x.size / fs
    lead = L['lead']
    if verbose:
        print('excerpt %d  %s  %.1f s @ %.0f Hz' % (i, lead, dur, fs))

    xb = bandpass(x, fs)
    n_atoms = int(round(N_ATOMS_PER_SEC * dur))
    mp = get_mp(i, xb, fs, n_atoms, force=force_mp, verbose=verbose)

    rec = dict(i=i, lead=lead, fs_raw=L.get('fs_raw'), dur=dur,
               n_atoms=n_atoms,
               resid_drop=1.0 - mp['resid_end'] / max(mp['resid0'], 1e-12))

    # ---- 两个参考源 × 两个 include 口径 ----
    # include 口径为何必须有：见 INCLUDES 的注释。Spindler 原生全时段检测、
    # 不接受分期输入；而 B1 的 N2only 是「只在 N2 期报告」。直接并列等于
    # 让 YASA 白吃一份技师分期信息，对照不成立。
    mask_n2 = n2_of(L)
    for ref_name, win in WINDOWS.items():
        ev_ref = L['events'].get(ref_name)
        if ev_ref is None or len(ev_ref) == 0:
            continue
        rec[ref_name] = {}
        for inc_name, inc_code in INCLUDES:
            imask = None if inc_code is None else mask_n2
            if verbose:
                print('  参考 %s ｜口径 %s ｜窗口 %s' % (ref_name, inc_name, win))
            r, sc = _scan_one_condition(mp, fs, ev_ref, win, imask, verbose=verbose)
            rec[ref_name][inc_name] = r

            A, Bc = r['A_self_selected'], r['B_oracle']
            mm, stab = r['match_sensitivity']['methods'], r['stability']

            # 保存网格（供后续画图 / 复核）；all 沿用旧文件名保持向下兼容
            suf = '' if inc_name == 'all' else '_' + inc_name
            np.savez_compressed(
                os.path.join(LOGDIR, '_b2_grid_ex%d_%s%s.npz' % (i, ref_name, suf)),
                F1=sc['F1'], R=sc['R'], P=sc['P'], RATE=sc['RATE'],
                FRAC=sc['FRAC'], LEN=sc['LEN'], NDET=sc['NDET'],
                n_grid=sc['n_grid'], t_grid=sc['t_grid'])
            if verbose:
                print('    A 自选 (N*=%.2f, T*=%.3f)  F1=%.3f  R=%.3f  P=%.3f  n_det=%d'
                      % (A['N_star'], A['T_star'], A['f1'], A['recall'],
                         A['precision'], A['n_det']))
                print('    B oracle (N=%.2f, T=%.3f)  F1=%.3f  R=%.3f  P=%.3f  n_det=%d'
                      % (Bc['N'], Bc['T'], Bc['f1'], Bc['recall'],
                         Bc['precision'], Bc['n_det']))
                print('    F1 网格跨度 %.3f（%.3f – %.3f）｜检出密度 %.0f – %.0f /小时'
                      % (stab['f1_spread'], stab['f1_min'], stab['f1_max'],
                         stab['rate_min'], stab['rate_max']))
                print('    匹配方法（同一批检测）：%s ｜跨度 %.3f'
                      % ('  '.join('%s %.3f' % (k, v['f1']) for k, v in mm.items()),
                         r['match_sensitivity']['f1_span']))
    return rec


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--force-mp', action='store_true')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()

    os.makedirs(RESDIR, exist_ok=True)
    os.makedirs(LOGDIR, exist_ok=True)
    idxs = list(range(1, LD.N_EXCERPT + 1))
    if a.limit:
        idxs = idxs[:a.limit]

    print('B2 Spindler · %d 段' % len(idxs))
    rows, t_all = [], time.time()
    for i in idxs:
        try:
            rows.append(run_one(i, force_mp=a.force_mp))
        except Exception as e:
            import traceback
            print('  [ERROR] excerpt %d: %s' % (i, e))
            traceback.print_exc()
            rows.append(dict(i=i, err=str(e)))

    ok = [r for r in rows if not r.get('err')]
    print('\n完成：%d/%d 段，用时 %.1f 分钟' % (len(ok), len(rows), (time.time() - t_all) / 60))

    # ---- 汇总 ----
    def pooled(items):
        """pooled 合并：先把各段的检出数/命中数相加，再算指标
        —— 与 B1 的 pooled 口径一致（不是各段指标的算术平均）。"""
        tot_det = sum(x['n_det'] for x in items)
        tot_ref = sum(x['n_ref'] for x in items)
        tp_det = sum(x['tp_det'] for x in items)
        tp_ref = sum(x['tp_ref'] for x in items)
        R = tp_ref / tot_ref if tot_ref else 0.0
        P = tp_det / tot_det if tot_det else 0.0
        return dict(n_det=tot_det, n_ref=tot_ref, tp_det=tp_det, tp_ref=tp_ref,
                    fp=tot_det - tp_det, fn=tot_ref - tp_ref,
                    recall=R, precision=P,
                    f1=2 * R * P / (R + P) if (R + P) else 0.0)

    summ = {}
    for ref in WINDOWS:
        rs = [r for r in ok if ref in r]
        if not rs:
            continue
        summ[ref] = {}
        for inc_name, _ in INCLUDES:
            cells = [r[ref][inc_name] for r in rs if inc_name in r[ref]]
            if not cells:
                continue
            summ[ref][inc_name] = dict(
                n_excerpt=len(cells),
                A_self_selected=pooled([c['A_self_selected'] for c in cells]),
                B_oracle=pooled([c['B_oracle'] for c in cells]),
                A_N=[c['A_self_selected']['N_star'] for c in cells],
                A_T=[c['A_self_selected']['T_star'] for c in cells],
                f1_median_grid=float(np.median(
                    [c['stability']['f1_median'] for c in cells])),
                f1_spread_grid=float(np.median(
                    [c['stability']['f1_spread'] for c in cells])),
                match_sens_span=float(np.median(
                    [c['match_sensitivity']['f1_span'] for c in cells])),
                match_sens_f1={k: float(np.median(
                    [c['match_sensitivity']['methods'][k]['f1'] for c in cells]))
                    for k in SP.MATCH_METHODS},
            )
            s = summ[ref][inc_name]
            sa, sb = s['A_self_selected'], s['B_oracle']
            print('\n[%s | %s] Spindler 自选：F1=%.3f R=%.3f P=%.3f（n_det=%d n_ref=%d）'
                  % (ref, inc_name, sa['f1'], sa['recall'], sa['precision'],
                     sa['n_det'], sa['n_ref']))
            print('[%s | %s] oracle 最优：F1=%.3f R=%.3f P=%.3f（n_det=%d）'
                  % (ref, inc_name, sb['f1'], sb['recall'], sb['precision'],
                     sb['n_det']))
            print('[%s | %s] 两者之差：F1 %+.3f'
                  % (ref, inc_name, sb['f1'] - sa['f1']))

    tag = ('_' + a.tag) if a.tag else ''
    jp = os.path.join(RESDIR, 'B2_Spindler_汇总%s.json' % tag)
    with open(jp, 'w', encoding='utf-8') as f:
        json.dump(dict(rows=rows, summary=summ, config=dict(
            algorithm='Spindler (LaRocco et al. 2018) —— 本文按论文公式复现 (reimplementation)',
            signal='统一预处理 100 Hz / 0.3-35 Hz / 50 Hz 陷波，算法内部再 11-17 Hz 带通',
            mp=dict(resolution=SP.RESOLUTION, scales=SP.SCALES,
                    atom_rate=N_ATOMS_PER_SEC, freq_range=list(SP.FREQ_RANGE)),
            grids=dict(n=len(SP.N_GRID), t=len(SP.T_GRID)),
            match='重叠匹配（论文 §2.2.2 的 Hit 方法），允许一对多；与 B1 同口径',
            windows={k: list(v) for k, v in WINDOWS.items()},
            includes={
                'all': 'Spindler 原生工作方式：全时段检测，不使用任何分期信息',
                'N2only': '只在 N2 期报告（按事件起点筛选），与 B1 的 N2only 严格同口径',
                'note': 'B1 的 include 是 YASA 的 epoch 级实现，此处为事件起点级，'
                        '属同类口径而非逐位一致，报告中已注明',
                'why': 'B1 的 N2only 不筛参考事件（六个口径 n_ref 恒为 355），'
                       '筛的是「算法报告哪些纺锤」；Spindler 原生全时段检测、'
                       '不接受分期输入，因此必须补 N2only 口径两侧才可并列',
            },
        )), f, ensure_ascii=False, indent=1)
    print('\n已写 %s' % jp)

    # ---- 逐段 CSV ----
    flat = []
    for r in ok:
        for ref in WINDOWS:
            if ref not in r:
                continue
            for inc_name, _ in INCLUDES:
                if inc_name not in r[ref]:
                    continue
                c = r[ref][inc_name]
                A, Bc, st = c['A_self_selected'], c['B_oracle'], c['stability']
                flat.append(dict(
                    excerpt=r['i'], lead=r['lead'], ref=ref, include=inc_name,
                    n_ref=c['n_ref'],
                    N_star=A['N_star'], T_star=A['T_star'],
                    f1_self=A['f1'], recall_self=A['recall'],
                    precision_self=A['precision'], n_det_self=A['n_det'],
                    f1_pct_rank=A['f1_pct_rank'],
                    N_oracle=Bc['N'], T_oracle=Bc['T'],
                    f1_oracle=Bc['f1'], recall_oracle=Bc['recall'],
                    precision_oracle=Bc['precision'], n_det_oracle=Bc['n_det'],
                    f1_grid_min=st['f1_min'], f1_grid_max=st['f1_max'],
                    f1_grid_spread=st['f1_spread'],
                    rate_min=st['rate_min'], rate_max=st['rate_max']))
    cp = os.path.join(RESDIR, 'B2_Spindler_逐excerpt%s.csv' % tag)
    pd.DataFrame(flat).to_csv(cp, index=False, encoding='utf-8-sig')
    print('已写 %s' % cp)


if __name__ == '__main__':
    main()
