#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""build_det_cache.py —— 为「级联误差」实验建立检测事件缓存

【设计原则（本实验的核心）】
  检测一律**不看分期**：四个算法都在全时段（1800 s）跑一遍，把原始检出事件存下来。
  分期信息只在**评估阶段**作为掩码事后施加。
  这样做才能把「级联误差」纯粹归因于分期来源 ——
  如果让分期在检测时就介入（例如 YASA 的 include），
  换一个分期来源就会连检测结果一起换掉，效果与来源混在一起说不清。

【为什么要缓存】
  同一个检测结果要放进 5 种分期条件里评估，而 B5 一次要 2.6 分钟、
  B2 的匹配追踪一次约 1 分钟 —— 不缓存就要重复跑 5 遍。
  一次检测、多种口径复用。

缓存内容（_运行日志/_detcache/）：
  B1_default / B1_widefreq / B1_loose      YASA 三组参数（出厂 / 加宽频段 / 放松阈值）
  B2_self / B2_oracle                      Spindler 自选参数 / 网格最优（oracle）
  B4_sumo                                  SUMO 零样本
  B5_ospn                                  OpenSpindleNet 零样本

⚠️ B2 的参数口径说明（与已发布数字的差异必须写明）
  已发布的 B2 表里，`self` 与 `oracle` 是**在每个 include 口径内各自选参**的
  （N2only 条件下的自选参数 ≠ all 条件下的自选参数）。
  本实验为了让「换分期来源」是唯一变量，统一采用 **all 条件（不看分期）**选出的参数，
  再施加不同掩码。因此本缓存的 B2 数字与已发布表的 N2only 列会**不逐位相同**，
  报告里会并列展示并解释 —— 这本身也是「选参是否该看分期」的一个发现。

用法：
  python build_det_cache.py            全量（8 段 × 7 个条件）
  python build_det_cache.py --arms B4_sumo,B5_ospn
"""

import os
import sys
import json
import time
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
LOGDIR = os.path.join(HERE, '_运行日志')
CACHE = os.path.join(LOGDIR, '_detcache')

sys.path.insert(0, HERE)
import load_dreams_spindle as LD   # noqa: E402

EPS = 1e-9
ARMS = ['B1_default', 'B1_widefreq', 'B1_loose',
        'B2_self', 'B2_oracle', 'B4_sumo', 'B5_ospn']


# ── B1: YASA 内置纺锤模块 ────────────────────────────────────────────────
B1_PARAMS = {
    'B1_default': dict(),
    'B1_widefreq': dict(freq_sp=(11, 16)),
    'B1_loose': dict(freq_sp=(10, 16),
                     thresh={'rel_pow': 0.1, 'corr': 0.5, 'rms': 1.0}),
}


def det_b1(i, arm):
    """YASA 纺锤检测，**hypno=None** -> 不做任何期别过滤（全时段）。"""
    import yasa
    l = LD.load_excerpt(i)
    sp = yasa.spindles_detect(l['x'], sf=l['fs'], hypno=None,
                              include=(1, 2, 3), verbose=False,
                              **B1_PARAMS[arm])
    if sp is None:
        return np.zeros((0, 2), dtype='float64')
    df = sp.summary()
    if df is None or len(df) == 0:
        return np.zeros((0, 2), dtype='float64')
    return np.column_stack([df['Start'].to_numpy(float), df['End'].to_numpy(float)])


# ── B2: Spindler（匹配追踪 + 重构 + 阈值）────────────────────────────────
def det_b2(i, arm, verbose=False):
    """Spindler 检测。

    (N, T) 取自**已保存的 all 条件网格**（不看分期）：
      · self   -> SP.select_parameters 按稳定性自选
      · oracle -> 网格上 F1 最大（看标签，作上界）
    """
    import run_b2_spindler as B2
    import spindler as SP

    l = LD.load_excerpt(i)
    x, fs = l['x'], l['fs']
    dur = x.size / fs
    xb = B2.bandpass(x, fs)
    n_atoms = int(round(B2.N_ATOMS_PER_SEC * dur))
    mp = B2.get_mp(i, xb, fs, n_atoms, verbose=verbose)

    gp = os.path.join(LOGDIR, '_b2_grid_ex%d_vis1.npz' % i)      # 无后缀 = all 条件
    if not os.path.exists(gp):
        raise FileNotFoundError('缺 B2 all 条件网格：%s（先跑 run_b2_spindler.py）' % gp)
    z = np.load(gp)
    surf = dict(rate=z['RATE'], frac=z['FRAC'], length=z['LEN'], nev=z['NDET'],
                n_grid=z['n_grid'], t_grid=z['t_grid'])
    F1 = z['F1']

    if arm == 'B2_self':
        sel = SP.select_parameters(surf, verbose=False)
        N, T = float(sel['N_star']), float(sel['T_star'])
    else:
        f1 = np.where(np.isnan(F1), -1.0, F1)
        ib, jb = np.unravel_index(int(np.argmax(f1)), f1.shape)
        N, T = float(z['n_grid'][ib]), float(z['t_grid'][jb])

    ev = B2.detect_at(mp, fs, N, T, (0.0, LD.EXCERPT_SEC), include_mask=None)
    return np.asarray(ev, dtype='float64').reshape(-1, 2), dict(N=N, T=T)


# ── B4: SUMO ────────────────────────────────────────────────────────────
def det_b4(i, verbose=False):
    import run_b4_sumo as B4
    L = LD.load_excerpt(i, do_preprocess=False)
    x100, fs = B4.sumo_preprocess(L['x_raw'], L['fs_raw'])
    sv = B4.sumo_detect_at_100(x100, whole=False, verbose=verbose)
    return B4.vec_to_events(sv, fs)


# ── B5: OpenSpindleNet ──────────────────────────────────────────────────
def det_b5(i, verbose=False):
    import run_b5_ospn as B5
    L = LD.load_excerpt(i, do_preprocess=False)
    x250 = B5.to_250(L['x_raw'], L['fs_raw'])
    return B5.ospn_detect(x250, verbose=verbose)


# ── 主流程 ───────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', default=','.join(ARMS))
    ap.add_argument('--limit', type=int, default=None)
    a = ap.parse_args()

    os.makedirs(CACHE, exist_ok=True)
    arms = [s.strip() for s in a.arms.split(',') if s.strip()]
    idxs = list(range(1, LD.N_EXCERPT + 1))
    if a.limit:
        idxs = idxs[:a.limit]

    meta = {}
    for arm in arms:
        print('\n' + '=' * 78)
        print('%s' % arm)
        print('=' * 78)
        t0 = time.time()
        store, params = {}, {}
        for i in idxs:
            try:
                if arm.startswith('B1'):
                    ev = det_b1(i, arm)
                elif arm.startswith('B2'):
                    ev, p = det_b2(i, arm)
                    params['ex%d' % i] = p
                elif arm == 'B4_sumo':
                    ev = det_b4(i)
                elif arm == 'B5_ospn':
                    ev = det_b5(i)
                else:
                    raise ValueError('未知臂：%s' % arm)
                store['ex%d' % i] = np.asarray(ev, dtype='float64').reshape(-1, 2)
                print('  excerpt %d: %4d 个检出' % (i, store['ex%d' % i].shape[0]))
            except Exception as e:
                import traceback
                print('  [ERROR] excerpt %d: %s' % (i, e))
                traceback.print_exc()
                store['ex%d' % i] = np.zeros((0, 2), dtype='float64')

        out = os.path.join(CACHE, '%s.npz' % arm)
        np.savez_compressed(out, **store)
        meta[arm] = dict(file=out, n_excerpt=len(idxs),
                         n_det_total=int(sum(v.shape[0] for v in store.values())),
                         params=params, sec=round(time.time() - t0, 1),
                         note=('YASA hypno=None -> 全时段检测，不做期别过滤'
                               if arm.startswith('B1') else
                               'Spindler (N,T) 取自 all 条件网格（不看分期）'
                               if arm.startswith('B2') else
                               'SUMO 官方预处理 + 115 s 分段'
                               if arm == 'B4_sumo' else
                               'OpenSpindleNet 250 Hz / 30 s 窗'))
        print('  -> %s（%d 个检出，用时 %.1f s）'
              % (os.path.basename(out), meta[arm]['n_det_total'], meta[arm]['sec']))

    with open(os.path.join(CACHE, '_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print('\n元信息 -> %s' % os.path.join(CACHE, '_meta.json'))


if __name__ == '__main__':
    main()
