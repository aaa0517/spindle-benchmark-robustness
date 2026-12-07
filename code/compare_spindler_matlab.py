# -*- coding: utf-8 -*-
# compare_spindler_matlab.py —— 比对 Python 移植版与官方 MATLAB 版
#
# ⭐ 目的：核验移植忠实度。审稿风险点——原论文发布的是 MATLAB 工具箱，
#   本文主表用 Python 移植版，若不核验，读者无从判断是否忠实。
#
# 比对方式：官方版返回**全网格**（atoms/s × threshold）的检出事件；
#   Python 版同样跑全网格，逐格比较检出事件数与边界。
#   注意：两版的**参数网格本身就有差异**（见下方 GRID_NOTE），
#   故比对只在**双方共有**的格子上做，并另行报告网格差异。
import os
import io
import sys
import numpy as np
import scipy.io as sio

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.normpath(os.path.join(HERE, '..'))
WORK = os.path.normpath(os.path.join(CODE, '..'))
sys.path.insert(0, CODE)

import spindler as SP                 # noqa: E402
import preprocess as PP               # noqa: E402

MAT_IN = os.path.join(HERE, 'mat_in')

# 官方 vs 移植的参数差异（**核验的核心发现**）
GRID_NOTE = [
    ('atoms/s 网格', '0.02:0.01:0.4（官方）', '0.01:0.01:0.4（本文）',
     '本文多出 0.01 一档'),
    ('threshold 网格', '[0, 1e-5..1e-2, 0.02:0.01:0.1, 0.2:0.1:1]',
     '[0, 1e-5..1e-2, 0.02:0.01:0.1, 0.2:0.1:1]', '一致'),
    ('最小纺锤时长', '0.5 s', '0.5 s', '一致'),
    ('最大纺锤时长', '3.0 s', '3.0 s', '一致'),
    ('事件最小间隔', '0.5 s', '0.25 s', '⚠️ 不一致'),
    ('Gabor 尺度 (2σ)', '[0.125 0.25 0.5] s', '[0.125 0.25 0.5] s', '一致'),
    ('频率分辨率', '0.5 Hz', '0.5 Hz', '一致'),
    ('滤波', '[1 35] Hz', '0.3–35 Hz（统一预处理）', '⚠️ 低频截止不同'),
]


def py_grid(x, fs):
    """跑 Python 移植版的全网格，返回 {atoms_per_s: {T: events(Nx2)}}。

    ⚠️ 2026-10-12 对齐官方链路：MP 前先做 EEGLAB 等价的 11–17 Hz firls 带通
      （eegfilt_bandpass）；matching_pursuit 的 n_atoms 是**原子个数**（整数），
      N_GRID 存的是 atoms/s，须按信号时长换算：count = rate * dur。
    """
    xb = SP.eegfilt_bandpass(x, fs)
    dur = xb.size / float(fs)
    max_atoms = int(round(SP.N_GRID[-1] * dur))
    mp = SP.matching_pursuit(xb, fs, n_atoms=max_atoms)
    out = {}
    for n in SP.N_GRID:
        rec_n = SP.reconstruct(mp, n_atoms=int(round(n * dur)))
        d = {}
        for T in SP.T_GRID:
            ev = SP.detect_from_recon(rec_n, fs, T,
                                      min_len=SP.MIN_LENGTH,
                                      max_len=SP.MAX_LENGTH,
                                      min_sep=SP.MIN_SEPARATION)
            d[round(float(T), 6)] = np.asarray(ev, dtype='float64').reshape(-1, 2)
        out[round(float(n), 6)] = d
    return out


def _unwrap(a):
    """剥掉 loadmat 的 object 外壳（只剥 size==1 的包装层），直到拿到数值/多维数据。"""
    a = np.asarray(a)
    while a.dtype == object and a.size == 1:
        a = a[0, 0] if a.ndim == 2 else a.ravel()[0]
        a = np.asarray(a)
    return a


def main(excerpts=(1, 2, 3, 4, 5, 6, 7, 8)):
    rows = []
    for i in excerpts:
        mf = os.path.join(MAT_IN, 'excerpt%d.mat' % i)
        of = os.path.join(HERE, 'mat_out_excerpt%d.mat' % i)
        if not os.path.exists(of):
            print('excerpt%d：官方结果缺失，跳过' % i)
            continue
        m = sio.loadmat(mf)
        x = m['x'].ravel()
        fs = float(m['fs'][0, 0])
        mo = sio.loadmat(of)['out']

        # 官方网格的键：out.atomsPerSecond = [spindles.atomsPerSecond] 把 40×23 个
        #   逐格标量拼成了 (1,920) 向量（列主序），故用 unique 还原网格值
        n_o = np.unique(_unwrap(mo['atomsPerSecond']).astype('float64').ravel())
        t_o = np.unique(_unwrap(mo['threshold']).astype('float64').ravel())
        assert n_o.size == int(_unwrap(mo['numAtoms']).ravel()[0]), 'N 网格还原失败'
        assert t_o.size == int(_unwrap(mo['numThresholds']).ravel()[0]), 'T 网格还原失败'
        ev_o = mo['events']
        if ev_o.dtype == object and ev_o.shape != (n_o.size, t_o.size):
            ev_o = ev_o[0, 0]          # 剥 struct 外壳 → (numAtoms, numThresholds) cell
        # ⚠️ out 结构是平铺的：numberSpindles 是 numAtoms×numThresholds 矩阵
        ns_o = np.atleast_1d(mo['numberSpindles']).ravel()

        pg = py_grid(x, fs)
        n_p = sorted(pg.keys())

        common_n = sorted(set(n_o.tolist()) & set(n_p))
        # 共有 N 上，逐格比检出数
        diffs, tot_o, tot_p, ncell = [], 0, 0, 0
        for n in common_n:
            d_p = pg[n]
            k_o = int(np.where(np.isclose(n_o, n))[0][0])
            for j, t in enumerate(t_o):
                tkey = round(float(t), 6)
                if tkey not in d_p:
                    continue
                raw = ev_o[k_o, j]
                # 逐层剥 cell，直到拿到数值矩阵 (k,2)
                while hasattr(raw, 'dtype') and raw.dtype == object and raw.size >= 1:
                    raw = raw[0, 0] if raw.ndim == 2 else raw.ravel()[0]
                a = np.atleast_2d(np.asarray(raw, dtype='float64')) \
                    if np.size(raw) else np.zeros((0, 2))
                b = d_p[tkey]
                if a.size and a.shape[1] != 2:
                    a = np.zeros((0, 2))       # 形状异常按空处理并计数
                diffs.append(len(a) - len(b))
                tot_o += len(a); tot_p += len(b); ncell += 1
        diffs = np.array(diffs)
        rows.append(dict(excerpt=i, n_cell=ncell,
                         tot_official=tot_o, tot_python=tot_p,
                         mean_diff=float(diffs.mean()) if ncell else 0.0,
                         max_abs=int(np.abs(diffs).max()) if ncell else 0,
                         pct_within1=float((np.abs(diffs) <= 1).mean() * 100)
                         if ncell else 0.0))
        print('excerpt%-2d 共有格 %5d ｜ 官方 %5d ｜ 移植 %5d ｜ 均值差 %+6.2f ｜ 最大 |差| %3d ｜ 差≤1 的格 %5.1f%%'
              % (i, rows[-1]['n_cell'], tot_o, tot_p, rows[-1]['mean_diff'],
                 rows[-1]['max_abs'], rows[-1]['pct_within1']))
    return rows


if __name__ == '__main__':
    main()