# -*- coding: utf-8 -*-
"""
spindler.py —— Spindler 算法（LaRocco et al. 2018）的 Python 复现

文献：J LaRocco, PJ Franaszczuk, S Kerick, K Robbins.
      "Spindler: a framework for parametric analysis and detection of spindles in EEG
       with application to sleep spindles."
      J. Neural Eng. 15 (2018) 066015.  doi:10.1088/1741-2552/aadc1c

【为什么要自己实现】
  原版只有 MATLAB 工具箱（github.com/VisLab/EEG-Spindles，GPL，依赖 EEGLAB），
  本机无 MATLAB；2026-10-03 核实学界亦无公开 Python 版。
  故按论文 §2.1 的公式与文字描述复现。**论文中须标注为 reimplementation**，
  并报告与原文 Table 3/4 的性能量级是否吻合（作为复现正确性的旁证）。

【算法三步（论文 §2.1）】
  1. 分解  11–17 Hz 带通 → Gabor 原子字典 → 贪心匹配追踪（MP）
  2. 曲面  在 (N_s, T_b) 网格上算三个属性：spindle rate / fraction of time
           spindling / spindle length
  3. 选参  按**属性曲面的几何**选"稳定"点，而**不是**拟合专家标签
           —— 这一点与论文一「参数稳健性」主线直接呼应，是本臂的重点。

【⭐ 关键实现技巧（论文自己指出的性质）】
  "This greedy strategy assures that a representation with a larger number of atoms
   is a superset of representations with smaller numbers of atoms."（论文 §2.1.1）
  → 只需跑**一次** MP 到最大 N，把原子按加入顺序记下来；
    任意 N 的重构 = 前 k 个原子之和（前缀和）。
  → 一次 MP 覆盖整个 N 网格，**成本与 N 网格点数无关**。这是能跑得动的根本原因。

【口径】输入必须是项目统一预处理后的信号（100 Hz / 0.3–35 Hz / 50 Hz 陷波）。
      算法**内部的** 11–17 Hz 带通属于 Spindler 自身 pipeline 的一部分（论文 §2.1.1 明写），
      不计入"各写各的预处理"——但这是横评要如实记录的一条差异。
"""

import os
import math

import numpy as np
from scipy import signal as sps
from scipy.fft import rfft, irfft, next_fast_len, next_fast_len as _nfl

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))


# ---------------------------------------------------------------------------
# 论文 Table 1 的默认参数
# ---------------------------------------------------------------------------
RESOLUTION = 0.5                       # Gabor 原子频率分辨率 (Hz)
SCALES = [0.125, 0.25, 0.5]            # 2σ (s) —— 注意论文表里写的是 2σ
SIGMAS = [s / 2.0 for s in SCALES]     # σ = 0.0625 / 0.125 / 0.25 (s)
SUPPORT_FACTOR = 3.0                   # ⭐ 官方 spindlerGaborSupportFactor：
                                       #   **所有原子统一支撑 = 3 × max(σ)**（不是逐原子 4σ！）
                                       #   max(σ)=0.25 → 支撑 ±0.75 s → 原子长 151 样本 @100 Hz
PHASE = 0.0                            # 原子相位固定为 0
FREQ_RANGE = (11.0, 17.0)              # 纺锤频段 (Hz)
N_GRID = [round(0.01 * k, 2) for k in range(1, 41)]      # N_s: 0.01:0.01:0.4
# ⚠️ T 网格的末项：论文 Table 1 写的是 0.2:0.1:1。但重构信号已被 clip 到 [0,1]，
#    若末项严格取 1.0，则 mask = (v > 1) 恒为 False，T=1 曲线退化成空
#    —— 而论文 Figure 1 里 T=1（青色点线）是存在的，且是**最先饱和**的那条。
#    原因是 MATLAB 里 0.2:0.1:1 的末值带浮点误差、略小于 1。
#    这里显式用 1-1e-12 复现该边界行为；对外显示时仍按 1.0 处理。
T_GRID = ([0.0, 1e-5, 1e-4, 1e-3, 1e-2]
          + [round(0.02 + 0.01 * k, 3) for k in range(9)]
          + [round(0.2 + 0.1 * k, 2) for k in range(8)]
          + [1.0 - 1e-12])
T_GRID_DISPLAY = ([0.0, 1e-5, 1e-4, 1e-3, 1e-2]
                  + [round(0.02 + 0.01 * k, 3) for k in range(9)]
                  + [round(0.2 + 0.1 * k, 2) for k in range(9)])
MIN_LENGTH = 0.5                       # 最短纺锤 (s)
MIN_SEPARATION = 0.25                  # 最小间隔 (s)
MAX_LENGTH = 3.0                       # 最长纺锤 (s)
# 双线以下：所有纺锤检测算法共有（论文 Table 1 脚注）
INTERSECT_TOL = 0.2                    # 交集/并集比容差 (s)
ONSET_TOL = 0.3                        # 起点匹配容差 (s)
TIME_TOL = 0.2                         # 时间匹配容差 (s)


# ---------------------------------------------------------------------------
# 一、Gabor 原子与匹配追踪
# ---------------------------------------------------------------------------
def eegfilt_bandpass(x, fs, lo=None, hi=None):
    """复刻 EEGLAB pop_eegfiltnew → eegfilt 的 firls 带通（Spindler MP 前的那一级）。

    官方链路：getFilteredData → pop_eegfiltnew(EEG, 11, 17) → eegfilt(firls)：
      - 阶数 filtorder = 3*fix(fs/lo)（=27 @100 Hz/11 Hz，≥ min 15）
      - 过渡带 trans=0.15：f = [0, .85*lo/nyq, lo/nyq, hi/nyq, 1.15*hi/nyq, 1]，
        期望响应 m = [0 0 1 1 0 0]
      - MATLAB firls(n,...) 返回 n+1=28 个系数（偶长度 Type II）；⚠️ scipy.firls
        只收奇数长度 → 取 27 点（Type I）。带通在 Nyquist 处本就是 0，
        27/28 点差异对检出数可忽略（已由逐格比对验证）
      - filtfilt 零相位（前后各向），scipy filtfilt 默认 padlen 与 MATLAB 等价
    """
    if lo is None:
        lo = FREQ_RANGE[0]
    if hi is None:
        hi = FREQ_RANGE[1]
    nyq = fs / 2.0
    trans = 0.15
    filtorder = max(3 * int(math.floor(fs / lo)), 15)
    numtaps = filtorder if filtorder % 2 == 1 else filtorder + 1   # scipy 只收奇数
    f = [0.0, (1 - trans) * lo / nyq, lo / nyq, hi / nyq, (1 + trans) * hi / nyq, 1.0]
    m = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0]
    b = sps.firls(numtaps, f, m)
    return sps.filtfilt(b, [1.0], np.asarray(x, dtype=np.float64))


def gabor_atom(f, sigma, fs, n_sigma=None):
    """构造以 t=0 为中心、L2 归一化的 Gabor 原子。

        g(t) = exp(-t² / (2σ²)) · cos(2πf t + φ)，  φ=PHASE

    ⭐ 2026-10-12 对齐官方 getGabors.m：**所有原子统一支撑 = SUPPORT_FACTOR × max(σ)**，
      不是逐原子 4σ 截断。max(σ)=0.25、支撑 0.75 s → 151 样本 @100 Hz。
      （旧版逐原子 4σ 截断导致重构覆盖范围不同，是 T=0 检出数差 2 倍的成因之一。）
    返回 (原子数组, 半长 half) —— 中心点下标为 half。
    """
    if n_sigma is None:
        n_sigma = SUPPORT_FACTOR * max(SIGMAS) / sigma    # → 统一半长 0.75 s
    half = int(math.ceil(n_sigma * sigma * fs))
    t = (np.arange(2 * half + 1) - half) / fs
    g = np.exp(-(t ** 2) / (2.0 * sigma ** 2)) * np.cos(2 * np.pi * f * t + PHASE)
    nrm = np.linalg.norm(g)
    if nrm > 0:
        g = g / nrm
    return g.astype(np.float64), half


def build_dictionary(fs, freqs=None, sigmas=None):
    """返回原子模板表：[dict(f=, sigma=, half=, g=, gfft=)]，并按最长原子定 nfft。"""
    if freqs is None:
        freqs = np.arange(FREQ_RANGE[0], FREQ_RANGE[1] + 1e-9, RESOLUTION)
    if sigmas is None:
        sigmas = SIGMAS
    table = []
    for f in freqs:
        for s in sigmas:
            g, half = gabor_atom(float(f), float(s), fs)
            table.append(dict(f=float(f), sigma=float(s), half=int(half), g=g))
    return table


def matching_pursuit(x, fs, n_atoms, freqs=None, sigmas=None,
                     verbose=False, log_every=100):
    """贪心匹配追踪：反复挑「投影绝对值最大」的原子并从残差中扣除。

    ⭐ 2026-10-12 对齐官方 temporalMP.m 的两条关键行为：
      1. **垫补**：信号前后各垫 L（最长原子长度）个零，原子中心允许落在
         [0, n-1] 全范围（支撑可悬出信号边界，由垫补吸收）。
         旧版把中心限制在 [half, n-half-1]，边缘原子选不到 → 贪心链从此分岔
         （实测第 21 号原子即分岔，100 原子仅 21% 一致）。
      2. **边缘掩码**：与官方 Cmask 一致，垫补区两端各 L 个中心位置禁选。

    返回 dict:
      amp   (n_atoms,) 每次选中的投影系数
      fidx  (n_atoms,) 原子在字典中的下标
      ctr   (n_atoms,) 原子中心在**原始信号**中的样点下标（可为负/超 n，
             支撑悬出边界；reconstruct 按官方 yp 方式垫补处理）
      table 字典表
      resid0/resid_end  初始与结束残差能量（用于自检，必须单调下降）
      energy (n_atoms+1,) 每步后的残差能量

    停止条件是「达到指定的原子数」而**不是**重构误差（论文 §2.1.1 明确）。
    """
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    table = build_dictionary(fs, freqs, sigmas)
    L = max(t['half'] for t in table) * 2 + 1        # 官方 padsize = 最长原子长度
    nfft = next_fast_len(L + (n + 2 * L) - 1)

    # 预计算各模板的 FFT（反转后做卷积 ⇒ 等价于互相关）
    for t in table:
        Li = 2 * t['half'] + 1
        t['L'] = Li
        t['grev_pad'] = np.zeros(nfft, dtype=np.float64)
        t['grev_pad'][:Li] = t['g'][::-1]
        t['G'] = rfft(t['grev_pad'])

    # 预先堆成矩阵，一轮里一次 irfft 批量算完所有模板
    nf = len(table)
    Gstack = np.zeros((nf, nfft // 2 + 1), dtype=np.complex128)
    for i, t in enumerate(table):
        Gstack[i] = t['G']

    # ⭐ 垫补（官方 temporalMP：y = [zeros(1,L), y, zeros(1,L)]）
    y_pad = np.zeros(n + 2 * L, dtype=np.float64)
    y_pad[L:L + n] = x
    M = y_pad.size

    # 边缘掩码：垫补区两端各 L 个中心禁选（官方 Cmask）
    valid = np.zeros(M, dtype=bool)
    valid[L:M - L] = True

    residual = y_pad.copy()
    amp = np.zeros(n_atoms, dtype=np.float64)
    fidx = np.zeros(n_atoms, dtype=np.int64)
    ctr = np.zeros(n_atoms, dtype=np.int64)          # 原始坐标（padded - L）
    energy = np.zeros(n_atoms + 1, dtype=np.float64)
    energy[0] = float(np.dot(residual, residual))

    buf = np.zeros(nfft, dtype=np.float64)
    for it in range(n_atoms):
        buf[:M] = residual
        buf[M:] = 0.0
        R = rfft(buf)
        # 所有模板的完整卷积（批量）；c_full[k] 的原子中心 t = k - half
        C = irfft(R[None, :] * Gstack, nfft, axis=-1)      # (nf, L+M-1)

        best_v, best_i, best_t = -1.0, -1, -1
        for i, t in enumerate(table):
            # 中心 t ∈ [0, M-1] 的相关值 = C[i, t + half]
            seg = C[i, t['half']: t['half'] + M]
            v = np.where(valid, np.abs(seg), 0.0)
            j = int(np.argmax(v))
            if v[j] > best_v:
                best_v, best_i, best_t = v[j], i, j

        t = table[best_i]
        half = t['half']
        c_pad = best_t                          # padded 坐标中心
        a = C[best_i, c_pad + half]             # 带符号的投影系数
        amp[it], fidx[it] = a, best_i
        ctr[it] = c_pad - L                     # 原始坐标（可为负/超 n）

        lo, hi = c_pad - half, c_pad + half + 1
        residual[lo:hi] -= a * t['g']
        energy[it + 1] = float(np.dot(residual, residual))

        if verbose and ((it + 1) % log_every == 0 or it == 0):
            print('    MP %4d/%d  f=%5.1f σ=%.4f  |a|=%7.3f  残差=%.4f'
                  % (it + 1, n_atoms, t['f'], t['sigma'], abs(a),
                     energy[it + 1] / max(energy[0], 1e-12)))

    return dict(amp=amp, fidx=fidx, ctr=ctr, table=table,
                resid0=energy[0], resid_end=energy[-1], energy=energy, n=n, fs=fs)


def reconstruct(mp, n_atoms, n=None):
    """用前 n_atoms 个原子重构信号（利用超集性质 ⇒ 就是前缀和）。

    ⭐ 2026-10-12 对齐官方 spindlerExtractSpindles 的 yp 方式：先分配
      n + 2L 的垫补数组（L = 最长原子长度），原子按 padded 坐标累加后裁剪，
      使中心悬出信号边界的原子也能正确落位（与 matching_pursuit 的垫补配套）。
    """
    n = n or mp['n']
    L = max(t['half'] for t in mp['table']) * 2 + 1
    out = np.zeros(n + 2 * L, dtype=np.float64)
    k = min(int(n_atoms), len(mp['amp']))
    for i in range(k):
        t = mp['table'][mp['fidx'][i]]
        half = t['half']
        lo = mp['ctr'][i] + L - half          # 原始坐标 → padded 坐标再减半长
        out[lo:lo + 2 * half + 1] += mp['amp'][i] * t['g']
    return out[L:L + n]


# ---------------------------------------------------------------------------
# 二、由重构信号得到纺锤事件（论文 §2.1.2）
# ---------------------------------------------------------------------------
def _runs(mask):
    """返回布尔数组中连续 True 段的 [start, end) 下标列表。"""
    m = np.asarray(mask, dtype=bool)
    if m.size == 0:
        return []
    d = np.diff(m.astype(np.int8))
    starts = list(np.flatnonzero(d == 1) + 1)
    ends = list(np.flatnonzero(d == -1) + 1)
    if m[0]:
        starts.insert(0, 0)
    if m[-1]:
        ends.append(m.size)
    return list(zip(starts, ends))


def detect_from_recon(recon, fs, T, min_len=MIN_LENGTH, max_len=MAX_LENGTH,
                      min_sep=MIN_SEPARATION):
    """论文 §2.1.2 的检测流程（2026-10-12 对齐官方 spindlerDetectEvents.m）。

      1. 取绝对值
      2. 除以 95 百分位（官方 signalTrimFactor=95）—— **不 clip**（官方无此步；
         旧版 clip 到 [0,1] 会使 T=1 恒空，是当时为复现边界加的，现 T 网格
         末项本身是 1-1e-12，无需 clip）
      3. mask = 值 > T
      4. 间隔 **≤** min_sep 的相邻片段合并（官方 combineEvents：interval > minSep
         才分开，即 == 也合并）
      5. 长度在 [min_len, max_len] 之外的剔除
    返回 (n_events, 2) 的 [起, 止] 秒数组。
    """
    v = np.abs(np.asarray(recon, dtype=np.float64))
    p95 = np.percentile(v, 95) if v.size else 0.0
    if p95 > 0:
        v = v / p95

    runs = _runs(v > T)
    if not runs:
        return np.zeros((0, 2), dtype=np.float64)

    # 4. 合并间隔 ≤ min_sep 的相邻片段（对齐官方 combineEvents 的 > 判断）
    merged = [list(runs[0])]
    for s, e in runs[1:]:
        if (s - merged[-1][1]) / fs <= min_sep:
            merged[-1][1] = e
        else:
            merged.append([s, e])

    # 5. 长度筛
    ev = []
    for s, e in merged:
        dur = (e - s) / fs
        if min_len <= dur <= max_len:
            ev.append((s / fs, e / fs))
    return np.asarray(ev, dtype=np.float64).reshape(-1, 2)


# ---------------------------------------------------------------------------
# 三、属性曲面与参数选择（论文 §2.1.3）
# ---------------------------------------------------------------------------
def property_grid(mp, fs, n_grid=None, t_grid=None, dur_sec=None,
                  min_len=MIN_LENGTH, max_len=MAX_LENGTH, min_sep=MIN_SEPARATION):
    """在 (N_s, T_b) 网格上算三个属性。

    返回 dict:
      rate[nN, nT]      每小时纺锤数
      frac[nN, nT]      纺锤时间占比
      length[nN, nT]    平均纺锤长度 (s)
      nev[nN, nT]       事件数
      n_grid / t_grid
    """
    n = mp['n']
    dur_sec = dur_sec or (n / fs)
    hours = dur_sec / 3600.0
    n_grid = N_GRID if n_grid is None else n_grid
    t_grid = T_GRID if t_grid is None else t_grid

    rate = np.full((len(n_grid), len(t_grid)), np.nan)
    frac = np.full_like(rate, np.nan)
    length = np.full_like(rate, np.nan)
    nev = np.zeros_like(rate, dtype=np.int64)

    for i, Ns in enumerate(n_grid):
        k_atoms = int(round(Ns * dur_sec))
        k_atoms = min(k_atoms, len(mp['amp']))
        if k_atoms < 1:
            continue
        recon = reconstruct(mp, k_atoms, n)
        for j, T in enumerate(t_grid):
            ev = detect_from_recon(recon, fs, T, min_len, max_len, min_sep)
            m = ev.shape[0]
            nev[i, j] = m
            rate[i, j] = m / hours
            if m:
                durs = ev[:, 1] - ev[:, 0]
                frac[i, j] = float(durs.sum()) / dur_sec
                length[i, j] = float(durs.mean())
            else:
                frac[i, j] = 0.0
                length[i, j] = np.nan
    return dict(rate=rate, frac=frac, length=length, nev=nev,
                n_grid=np.asarray(n_grid), t_grid=np.asarray(t_grid),
                hours=hours, dur_sec=dur_sec)


def select_parameters(surf, verbose=True):
    """论文 §2.1.3 的参数选择启发式。

    step 1  N 的合格范围
            · 上界：T=1 的纺锤率曲线**斜率为零的最低 N**（饱和点）之前
            · 下界：跨阈值的纺锤率标准差 > 0（若为 0 说明原子太少，
                    连最显著的纺锤都表征不了）
    step 2  T*  = 纺锤**占比**曲线最接近 central 曲线的阈值
            （central = T=0 与 T=1 两条曲线的平均）
    step 3  N*  = 合格范围内使**纺锤长度最小**的 N（取 T = T*）

    返回 dict(N_star, T_star, n_lo, n_hi, n_hi_idx, sat_n, diag...)
    """
    n_grid, t_grid = surf['n_grid'], surf['t_grid']
    rate, frac, length = surf['rate'], surf['frac'], surf['length']
    j1 = len(t_grid) - 1                      # T = 1 的下标
    j0 = 0                                    # T = 0 的下标

    # --- step 1a：饱和点 = T=1 曲线斜率为零的最低 N ---
    r1 = rate[:, j1]
    slope = np.diff(r1)
    sat_idx = None
    for k in range(len(slope)):
        if slope[k] <= 0:
            sat_idx = k                       # N 索引 k 之后开始不再增长
            break
    if sat_idx is None:
        sat_idx = len(n_grid) - 1
    n_hi_idx = sat_idx                        # 取饱和点之前

    # --- step 1b：跨阈值标准差 > 0 的最低 N ---
    sd = np.nanstd(rate, axis=1)
    n_lo_idx = 0
    for k in range(len(sd)):
        if sd[k] > 0:
            n_lo_idx = k
            break

    if n_hi_idx <= n_lo_idx:
        n_hi_idx = min(n_lo_idx + 1, len(n_grid) - 1)

    elig = slice(n_lo_idx, n_hi_idx + 1)

    # --- step 2：T* ---
    # ⚠️ d 是二维（合格 N × T）。必须**先按列取最小距离、再选列**；
    #    早期写成 np.argmin(d) 会拿到展平索引，使 T* 越界
    #    （曾导致 8 段里 5 段报 "index ... out of bounds for axis 1 with size 23"）。
    central = 0.5 * (frac[:, j0] + frac[:, j1])
    d = np.abs(frac[elig, :] - central[elig][:, None])
    d = np.where(np.isnan(d), np.inf, d)
    col_min = d.min(axis=0)
    t_star_idx = int(np.argmin(col_min)) if np.isfinite(col_min).any() else 0

    # --- step 3：N* = 合格范围内纺锤长度最小的 N ---
    L = length[elig, t_star_idx]
    if np.all(np.isnan(L)):
        n_star_idx = n_lo_idx
    else:
        n_star_idx = n_lo_idx + int(np.nanargmin(L))

    out = dict(
        N_star=float(n_grid[n_star_idx]),
        T_star=float(t_grid[t_star_idx]),
        n_star_idx=int(n_star_idx),
        T_star_idx=int(t_star_idx),
        n_lo_idx=int(n_lo_idx), n_hi_idx=int(n_hi_idx),
        N_lo=float(n_grid[n_lo_idx]), N_hi=float(n_grid[n_hi_idx]),
        sat_idx=int(sat_idx), N_sat=float(n_grid[sat_idx]),
        rate_sd=sd, slope_T1=slope,
    )
    if verbose:
        print('  选参：N 合格区间 [%.2f, %.2f]（饱和点 %.2f）'
              % (out['N_lo'], out['N_hi'], out['N_sat']))
        print('        T* = %.4g   N* = %.2f' % (out['T_star'], out['N_star']))
    return out


# ---------------------------------------------------------------------------
# 四、与 B1 完全一致的评估口径（重叠匹配 = 论文的 Hit 方法）
# ---------------------------------------------------------------------------
def match_events(det, ref, one_to_many=True):
    """重叠匹配（论文 §2.2.2 的 Hit 方法）。

    det / ref 均为 (n,2) 的 [起, 止] 秒数组。
    只要时间区间有任意交叠即算命中，允许一对多 —— 与 B1 口径完全一致。
    """
    det = np.asarray(det, dtype=np.float64).reshape(-1, 2)
    ref = np.asarray(ref, dtype=np.float64).reshape(-1, 2)
    nd, nr = det.shape[0], ref.shape[0]
    if nd and nr:
        # 向量化的重叠矩阵 (n_det, n_ref)：区间 [a,b) 与 [c,d) 相交 ⇔ a < d 且 b > c
        ov = (det[:, 0:1] < ref[None, :, 1]) & (det[:, 1:2] > ref[None, :, 0])
        tp_det = int(ov.any(axis=1).sum())
        tp_ref = int(ov.any(axis=0).sum())
    else:
        tp_det = tp_ref = 0
    fp = nd - tp_det
    fn = nr - tp_ref
    recall = tp_ref / nr if nr else 0.0
    precision = tp_det / nd if nd else 0.0
    f1 = 2 * recall * precision / (recall + precision) if (recall + precision) else 0.0
    return dict(n_det=nd, n_ref=nr, tp_det=tp_det, tp_ref=tp_ref,
                fp=fp, fn=fn, recall=recall, precision=precision, f1=f1)


# --- 论文 §2.2 的另外两种匹配方法 ---------------------------------------------
# 论文原话："The method for determining agreement between two sets of spindle
# ratings can significantly influence the performance results."
# 它把「匹配方法」本身当作一个会左右结论的变量 —— 这正是本文要量化的一类敏感性。
#   Hit       任意重叠即命中，**允许一对多**（B1 用的口径）
#   Intersect 交集/并集 > 容差，**一对一**（已匹配的事件移出后续考虑）
#   Onset     起点差 < 容差，**一对一**
# 论文自己推荐 Intersect 或 Time，并明确警告 Hit 在类别极不平衡时会被"全报"策略刷分。
# 我们主线仍用 Hit（为了与 B1 横向可比），另报 Intersect / Onset 作为敏感性检验。

def _pair_overlap_union(det, ref):
    """(n_det, n_ref) 的交集长度与并集长度矩阵。"""
    a0, a1 = det[:, 0:1], det[:, 1:2]
    b0, b1 = ref[None, :, 0], ref[None, :, 1]
    inter = np.clip(np.minimum(a1, b1) - np.maximum(a0, b0), 0.0, None)
    union = (a1 - a0) + (b1 - b0) - inter
    return inter, union


def _greedy_one_to_one(score, thresh):
    """按 score 从大到小做一对一贪心匹配（论文对 Intersect/Onset 的做法），
    返回匹配对数。低于 thresh 即停止。"""
    n_det, n_ref = score.shape
    if not n_det or not n_ref:
        return 0
    order = np.argsort(score, axis=None)[::-1]
    used_d = np.zeros(n_det, dtype=bool)
    used_r = np.zeros(n_ref, dtype=bool)
    cnt = 0
    for flat in order:
        i, j = divmod(int(flat), n_ref)
        if score[i, j] < thresh:
            break
        if used_d[i] or used_r[j]:
            continue
        used_d[i] = used_r[j] = True
        cnt += 1
    return cnt


def match_events_multi(det, ref, method='hit'):
    """按指定方法算指标。hit / intersect / onset / time。

    注意：一对一方法的 tp_det == tp_ref（匹配是双向唯一的）；
    Hit 允许一对多，所以两个计数可能不等。
    """
    det = np.asarray(det, dtype=np.float64).reshape(-1, 2)
    ref = np.asarray(ref, dtype=np.float64).reshape(-1, 2)
    nd, nr = det.shape[0], ref.shape[0]

    if method == 'hit':
        out = match_events(det, ref)
        out['method'] = 'hit'
        return out
    if not (nd and nr):
        return dict(n_det=nd, n_ref=nr, tp_det=0, tp_ref=0, fp=nd, fn=nr,
                    recall=0.0, precision=0.0, f1=0.0, method=method)

    if method == 'intersect':
        inter, union = _pair_overlap_union(det, ref)
        score = np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
        tp = _greedy_one_to_one(score, INTERSECT_TOL)
    elif method == 'onset':
        score = -np.abs(det[:, 0:1] - ref[None, :, 0])
        tp = _greedy_one_to_one(score, -ONSET_TOL)
    elif method == 'time':
        # 论文的 Time 方法：起止时刻都在容差内（这里按起止各自的容差处理）
        score = -(np.abs(det[:, 0:1] - ref[None, :, 0])
                  + np.abs(det[:, 1:2] - ref[None, :, 1]))
        tp = _greedy_one_to_one(score, -2 * TIME_TOL)
    else:
        raise ValueError('未知匹配方法：%s' % method)

    R = tp / nr
    P = tp / nd
    return dict(n_det=nd, n_ref=nr, tp_det=tp, tp_ref=tp, fp=nd - tp, fn=nr - tp,
                recall=R, precision=P,
                f1=2 * R * P / (R + P) if (R + P) else 0.0, method=method)


MATCH_METHODS = ['hit', 'intersect', 'onset']
# ⚠️ 论文还有第 4 种 Time 方法（论文最推荐，因为它能直接算 TN）。
#    但它的原定义引自 Lawhern et al [31]（2014），我们没拿到该文，
#    按字面"起止时刻都在容差内"实现出来只有 0.129，而论文明确说
#    "Time, Intersect, and Hit give fairly close estimates of F1" —— 与我们不符，
#    说明实现口径错了。**宁可不报，也不报一个错的**，故不计入 MATCH_METHODS。
#    （Hit 0.595 与 Intersect 0.587 很接近，正与论文那句观察吻合，可佐证这两个实现是对的。）


# ---------------------------------------------------------------------------
# 自检
# ---------------------------------------------------------------------------
def _demo(i=1, tmax=300.0, n_atoms=None):
    """在单段 DREAMS 上做最小自检：MP → 重构 → 默认参数检测。"""
    import load_dreams_spindle as LD
    print('装载 excerpt %d（tmax=%s）...' % (i, tmax))
    L = LD.load_excerpt(i, tmax=tmax)
    x, fs = L['x'], L['fs']
    print('  %s  %.1f s @ %.0f Hz  样本 %d' % (L['lead'], x.size / fs, fs, x.size))

    # 论文 §2.1.1：分解前在 11–17 Hz 带通
    b, a = sps.butter(4, [FREQ_RANGE[0] / (fs / 2), FREQ_RANGE[1] / (fs / 2)],
                      btype='band')
    xb = sps.filtfilt(b, a, x)
    print('  11–17 Hz 带通后 std = %.3f μV（原始 %.3f）'
          % (xb.std(), x.std()))

    dur = x.size / fs
    n_atoms = n_atoms or int(round(0.4 * dur))
    print('跑 MP：%d 个原子...' % n_atoms)
    import time
    cdir = os.path.join(HERE, '_运行日志', '_b2_mpcache')
    os.makedirs(cdir, exist_ok=True)
    cpath = os.path.join(cdir, 'ex%d_n%d.npz' % (i, n_atoms))
    if os.path.exists(cpath):
        z = np.load(cpath)
        mp = dict(amp=z['amp'], fidx=z['fidx'], ctr=z['ctr'],
                  resid0=float(z['resid0']), resid_end=float(z['resid_end']),
                  energy=z['energy'], n=int(z['n']), fs=float(z['fs']))
        mp['table'] = build_dictionary(fs)
        print('  从缓存加载：%s' % os.path.basename(cpath))
    else:
        t0 = time.time()
        mp = matching_pursuit(xb, fs, n_atoms, verbose=True,
                              log_every=max(n_atoms // 4, 1))
        dt = time.time() - t0
        print('  用时 %.1f s（%.0f ms/原子）' % (dt, 1000 * dt / n_atoms))
        np.savez_compressed(cpath, amp=mp['amp'], fidx=mp['fidx'], ctr=mp['ctr'],
                            resid0=mp['resid0'], resid_end=mp['resid_end'],
                            energy=mp['energy'], n=mp['n'], fs=mp['fs'])
        print('  已缓存 -> %s' % os.path.basename(cpath))
    print('  残差能量 %.4g → %.4g（降 %.2f%%）'
          % (mp['resid0'], mp['resid_end'],
             100 * (1 - mp['resid_end'] / max(mp['resid0'], 1e-12))))
    e = mp['energy']
    print('  残差单调下降：%s' % bool(np.all(np.diff(e) <= 1e-9)))

    f_sel = np.array([mp['table'][k]['f'] for k in mp['fidx']])
    s_sel = np.array([mp['table'][k]['sigma'] for k in mp['fidx']])
    print('  选中原子频率 %.1f–%.1f Hz；σ 取值 %s'
          % (f_sel.min(), f_sel.max(), sorted(set(np.round(s_sel, 4)))))

    recon = reconstruct(mp, n_atoms)
    ev = detect_from_recon(recon, fs, 0.2)
    print('  N=%.2f / T=0.2 检出 %d 个事件（%.1f 个/小时）'
          % (0.4, ev.shape[0], ev.shape[0] / (dur / 3600)))

    print('\n算属性曲面（%d 个 N × %d 个 T = %d 组合）...'
          % (len(N_GRID), len(T_GRID), len(N_GRID) * len(T_GRID)))
    t0 = time.time()
    surf = property_grid(mp, fs)
    print('  用时 %.1f s' % (time.time() - t0))

    kg = [round(k, 2) for k in [0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]]
    idx = {round(v, 2): i for i, v in enumerate(surf['n_grid'])}
    print('\n  【验证点 1】T=1 时的 spindle rate 随 N 的走向（论文说会先升后饱和）')
    print('     %-6s %s' % ('N', '   '.join('%.2f' % k for k in kg)))
    r1 = surf['rate'][:, len(surf['t_grid']) - 1]
    print('     %-6s %s' % ('rate', '   '.join('%5.1f' % r1[idx[k]] for k in kg)))
    sl = np.diff(r1)
    first_nonpos = next((k for k in range(len(sl)) if sl[k] <= 0), None)
    print('     首个斜率为零/负的位置：N = %s'
          % ('%.2f' % surf['n_grid'][first_nonpos] if first_nonpos is not None else '无（全程递增）'))

    print('\n  【验证点 2】跨阈值标准差（应为正，否则说明原子太少）')
    sd = np.nanstd(surf['rate'], axis=1)
    print('     %-6s %s' % ('sd', '   '.join('%5.1f' % sd[idx[k]] for k in kg)))

    print('\n  【验证点 3】纺锤时间占比（%）随 T 的变化，取 N=0.2')
    i20 = idx[0.2]
    tshow = [0.0, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0]
    ti = [int(np.argmin(np.abs(surf['t_grid'] - t))) for t in tshow]
    print('     %-6s %s' % ('T', '   '.join('%5.2f' % surf['t_grid'][k] for k in ti)))
    print('     %-6s %s' % ('frac', '   '.join('%5.2f' % (100 * surf['frac'][i20, k]) for k in ti)))

    sel = select_parameters(surf)
    return mp, surf, sel


if __name__ == '__main__':
    import sys
    a = sys.argv[1:]
    if a and a[0] == 'demo':
        _demo(int(a[1]) if len(a) > 1 else 1,
              float(a[2]) if len(a) > 2 else 300.0,
              int(a[3]) if len(a) > 3 else None)
    else:
        print(__doc__)
