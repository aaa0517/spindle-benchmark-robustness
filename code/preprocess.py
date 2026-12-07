# -*- coding: utf-8 -*-
"""统一预处理模块 —— A1–A6 / B1–B3 九个分析臂**共用**，谁都不许自己再处理一遍。

为什么必须有这个文件
--------------------
`load_archive.py` 只负责「还原物理量 + 切 epoch」，**不做任何滤波**。
而 `算法实现/README_待填清单.md` 的硬约束要求：所有臂的输入必须是**同一份**预处理数据
（100 Hz / 0.3–35 Hz 带通 + 50 Hz 陷波 / 30 s epoch）。
把这段口径集中到一个文件，是为了防止退回「各写各的预处理」——那正是论文一要批评的领域现状。

统一口径（与 论文一_方法_2.2预处理 一致）
----------------------------------------
    采样率   100 Hz（不足则升采样到 100 Hz；Sleep-EDF 原生就是 100 Hz）
    带通     0.3–35 Hz，Butterworth 4 阶，SOS + 零相位 sosfiltfilt
    陷波     50 Hz，IIR 陷波，Q=30
    分段     30 s / epoch，无重叠
    裁剪     「首次入睡前 30 min ～ 末次醒来后 30 min」（= load_archive.collect_epochs(trim=True)）

⚠️ 两条诚实说明
--------------
1. **50 Hz 陷波在 35 Hz 低通之后其实是冗余的**：低通已经把 50 Hz 去掉了。
   保留它是为了严格对齐已定稿的方法章节口径；它不会改变结果，但**别以为它在起主要作用**。
   真正的工频抑制来自 0.3–35 Hz 那条带通。
2. **零相位滤波（filtfilt）不是因果系统**，离线分析可以这么用，但结果不能拿来论证在线/实时性能。
   论文里写清「离线零相位滤波」这一点，否则会被审稿人问。

用法
----
    python preprocess.py demo SC4001E0     # 打印一条记录处理前后的对比
    python preprocess.py check             # 全量跑一遍，确认所有记录都能处理
"""

import os
import sys

import numpy as np
from scipy.signal import butter, iirnotch, sosfiltfilt, filtfilt, resample_poly

import load_archive as LA

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
DATA = os.path.join(WORK, '01_数据集')
LOGDIR = os.path.join(HERE, '_运行日志')

# ── 统一口径常量（改这里就是改全项目的口径，不要在各臂脚本里另写）────────────
FS_TARGET = 100.0          # Hz
BAND = (0.3, 35.0)         # Hz
NOTCH = 50.0               # Hz（见上文说明：低通之后冗余）
NOTCH_Q = 30.0
ORDER = 4
EPOCH_SEC = 30.0
TRIM_PAD_EP = 60           # 30 min


def trim_bounds(codes, pad_ep=TRIM_PAD_EP):
    """裁剪区间，口径与 load_archive.collect_epochs(trim=True) 完全一致。

    返回 (a, b)：保留 epoch 索引 [a, b)。
    """
    codes = np.asarray(codes)
    sl = np.where((codes >= 1) & (codes <= 5))[0]     # 排除 W=0 / M=6 / ?=7
    if len(sl) == 0:
        return 0, len(codes)
    a = max(0, int(sl[0]) - pad_ep)
    b = min(len(codes), int(sl[-1]) + pad_ep + 1)
    return a, b


def resample_to(x, fs, fs_out=FS_TARGET):
    """按有理数重采样（抗混叠），返回 (x_out, fs_out)。fs 相同时原样返回。"""
    if abs(fs - fs_out) < 1e-9:
        return x, fs
    # 用 1000 为分母构造有理数比，避免浮点误差
    from fractions import Fraction
    fr = Fraction(fs_out / fs).limit_denominator(1000)
    y = resample_poly(x, fr.numerator, fr.denominator)
    # 实际输出采样率 = 输入 fs × 上/下采样比。
    # 【2026-10-03 修复】曾误写成 fs_out * up / down：
    #   50 Hz -> 报成 200 Hz、200 Hz -> 报成 50 Hz，时长跟着翻倍或减半。
    #   一直没暴露是因为 Sleep-EDF 原生 100 Hz，走的上面 fs == fs_out 的短路分支。
    #   DREAMS 纺锤库有 50 / 100 / 200 Hz 三种，一装载就暴露了。
    fs_real = float(fs * fr.numerator / fr.denominator)
    if abs(fs_real - fs_out) > 1e-6:
        raise ValueError('重采样比近似失败：目标 %.4f Hz，实得 %.4f Hz' % (fs_out, fs_real))
    return y, fs_real


def _notch(x, fs, freq=NOTCH, q=NOTCH_Q):
    if not freq or freq <= 0 or freq >= fs / 2.0:
        return x
    b, a = iirnotch(freq, q, fs=fs)
    return filtfilt(b, a, x)


def _bandpass(x, fs, lo=BAND[0], hi=BAND[1], order=ORDER):
    nyq = fs / 2.0
    hi_eff = min(hi, nyq * 0.99)
    if not (0 < lo < hi_eff):
        return x
    sos = butter(order, [lo, hi_eff], btype='band', fs=fs, output='sos')
    return sosfiltfilt(sos, x)


def preprocess(x, fs, notch=NOTCH, band=BAND, order=ORDER,
               fs_target=FS_TARGET, do_resample=True):
    """单通道：重采样 → 陷波 → 带通。返回 (x_out, fs_out)，dtype float32。

    输入必须是**物理量**（μV），不是 EDF 里的 int16 数字化值。
    """
    y = np.asarray(x, dtype='float64').ravel()
    fs_out = float(fs)
    if do_resample:
        y, fs_out = resample_to(y, fs_out, fs_target)
    y = _notch(y, fs_out, notch, NOTCH_Q)
    y = _bandpass(y, fs_out, band[0], band[1], order)
    return y.astype('float32'), fs_out


def preprocess_record(rec, ch, trim=True, do_resample=True, **kw):
    """对一条已 load 的记录做统一预处理。

    返回 dict：
        x        np.float32 一维数组，已滤波的 EEG（μV）
        fs       预处理后的采样率（预期 100.0）
        codes    与该段一一对应的分期 int8 编码（-1 表示未标注）
        stage    同上，字符形式
        i0,i1    该段在原记录 epoch 坐标里的起止（便于回溯）
    """
    codes = np.asarray(rec['stage_code'])
    i0, i1 = trim_bounds(codes) if trim else (0, len(codes))
    per = int(round(EPOCH_SEC * rec['fs'][ch]))
    s = rec['signals'][ch][i0 * per:i1 * per]
    x, fs = preprocess(s, rec['fs'][ch], do_resample=do_resample, **kw)
    return {'x': x, 'fs': fs,
            'codes': codes[i0:i1].copy(),
            'stage': np.asarray(rec['stage'])[i0:i1].copy(),
            'i0': i0, 'i1': i1}


def to_mne_raw(chans, fs, ch_names):
    """把预处理后的信号包成 mne Raw（**YASA 只接受 mne.io.BaseRaw，不吃 ndarray**）。

    chans  : (n_ch, n_samples) 物理量 μV
    mne 内部按 **Volt** 工作，这里显式换算，别让 YASA 收到「μV 当 V」的数据。
    """
    import mne
    data_v = np.atleast_2d(np.asarray(chans, dtype='float64')) * 1e-6
    info = mne.create_info(list(ch_names), float(fs), ch_types=['eeg'] * len(ch_names))
    return mne.io.RawArray(data_v, info, verbose='ERROR')


# ── 自检 ────────────────────────────────────────────────────────────────────
def _fmt_dist(codes):
    u, c = np.unique(codes, return_counts=True)
    n = len(codes)
    return '  '.join('%s %.1f%%' % (LA.CODE_STAGE.get(int(k), int(k)), 100.0 * v / n)
                     for k, v in zip(u, c) if k >= 0)


def _demo(rec_id='SC4001E0'):
    man = LA.load_manifest()
    if rec_id not in man:
        cand = [k for k in man if rec_id in k]
        if not cand:
            print('manifest 里找不到 %s' % rec_id)
            return
        rec_id = cand[0]
    e = man[rec_id]
    rec = LA.load(os.path.join(DATA, e['npz']))
    ch = 'EEG Fpz-Cz'

    codes = np.asarray(rec['stage_code'])
    a, b = trim_bounds(codes)
    L = []
    P = L.append
    P('记录 %s（%s）通道 %s' % (rec_id, e['subset'], ch))
    P('  原始 epoch 数 %d   裁剪区间 [%d, %d)  → 保留 %d 个 epoch（%.2f h）'
      % (len(codes), a, b, b - a, (b - a) * EPOCH_SEC / 3600))
    P('  裁剪前分期分布：%s' % _fmt_dist(codes))
    P('  裁剪后分期分布：%s' % _fmt_dist(codes[a:b]))

    r = preprocess_record(rec, ch)
    x = r['x']
    P('  预处理后：%d 点 @ %.1f Hz = %.2f h，dtype %s'
      % (x.size, r['fs'], x.size / r['fs'] / 3600, x.dtype))
    P('  幅度：RMS %.2f μV  范围 [%.1f, %.1f] μV' % (float(np.sqrt((x ** 2).mean())),
                                                     float(x.min()), float(x.max())))

    # 频带能量：验证 0.3–35 Hz 之外确实被压下去了
    raw = rec['signals'][ch][a * int(EPOCH_SEC * rec['fs'][ch]):b * int(EPOCH_SEC * rec['fs'][ch])]
    raw = np.asarray(raw, dtype='float64')
    for nm, arr in (('滤波前', raw), ('滤波后', x.astype('float64'))):
        f = np.fft.rfftfreq(arr.size, 1.0 / rec['fs'][ch])
        Pw = np.abs(np.fft.rfft(arr)) ** 2
        tot = Pw[1:].sum()
        def bandpow(lo, hi):
            m = (f >= lo) & (f < hi)
            return 100.0 * Pw[m].sum() / tot
        P('  %s能量占比：  <0.3Hz %5.2f%% | 0.3-35Hz %5.2f%% | >35Hz %5.2f%%'
          % (nm, bandpow(0, 0.3), bandpow(0.3, 35), bandpow(35, f[-1])))
    P('  （<0.3 Hz 与 >35 Hz 的占比应显著下降 —— 这就是「滤波真的生效了」的证据）')

    os.makedirs(LOGDIR, exist_ok=True)
    io_open = __import__('io').open
    io_open(os.path.join(LOGDIR, '_preprocess_demo.log'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('\n'.join(L))


def _check():
    """全量自检：每条记录都能预处理，且长度与 epoch 数对得上。"""
    man = LA.load_manifest()
    bad = []
    rows = []
    for i, (rid, e) in enumerate(sorted(man.items()), 1):
        try:
            rec = LA.load(os.path.join(DATA, e['npz']))
            r = preprocess_record(rec, 'EEG Fpz-Cz')
            n_ep = len(r['codes'])
            n_samp = int(round(n_ep * EPOCH_SEC * r['fs']))
            ok = abs(r['x'].size - n_samp) <= r['fs']
            rows.append((rid, e['subset'], n_ep, r['x'].size, r['fs'], ok))
            if not ok:
                bad.append((rid, n_ep, r['x'].size))
        except Exception as ex:
            bad.append((rid, 'ERR', repr(ex)[:120]))
        if i % 40 == 0:
            print('  ...已处理 %d/%d' % (i, len(man)))
    print('记录数 %d，异常 %d' % (len(rows), len(bad)))
    for b in bad[:20]:
        print('  ✗', b)
    fs_set = sorted(set(r[4] for r in rows))
    print('预处理后采样率集合：', fs_set)
    print('epoch 总数：%d（裁剪后）' % sum(r[2] for r in rows))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'demo':
        _demo(sys.argv[2] if len(sys.argv) > 2 else 'SC4001E0')
    elif len(sys.argv) > 1 and sys.argv[1] == 'check':
        _check()
    else:
        print(__doc__)
