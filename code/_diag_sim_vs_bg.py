# -*- coding: utf-8 -*-
"""诊断：为何仿真臂 Spindler 检出量远低于纯背景实验。

同一段真实背景（patient1 t=16671.5, 1800 s）：
  · 纯背景实验：Spindler 约 144/h（该段）→ 0.5 h 约 72 个
  · 参数化仿真臂：该文件 Spindler 总检出约 40 个（含约 40 个命中）

若两者信号一致，加了 55 个纺锤后检出数不应下降。
本脚本对比三者的信号特征与检出数：
  A. 原始背景（读 EDF → 统一预处理）
  B. sim EDF（读回 → 统一预处理）
  C. 纯背景实验读数（对 A 直接跑检测器）
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)

import edf_lib as E
import preprocess as PP
import sim_detectors as SD

SIMD = os.path.join(WORK, '03_输出结果', '02_完整性清单', 'sim_edf')
PDIR = os.path.join(WORK, '01_数据集', 'dreams', 'extracted', 'patients')

REC, T0, T1 = 'patient1', 16671.5, 18471.5
SIM_FILE = os.path.join(SIMD, 'sim_patient1_2003-10-26_t16671.edf')


def read_raw_bg(rec, t0, t1):
    p = os.path.join(PDIR, rec + '.edf')
    h = E.read_header(p)
    sig, fs_list = E.read_signals(p, h)
    ch = next(c for c in h['labels'] if 'CZ' in c.upper() or c.upper().startswith('CZ'))
    j = h['labels'].index(ch)
    phys = E.digital_to_physical(sig[ch], h['phys_mins'][j], h['phys_maxs'][j],
                                 h['dig_mins'][j], h['dig_maxs'][j])
    x, fs = PP.preprocess(np.asarray(phys, dtype='float64'), float(fs_list[j]))
    a = max(0, int(round(t0 * fs)))
    b = min(len(x), int(round(t1 * fs)))
    return x[a:b], fs, ch


def read_sim():
    h = E.read_header(SIM_FILE)
    sig, fs_list = E.read_signals(SIM_FILE, h)
    ch = [c for c in h['labels'] if 'Annotation' not in c][0]
    j = h['labels'].index(ch)
    phys = E.digital_to_physical(sig[ch], h['phys_mins'][j], h['phys_maxs'][j],
                                 h['dig_mins'][j], h['dig_maxs'][j])
    x = np.asarray(phys, dtype='float64')
    fs = float(fs_list[j])
    # sim EDF 已是统一预处理后的 100 Hz，直接使用（与 run_sim_eval 一致）
    return x, fs, ch


def band_rms(x, fs, lo, hi):
    from scipy.signal import butter, filtfilt
    b, a = butter(4, [lo / (fs / 2), hi / (fs / 2)], btype='band')
    y = filtfilt(b, a, x)
    return float(np.sqrt(np.mean(y ** 2))), float(np.max(np.abs(y)))


def report(name, x, fs):
    rms_all = float(np.sqrt(np.mean(x ** 2)))
    s_rms, s_max = band_rms(x, fs, 11, 17)
    print('%-16s n=%d fs=%.0f  dur=%.1f s' % (name, len(x), fs, len(x) / fs))
    print('   全带 RMS %8.2f μV | 峰值 %8.1f μV' % (rms_all, float(np.max(np.abs(x)))))
    print('   11–17 Hz RMS %7.3f μV | 峰值 %7.2f μV   <= 纺锤带能量' % (s_rms, s_max))
    return rms_all, s_rms


def det_count(x, fs):
    out = {}
    for arm, cn in [('B2_Spindler', 'Spindler'), ('B4_SUMO', 'SUMO'), ('B1_YASA', 'YASA')]:
        try:
            det = SD.run(arm, x, fs)
            out[cn] = len(det)
        except Exception as e:
            out[cn] = 'ERR:%s' % str(e)[:30]
    return out


def main():
    print('=' * 74)
    print('诊断目标：同一段背景，纯背景实验 vs 仿真臂 的检出量差异')
    print('=' * 74)
    print()

    bg, fs_bg, ch = read_raw_bg(REC, T0, T1)
    print('[A] 原始背景（读 DREAMS EDF → 统一预处理）  通道: %s' % ch)
    rmsA, sigA = report('A 原始背景', bg, fs_bg)
    dA = det_count(bg, fs_bg)
    print('   检出数: %s' % dA)
    print()

    sim, fs_sim, ch_sim = read_sim()
    print('[B] 仿真 EDF（读回，不再预处理）  通道: %s' % ch_sim)
    rmsB, sigB = report('B 仿真EDF', sim, fs_sim)
    dB = det_count(sim, fs_sim)
    print('   检出数: %s' % dB)
    print()

    print('=' * 74)
    print('对比')
    print('=' * 74)
    print('  RMS 比值  B/A = %.3f' % (rmsB / rmsA if rmsA else 0))
    print('  纺锤带 RMS 比值 B/A = %.3f' % (sigB / sigA if sigA else 0))
    print('  检出比  Spindler B/A = %s' % (
        ('%.2f' % (dB['Spindler'] / dA['Spindler'])) if isinstance(dA['Spindler'], int) and dA['Spindler'] else 'n/a'))
    print()
    print('  若 B 的纺锤带 RMS 明显低于 A → 写 EDF 或重读环节丢失了高频/幅度')
    print('  若 B/A ≈ 1 而检出骤降 → 检测器输入口径不同（如二次预处理）')


if __name__ == '__main__':
    main()
