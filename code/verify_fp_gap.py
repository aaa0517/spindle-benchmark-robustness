# -*- coding: utf-8 -*-
"""verify_fp_gap.py —— 决定性对照：Spindler 混合信号 fp=2 vs 纯背景 401 之谜

三组实验（同一 sim_detectors 模块、同一参数 N=0.13/T=0.2、同一背景段）：
  A) 混合信号 EDF（注入 55 事件）—— 预期复现 SIM_汇总.json 口径
  B) 纯背景（read_bg 现算，不写盘）—— 预期复现 bg_only 口径（~57/段）
  C) 纯背景写入 EDF 再读回 —— 排除 EDF 往返损失
"""
import os, sys, io
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import sim_detectors as SD
import edf_writer as EW
import build_sim_edf as BSE
import edf_lib as E

SIMD = os.path.join(WORK, '03_输出结果', '02_完整性清单', 'sim_edf')
ARM = 'B2_Spindler'
REC, T0, T1 = 'patient1', 16671.5, 18471.5
EDF_MIX = os.path.join(SIMD, 'sim_patient1_2003-10-26_t16671.edf')


def read_sim_edf(path):
    h = E.read_header(path)
    lab = h['labels'][0]          # read_signals 返回 dict，键 = label
    sig, fsl = E.read_signals(path, h)
    x = E.digital_to_physical(sig[lab], h['phys_mins'][0], h['phys_maxs'][0],
                              h['dig_mins'][0], h['dig_maxs'][0])
    return np.asarray(x, dtype='float64'), float(fsl[0])


def run(x, fs, tag):
    ev = SD.run(ARM, x, fs)
    dur = len(x) / fs
    durs = (ev[:, 1] - ev[:, 0]) if len(ev) else np.zeros(0)
    print('[%s] 检出 %d 个 | %.1f 个/小时 | 时长中位 %s s | 最短 %s 最长 %s' % (
        tag, len(ev), 3600.0 * len(ev) / dur,
        round(float(np.median(durs)), 3) if len(durs) else '-',
        round(float(durs.min()), 3) if len(durs) else '-',
        round(float(durs.max()), 3) if len(durs) else '-'))
    return ev


print('== A) 混合信号 EDF（注入 55 事件）==')
xm, fsm = read_sim_edf(EDF_MIX)
print('    信号 %.1f s @ %.0f Hz | 幅值 p2p %.1f uV | std %.2f' % (
    len(xm) / fsm, fsm, xm.max() - xm.min(), xm.std()))
ev_a = run(xm, fsm, 'A 混合')

print('\n== B) 纯背景（read_bg 现算）==')
xb, fsb = BSE.read_bg(REC, T0, T1)
print('    信号 %.1f s @ %.0f Hz | 幅值 p2p %.1f uV | std %.2f' % (
    len(xb) / fsb, fsb, xb.max() - xb.min(), xb.std()))
ev_b = run(xb, fsb, 'B 纯背景')

print('\n== C) 纯背景写入 EDF 再读回 ==')
tmp = os.path.join(HERE, '_运行日志', '_fpcheck_roundtrip.edf')
EW.write_edf(tmp, {'EEG': xb}, fsb)
xc, fsc = read_sim_edf(tmp)
print('    往返差异 max=%.4f uV' % float(np.max(np.abs(xc - xb))))
ev_c = run(xc, fsc, 'C 往返')

print('\n== D) 混合信号写入 EDF 前的内存数组（重建：bg+syn）==')
# 复现 build_sim_edf 的叠加：读 bg + 注入（同种子不可复现到逐点，但量级足够）
import sim_generator as SG
r = np.random.default_rng(1000 * 1)
evs = SG.build_trial(r, t_lim=(20.0, len(xb) / fsb - 20.0), n_target=55, model='gauss')
syn, n_syn, truth = SG.render(evs, fsb, len(xb) / fsb)
xd = xb + syn
ev_d = run(xd, fsb, 'D 内存混合')

print('\n== 汇总 ==')
print('A 混合EDF: %d | B 纯背景: %d | C 往返: %d | D 内存混合: %d' % (
    len(ev_a), len(ev_b), len(ev_c), len(ev_d)))
