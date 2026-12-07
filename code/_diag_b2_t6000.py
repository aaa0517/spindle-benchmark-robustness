# -*- coding: utf-8 -*-
"""_diag_b2_t6000.py —— 查清 patient6/t6000 段 Spindler 基线 F1 仅 0.055 的原因

## 症状
2×2 多段实验里，patient6/t6000 的**无慢波基线**上 Spindler：
    n_det 与 TP 都极少（rec 0.051 / prec 0.059），而只要注入慢波（P1/P2，仅 26 个）
    就跳到 rec 0.864 / prec 0.85（F1 0.836–0.857）。
即「加噪声反而大幅变好」——这不合常理，必须先排除实验假象再谈结论。

## 三个候选解释（逐一排除）
H1 段本身有问题：该段背景在 11–17 Hz 有异常高功率，Spindler 的
   `A`（幅度阈值）是按段自适应估的，可能会被抬到很高 → 全部漏检。
H2 参考错位：truth.json 与该段背景不匹配（如 patient6 两段混了）。
H3 注入纺锤本身幅度偏低：纯背景条件下检测不到，靠慢波"抬上去"不成立。

判据：
· 量该段 11–17 Hz 绝对功率与 RMS，与 patient1/t16671 对比（H1）
· 量 59 个注入纺锤的幅度分布，与三段的参考比对（H3）
· 用该段**自己的**注入纺锤在干净背景上直接跑 Spindler，看 detect 的原始输出
  （若 n_det 极少 → H1 成立，属段特性；若 n_det 正常但匹配不上 → H2 成立）
"""
import os
import sys
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)

import sim_detectors as SD              # noqa: E402
import sim_generator as G               # noqa: E402
from run_sim_eval import match, MIN_OVERLAP  # noqa: E402
from sim_physio_2x2_multi import load_bg, make_spindles, truth_path, SEGS  # noqa: E402
from sim_sw_dose_response import sig_stats  # noqa: E402


def main():
    rows = []
    for si, (rec, t0, t1, rsw, note) in enumerate(SEGS):
        bg, fs, ch = load_bg(rec, t0, t1)
        dur = len(bg) / fs
        sp = make_spindles(truth_path(rec, t0))
        sp_wave = G.render(sp, fs, dur)[0]
        ref = np.array([[e['start'], e['end']] for e in sp], dtype='float64')
        amps = np.array([e['A'] for e in sp], dtype='float64')
        st = sig_stats(bg, fs)      # ⚠️ 只看**纯背景**，不含注入纺锤

        print('\n' + '=' * 88)
        print('%s t%d  %s  dur %.0f s  纺锤 %d 个' % (rec, int(t0), ch, dur, len(sp)))
        print('  纯背景：RMS %5.2f μV  ptp %.1f | 慢波带功率 %6.1f μV² | '
              '**纺锤带功率 %7.2f μV²**  占比 %.4f'
              % (st['rms'], st['ptp'], st['sw_pow'], st['sa_pow'], st['sigma_frac']))
        print('  注入纺锤幅度：均值 %.1f  中位 %.1f  P10 %.1f  P90 %.1f μV'
              % (amps.mean(), np.median(amps), np.percentile(amps, 10),
                 np.percentile(amps, 90)))

        for tag, x in [('纯背景', bg), ('背景+纺锤', bg + sp_wave)]:
            det = SD.run('B2_Spindler', x, fs)
            pairs = match(det, ref, fs, MIN_OVERLAP) if tag != '纯背景' else []
            nd = len(det)
            extra = ('  TP %d  prec %.3f  rec %.3f'
                     % (len(pairs), len(pairs) / nd if nd else 0,
                        len(pairs) / len(ref))) if tag != '纯背景' else ''
            # ⚠️ `SD.run` 返回的已是**秒**（detect_at 内部已 /fs），不要再除 fs。
            #    我初版写成 (e[1]-e[0])/fs → 时长全部除以 100，0.01 s 这种荒谬值就是它造成的。
            durs = [(e[1] - e[0]) for e in det] if nd else []
            print('  %-10s Spindler n_det=%4d%s' % (tag, nd, extra))
            if durs:
                print('             检出时长：中位 %.2f s（P10 %.2f / P90 %.2f）'
                      % (np.median(durs), np.percentile(durs, 10),
                         np.percentile(durs, 90)))
        rows.append(dict(rec=rec, t0=t0,
                         bg_rms=st['rms'], bg_sigma_pow=st['sa_pow'],
                         amp_mean=float(amps.mean()), amp_med=float(np.median(amps)),
                         n_sp=len(sp)))


if __name__ == '__main__':
    main()