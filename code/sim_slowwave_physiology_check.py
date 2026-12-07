# -*- coding: utf-8 -*-
"""sim_slowwave_physiology_check.py —— 核对生成器注入的慢波密度是否有生理依据

## 为什么必须做
生成器 `sim_generator.build_trial` 在 20–1780 s 内**连续无缝**铺满慢振荡
（周期 0.9–1.4 s，幅度 40–110 μV），实测约 **47 个/min**。
剂量-反应已证明这些慢波是仿真臂排序反转的直接原因。

但「机制查清」与「机制合理」是两件事：
  · 若真实 N2 背景本来就有同量级、同密度的慢波 → 生成器没错，抑制是真实条件的必然结果；
  · 若真实 N2 远没有这么多 → 生成器在建模「纺锤-慢波耦合」时**无意中把 N2 变成了 N3**，
    那仿真臂的排序不能外推到真实数据，这是**生成器设计缺陷**而不是生理现象。
后者会让第 5 章的结论从「仿真评测需披露干扰事件」升级为
「本文所用生成器存在背景污染，仿真臂结论须重估」——性质完全不同，必须查清。

## 判据（与生成器同口径，不另设宽松阈值）
把真实背景带通到 0.5–2 Hz（覆盖生成器的 1/1.4–1/0.9 Hz = 0.71–1.11 Hz），
找 |x| 的局部峰，峰间至少 0.5 s，峰值幅度 ≥ 40 μV（生成器慢波幅度下界）记一次。
同时报 ≥ 70 μV（生成器幅度中位量级）的更严口径。

⚠️ 这是**代理判据**：真实慢波没有唯一公认的事件定义，
   故结论必须落在「量级差多少倍」上，不能抠小数点。
"""
import os
import sys
import json

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)

import edf_lib as E           # noqa: E402
import preprocess as PP       # noqa: E402

SIMD = os.path.join(WORK, '03_输出结果', '02_完整性清单', 'sim_edf')
PDIR = os.path.join(WORK, '01_数据集', 'dreams', 'extracted', 'patients')
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')


def count_slow(x, fs, amp_thr=40.0, min_gap=0.5):
    """在 0.5–2 Hz 带通信号上数「大慢波」爆发。

    返回 (n_events, peaks_amp) —— 峰幅度数组用于报分布，避免只看计数。
    """
    from scipy.signal import butter, filtfilt, find_peaks
    b, a = butter(4, [0.5 / (fs / 2), 2.0 / (fs / 2)], btype='band')
    y = filtfilt(b, a, np.asarray(x, dtype='float64'))
    dist = int(round(min_gap * fs))
    idx, _ = find_peaks(np.abs(y), height=amp_thr, distance=dist)
    return len(idx), np.abs(y[idx]) if len(idx) else np.array([])


def load_seg(rec, t0, t1):
    """读一段真实背景，走与仿真臂一致的前两代预处理，返回 (x, fs, ch)。"""
    p = os.path.join(PDIR, rec + '.edf')
    h = E.read_header(p)
    sig, fsl = E.read_signals(p, h)
    ch = next(c for c in h['labels'] if 'CZ' in c.upper())
    j = h['labels'].index(ch)
    phys = E.digital_to_physical(sig[ch], h['phys_mins'][j], h['phys_maxs'][j],
                                 h['dig_mins'][j], h['dig_maxs'][j])
    x, fs = PP.preprocess(np.asarray(phys, dtype='float64'), float(fsl[j]))
    a, b = int(round(t0 * fs)), int(round(t1 * fs))
    return np.asarray(x[a:b], dtype='float64'), float(fs), ch


def main():
    man = json.load(open(os.path.join(SIMD, 'manifest.json'), encoding='utf-8'))
    rows = []
    for m in man:
        rec, t0, t1 = m['rec'], float(m['t0']), float(m['t1'])
        try:
            x, fs, ch = load_seg(rec, t0, t1)
        except Exception as e:
            print('跳过 %s t%.0f：%s' % (rec, t0, str(e)[:60]))
            continue
        dur_min = len(x) / fs / 60.0
        n40, amp40 = count_slow(x, fs, 40.0)
        n70, amp70 = count_slow(x, fs, 70.0)
        rms = float(np.sqrt(np.mean(x ** 2)))
        rows.append(dict(rec=rec, t0=t0, t1=t1, ch=ch, dur_min=dur_min,
                         rms_uV=rms,
                         n_sw40=n40, sw40_per_min=n40 / dur_min,
                         n_sw70=n70, sw70_per_min=n70 / dur_min,
                         amp40_med=float(np.median(amp40)) if len(amp40) else np.nan,
                         amp40_p90=float(np.percentile(amp40, 90)) if len(amp40) else np.nan))
        print('%-9s t%6.0f  %5.1f min  RMS %5.2f μV  ≥40μV %3d (%.1f/min)  ≥70μV %3d (%.1f/min)'
              % (rec, t0, dur_min, rms, n40, n40 / dur_min, n70, n70 / dur_min))

    df = pd.DataFrame(rows)
    # 池化率 = 总事件数 / 总时长（不是各段率的平均，避免短段被过度加权）
    pool = df['n_sw40'].sum() / df['dur_min'].sum()
    pool70 = df['n_sw70'].sum() / df['dur_min'].sum()

    # ⚠️ 注入密度必须从剂量实验的产物 CSV 现取，不许手抄常量 ——
    #    手抄的 47 与本实验实际铺的个数会因随机流不同而漂移。
    inj = np.nan
    pcsv = os.path.join(RES, 'SIM_慢波剂量反应_逐条件.csv')
    if os.path.exists(pcsv):
        d = pd.read_csv(pcsv, encoding='utf-8-sig')
        d = d[(d['cond'] == 'bg') & (d['density'] == 1.0)]
        if len(d):
            inj = float(d['sw_per_min'].iloc[0])
    if not np.isfinite(inj):
        inj = 47.0
        print('⚠️ 未找到剂量实验产物，注入密度回退为默认 47/min')

    print('\n' + '=' * 78)
    print('真实 N2 背景池化：≥40 μV 慢波 %.1f 个/min；≥70 μV 慢波 %.1f 个/min'
          % (pool, pool70))
    print('生成器注入：约 %.1f 个/min（周期 0.9–1.4 s，幅度 40–110 μV，连续无缝）' % inj)
    print('比值：%.1f 倍（≥40 μV 口径）；%.1f 倍（≥70 μV 严口径）'
          % (inj / max(pool, 1e-9), inj / max(pool70, 1e-9)))
    print('=' * 78)

    p = os.path.join(RES, 'SIM_真实慢波密度核对.csv')
    df.to_csv(p, index=False, encoding='utf-8-sig')
    json.dump(dict(rows=rows, pool_sw40_per_min=float(pool),
                   pool_sw70_per_min=float(pool70),
                   inject_per_min=float(inj),
                   ratio40=float(inj / max(pool, 1e-9)),
                   ratio70=float(inj / max(pool70, 1e-9))),
              open(os.path.join(RES, 'SIM_真实慢波密度核对.json'), 'w',
                   encoding='utf-8'), ensure_ascii=False, indent=1)
    print('\n结果 -> %s' % p)


if __name__ == '__main__':
    main()
