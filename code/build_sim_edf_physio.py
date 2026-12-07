# -*- coding: utf-8 -*-
"""build_sim_edf_physio.py —— 生理版仿真臂：只把慢波改到生理水平，其余一字不动

## 动机
剂量-反应与 2×2 析因已证明：仿真臂 SUMO 位移的根因是生成器连续铺满的慢波
（46.9 个/min，真实 N2 仅 0.7 个/min；幅度均值 75 μV，真实 44.8 μV）。
本脚本按已标定的生理参数重建仿真 EDF，与原版并存：

    原版 `sim_edf`          → 保留，作为「慢波主导背景」的敏感性分析
    新版 `sim_edf_physio`   → 主分析（生理背景）

## ⭐ 可比性原则（本脚本的全部设计都服从这一条）
**唯一变量必须是慢波。** 故：
· 纺锤 / K 复合波**从原版 truth.json 原样重建**（位置、时长、幅度、f0、beta、
  sigma 全部取自原版），不重新抽样 —— 若重新跑 `build_trial`，慢波数量一变，
  rng 消耗顺序就错位，纺锤集合整体改变，两版就不可比了。
· ⚠️ 唯一的不可控差异：`EVENT_FIELDS` 不含 `phi`，原相位未存入 truth，
  故重建时 phi=0。纺锤是幅度调制信号，相位只决定波形起点，对包络与频谱无影响。
· 背景段、预处理、通道、叠加方式、写 EDF 的参数全部沿用原版。

## 生理参数（由 `sim_physio_2x2_probe.py` 标定）
· 密度 0.7 个/min → 1800 s 内约 21 个（原版 1375 个）
· 幅度 U(24, 66) μV（= 原版 U(40,110) × 0.6，均值 45 μV ≈ 真实 44.8）
· 周期仍 U(0.9, 1.4) s，随机位置、互不重叠

## ⚠️ 已知局限（必须写进论文）
原版有 50% 纺锤与慢波 up-state 耦合；生理版慢波只有 21 个，无法承载原耦合结构。
故**生理版不得用于评价纺锤-慢波耦合相关指标**，只用于评价检测器的整体表现。
"""
import os
import io
import sys
import json
import shutil

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
LOGD = os.path.join(HERE, '_运行日志')
PDIR = os.path.join(WORK, '01_数据集', 'dreams', 'extracted', 'patients')
BASE = os.path.join(WORK, '03_输出结果', '02_完整性清单')
SRC = os.path.join(BASE, 'sim_edf')
OUT = os.path.join(BASE, 'sim_edf_physio')

sys.path.insert(0, HERE)
import edf_lib as E           # noqa: E402
import preprocess as PP       # noqa: E402
import sim_generator as SG    # noqa: E402
import edf_writer as EW       # noqa: E402

CH = 'CZ-A1'
SEED = 20261010
# 生理参数（标定值，勿随意改；改动须同步报告）
SW_PER_MIN = 0.7
SW_AMP = (24.0, 66.0)


def read_bg(rec, t0, t1):
    p = os.path.join(PDIR, rec + '.edf')
    h = E.read_header(p)
    j = h['labels'].index(CH)
    sig, fs_list = E.read_signals(p, h)
    fs_raw = float(fs_list[j])
    phys = E.digital_to_physical(sig[CH], h['phys_mins'][j], h['phys_maxs'][j],
                                 h['dig_mins'][j], h['dig_maxs'][j])
    x, fs = PP.preprocess(np.asarray(phys, dtype='float64'), fs_raw)
    a = max(0, int(round(t0 * fs)))
    b = max(a + 1, min(len(x), int(round(t1 * fs))))
    return x[a:b], fs


def rebuild(e):
    """按原版 truth 的参数重建非慢波事件（不含慢波，慢波另行按生理重铺）。"""
    k = e['kind']
    if k == 'spindle':
        return SG.spindle(e['start'], e['dur'], A=e['A'], f0=e['f0'],
                          beta=e['beta'], sigma=e['sigma'])
    if k == 'qps_spindle':
        return SG.qps_spindle(e['start'], e['dur'], A=e['A'], f0=e['f0'],
                              beta=e['beta'], asym=e.get('asym', 0.0))
    if k == 'k_complex':
        return SG.k_complex(e['start'], A=e['A'], dur=e['dur'])
    return None


def make_physio_slow(dur, rng, t_lo=20.0, t_hi=None):
    """按生理密度随机铺慢波，互不重叠。

    ⚠️ 与生成器的原逻辑（连续无缝铺满）相反：这里是**稀疏随机**。
       真实慢波本来就是事件性的，不是连续振荡。
    """
    t_hi = dur - 20.0 if t_hi is None else t_hi
    n = max(1, int(round(SW_PER_MIN * (t_hi - t_lo) / 60.0)))
    evs, guard = [], 0
    while len(evs) < n and guard < n * 200:
        guard += 1
        per = rng.uniform(0.9, 1.4)
        d = per * rng.uniform(0.92, 1.08)
        t0 = float(rng.uniform(t_lo, t_hi - d))
        if any(not (t0 + d < e['start'] or t0 > e['start'] + e['dur']) for e in evs):
            continue
        evs.append(SG.slow_osc(t0, d, A_so=float(rng.uniform(*SW_AMP)),
                               f_so=1.0 / per,
                               phi_so=float(rng.uniform(0, 2 * np.pi))))
    evs.sort(key=lambda z: z['start'])
    return evs


def main():
    man_src = json.load(io.open(os.path.join(SRC, 'manifest.json'), encoding='utf-8'))
    os.makedirs(OUT, exist_ok=True)
    manifest = []

    for k, m in enumerate(man_src, 1):
        f_ = m['file']
        rec, t0, t1 = m['rec'], float(m['t0']), float(m['t1'])
        old = json.load(io.open(os.path.join(SRC, f_.replace('.edf', '_truth.json')),
                                encoding='utf-8'))
        try:
            bg, fs = read_bg(rec, t0, t1)
        except Exception as e:
            print('  [%d/%d] %-11s 读背景失败：%s' % (k, len(man_src), rec, str(e)[:50]))
            continue
        dur = len(bg) / fs

        keep = [rebuild(e) for e in old['events'] if e['kind'] != 'slow_osc']
        keep = [x for x in keep if x is not None]
        r = np.random.default_rng(SEED + 1000 * k)
        slow = make_physio_slow(dur, r)
        evs = keep + slow

        syn, n_syn, truth = SG.render(evs, fs, dur)
        mixed = np.clip(bg + syn, -500.0, 500.0)

        SPINDLE_KINDS = ('spindle', 'qps_spindle')
        mask = np.zeros(len(mixed), dtype=np.uint8)
        for e in truth:
            if e['kind'] not in SPINDLE_KINDS:
                continue
            i0 = int(round(e['true_start'] * fs))
            i1 = int(round(e['true_end'] * fs))
            mask[i0:i1] = 1
        assert mask.sum() > 0, '真值掩码全为 0'
        old_mask = np.load(os.path.join(SRC, f_.replace('.edf', '_mask.npy')))
        # ⭐ 纺锤掩码必须与原版**完全一致** —— 这是「唯一变量是慢波」的硬校验。
        #    若此处失败，说明 rebuilt 事件没对上，两版不可比，必须停。
        if mask.shape != old_mask.shape or not np.array_equal(mask, old_mask):
            raise SystemExit('纺锤掩码与原版不一致（%s），可比性被破坏，停止'
                             % f_)

        name = 'simp_%s_%s_t%d.edf' % (rec, m['date'], int(t0))
        path = os.path.join(OUT, name)
        EW.write_edf(path, {'CZ-A1': mixed}, fs, phys_range=(-500.0, 500.0),
                     patient_id='SIMPHY_%s' % rec)
        with io.open(os.path.join(OUT, name.replace('.edf', '_truth.json')), 'w',
                     encoding='utf-8') as f:
            json.dump(dict(seg=dict(rec=rec, date=m['date'], t0=t0, t1=t1, fs=fs,
                                    dur_s=dur),
                           seed=SEED + 1000 * k, model='physio',
                           events=truth, n_events=len(truth),
                           n_spindle=int(mask.sum()),
                           mask_density=float(mask.mean()),
                           slow_mode='physio', sw_per_min=SW_PER_MIN,
                           sw_amp=list(SW_AMP)),
                      f, ensure_ascii=False, indent=1)
        np.save(os.path.join(OUT, name.replace('.edf', '_mask.npy')), mask)

        spi = [e for e in truth if e['kind'] in SPINDLE_KINDS]
        manifest.append(dict(file=name, model='physio', rec=rec, date=m['date'],
                             t0=int(t0), t1=int(t1), fs=fs, dur_s=round(dur, 1),
                             bg_peak=round(float(np.abs(bg).max()), 1),
                             n_events=len(truth), n_spindle=len(spi),
                             n_slow=sum(1 for e in truth if e['kind'] == 'slow_osc'),
                             n_kcomp=sum(1 for e in truth if e['kind'] == 'k_complex'),
                             mix_peak=round(float(np.abs(mixed).max()), 1),
                             rms=round(float(np.sqrt(np.mean(mixed ** 2))), 2)))
        print('  [%d/%d] %-11s t=%-6d %5.0fs  bg峰%5.1f → 混合峰%5.1f  RMS %5.2f  '
              '事件%3d（纺锤%2d/慢振%2d/K复合%2d）'
              % (k, len(man_src), rec, int(t0), dur, float(np.abs(bg).max()),
                 float(np.abs(mixed).max()), manifest[-1]['rms'],
                 len(truth), len(spi), manifest[-1]['n_slow'],
                 manifest[-1]['n_kcomp']))

    with io.open(os.path.join(OUT, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print('\n共写出 %d 个 EDF -> %s' % (len(manifest), OUT))
    print('纺锤总数 = %d（应与原版相同）' % sum(m['n_spindle'] for m in manifest))


if __name__ == '__main__':
    main()
