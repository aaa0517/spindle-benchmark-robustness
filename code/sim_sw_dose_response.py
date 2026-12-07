# -*- coding: utf-8 -*-
"""sim_sw_dose_response.py —— 慢波密度剂量-反应扫描（把「相关」升级为「因果」）

## 要回答的问题
前一轮归因实验（`_diag_injection_attribution.py`）在**单段、单密度**上发现：
        A 纯背景 Spindler 72 → B1 加慢波 0 → B2 只加纺锤 78 → B3 两者 41
故判定「慢波是抑制源」。但那只是**两个点**的比较，属于相关证据。
本脚本沿密度轴扫四档，检验剂量-反应（dose-response）：
        若误报率随慢波密度**单调下降**、且真纺锤 recall 随密度**单调下降**，
        则「慢波 → 抬高自适应阈值 → 双向压制」这条机制才站得住。

## 设计（唯一变量原则）
固定不动：同一段真实背景（patient1, t0=16671.5, 1800 s, CZ-A1）、
          同一批注入纺锤（truth.json 的 55 个真实参数，位置/幅度/频率全不改）、
          四臂参数与匹配口径（重叠 ≥20%、一对一贪心，同 `run_sim_eval.match`）。
唯一变化：慢波密度 ∈ {0, 0.25×, 0.5×, 1×}。

## ⭐ 嵌套子集稀疏化
1× 的慢波序列按原始 `build_trial` 几何连续铺满 20–1780 s（周期 0.9–1.4 s，A 40–110 μV）。
降密度**不重新抽样**，而是按 `i % step == 0` 取子集：
        0.25× ⊂ 0.5× ⊂ 1×（严格包含）
→ 任何跨密度的差异只能归因于**密度**，不可能来自「换了一批慢波、位置恰好不同」。
   若改成独立重采样，密度与相位会混杂，剂量-反应曲线就无法解释。

## 2×4 网格
行：是否注入纺锤（absent / present）—— 分开才能把「背景误报」与「真纺锤漏检」两个方向拆开；
列：慢波密度四档。共 8 条件 × 4 臂 = 32 次检测。

## 输出
  03_结果表与图表/SIM_慢波剂量反应_逐条件.csv   每个条件×每臂一行
  03_结果表与图表/SIM_慢波剂量反应_汇总.json    含 slow_power 等客观强度量

用法：
    python sim_sw_dose_response.py                # 全跑
    python sim_sw_dose_response.py --smoke        # 只 YASA/OSPN × 密度 0/1，计时用
    python sim_sw_dose_response.py --arms B2_Spindler
"""
import os
import sys
import json
import time
import argparse

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)

import edf_lib as E          # noqa: E402
import preprocess as PP      # noqa: E402
import sim_detectors as SD   # noqa: E402
import sim_generator as G    # noqa: E402
from run_sim_eval import match, MIN_OVERLAP   # noqa: E402  复用同一匹配口径

SIMD = os.path.join(WORK, '03_输出结果', '02_完整性清单', 'sim_edf')
PDIR = os.path.join(WORK, '01_数据集', 'dreams', 'extracted', 'patients')
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
REC, T0, T1 = 'patient1', 16671.5, 18471.5
TRUTH = os.path.join(SIMD, 'sim_patient1_2003-10-26_t16671_truth.json')

# 与 build_trial 完全一致的慢波铺设区间
SW_LO, SW_HI = 20.0, 1780.0
SEED = 20261105
DENSITIES = [0.0, 0.25, 0.5, 1.0]
ARMS_ALL = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']


# ── 数据与信号 ─────────────────────────────────────────────
def load_bg():
    """取真实 N2 背景段，走与全项目一致的前两代预处理（100 Hz, 0.3–35 Hz, 50 Hz 陷波）。"""
    p = os.path.join(PDIR, REC + '.edf')
    h = E.read_header(p)
    sig, fsl = E.read_signals(p, h)
    ch = next(c for c in h['labels'] if 'CZ' in c.upper())
    j = h['labels'].index(ch)
    phys = E.digital_to_physical(sig[ch], h['phys_mins'][j], h['phys_maxs'][j],
                                 h['dig_mins'][j], h['dig_maxs'][j])
    x, fs = PP.preprocess(np.asarray(phys, dtype='float64'), float(fsl[j]))
    a, b = int(round(T0 * fs)), int(round(T1 * fs))
    return np.asarray(x[a:b], dtype='float64'), float(fs)


def build_slow_series(t_lo, t_hi, seed=SEED):
    """复刻 `sim_generator.build_trial` 的慢波铺设（连续无缝，t += d）。

    ⚠️ 必须**逐行对齐**原生成器的抽样顺序，否则 1× 档就不是真正的「原仿真条件」，
       剂量-反应的 1× 端点也就无法与已发表的仿真臂结果对上。
    """
    rng = np.random.default_rng(seed)
    so_period = rng.uniform(0.9, 1.4)
    t = t_lo
    evs = []
    while t < t_hi:
        d = so_period * rng.uniform(0.92, 1.08)
        evs.append(G.slow_osc(t, d, A_so=rng.uniform(40, 110),
                              f_so=1.0 / so_period,
                              phi_so=rng.uniform(0, 2 * np.pi)))
        t += d
    return evs


def thin_nested(evs, frac):
    """嵌套子集稀疏化：0.25× ⊂ 0.5× ⊂ 1×（i % step == 0）。

    ⚠️ 不能写成 `rng.choice` 独立抽样 —— 那样每档位置都变，
       「密度效应」与「相位效应」会完全混杂，曲线不可解释。
    """
    if frac >= 1.0:
        return list(evs)
    if frac <= 0.0:
        return []
    step = int(round(1.0 / frac))
    if abs(step * frac - 1.0) > 1e-6:
        raise ValueError('密度必须能写成 1/整数：%s' % frac)
    return [e for i, e in enumerate(evs) if i % step == 0]


def make_spindles():
    """取 truth.json 里的注入纺锤（kind=='spindle'），参数原封不动复用。"""
    d = json.load(open(TRUTH, encoding='utf-8'))
    evs = d if isinstance(d, list) else d.get('events', [])
    out = []
    for e in evs:
        if e.get('kind') != 'spindle':
            continue
        out.append(G.spindle(float(e['start']), float(e['dur']),
                             A=float(e['A']), f0=float(e['f0']),
                             beta=float(e.get('beta', 1.2)),
                             sigma=float(e.get('sigma', e['dur'] / 2)),
                             phi=float(e.get('phi', 0))))
    return out


# ── 客观强度量 ─────────────────────────────────────────────
def band_frac(x, fs, lo, hi, ref=(0.3, 35.0)):
    """频带功率占比 —— 用来量化「慢波到底把信号变成了什么样」，
    比「注入个数」更本质：自适应阈值检测器看的是功率/方差，不是事件计数。

    ⚠️ 占比指标在 1/f 信号上**辨别力很弱**：0.5–2 Hz 本来就占 0.3–35 Hz 的大部分功率，
       实测纯背景已到 0.60，加满慢波才 0.94，五倍的密度变化只换来 0.34 的位移。
       故必须**同时报绝对功率**（见 `band_pow`），占比只能当辅助。
    """
    from scipy.signal import welch
    f, p = welch(np.asarray(x, dtype='float64'), fs=fs, nperseg=int(4 * fs))
    m = (f >= lo) & (f <= hi)
    mr = (f >= ref[0]) & (f <= ref[1])
    return float(p[m].sum() / max(p[mr].sum(), 1e-30))


def band_pow(x, fs, lo, hi):
    """频带绝对功率（μV²，对频率积分）。尺度敏感的客观剂量量。"""
    from scipy.signal import welch
    f, p = welch(np.asarray(x, dtype='float64'), fs=fs, nperseg=int(4 * fs))
    m = (f >= lo) & (f <= hi)
    df = float(f[1] - f[0]) if len(f) > 1 else 1.0
    return float(p[m].sum() * df)


def sig_stats(x, fs=100.0):
    from scipy.stats import kurtosis, skew
    return dict(rms=float(np.sqrt(np.mean(x ** 2))),
                ptp=float(np.percentile(x, 99.5) - np.percentile(x, 0.5)),
                kurt=float(kurtosis(x)),
                skew=float(skew(x)),
                sw_frac=band_frac(x, fs, 0.5, 2.0),        # 慢波/δ 带占比
                sw_pow=band_pow(x, fs, 0.5, 2.0),          # ⭐ 慢波带绝对功率 μV²
                sa_pow=band_pow(x, fs, 11.0, 16.0),        # 纺锤带绝对功率 μV²
                sigma_frac=band_frac(x, fs, 11.0, 16.0))   # 纺锤带占比


# ── 单条件评测 ─────────────────────────────────────────────
def eval_cond(x, fs, ref, arm):
    """返回该条件该臂的计数指标。ref 为空表示纯背景条件（无纺锤）。"""
    t0 = time.time()
    det = SD.run(arm, x, fs)
    dt = time.time() - t0
    n_det = int(len(det))
    if len(ref) == 0:
        return dict(n_det=n_det, n_tp=0, n_fp=n_det, n_ref=0,
                    prec=np.nan, rec=np.nan, f1=np.nan, sec=dt), det
    pairs = match(det, ref, fs, MIN_OVERLAP)
    n_tp = len(pairs)
    n_fp = n_det - n_tp
    n_fn = len(ref) - n_tp
    prec = n_tp / n_det if n_det else 0.0
    rec = n_tp / len(ref) if len(ref) else np.nan
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return dict(n_det=n_det, n_tp=n_tp, n_fp=n_fp, n_ref=len(ref),
                prec=prec, rec=rec, f1=f1, sec=dt), det


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='*', default=None)
    ap.add_argument('--smoke', action='store_true', help='只跑 YASA/OSPN、密度 0 与 1，计时')
    args = ap.parse_args()

    args.arms_explicit = args.arms is not None
    arms = ARMS_ALL if args.arms is None else args.arms
    dens = DENSITIES
    if args.smoke:
        # ⚠️ smoke 只负责「缩网格」，**不能覆盖用户显式指定的 --arms**。
        #    初版无条件 `arms = ['B1_YASA','B5_OSPN']`，导致
        #    `--smoke --arms B2_Spindler B4_SUMO` 静默跑成 YASA/OSPN，
        #    两次输出逐字相同 —— 这类静默替换会让人以为测了 Spindler 其实没测。
        if not args.arms_explicit:
            arms = ['B1_YASA', 'B5_OSPN']
        dens = [0.0, 1.0]

    print('检测臂可用性：')
    for k, v in SD.available().items():
        print('  %-14s %s' % (k, 'OK' if v is True else v))
    print()

    bg, fs = load_bg()
    dur = len(bg) / fs
    print('背景 %s  t=%.1f–%.1f s  时长 %.0f s  fs=%.0f Hz  通道 CZ-A1'
          % (REC, T0, T1, dur, fs))

    slow_all = build_slow_series(SW_LO, SW_HI, SEED)
    sp = make_spindles()
    print('慢波母集 %d 个（20–1780 s 连续铺设）；注入纺锤 %d 个（truth.json 原参数）'
          % (len(slow_all), len(sp)))
    print('=' * 96)

    rows = []
    meta = dict(rec=REC, t0=T0, t1=T1, dur_s=dur, fs=fs,
                n_slow_full=len(slow_all), n_spindle=len(sp),
                min_overlap=MIN_OVERLAP, seed=SEED, sw_range=[SW_LO, SW_HI])

    for dens in dens:
        sw = thin_nested(slow_all, dens)
        sw_wave = G.render(sw, fs, dur)[0] if sw else np.zeros_like(bg)
        sp_wave = G.render(sp, fs, dur)[0]

        # 两行：纯背景 / 背景+纺锤。纺锤波在四档密度间**完全相同**，故 recall 的
        # 任何跨档变化只能来自慢波，不可能是「纺锤换了」。
        for has_sp, tag in [(False, 'bg'), (True, 'bg+sp')]:
            x = bg + sw_wave + (sp_wave if has_sp else 0.0)
            st = sig_stats(x, fs)
            ref = np.array([[e['start'], e['end']] for e in sp], dtype='float64') \
                if has_sp else np.zeros((0, 2))
            rate = len(sw) / ((SW_HI - SW_LO) / 60.0) if sw else 0.0
            print('\n[密度 %.2f× | %s] 慢波 %4d 个 = %4.1f 个/min  RMS %6.2f μV  '
                  'p99.5 %6.1f  慢波带功率 %8.1f μV²  纺锤带功率 %6.2f μV²'
                  % (dens, tag, len(sw), rate, st['rms'], st['ptp'],
                     st['sw_pow'], st['sa_pow']))
            for arm in arms:
                m, det = eval_cond(x, fs, ref, arm)
                m.update(dict(density=dens, cond=tag, arm=arm, n_slow=len(sw),
                              sw_per_min=rate, **st))
                rows.append(m)
                if has_sp:
                    print('   %-14s n_det=%4d  TP=%3d  FP=%4d  rec=%.3f  prec=%.3f  '
                          'F1=%.3f  (%.1fs)'
                          % (arm, m['n_det'], m['n_tp'], m['n_fp'], m['rec'],
                             m['prec'], m['f1'], m['sec']))
                else:
                    print('   %-14s n_det=%4d  背景误报 %6.1f /h  (%.1fs)'
                          % (arm, m['n_det'], m['n_det'] / (dur / 3600.0), m['sec']))

    # ── 附加对照：整体尺度放大（x → k·x）──────────────────────────────
    # 目的：把「慢波」与「单纯幅度变大」区分开。
    # 若抑制只是幅度增益引起，则放大同样倍数应产生同样的压制；
    # 若放大后结果几乎不动（自适应阈值检测器按自身 σ 定阈 → 尺度不变），
    # 而密度扫描大动 → 抑制来自**谱结构**（功率被搬到 0.5–2 Hz），不是幅度。
    # 这是把「慢波」从「信噪比变差」这个更笼统的解释里摘出来的关键一步。
    if not args.smoke:
        sp_wave = G.render(sp, fs, dur)[0]
        for k in [1.0, 2.0, 4.0]:
            for has_sp, base in [(False, 'bg'), (True, 'bg+sp')]:
                x = (bg + (sp_wave if has_sp else 0.0)) * k
                st = sig_stats(x, fs)
                tag = '%s@x%g' % (base, k)
                ref = np.array([[e['start'], e['end']] for e in sp], dtype='float64') \
                    if has_sp else np.zeros((0, 2))
                print('\n[尺度对照 %s] RMS %6.2f μV  慢波带功率 %8.1f μV²  纺锤带功率 %6.2f μV²'
                      % (tag, st['rms'], st['sw_pow'], st['sa_pow']))
                for arm in arms:
                    m, det = eval_cond(x, fs, ref, arm)
                    m.update(dict(density=np.nan, cond=tag, arm=arm, n_slow=0,
                                  sw_per_min=0.0, **st))
                    rows.append(m)
                    if has_sp:
                        print('   %-14s n_det=%4d  TP=%3d  rec=%.3f  prec=%.3f  F1=%.3f'
                              % (arm, m['n_det'], m['n_tp'], m['rec'], m['prec'], m['f1']))
                    else:
                        print('   %-14s n_det=%4d  背景误报 %6.1f /h'
                              % (arm, m['n_det'], m['n_det'] / (dur / 3600.0)))

    df = pd.DataFrame(rows)
    df['fa_per_h'] = np.where(df['cond'].str.startswith('bg') & (df['n_ref'] == 0),
                              df['n_det'] / (dur / 3600.0), np.nan)
    os.makedirs(RES, exist_ok=True)
    suffix = '_smoke' if args.smoke else ''
    pc = os.path.join(RES, 'SIM_慢波剂量反应_逐条件%s.csv' % suffix)
    df.to_csv(pc, index=False, encoding='utf-8-sig')
    pj = os.path.join(RES, 'SIM_慢波剂量反应_汇总%s.json' % suffix)
    json.dump(dict(meta=meta, rows=rows), open(pj, 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)

    print('\n' + '=' * 96)
    print('结果 -> %s' % pc)
    print('     -> %s' % pj)


if __name__ == '__main__':
    main()
