# -*- coding: utf-8 -*-
"""sim_physio_2x2_multi.py —— 把 2×2 析因（密度 × 幅度）从 1 段扩到多段

## 为什么要扩
单段版本（`sim_physio_2x2_probe.py`，patient1/t16671）已给出：
    P2 双生理（密度 0.7/min、幅度均值 45 μV）下四臂 F1 回到基线（Δ ≤ 0.006），
    排序 SUMO > Spindler > OSPN > YASA = 真实臂同序。
但**只有 1 段**，审稿人会直接问「这是不是单段特例」。本脚本扩到 3 段，且**刻意挑出背景差异**：

| 段 | 真实慢波密度（≥40 μV） | 与 t16671 的差异 | 用途 |
|---|---|---|---|
| patient1 / t16671.5 | **0.20 /min**（最低） | — | 单段版本的同一段，作锚点 |
| patient6 / t6000.0  | **1.40 /min**（最高，7 倍） | 换受试者 + 换段 | 检验密度效应的稳健性 |
| patient6 / t16240.0 | **0.27 /min**（接近最低） | 换段不换人 | 把「受试者效应」与「段落效应」分开 |

选段依据来自 `SIM_真实慢波密度核对.csv` 的实测值，不是凭感觉。
⭐ t6000 与 t16240 是**同一受试者的不同段**：若两者结果一致，说明不是受试者特异；
   若 t6000（真实慢波多）与 t16671 差异更大，说明「真实慢波越多、注入慢波的相对污染越小」。

## 设计与单段版完全一致（唯一变量原则）
· 慢波位置共用：P1/P2 的慢波 = 1× 母集按 `i % 65 == 0` 取的**嵌套子集**
· 幅度共用：A_low = A_high × 0.6（75 × 0.6 = 45 μV ≈ 真实慢波均值 44.8 μV）
· 纺锤取自同目录 `truth.json` 原参数（位置/时长/幅度/f0/啁啾全不改）
· 每段独立铺慢波（seed 由段索引派生），但**同一段内五个条件共用同一批慢波位置**

## 输出
  03_结果表与图表/SIM_慢波2x2析因_多段.csv        段 × 条件 × 臂 逐行
  03_结果表与图表/SIM_慢波2x2析因_多段_汇总.json  含各段排序与ΔF1汇总

用法：
    python sim_physio_2x2_multi.py                       # 全部 3 段
    python sim_physio_2x2_multi.py --segs 0 2            # 只跑第 1、3 段
    python sim_physio_2x2_multi.py --arms B4_SUMO        # 计时用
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

import edf_lib as E                         # noqa: E402
import preprocess as PP                     # noqa: E402
import sim_detectors as SD                  # noqa: E402
import sim_generator as G                   # noqa: E402
from run_sim_eval import match, MIN_OVERLAP  # noqa: E402
from sim_sw_dose_response import (build_slow_series, sig_stats,  # noqa: E402
                                  SW_LO, SW_HI)

SIMD = os.path.join(WORK, '03_输出结果', '02_完整性清单', 'sim_edf')
PDIR = os.path.join(WORK, '01_数据集', 'dreams', 'extracted', 'patients')
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')

ARMS = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']
CN = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler', 'B4_SUMO': 'SUMO',
      'B5_OSPN': 'OpenSpindleNet'}
AMP_K = 0.6
D_LOW_STEP = 65      # 1375/65 ≈ 21 个 → 21/29.33 min = 0.72/min ≈ 真实 0.7/min

# (rec, t0, t1, 该段真实慢波密度 /min, 备注) —— 密度取自 SIM_真实慢波密度核对.csv 实测
SEGS = [
    ('patient1', 16671.5, 18471.5, 0.20, '最低密度段（单段版原锚点）'),
    ('patient6', 6000.0, 7800.0, 1.40, '最高密度段（换受试者）'),
    ('patient6', 16240.0, 18040.0, 0.27, '低密度段（同受试者不同段）'),
]


def load_bg(rec, t0, t1):
    """取真实 N2 背景段，走与全项目一致的前两代预处理（100 Hz, 0.3–35 Hz, 50 Hz 陷波）。

    ⚠️ 导联与 `build_sim_edf.py` 一致取 CZ-A1；若该文件无 CZ 则回退到含 CZ 的通道名。
    """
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


def truth_path(rec, t0):
    """按 build_sim_edf 的命名规则定位该段的 truth.json。

    ⚠️ 文件名用的是 **int(t0) 截断**，不是四舍五入：
       t0=16671.5 的文件名是 `_t16671_`，`round` 会给出 16672 → 找不到。
    """
    import glob
    pat = os.path.join(SIMD, 'sim_%s_*_t%d_truth.json' % (rec, int(t0)))
    hit = sorted(glob.glob(pat))
    if not hit:
        raise SystemExit('找不到 %s' % pat)
    return hit[0]


def make_spindles(tp):
    """取 truth.json 里的注入纺锤（kind=='spindle'），参数原封不动复用。"""
    d = json.load(open(tp, encoding='utf-8'))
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


def rescale(evs, k):
    """只缩放慢波幅度，位置/周期/相位保持不变。"""
    out = []
    for e in evs:
        out.append(G.slow_osc(e['start'], e['dur'], A_so=e['A'] * k,
                              f_so=e['f0'], phi_so=e.get('phi', 0.0)))
    return out


CONDS = ['0 无慢波（基线）', 'P1 密度生理/幅度原样', 'P2 密度生理/幅度生理',
         'P3 密度原样/幅度生理', 'D 密度原样/幅度原样（1×）']


def eval_seg(rec, t0, t1, real_sw, note, arms, si):
    bg, fs, ch = load_bg(rec, t0, t1)
    dur = len(bg) / fs
    sp = make_spindles(truth_path(rec, t0))
    sp_wave = G.render(sp, fs, dur)[0]
    ref = np.array([[e['start'], e['end']] for e in sp], dtype='float64')

    # ⚠️ 每段用不同 seed 铺慢波（与 build_sim_edf 的做法一致），
    #    但**同一段内五个条件共用同一批位置**——否则密度与相位会混杂。
    slow_all = build_slow_series(SW_LO, SW_HI, seed=20261105 + 1000 * si)
    slow_low = [e for i, e in enumerate(slow_all) if i % D_LOW_STEP == 0]
    mins = (SW_HI - SW_LO) / 60.0

    tag_seg = '%s t%d' % (rec, int(t0))
    print('\n' + '=' * 96)
    print('【%s】%s ｜ %s ｜ dur %.0f s ｜ 纺锤 %d 个'
          % (tag_seg, ch, note, dur, len(sp)))
    print('  慢波母集 %d（%.1f/min）｜ 稀疏子集 %d（%.2f/min）｜ 该段真实慢波密度 %.2f/min'
          % (len(slow_all), len(slow_all) / mins, len(slow_low),
             len(slow_low) / mins, real_sw))

    cond_sets = [
        (CONDS[0], []),
        (CONDS[1], rescale(slow_low, 1.0)),
        (CONDS[2], rescale(slow_low, AMP_K)),
        (CONDS[3], rescale(slow_all, AMP_K)),
        (CONDS[4], slow_all),
    ]

    rows = []
    # ⚠️⚠️ 硬校验：五个条件必须各自拿到**独立的 MP 缓存键**。
    #    2026-11-05 踩过：`_cache_tag` 旧版只哈希前 4096 个样本（41 s），
    #    patient6/t6000 首个注入纺锤在 45.7 s → `bg` 与 `bg+sp` 撞同一键，
    #    两条曲线逐字相同，基线 F1 假性 0.055，差点当成「段特性」解释。
    #    修复后仍在此断言，防止未来再退化。
    tags = {}
    for tag, sw in cond_sets:
        w = G.render(sw, fs, dur)[0] if sw else np.zeros_like(bg)
        tk = SD._cache_tag(bg + sp_wave + w)
        if tk in tags:
            raise AssertionError(
                'MP 缓存键碰撞：%r 与 %r 同为 %d（背景 %s t%d）。'
                '请检查 sim_detectors._cache_tag 是否又退化为前缀哈希。'
                % (tag, tags[tk], tk, rec, int(t0)))
        tags[tk] = tag

    for tag, sw in cond_sets:
        t_start = time.time()
        w = G.render(sw, fs, dur)[0] if sw else np.zeros_like(bg)
        x = bg + sp_wave + w
        st = sig_stats(x, fs)
        rate = len(sw) / mins if sw else 0.0
        line = []
        for arm in arms:
            det = SD.run(arm, x, fs)
            pairs = match(det, ref, fs, MIN_OVERLAP)
            n_det, n_tp = len(det), len(pairs)
            prec = n_tp / n_det if n_det else 0.0
            rec_ = n_tp / len(ref)
            f1 = 2 * prec * rec_ / (prec + rec_) if (prec + rec_) > 0 else 0.0
            rows.append(dict(seg=tag_seg, rec=rec, t0=t0, real_sw_per_min=real_sw,
                             cond=tag, arm=arm, n_slow=len(sw), sw_per_min=rate,
                             n_det=n_det, n_tp=n_tp, n_fp=n_det - n_tp,
                             prec=prec, recall=rec_, f1=f1, **st))
            line.append('%s F1=%.3f(rec %.3f/prec %.3f)' % (CN[arm], f1, rec_, prec))
        print('  [%-22s] %4d 个=%4.1f/min  RMS %5.2f μV  慢波带功率 %6.1f μV²   (%.0fs)'
              % (tag, len(sw), rate, st['rms'], st['sw_pow'], time.time() - t_start))
        print('      ' + ' ｜ '.join(line))
    return rows


def rank_of(f1map):
    order = sorted(ARMS, key=lambda a: -f1map[a])
    return {a: order.index(a) + 1 for a in ARMS}, order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--segs', nargs='*', type=int, default=None,
                    help='要跑的段索引（0 起）；默认全部')
    ap.add_argument('--arms', nargs='*', default=None)
    args = ap.parse_args()
    arms = ARMS if args.arms is None else args.arms
    seg_idx = list(range(len(SEGS))) if args.segs is None else args.segs

    rows = []
    for si in seg_idx:
        rec, t0, t1, rsw, note = SEGS[si]
        try:
            rows += eval_seg(rec, t0, t1, rsw, note, arms, si)
        except Exception as e:
            print('  !! %s t%d 失败：%s' % (rec, int(t0), str(e)[:120]))

    df = pd.DataFrame(rows)
    p = os.path.join(RES, 'SIM_慢波2x2析因_多段.csv')
    df.to_csv(p, index=False, encoding='utf-8-sig')

    # ── 汇总：各段 × 条件的 F1 与排序 ──
    print('\n\n' + '#' * 96)
    summary = {}
    for seg in df['seg'].unique():
        d = df[df['seg'] == seg]
        piv = d.pivot_table(index='cond', columns='arm', values='f1').reindex(
            [c for c in CONDS if c in set(d['cond'])])
        print('\n--- %s ---' % seg)
        print('%-24s %8s %8s %8s %8s' % ('条件', *[CN[a] for a in ARMS]))
        for c in piv.index:
            print('%-24s %8.3f %8.3f %8.3f %8.3f'
                  % (c, *[float(piv.loc[c, a]) for a in ARMS]))
        base = piv.loc[CONDS[0]]
        print('相对基线 ΔF1：')
        dd = {}
        for c in piv.index:
            if c == CONDS[0]:
                continue
            dl = {a: float(piv.loc[c, a] - base[a]) for a in ARMS}
            dd[c] = dl
            print('  %-22s %s' % (c, '  '.join('%s %+.3f' % (CN[a], dl[a])
                                              for a in ARMS)))
        # 各条件排序
        print('排序：')
        rk = {}
        for c in piv.index:
            f1m = {a: float(piv.loc[c, a]) for a in ARMS}
            r, order = rank_of(f1m)
            # ⚠️ 同时留中文名（打印）与算法 key（比较）：曾只用中文名去比 key 列表，
            #    结果永远不等，把「同序」误报成「不同序」。
            rk[c] = dict(order=[CN[a] for a in order], order_key=list(order), rank=r)
            print('  %-22s %s' % (c, ' > '.join(CN[a] for a in order)))
        summary[seg] = dict(
            delta={c: {CN[a]: v for a, v in dl.items()} for c, dl in dd.items()},
            rank={c: rk[c]['order'] for c in rk},
            rank_key={c: rk[c]['order_key'] for c in rk},
            # 供绘图与跨段判据直接取用，免得到处重算
            same_as_base_P2=(rk[CONDS[2]]['order_key'] == rk[CONDS[0]]['order_key']),
            same_as_real_P2=(rk[CONDS[2]]['order_key'] == REAL_ORDER),
            base_same_as_real=(rk[CONDS[0]]['order_key'] == REAL_ORDER),
            max_abs_delta_P2=max(abs(v) for v in dd[CONDS[2]].values()))

    # ── 跨段一致性判据 ──
    print('\n' + '#' * 96)
    print('跨段一致性（P2 双生理 相对基线 的最大 |ΔF1|，及排序是否与真实臂同序）')
    # 真实臂主表排序（固定锚点，硬编码自 主表_四算法两口径.csv 全时段行）
    REAL_ORDER = ['B4_SUMO', 'B2_Spindler', 'B5_OSPN', 'B1_YASA']
    # ⚠️ 判据要分两层，不能只看「P2 是否 = 真实臂顺序」：
    #    P2 的任务是「回到同段的基线」，不是「回到真实臂」。若某段**基线**本身
    #    就与真实臂顺序不同（该段背景特性，与慢波无关），那么 P2 跟着基线走才是对的。
    #    故同时报两列：与基线同序（主判据）/ 与真实臂同序（次判据）。
    for seg, s in summary.items():
        p2 = s['rank'][CONDS[2]]
        p2_k = s['rank_key'][CONDS[2]]
        base_k = s['rank_key'][CONDS[0]]
        print('  %-20s max|ΔF1(P2)| = %.3f   P2 排序 %s'
              % (seg, s['max_abs_delta_P2'], ' > '.join(p2)))
        print('  %-20s   ├ 与同段基线同序：%s'
              % ('', '✓' if p2_k == base_k else '✗（异常，须查）'))
        print('  %-20s   └ 与真实臂同序  ：%s%s'
              % ('', '✓' if p2_k == REAL_ORDER else '✗',
                 '' if base_k == REAL_ORDER else
                 '（该段基线即不同序，非慢波所致）'))
    print('\n真实臂主表排序：SUMO > Spindler > OpenSpindleNet > YASA')

    out = dict(segs=[dict(rec=r, t0=t0, t1=t1, real_sw_per_min=rsw, note=n)
                     for r, t0, t1, rsw, n in SEGS],
               amp_k=AMP_K, d_low_step=D_LOW_STEP,
               real_order=[CN[a] for a in REAL_ORDER],
               summary=summary)
    pj = os.path.join(RES, 'SIM_慢波2x2析因_多段_汇总.json')
    json.dump(out, open(pj, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('\n结果 -> %s\n       -> %s' % (p, pj))


if __name__ == '__main__':
    main()