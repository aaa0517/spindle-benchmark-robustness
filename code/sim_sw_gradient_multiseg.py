# -*- coding: utf-8 -*-
"""sim_sw_gradient_multiseg.py —— 慢波密集梯度的**多段**复测（加固 8.2× 阈值）

## 为什么必须做
原 `sim_sw_dense_gradient.py` 只在一段背景上（patient1 t=16671.5）跑完 ×2 阶梯，
于是「首次名次翻转在 8.2× 真实密度」这条结论只有 **1 段证据**。审稿人会问：
这是生成器的性质，还是这一段背景的偶然？本脚本在**多个互相独立、均无纺锤**的
干净背景段上重复同一个阶梯，报告每段的翻转阈值与四臂 F1 轨迹。

## 背景段的选择（必须无纺锤，否则 F1 不可解释）
来源 `02_代码/_运行日志/sim_background_verified.json` 的 clean 列表（26 段，
经 YASA 快筛 + SUMO 复核均零检出）。该列表按 300 s 步长滑动产生，**彼此高度重叠**
（patient6 的 5–15 号段两两相差 300 s），若直接全用会把「同一段波形」当成多段，
制造伪重复。故按受试者分组、每组仅取**互不重叠**的代表段：

  group A = patient1  （DREAMS 8 段之一，与主仿真臂同一患者，锚点段）
  group B = patient6  （另一位患者的 N2，独立背景）

每组取起点间隔 ≥ 1800 s（= 段长）的若干段，最多 MAX_PER_GROUP 段。

## 唯一变量与不变量
变化：背景段、慢波密度（×2 阶梯，严格嵌套）。
固定：慢波母集种子（同一 group 内共用同一个母集 → 各档严格嵌套）、
      注入纺锤（truth.json 的 55 个 spindle，参数原封不动，按**段内相对时刻**放置）、
      四臂参数与匹配口径（重叠 ≥ 20%、一对一贪心，同 run_sim_eval.match）。

⚠️ **一处必须如实记录**：注入纺锤来自 patient1 那一段的 truth.json，
用于 patient6 背景时，事件仍是同一批「参数随机抽取的合成纺锤」，但其与背景的
生理匹配度未经校验。因此该组的绝对 F1 不可与 group A 横向比较，
**只有组内「翻转阈值」才可跨段比较**。这一点写进输出 meta。

## 输出
  03_结果表与图表/SIM_密集梯度_多段_逐条件.csv
  03_结果表与图表/SIM_密集梯度_多段_汇总.json

用法：
  python sim_sw_gradient_multiseg.py --plan          # 只打印选段方案
  python sim_sw_gradient_multiseg.py --smoke         # 1 段 × 3 档 × 2 臂，计时
  python sim_sw_gradient_multiseg.py                 # 全跑
"""
import os
import sys
import io
import json
import time
import argparse

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
LOGD = os.path.join(HERE, '_运行日志')
sys.path.insert(0, HERE)
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import sim_detectors as SD                     # noqa: E402
import sim_generator as G                      # noqa: E402
import sim_sw_dose_response as DOSE            # noqa: E402
import build_sim_edf as BSE                    # noqa: E402
from sim_sw_dense_gradient import (            # noqa: E402
    build_series, pick_nested, GRID_SEED, N_EXPECT, STEPS)
from run_sim_eval import MIN_OVERLAP            # noqa: E402

REAL_RATE = 0.7            # 真实 N2 慢波基准密度（≥40 μV 判据，见 ARM_仿真波机制 §实测）
ARMS = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']
ARM_SHORT = {a: a.split('_', 1)[1] for a in ARMS}
MAX_PER_GROUP = 4
MAX_MULT = 64.0            # 阶梯最高档（×真实密度），母集按此规模铺设
# ×2 阶梯：1×(生理锚点) → 2 → 4 → 8 → 16 → 32（母集够则到 64）
# ⚠️ 只用 1× 及以上：①本文问的是「污染要多重才给错答案」，低于生理密度无意义；
#    ②0.5× 与 1× 的个数比不是 2 的幂，步长 49 vs 24 无法严格嵌套（已实测违反）。
MULTS = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]


def dense_subset(evs, n):
    """取 n 个事件，且严格嵌套（n 小者必为大者的子集）。

    ⚠️ 不能用 `linspace(0, L-1, n)` 等距抽，也不能用 `step = round(L/n)`：
       两者都会让 8× 的 step=4 与 16× 的 step=9 不成整数倍 → 子集关系破坏（已实测）。
       唯一稳妥做法：**step 取 2 的幂**，即 step = 2**floor(log2(L/n))，
       这样每次把 n 翻倍，step 恰好减半，嵌套严格成立。
    """
    L = len(evs)
    if n >= L:
        return list(evs)
    if n <= 0:
        return []
    k = max(0, int(np.floor(np.log2(L / float(n)))))
    step = 1 << k
    return [evs[i] for i in range(0, L, step)]


def plan_segments(max_per_group=MAX_PER_GROUP):
    """从 26 段 clean 里挑互不重叠的代表段（按受试者分组）。"""
    v = json.load(io.open(os.path.join(LOGD, 'sim_background_verified.json'),
                          encoding='utf-8'))
    by_rec = {}
    for c in v['clean']:
        by_rec.setdefault(c['rec'], []).append(c)
    picked = []
    for rec in sorted(by_rec):
        segs = sorted(by_rec[rec], key=lambda c: c['t0'])
        chosen, last_end = [], None
        for c in segs:
            if last_end is not None and c['t0'] < last_end:
                continue                       # 与已选段重叠 → 跳过（防伪重复）
            chosen.append(c)
            last_end = c['t1']
            if len(chosen) >= max_per_group:
                break
        picked.extend(chosen)
    return picked, len(v['clean'])


def load_seg(rec, t0, t1):
    """读真实 N2 背景段（同一预处理：100 Hz / 0.3–35 Hz / 50 Hz 陷波）。"""
    return BSE.read_bg(rec, t0, t1)


def shift_spindles(sp, dur, offset=0.0):
    """把 truth.json 的纺锤按段内相对时刻放置；超出段长的丢弃。"""
    out = []
    for e in sp:
        s = offset + e['start'] - DOSE.SW_LO
        if s + e['end'] - e['start'] > dur:
            continue
        out.append(dict(e, start=s, end=s + (e['end'] - e['start'])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', action='store_true', help='只打印选段方案')
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--max-per-group', type=int, default=MAX_PER_GROUP)
    args = ap.parse_args()

    segs, n_clean = plan_segments(args.max_per_group)
    print('clean 段总数 %d → 去重叠后选 %d 段' % (n_clean, len(segs)))
    for i, c in enumerate(segs, 1):
        print('  [%d] %-9s %8.1f–%8.1f s  (%.0f s)' %
              (i, c['rec'], c['t0'], c['t1'], c['dur_s']))
    if args.plan:
        return

    arms = ARMS
    mults = MULTS
    if args.smoke:
        segs = segs[:1]
        mults = [1.0, 4.0, 16.0]
        arms = ['B1_YASA', 'B4_SUMO']
        print('SMOKE：1 段 × 3 档 × 2 臂')

    print('\n检测臂可用性：')
    for k, v in SD.available().items():
        print('  %-14s %s' % (k, 'OK' if v is True else v))

    sp_all = DOSE.make_spindles()
    print('\n注入纺锤模板 %d 个（truth.json 原参数，kind=spindle）' % len(sp_all))

    rows = []
    for si, c in enumerate(segs, 1):
        rec, t0, t1 = c['rec'], c['t0'], c['t1']
        bg, fs = load_seg(rec, t0, t1)
        dur = len(bg) / fs
        dur_min = dur / 60.0
        tag = '%s_t%05d' % (rec, int(round(t0)))

        # ── 该段慢波母集铺设 ────────────────────────────────────────
        # 设计原则（踩过三个坑后定型）：
        #  坑① 母集压到 1× 规模 → step 反向，阶梯变成递减（跑出 0.05× 假档）
        #  坑② step=round(L/n) → 8× 的 step=4、16× 的 step=9，不成整数倍，嵌套破坏
        #  坑③ 母集个数取 2 的幂 → 1× 实际变成 1.52×，整条阶梯右移，阈值不可比
        # 正解：**按事件而不是按倍数**设计。母集个数 N_MAX 直接对齐 2 的幂，
        #      档位 = 每隔 2^k 取一个，k 从 K_MAX 递减到 0；则第 j 档实际密度
        #      严格等于 N_MAX/(2^(K_MAX-j)) / 段分钟数，×2 关系天然成立。
        dur_min = dur / 60.0
        evs_full = build_series(GRID_SEED + si * 1000)
        # 母集覆盖的最高档：母集本身能撑多少倍就用多少倍（不硬凑）
        mult_cap = min(MAX_MULT, (len(evs_full) / dur_min) / REAL_RATE)
        seg_mults = [m for m in MULTS if m <= mult_cap + 1e-9]
        if not seg_mults:
            raise RuntimeError('母集过小，连 1× 都覆盖不了：%d' % len(evs_full))

        # 母集规模 = 最高档密度 × 段长，向上对齐到 2 的幂。
        # ⚠️ 必须向上取整：向下会砍掉最高档（母集 512 只能到 24×，撑不到 32×）。
        #    向上取整后档位 = N_MAX/2^j，阶梯底端会多出 <1× 的档，无害且可作背景参照。
        n_top = int(round(REAL_RATE * seg_mults[-1] * dur_min))
        N_MAX = 1 << (int(n_top) .bit_length())        # 向上取 2 的幂
        N_MAX = min(N_MAX, len(evs_full))
        slow_full = pick_nested(evs_full, 1)[:N_MAX]
        k_max = int(np.log2(N_MAX))

        # 由 N_MAX 反推每档实际密度（严格 ×2），保留覆盖 [0.5×, mult_cap] 的档
        seg_mults = []
        for j in range(k_max + 1):
            n = N_MAX >> j
            mult = (n / dur_min) / REAL_RATE
            if mult < 0.45:                            # 低于 0.5× 的档没有解释价值
                break
            seg_mults.append(round(mult, 3))
        seg_mults = sorted(set(seg_mults))

        def take(mult):
            """按目标倍数取嵌套子集：n = round(倍数 × 1× 事件数)，step 取 2 的幂。"""
            n = int(round(REAL_RATE * mult * dur_min))
            return dense_subset(slow_full, max(1, n))

        slow = take(seg_mults[-1])
        print('\n' + '=' * 96)
        print('[%d/%d] %-16s dur=%.0f s  母集 %d 个（2^%d）'
              % (si, len(segs), tag, dur, N_MAX, k_max))
        print('    阶梯：%s' % ' / '.join('%.2fx' % m for m in seg_mults))

        sp = shift_spindles(sp_all, dur, offset=0.0)
        ref_arr = np.array([[e['start'], e['end']] for e in sp], dtype='float64')
        sp_wave = G.render(sp, fs, dur)[0]
        print('    注入纺锤 %d 个（段内重放置）' % len(sp))

        conds = [('0 baseline', [], 0.0)]
        for mult in seg_mults:
            sw = take(mult)
            if not sw:
                continue
            conds.append(('%gx' % mult, sw, float(len(sw)) / dur_min))
        # 嵌套性硬校验：小倍数的事件必须全部出现在大倍数里（按起点判）
        for a, b in zip(seg_mults, seg_mults[1:]):
            sa = {round(e['start'], 6) for e in take(a)}
            sb = {round(e['start'], 6) for e in take(b)}
            assert sa <= sb, '嵌套性破坏：%gx 不是 %gx 的子集' % (a, b)
        print('    ✓ 嵌套性校验通过（%s）' % ' / '.join('%gx' % m for m in seg_mults))

        for cname, sw, rate in conds:
            sw_wave = G.render(sw, fs, dur)[0] if sw else np.zeros_like(bg)
            for has_sp, kind in [(False, 'bg'), (True, 'bg+sp')]:
                x = bg + sw_wave + (sp_wave if has_sp else 0.0)
                st = DOSE.sig_stats(x, fs)
                ref = ref_arr if has_sp else np.zeros((0, 2))
                for arm in arms:
                    m, _ = DOSE.eval_cond(x, fs, ref, arm)
                    m.update(dict(seg=tag, rec=rec, seg_t0=t0, seg_idx=si,
                                  arm=arm, arm_short=ARM_SHORT[arm],
                                  cond=cname, cond_kind=kind,
                                  n_slow=len(sw), sw_per_min=rate,
                                  x_real=(rate / REAL_RATE if rate else 0.0),
                                  n_ref=len(ref), min_overlap=MIN_OVERLAP,
                                  **st))
                    rows.append(m)
            if kind == 'bg+sp':
                f1s = {ARM_SHORT[r['arm']]: r['f1'] for r in rows
                       if r['seg'] == tag and r['cond'] == cname and r['cond_kind'] == 'bg+sp'}
                print('    %-14s %6.2f× | ' % (cname, rate / REAL_RATE) +
                      '  '.join('%s=%.3f' % (k, f1s[k]) for k in
                                [ARM_SHORT[a] for a in arms]))

    df = pd.DataFrame(rows)
    df['fa_per_h'] = np.where(df['cond_kind'] == 'bg',
                              df['n_det'] / (df['seg_idx'].map(
                                  {i: s['dur_s'] for i, s in enumerate(segs, 1)}) / 3600.0),
                              np.nan)
    os.makedirs(RES, exist_ok=True)
    suffix = '_smoke' if args.smoke else ''
    pc = os.path.join(RES, 'SIM_密集梯度_多段_逐条件%s.csv' % suffix)
    df.to_csv(pc, index=False, encoding='utf-8-sig')

    # ── 每段翻转阈值 ──
    flip = {}
    for tag in df['seg'].unique():
        d = df[(df['seg'] == tag) & (df['cond_kind'] == 'bg+sp')]
        base = d[d['n_slow'] == 0].set_index('arm_short')['f1']
        order0 = list(base.sort_values(ascending=False).index)
        for x, g in d.sort_values('x_real').groupby('x_real'):
            if x == 0:
                continue
            cur = g.set_index('arm_short')['f1']
            if list(cur.sort_values(ascending=False).index) != order0:
                flip[tag] = dict(first_flip_x=float(x), order_at_1x=order0,
                                 order_flipped=list(cur.sort_values(ascending=False).index),
                                 f1={k: round(float(v), 3) for k, v in cur.items()})
                break
        else:
            flip[tag] = dict(first_flip_x=None, order_at_1x=order0,
                             order_flipped=None,
                             f1={k: round(float(v), 3) for k, v in
                                 d[d['x_real'] == d['x_real'].max()]
                                 .set_index('arm_short')['f1'].items()})

    meta = dict(n_clean_total=n_clean, n_seg=len(segs),
                segs=[dict(rec=c['rec'], t0=c['t0'], t1=c['t1']) for c in segs],
                steps=mults, max_mult=MAX_MULT,
                grid_seed=GRID_SEED, real_rate_per_min=REAL_RATE,
                min_overlap=MIN_OVERLAP, arms=ARMS,
                caveat=('注入纺锤模板取自 patient1 truth.json；用于 patient6 背景时'
                        '仅保证事件参数分布不变，与背景的生理匹配度未校验，'
                        '故跨组绝对 F1 不可比，只有组内翻转阈值可比。'))
    pj = os.path.join(RES, 'SIM_密集梯度_多段_汇总%s.json' % suffix)
    json.dump(dict(meta=meta, flip=flip, rows=rows),
              open(pj, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

    print('\n' + '=' * 96)
    print('【每段首次名次翻转阈值】')
    for k, v in flip.items():
        print('  %-16s 阈值 = %s×   1× 序 %s' %
              (k, ('%.1f' % v['first_flip_x']) if v['first_flip_x'] else '未翻转',
               '>'.join(v['order_at_1x'])))
    print('\n结果 -> %s' % pc)
    print('     -> %s' % pj)


if __name__ == '__main__':
    main()