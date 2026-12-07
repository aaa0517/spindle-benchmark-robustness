#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_cascade.py —— ⭐ 论文一核心研究问题：分期→纺锤的**级联误差**

【研究问题】
  纺锤检测普遍要「只在 N2 期报告」。但 N2 的边界从哪来？
  真实场景里两种可能：
    (a) 技师逐帧视觉分期（基准/上限）—— 学术横评默认如此；
    (b) 自动分期（实验室商用系统 / 开源工具）—— 真实部署如此。
  一旦换成 (b)，N2 边界会漂移，而漂移会通过「哪些纺锤被允许报告」这一关
  传导到最终检测指标。**这就是级联误差。**
  本脚本量化它，并检验**劣化幅度是否因算法代际而异**。

【实验设计（关键：让分期来源成为唯一变量）】
  检测：四个算法各自**全时段**跑一遍（不看分期），结果从 build_det_cache.py 取缓存。
  分期：只在评估阶段作为**事后掩码**施加。
  -> 换分期来源时检测结果保持不变，差异只能来自分期。这是本设计成立的前提。

  五级阶梯（分期信息从无到有、从差到好）：
    0. none            不用分期
    1. auto_dreams     DREAMS 自带自动分期（≈ 商用系统）
    2. auto_yasa_eeg   YASA 自动分期（仅 EEG）
    3. auto_yasa_full  YASA 自动分期（EEG+EOG+EMG）
    4. tech            技师视觉分期（上限）
  另有 tech_edf（EDF 内嵌通道版技师分期）—— 只用于 excerpt7 数据不一致的稳健性检验。

【三个派生量（论文的核心表述）】
  · 分期收益   gain(S)  = F1(S) − F1(none)         分期信息本身值多少
  · 级联代价   cost(S)  = F1(tech) − F1(S)         用自动分期替代技师的损失
  · ⭐ 兑现率  yield(S) = gain(S) / gain(tech)      自动分期把「技师分期的收益」兑现了几成
      yield ≈ 1  -> 自动分期够用，级联误差可忽略
      yield ≈ 0  -> 自动分期白给，等于没用分期
      负值       -> 错误的分期比不用分期更糟（有代价的坏信息）

用法：
  python run_cascade.py
  python run_cascade.py --ref vis2
  python run_cascade.py --exclude B1_widefreq
"""

import os
import sys
import json
import argparse

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RESDIR = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
LOGDIR = os.path.join(HERE, '_运行日志')
CACHE = os.path.join(LOGDIR, '_detcache')

sys.path.insert(0, HERE)
import spindler as SP               # noqa: E402
import load_dreams_spindle as LD    # noqa: E402
import edf_lib as E                 # noqa: E402

GRID_SEC = 5.0
N_GRID = 360
SRC_DIR = os.path.join(WORK, '01_数据集', 'dreams', 'extracted', 'spindles')

# DREAMS(R&K) -> CANON(AASM)；N4 并入 N3
D2C = {5: 0, 3: 1, 2: 2, 1: 3, 0: 3, 4: 4, -1: -1, -2: -2, -3: -2}

# ── 掩码类型：把「睡眠/清醒错判」与「N2 边界错判」分开 ⭐ ────────────────
#   这个拆分很关键：睡眠/清醒二分类对自动分期是最容易的，
#   而「在睡眠内部把 N2 和 N3 分开」最难。若级联代价主要来自后者，
#   说明自动分期的瓶颈不在整体准确率，而在 N2/N3 边界。
MASK_KINDS = [
    ('N2', '限N2', lambda c: np.asarray(c) == 2),
    ('SLEEP', '限睡眠(非清醒)', lambda c: (np.asarray(c) >= 1) & (np.asarray(c) <= 4)),
]

STAGE_SRCS = [
    ('auto_dreams',    'DREAMS自动',        'aut5'),
    ('auto_yasa_eeg',  'YASA自动(仅EEG)',   'yasa_eeg5'),
    ('auto_yasa_full', 'YASA自动(+EOG+EMG)', 'yasa_full5'),
    ('tech',           '技师(上限)',        'tech5'),
]
AUTO_SRCS = ['auto_dreams', 'auto_yasa_eeg', 'auto_yasa_full']

LEVELS = [('none', '不用分期（下限）', None, None)]
for _k, _klab, _kfn in MASK_KINDS:
    for _s, _slab, _fld in STAGE_SRCS:
        LEVELS.append(('%s|%s' % (_k, _s), '%s·%s' % (_slab, _klab), _fld, _kfn))
LEVELS.append(('N2|tech_edf', '技师EDF内嵌版·限N2', 'tech_edf5',
               lambda c: np.asarray(c) == 2))

LEVEL_LABEL = {k: lab for k, lab, _, _ in LEVELS}

ARMS = [
    ('B1_default',  'YASA',           1, '工具内置·default'),
    ('B1_widefreq', 'YASA',           1, '工具内置·widefreq(11-16)'),
    ('B1_loose',    'YASA',           1, '工具内置·loose(10-16,松阈值)'),
    ('B2_self',     'Spindler',       2, '第二代·自选参数'),
    ('B2_oracle',   'Spindler',       2, '第二代·oracle 上界'),
    ('B4_sumo',     'SUMO',           3, '第三代·零样本'),
    ('B5_ospn',     'OpenSpindleNet', 3, '第三代·零样本'),
]
GEN_NAME = {1: '工具内置（YASA 出厂参数）', 2: '第二代（信号结构先验）', 3: '第三代（深度学习）'}

WINDOWS = {'vis1': (0.0, 1000.0), 'vis2': (0.0, 1800.0)}


# ── 分期来源 ─────────────────────────────────────────────────────────────
def load_staging():
    p = os.path.join(RESDIR, 'A2_DREAMS分期_汇总.json')
    if not os.path.exists(p):
        raise FileNotFoundError('缺 A2 汇总，请先跑 run_a2_yasa_dreams.py：%s' % p)
    A2 = json.load(open(p, encoding='utf-8'))
    out = {}
    for r in A2['rows']:
        if r.get('err'):
            continue
        i = int(r['i'])
        d = {k: np.asarray(r[k], dtype='int64') for k in
             ('tech5', 'aut5', 'yasa_eeg5', 'yasa_full5') if r.get(k) is not None}
        ep = os.path.join(SRC_DIR, 'excerpt%d.edf' % i)
        h = E.read_header(ep)
        if 'hypnogram' in h['labels']:
            sigs, _ = E.read_signals(ep, h)
            j = h['labels'].index('hypnogram')
            ph = E.digital_to_physical(sigs['hypnogram'].astype('float64'),
                                       h['phys_mins'][j], h['phys_maxs'][j],
                                       h['dig_mins'][j], h['dig_maxs'][j])
            code = np.rint(ph).astype('int64')[:1800:5][:N_GRID]
            d['tech_edf5'] = np.array([D2C.get(int(c), -2) for c in code], dtype='int64')
        d['lead'] = r['lead']
        d['fs_raw'] = r['fs_raw']
        out[i] = d
    return out


def load_cache(arm):
    p = os.path.join(CACHE, '%s.npz' % arm)
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return {int(k[2:]): z[k] for k in z.files}


# ── 掩码与匹配 ───────────────────────────────────────────────────────────
def mask_keep(ev, codes5, kind_fn):
    """只保留「事件起点落在掩码允许期别内」的检出。

    与 B4/B5 已发布口径一致：它们用的样本级掩码（hypno_upsample）在每个 5 s 格内
    是常数，故等价于按 5 s 格判定事件起点。
    """
    ev = np.asarray(ev, dtype='float64').reshape(-1, 2)
    if ev.shape[0] == 0 or codes5 is None or kind_fn is None:
        return ev
    m = kind_fn(codes5)
    idx = np.floor(ev[:, 0] / GRID_SEC).astype(np.int64)
    np.clip(idx, 0, m.size - 1, out=idx)
    return ev[m[idx]]


def win_filter(ev, t0, t1):
    ev = np.asarray(ev, dtype='float64').reshape(-1, 2)
    if ev.shape[0] == 0:
        return ev
    m = (ev[:, 0] >= t0) & (ev[:, 1] <= t1)
    return ev[m]


def prf(tp_d, fp, tp_r, fn):
    R = tp_r / (tp_r + fn) if (tp_r + fn) else 0.0
    P = tp_d / (tp_d + fp) if (tp_d + fp) else 0.0
    return R, P, (2 * R * P / (R + P) if (R + P) else 0.0)


# ── 主流程 ───────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exclude', default='')
    ap.add_argument('--tag', default='')
    a = ap.parse_args()

    os.makedirs(RESDIR, exist_ok=True)
    staging = load_staging()
    ex_ids = sorted(staging)

    # 参考事件一次性读好（vis1 窗口 0-1000 s / vis2 窗口 0-1800 s）
    refs = {}
    for rn, win in WINDOWS.items():
        refs[rn] = {}
        for i in ex_ids:
            L = LD.load_excerpt(i, tmax=win[1])
            ev = L['events'].get(rn)
            refs[rn][i] = None if ev is None else LD.in_window(ev, win[0], win[1])

    excl = [s.strip() for s in a.exclude.split(',') if s.strip()]
    arms = [(k, alg, g, lab) for (k, alg, g, lab) in ARMS if k not in excl]

    rows = []
    per_rows = []
    for arm, alg, gen, lab in arms:
        cache = load_cache(arm)
        if cache is None:
            print('  [跳过] 缺缓存：%s（先跑 build_det_cache.py）' % arm)
            continue
        for ref_name, win in WINDOWS.items():
            for lname, ldesc, fld, kfn in LEVELS:
                items = []
                for i in ex_ids:
                    if i not in cache or refs[ref_name].get(i) is None:
                        continue
                    ev = win_filter(cache[i], *win)
                    if fld is not None:
                        codes = staging[i].get(fld)
                        if codes is None:
                            continue
                        ev = mask_keep(ev, codes, kfn)
                    m = SP.match_events(ev, refs[ref_name][i])
                    m['i'] = i
                    m['lead'] = staging[i]['lead']
                    items.append(m)
                if not items:
                    continue
                # 逐段明细（供相关性/耦合分析与图）
                for x in items:
                    R_, P_, F1_ = prf(x['tp_det'], x['fp'], x['tp_ref'], x['fn'])
                    per_rows.append(dict(
                        arm=arm, algorithm=alg, generation=gen, ref=ref_name,
                        level=lname, level_label=ldesc, excerpt=x['i'], lead=x['lead'],
                        n_det=x['tp_det'] + x['fp'], n_ref=x['tp_ref'] + x['fn'],
                        tp_det=x['tp_det'], fp=x['fp'], tp_ref=x['tp_ref'], fn=x['fn'],
                        recall=R_, precision=P_, f1=F1_))
                tp_d = sum(x['tp_det'] for x in items)
                fp = sum(x['fp'] for x in items)
                tp_r = sum(x['tp_ref'] for x in items)
                fn = sum(x['fn'] for x in items)
                R, P, F1 = prf(tp_d, fp, tp_r, fn)
                f1s = [prf(x['tp_det'], x['fp'], x['tp_ref'], x['fn'])[2] for x in items]
                rows.append(dict(
                    arm=arm, algorithm=alg, generation=gen, arm_label=lab,
                    ref=ref_name, level=lname, level_label=ldesc,
                    n_det=tp_d + fp, n_ref=tp_r + fn, tp_det=tp_d, fp=fp, tp_ref=tp_r, fn=fn,
                    recall=R, precision=P, f1=F1,
                    f1_mean=float(np.mean(f1s)),
                    f1_std=float(np.std(f1s, ddof=1)) if len(f1s) > 1 else 0.0,
                    n_excerpt=len(items)))

    df = pd.DataFrame(rows)
    pcsv = os.path.join(RESDIR, 'C1_级联误差_逐条件%s.csv' % (a.tag or ''))
    df.to_csv(pcsv, index=False, encoding='utf-8-sig')
    print('逐条件 CSV -> %s' % pcsv)

    dfx = pd.DataFrame(per_rows)
    pxcsv = os.path.join(RESDIR, 'C1_级联误差_逐段%s.csv' % (a.tag or ''))
    dfx.to_csv(pxcsv, index=False, encoding='utf-8-sig')
    print('逐段明细 CSV -> %s（%d 行）' % (pxcsv, len(dfx)))

    # ---- 阶梯表（vis1）：两种掩码类型 ----
    for kind, kind_lab, _ in MASK_KINDS:
        cols = ['none'] + ['%s|%s' % (kind, s) for s, _, _ in STAGE_SRCS]
        print('\n' + '=' * 104)
        print('⭐ 分期阶梯 × 算法：F1 ｜ 掩码 = %s ｜ 参考 = 专家1 / 窗口 = 前 1000 s / pooled'
              % kind_lab)
        print('=' * 104)
        hdr = '%-18s' % '算法'
        for c in cols:
            hdr += '%15s' % ('不用分期' if c == 'none' else LEVEL_LABEL[c].split('·')[0])
        print(hdr)
        print('-' * 104)
        for arm, alg, gen, lab in arms:
            sub = df[(df.arm == arm) & (df.ref == 'vis1')]
            if sub.empty:
                continue
            g = {r.level: float(r.f1) for r in sub.itertuples()}
            line = '%-18s' % arm
            for c in cols:
                line += '%15s' % ('%.3f' % g[c] if c in g else '—')
            print(line)

    # ---- 派生量 ----
    # ⚠️ 「兑现率 = gain(auto)/gain(tech)」在 gain(tech)≈0 时会退化（分母趋零，
    #    算出 3.21 这种数毫无意义）。实测技师分期的净收益本来就≈0，
    #    故本表改用三个**有界且可解释**的量：
    #      技师收益   = F1(技师) − F1(不用分期)    分期信息本身值多少
    #      级联代价   = F1(技师) − F1(自动)        用自动替代技师的损失
    #      自动净收益 = F1(自动) − F1(不用分期)    ⭐ 自动分期到底有没有用（<0 = 不如不用）
    derived = {}
    for kind, kind_lab, _ in MASK_KINDS:
        print('\n' + '=' * 112)
        print('⭐ 派生量 ｜ 掩码 = %s（vis1 / pooled）' % kind_lab)
        print('=' * 112)
        print('%-16s %-18s %10s %10s %10s %10s %10s %10s' %
              ('算法', '分期来源', 'F1不用', 'F1自动', 'F1技师',
               '技师收益', '级联代价', '自动净收益'))
        print('-' * 112)
        for arm, alg, gen, lab in arms:
            sub = df[(df.arm == arm) & (df.ref == 'vis1')]
            if sub.empty:
                continue
            g = {r.level: float(r.f1) for r in sub.itertuples()}
            f1n = g.get('none', 0.0)
            f1t = g.get('%s|tech' % kind)
            if f1t is None:
                continue
            gain_tech = f1t - f1n
            derived.setdefault(arm, {}).setdefault(kind, {'tech': dict(
                f1=f1t, f1_none=f1n, gain=gain_tech, gain_tech=gain_tech,
                cost=0.0, auto_vs_none=gain_tech)})
            for s in AUTO_SRCS:
                lv = '%s|%s' % (kind, s)
                if lv not in g:
                    continue
                d = dict(f1=g[lv], f1_none=f1n, f1_tech=f1t,
                         gain=g[lv] - f1n, cost=f1t - g[lv],
                         gain_tech=gain_tech, auto_vs_none=g[lv] - f1n)
                derived[arm][kind][s] = d
                print('%-16s %-18s %10.3f %10.3f %10.3f %10.3f %10.3f %10.3f%s'
                      % (arm, LEVEL_LABEL[lv].split('·')[0], f1n, g[lv], f1t,
                         gain_tech, d['cost'], d['auto_vs_none'],
                         '  ⚠️不如不用' if d['auto_vs_none'] < 0 else ''))
            print('%-16s %-18s %10.3f %10s %10.3f %10.3f %10s %10.3f'
                  % ('', '（技师=上限）', f1n, '—', f1t, gain_tech, '—', gain_tech))
            print('-' * 112)

    # ---- 代际聚合 ----
    gen_rows = []
    for kind, kind_lab, _ in MASK_KINDS:
        print('\n' + '=' * 104)
        print('⭐ 按代际汇总：自动分期的级联代价 ｜ 掩码 = %s（vis1，越大越严重）' % kind_lab)
        print('=' * 104)
        print('%-30s' % '代际', end='')
        for s in AUTO_SRCS:
            print('%20s' % LEVEL_LABEL['%s|%s' % (kind, s)].split('·')[0], end='')
        print('%10s' % '臂数')
        for gen in (1, 2, 3):
            sub_rows = [r for r in rows if r['generation'] == gen and r['ref'] == 'vis1']
            if not sub_rows:
                continue
            arms_g = sorted(set(r['arm'] for r in sub_rows))
            print('%-30s' % GEN_NAME[gen], end='')
            for s in AUTO_SRCS:
                lv = '%s|%s' % (kind, s)
                vals = []
                for arm in arms_g:
                    g = {r['level']: r['f1'] for r in sub_rows if r['arm'] == arm}
                    if lv in g and ('%s|tech' % kind) in g:
                        vals.append(g['%s|tech' % kind] - g[lv])
                if vals:
                    print('%20s' % ('%.3f' % float(np.mean(vals))), end='')
                    gen_rows.append(dict(generation=gen, kind=kind, source=s,
                                         cost_mean=float(np.mean(vals)),
                                         cost_min=float(np.min(vals)),
                                         cost_max=float(np.max(vals)), n_arms=len(vals)))
                else:
                    print('%20s' % '—', end='')
            print('%10d' % len(arms_g))

    out = dict(rows=rows, derived=derived, gen_summary=gen_rows,
               config=dict(
                   question='N2 期边界由技师标注 vs 自动分期给出，纺锤检测差多少；劣化是否因代际而异',
                   design='检测全时段跑一遍（不看分期）+ 分期只作事后掩码 —— '
                          '换分期来源时检测结果不变，差异纯归因于分期',
                   levels=[dict(key=k, label=lab) for k, lab, _, _ in LEVELS],
                   mask_kinds={'N2': '只在 N2 期报告（项目原有主口径）',
                               'SLEEP': '只在睡眠期报告（排除 WAKE）—— 用于把'
                                        '「睡眠/清醒错判」与「N2 内部边界错判」分开'},

                   arms=[dict(key=k, algorithm=alg, generation=g, label=lab)
                         for k, alg, g, lab in ARMS],
                   windows=WINDOWS,
                   match='重叠匹配 Hit（与全项目一致）',
                   agg='pooled（先加总混淆计数再算指标）；另报逐段 F1 均值±SD',
                   staging_sources='A2_DREAMS分期_汇总.json（DREAMS 自带自动分期 + YASA 两种装配）',
                   detection_sources='_运行日志/_detcache/*.npz（build_det_cache.py 产出）'))
    pj = os.path.join(RESDIR, 'C1_级联误差_汇总%s.json' % (a.tag or ''))
    with open(pj, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    print('\n汇总 JSON -> %s' % pj)


if __name__ == '__main__':
    main()
