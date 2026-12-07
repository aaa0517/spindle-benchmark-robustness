#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_n2_calib.py —— ⭐ 级联误差的**机制分解**：总量亏空 vs 边界位置

【要回答的问题】
  run_cascade.py 已证明：把 N2 掩码来源从技师换成自动分期，F1 掉 8–15 pp，
  且这个落差几乎全部集中在「睡眠内部的 N2/N3 边界」。
  但还没回答下一步 —— **落差到底是因为什么？** 两种互斥的解释：

    (甲) 总量亏空：自动分期报的 N2 **总时长**偏离（少了就漏掉专家标注，多了就放进误报）。
         若是这个原因，只要把总量校准回来就能挽回大部分损失。
    (乙) 边界位置错误：总量即使对，边界画的地方也不对（N2 与 N3 混淆）。
         若是这个原因，补总量没用，必须改进分期器对 N2/N3 的判别。

【实验设计 —— 四个掩码，全部在同一批 excerpt、同一批检出事件上评估】

    1. pos_tech      技师 N2 位置（上限，作为总时长基准）
    2. cal|<src>     把该来源的 N2 掩码**双向校准**到技师总量
                     （不足则沿边界外扩，超了则从段边缘内缩；只动边缘，不动内部）
    3. shuf_src|src  总量 = **该来源自报的** N2 总量，位置在「该来源自己判定的睡眠期」内
                     随机重放（保持技师的段长分布）—— 该来源自身的「位置零假设」
    4. shuf_tech|src 总量 = 技师总量，位置在**全窗口**随机重放 —— 「总量对、位置毫无信息」的地板

  ⭐ 三个判读量（都相减，故 excerpt 集合完全一致，无样本量偏差）
    · 位置价值 = F1(原样自动) − F1(shuf_src)     >0 表示该来源画的 N2 位置确实比乱划好
    · 总量价值 = F1(cal)      − F1(原样自动)     校准总量能挽回多少
    · 残余差距 = F1(pos_tech) − F1(cal)          总量补齐后仍然差多少（= 边界精度上限）

  注：`shuf_src` 用「来源自报总量」而非「技师总量」，是为了**永远可行** ——
  技师总量未必放得进该来源声明的睡眠区（实测 YASA 在部分 30 min 窗口内如此），
  勉强塞会引入样本量偏差。来源自报的总量按定义一定放得进自己的睡眠区。

  随机对照固定随机种子，结果可复现。

用法：
  python run_n2_calib.py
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

GRID_SEC = 5.0
SEED = 20261006
SLEEP_CODES = {1, 2, 3, 4}          # CANON：1=N1 2=N2 3=N3 4=REM
ALL_CODES = {0, 1, 2, 3, 4}

WINDOWS = {'vis1': (0.0, 1000.0), 'vis2': (0.0, 1800.0)}

ARMS = [
    ('B1_default',  'YASA',           1, '工具内置·default'),
    ('B1_widefreq', 'YASA',           1, '工具内置·widefreq(11-16)'),
    ('B1_loose',    'YASA',           1, '工具内置·loose(10-16,松阈值)'),
    ('B2_self',     'Spindler',       2, '第二代·自选参数'),
    ('B2_oracle',   'Spindler',       2, '第二代·oracle 上界'),
    ('B4_sumo',     'SUMO',           3, '第三代·零样本'),
    ('B5_ospn',     'OpenSpindleNet', 3, '第三代·零样本'),
]

CAL_SRCS = [('auto_dreams', 'DREAMS自动', 'aut5'),
            ('auto_yasa_eeg', 'YASA自动(仅EEG)', 'yasa_eeg5')]

LEV_TECH = 'pos_tech'
LEV_CAL = 'cal'
LEV_SHUF_SRC = 'shuf_src'
LEV_SHUF_TECH = 'shuf_tech'


# ── 掩码构造 ─────────────────────────────────────────────────────────────
def runs_of(mask):
    """布尔掩码中所有 True 段的长度列表（多重集）。"""
    m = np.asarray(mask, bool)
    d = np.diff(np.r_[False, m, False].astype(np.int8))
    return (np.where(d == -1)[0] - np.where(d == 1)[0]).tolist()


def _edges(m):
    """返回所有 True 段的边界格（每段最左与最右），按段序。"""
    d = np.diff(np.r_[False, m, False].astype(np.int8))
    st = np.where(d == 1)[0]
    en = np.where(d == -1)[0] - 1
    return list(zip(st.tolist(), en.tolist()))


def calibrate_to(mask, codes, target,
                 allow_first=SLEEP_CODES, allow_second=ALL_CODES):
    """双向校准：把 mask 的 True 个数调到 target，**只动段落边缘，不动内部**。

    不足 -> 从与当前掩码相邻的格子向外扩（先只在 allow_first 内，再放宽到 allow_second）。
    超了 -> 从各段两端轮流内缩。
    返回 (新掩码, 是否精确达标)。
    """
    m = np.asarray(mask, bool).copy()
    if m.sum() == 0:
        return None, False
    codes = np.asarray(codes)

    # —— 扩张 ——
    if m.sum() < target:
        for allowed in (allow_first, allow_second):
            guard = 0
            while m.sum() < target and guard < 10 * m.size:
                guard += 1
                cand = set()
                for p in np.where(m)[0]:
                    for d in (p - 1, p + 1):
                        if 0 <= d < m.size and (not m[d]) and int(codes[d]) in allowed:
                            cand.add(int(d))
                if not cand:
                    break
                cand = sorted(cand)
                need = int(target - m.sum())
                if len(cand) > need:
                    cand = cand[:need]      # 恰好截断，绝不超
                m[cand] = True

    # —— 收缩（从段落两端轮流剪）——
    elif m.sum() > target:
        guard = 0
        while m.sum() > target and guard < 10 * m.size:
            guard += 1
            cut = False
            for st, en in _edges(m):
                if en > st:                 # 段长 >1 才可剪
                    if m.sum() <= target:
                        break
                    # 交替剪左/右：用总步数的奇偶决定，保证对称
                    if (guard + st) % 2 == 0:
                        m[st] = False
                    else:
                        m[en] = False
                    cut = True
            if not cut:
                break

    return m, bool(m.sum() == target)


def place_runs(lens, allowed, rng, max_try=400):
    """把段长多重集随机放进 allowed（布尔数组）内，互不重叠。

    返回布尔掩码；放不下返回 None。构造出的掩码与真实 N2 有相同的**段长分布**，
    只有位置是随机的 —— 这样测的是「位置」而不是「碎片化」。
    """
    n = allowed.size
    a = np.asarray(allowed, bool)
    cs = np.cumsum(np.r_[0, a.astype(np.int64)])
    ar = np.arange(n)
    for _ in range(max_try):
        m = np.zeros(n, bool)
        ok = True
        for L in rng.permutation(np.asarray(lens, dtype=np.int64)):
            L = int(L)
            if L <= 0 or L > n:
                ok = False
                break
            s = np.arange(0, n - L + 1)
            if s.size == 0:
                ok = False
                break
            fit = (cs[s + L] - cs[s]) == L
            free = ~m[s[:, None] + ar[:L][None, :]].any(axis=1)
            valid = s[fit & free]
            if valid.size == 0:
                ok = False
                break
            start = int(valid[rng.integers(valid.size)])
            m[start:start + L] = True
        if ok:
            return m
    return None


# ── 辅助 ─────────────────────────────────────────────────────────────────
def load_staging():
    p = os.path.join(RESDIR, 'A2_DREAMS分期_汇总.json')
    A2 = json.load(open(p, encoding='utf-8'))
    out = {}
    for r in A2['rows']:
        if r.get('err'):
            continue
        out[int(r['i'])] = {k: np.asarray(r[k], dtype='int64')
                            for k in ('tech5', 'aut5', 'yasa_eeg5', 'yasa_full5')
                            if r.get(k) is not None}
    return out


def load_cache(arm):
    p = os.path.join(CACHE, '%s.npz' % arm)
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return {int(k[2:]): z[k] for k in z.files}


def prf(tp_d, fp, tp_r, fn):
    R = tp_r / (tp_r + fn) if (tp_r + fn) else 0.0
    P = tp_d / (tp_d + fp) if (tp_d + fp) else 0.0
    return R, P, (2 * R * P / (R + P) if (R + P) else 0.0)


def mask_apply(ev, mask_bool):
    ev = np.asarray(ev, dtype='float64').reshape(-1, 2)
    if ev.shape[0] == 0:
        return ev
    idx = np.floor(ev[:, 0] / GRID_SEC).astype(np.int64)
    np.clip(idx, 0, mask_bool.size - 1, out=idx)
    return ev[mask_bool[idx]]


def win_filter(ev, t0, t1):
    ev = np.asarray(ev, dtype='float64').reshape(-1, 2)
    if ev.shape[0] == 0:
        return ev
    return ev[(ev[:, 0] >= t0) & (ev[:, 1] <= t1)]


# ── 主流程 ───────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='')
    a = ap.parse_args()

    os.makedirs(RESDIR, exist_ok=True)
    rng = np.random.default_rng(SEED)

    staging = load_staging()
    ex_ids = sorted(staging)

    refs = {}
    for rn, win in WINDOWS.items():
        refs[rn] = {}
        for i in ex_ids:
            L = LD.load_excerpt(i, tmax=win[1])
            ev = L['events'].get(rn)
            refs[rn][i] = None if ev is None else LD.in_window(ev, win[0], win[1])

    # ── 一、构造掩码 ─────────────────────────────────────────────────────
    masks, diag, skipped = {}, [], []
    for rn, win in WINDOWS.items():
        c0, c1 = int(win[0] / GRID_SEC), int(win[1] / GRID_SEC)
        for i in ex_ids:
            if refs[rn].get(i) is None:
                continue
            tech = np.asarray(staging[i]['tech5'])[c0:c1] == 2
            tgt = int(tech.sum())
            lens_tech = runs_of(tech)
            masks[(rn, i, LEV_TECH)] = tech.copy()
            masks[(rn, i, LEV_TECH + '_lens')] = lens_tech

            for skey, slab, fld in CAL_SRCS:
                codes = np.asarray(staging[i][fld])[c0:c1]
                auto = codes == 2
                n_auto = int(auto.sum())
                row = dict(ref=rn, excerpt=i, source=skey, source_label=slab,
                           n_grid=c1 - c0, n_tech_n2=tgt, n_auto_n2=n_auto,
                           n_ref_events=int(len(refs[rn][i])),
                           deficit=tgt - n_auto,
                           deficit_ratio=(tgt - n_auto) / tgt if tgt else 0.0)

                # (1) 原样（不校准）—— 只入掩码表供「可达率 f」对照，评估用 C1 的结果
                masks[(rn, i, 'raw|%s' % skey)] = auto.copy()

                # (2) 双向校准到技师总量
                cal, exact = calibrate_to(auto, codes, tgt)
                if cal is None:
                    skipped.append((rn, i, skey, 'auto 在该窗口无 N2'))
                    row.update(cal_ok=False, cal_exact=False)
                else:
                    masks[(rn, i, '%s|%s' % (LEV_CAL, skey))] = cal
                    row.update(cal_ok=True, cal_exact=exact,
                               n_cal_n2=int(cal.sum()))

                # (3) 该来源自身总量 · 该来源睡眠内随机
                lens_src = runs_of(auto)
                sleep_pos = np.isin(codes, list(SLEEP_CODES))
                if n_auto > 0 and lens_src:
                    ss = place_runs(lens_src, sleep_pos, rng)
                else:
                    ss = None
                if ss is None:
                    skipped.append((rn, i, skey, 'shuf_src 放不下'))
                    row['shuf_src_ok'] = False
                else:
                    masks[(rn, i, '%s|%s' % (LEV_SHUF_SRC, skey))] = ss
                    row.update(shuf_src_ok=True, n_shuf_src_n2=int(ss.sum()))
                    row['shuf_src_inside_sleep'] = float(
                        (ss & sleep_pos).sum() / max(1, ss.sum()))

                # (4) 技师总量 · 全窗口随机
                st = place_runs(lens_tech, np.ones(c1 - c0, bool), rng)
                if st is None:
                    skipped.append((rn, i, skey, 'shuf_tech 放不下'))
                    row['shuf_tech_ok'] = False
                else:
                    masks[(rn, i, '%s|%s' % (LEV_SHUF_TECH, skey))] = st
                    row.update(shuf_tech_ok=True, n_shuf_tech_n2=int(st.sum()))

                # 睡眠区容量诊断：来源声明的睡眠能不能装下技师总量的 N2
                row['n_sleep_cells'] = int(sleep_pos.sum())
                row['sleep_capacity_ok'] = bool(sleep_pos.sum() >= tgt)
                diag.append(row)

    if skipped:
        print('⚠️ 跳过的掩码构造（%d 条）：' % len(skipped))
        for s in skipped[:12]:
            print('   ', s)

    # ── 一·补 ⭐ 参考事件可达率 f ─────────────────────────────────────────
    # f = 落在掩码内的【参考事件】比例 = 该掩码下 F1 的**理论上限 2f/(1+f) 的唯一决定量**。
    #   · 总量决定 f（掩码覆盖多少时间 -> 能碰到多少专家标注）
    #   · 位置决定「在给定 f 之下实际抓到多少」
    # 所以把 f 单列出来，就能把「总量」与「位置」两个作用彻底分开。
    all_levels = [LEV_TECH] + \
                 ['%s|%s' % (p, s) for p in ('raw', LEV_CAL, LEV_SHUF_SRC, LEV_SHUF_TECH)
                  for s, _, _ in CAL_SRCS]
    cov = []
    for rn, win in WINDOWS.items():
        c0, c1 = int(win[0] / GRID_SEC), int(win[1] / GRID_SEC)
        for i in ex_ids:
            if refs[rn].get(i) is None:
                continue
            rev = np.asarray(refs[rn][i], dtype='float64').reshape(-1, 2)
            if rev.shape[0] == 0:
                continue
            idx = np.floor(rev[:, 0] / GRID_SEC).astype(np.int64)
            np.clip(idx, 0, c1 - c0 - 1, out=idx)
            for lk in all_levels:
                mb = masks.get((rn, i, lk))
                if mb is None:
                    continue
                cov.append(dict(ref=rn, excerpt=i, level=lk,
                                n_ref=int(rev.shape[0]),
                                n_in=int(mb[idx].sum())))
    dcov = pd.DataFrame(cov)
    if not dcov.empty:
        p = os.path.join(RESDIR, 'C2_参考事件可达率%s.csv' % (a.tag or ''))
        dcov.to_csv(p, index=False, encoding='utf-8-sig')
        print('参考事件可达率 CSV -> %s（%d 行）' % (p, len(dcov)))

        print('\n' + '=' * 100)
        print('⭐ 参考事件可达率 f（掩码覆盖了多少专家标注 → 决定 F1 上限 2f/(1+f)）')
        print('=' * 100)
        show = [LEV_TECH] + ['%s|%s' % (p, s) for p in ('raw', LEV_CAL, LEV_SHUF_SRC, LEV_SHUF_TECH)
                             for s, _, _ in CAL_SRCS]
        n_all = dcov.groupby(['ref', 'excerpt']).n_ref.first().groupby('ref').sum()
        order = {'pos_tech': 0, 'raw': 1, 'cal': 2, 'shuf_tech': 3, 'shuf_src': 4}
        show = sorted(show, key=lambda k: (k.split('|')[-1] if '|' in k else '',
                                           order.get(k.split('|')[0], 9)))
        print('%-8s %-26s %9s %9s %9s %11s' %
              ('参考', '级别', '参考事件', '落在掩码内', 'f', 'F1上限'))
        for rn in ('vis1', 'vis2'):
            for lk in show:
                s = dcov[(dcov.ref == rn) & (dcov.level == lk)]
                if s.empty:
                    continue
                nr, ni = int(s.n_ref.sum()), int(s.n_in.sum())
                f = ni / nr if nr else 0.0
                print('%-8s %-26s %9d %9d %9.3f %11.3f' %
                      (rn, lk, nr, ni, f, 2 * f / (1 + f) if f else 0.0))
            print('-' * 100)
    summary_f = []
    if not dcov.empty:
        for rn in ('vis1', 'vis2'):
            for lk in all_levels:
                s = dcov[(dcov.ref == rn) & (dcov.level == lk)]
                if s.empty:
                    continue
                nr, ni = int(s.n_ref.sum()), int(s.n_in.sum())
                f = ni / nr if nr else 0.0
                summary_f.append(dict(ref=rn, level=lk, n_ref=nr, n_in=ni, f=f,
                                      f1_ceiling=2 * f / (1 + f) if f else 0.0))

    # ── 二、评估 ─────────────────────────────────────────────────────────
    rows, per_rows = [], []
    for arm, alg, gen, lab in ARMS:
        cache = load_cache(arm)
        if cache is None:
            print('  [跳过] 缺缓存：%s' % arm)
            continue
        for rn, win in WINDOWS.items():
            lv_keys = [LEV_TECH] + \
                      ['%s|%s' % (p, s) for p in (LEV_CAL, LEV_SHUF_SRC, LEV_SHUF_TECH)
                       for s, _, _ in CAL_SRCS]
            for lk in lv_keys:
                items = []
                for i in ex_ids:
                    if i not in cache or refs[rn].get(i) is None:
                        continue
                    mb = masks.get((rn, i, lk))
                    if mb is None:
                        continue
                    ev = mask_apply(win_filter(cache[i], *win), mb)
                    m = SP.match_events(ev, refs[rn][i])
                    m['i'] = i
                    items.append(m)
                if not items:
                    continue
                for x in items:
                    R_, P_, F1_ = prf(x['tp_det'], x['fp'], x['tp_ref'], x['fn'])
                    per_rows.append(dict(arm=arm, algorithm=alg, generation=gen,
                                         ref=rn, level=lk, excerpt=x['i'],
                                         n_det=x['tp_det'] + x['fp'],
                                         n_ref=x['tp_ref'] + x['fn'],
                                         tp_det=x['tp_det'], fp=x['fp'],
                                         tp_ref=x['tp_ref'], fn=x['fn'],
                                         recall=R_, precision=P_, f1=F1_))
                tp_d = sum(x['tp_det'] for x in items)
                fp = sum(x['fp'] for x in items)
                tp_r = sum(x['tp_ref'] for x in items)
                fn = sum(x['fn'] for x in items)
                R, P, F1 = prf(tp_d, fp, tp_r, fn)
                rows.append(dict(arm=arm, algorithm=alg, generation=gen,
                                 arm_label=lab, ref=rn, level=lk,
                                 n_det=tp_d + fp, n_ref=tp_r + fn,
                                 tp_det=tp_d, fp=fp, tp_ref=tp_r, fn=fn,
                                 recall=R, precision=P, f1=F1,
                                 n_excerpt=len(items)))

    df = pd.DataFrame(rows)
    dfx = pd.DataFrame(per_rows)
    dd = pd.DataFrame(diag)
    for name, d in (('逐条件', df), ('逐段', dfx), ('总量诊断', dd)):
        p = os.path.join(RESDIR, 'C2_N2校准与位置对照_%s%s.csv' % (name, a.tag or ''))
        d.to_csv(p, index=False, encoding='utf-8-sig')
        print('%s CSV -> %s（%d 行）' % (name, p, len(d)))

    # ── 三、总量诊断 ─────────────────────────────────────────────────────
    print('\n' + '=' * 100)
    print('⭐ 总量诊断：自动分期的 N2 总量 vs 技师（窗口内 5 s 格数）')
    print('=' * 100)
    print('%-7s %-20s %9s %9s %9s %9s %10s' %
          ('参考', '分期来源', '技师N2', '自动N2', '池化偏差', '逐段最小', '逐段最大'))
    for rn in WINDOWS:
        for skey, slab, _ in CAL_SRCS:
            s = dd[(dd.ref == rn) & (dd.source == skey)]
            if s.empty:
                continue
            print('%-7s %-20s %9d %9d %8.1f%% %8.0f%% %9.0f%%' %
                  (rn, slab, s.n_tech_n2.sum(), s.n_auto_n2.sum(),
                   100 * (s.n_tech_n2.sum() - s.n_auto_n2.sum()) / max(1, s.n_tech_n2.sum()),
                   100 * s.deficit_ratio.min(), 100 * s.deficit_ratio.max()))
    print('（偏差 >0 = 自动报少了；逐段最小值/最大值说明它是**双向**的，不是单向低估）')
    if 'sleep_capacity_ok' in dd:
        bad = dd[~dd.sleep_capacity_ok]
        print('⚠️ 来源声明的睡眠区装不下「技师总量 N2」的段数：%d / %d' % (len(bad), len(dd)))

    # ── 四、四方对照 ─────────────────────────────────────────────────────
    c1p = os.path.join(RESDIR, 'C1_级联误差_逐条件.csv')
    d1 = pd.read_csv(c1p) if os.path.exists(c1p) else None

    def f1of(arm, rn, lk):
        q = df[(df.arm == arm) & (df.ref == rn) & (df.level == lk)]
        return float(q.f1.iloc[0]) if len(q) else np.nan

    def raw_of(arm, rn, skey):
        if d1 is None:
            return np.nan
        q = d1[(d1.arm == arm) & (d1.ref == rn) & (d1.level == 'N2|%s' % skey)]
        return float(q.f1.iloc[0]) if len(q) else np.nan

    detail = {}
    for rn in ('vis1', 'vis2'):
        print('\n' + '=' * 118)
        print('⭐⭐ 机制分解：总量亏空 vs 边界位置 ｜ 参考 = %s ｜ pooled F1' % rn)
        print('=' * 118)
        hdr = '%-13s' % '算法'
        for skey, slab, _ in CAL_SRCS:
            hdr += '│%18s %9s %9s %9s %9s %9s' % (
                '[%s]' % slab, '原样', '外扩校准', '源自报·睡眠内随机', '技师总量·随机', '技师位置')
        print(hdr)
        print('-' * 118)
        for arm, alg, gen, lab in ARMS:
            line = '%-13s' % arm
            for skey, slab, _ in CAL_SRCS:
                raw = raw_of(arm, rn, skey)
                c = f1of(arm, rn, '%s|%s' % (LEV_CAL, skey))
                ss = f1of(arm, rn, '%s|%s' % (LEV_SHUF_SRC, skey))
                st = f1of(arm, rn, '%s|%s' % (LEV_SHUF_TECH, skey))
                tc = f1of(arm, rn, LEV_TECH)
                line += '│%18s %9s %9s %9s %9s %9s' % (
                    '', '%.3f' % raw if np.isfinite(raw) else '—',
                    '%.3f' % c if np.isfinite(c) else '—',
                    '%.3f' % ss if np.isfinite(ss) else '—',
                    '%.3f' % st if np.isfinite(st) else '—', '%.3f' % tc)
                detail.setdefault(rn, {}).setdefault(arm, {})[skey] = dict(
                    raw=raw, cal=c, shuf_src=ss, shuf_tech=st, tech=tc)
            print(line)

        print('-' * 118)
        print('判读：位置价值 = 原样 − 源自报·随机（>0 说明位置比乱划好）｜'
              '总量价值 = 外扩校准 − 原样｜残余 = 技师位置 − 外扩校准')
        print('%-13s' % '算法', end='')
        for skey, slab, _ in CAL_SRCS:
            print('%38s' % ('%s：位置/总量/残余' % slab), end='')
        print()
        for arm, alg, gen, lab in ARMS:
            print('%-13s' % arm, end='')
            for skey, slab, _ in CAL_SRCS:
                d = detail.get(rn, {}).get(arm, {}).get(skey)
                if not d or not np.isfinite(d['raw']):
                    print('%38s' % '—', end='')
                    continue
                print('%38s' % ('%+.3f / %+.3f / %+.3f' % (
                    d['raw'] - d['shuf_src'], d['cal'] - d['raw'],
                    d['tech'] - d['cal'])), end='')
            print()

    # ── 五、汇总 ─────────────────────────────────────────────────────────
    summary = []
    for rn in ('vis1', 'vis2'):
        for skey, slab, _ in CAL_SRCS:
            for key, val in (('位置价值', 'pos_val'), ('总量价值', 'tot_val'),
                             ('残余差距', 'resid')):
                v = []
                for arm, alg, gen, lab in ARMS:
                    d = detail.get(rn, {}).get(arm, {}).get(skey)
                    if not d or not np.isfinite(d['raw']):
                        continue
                    v.append({'位置价值': d['raw'] - d['shuf_src'],
                              '总量价值': d['cal'] - d['raw'],
                              '残余差距': d['tech'] - d['cal']}[key])
                if v:
                    summary.append(dict(ref=rn, source=skey, source_label=slab,
                                        metric=key, mean=float(np.mean(v)),
                                        median=float(np.median(v)),
                                        min=float(np.min(v)), max=float(np.max(v)),
                                        n_arms=len(v)))
    print('\n' + '=' * 100)
    print('⭐ 三量汇总（7 个算法臂上的均值）')
    print('=' * 100)
    print('%-7s %-20s %-10s %9s %9s %9s %9s' %
          ('参考', '分期来源', '量', '均值', '中位数', '最小', '最大'))
    for s in summary:
        print('%-7s %-20s %-10s %9.3f %9.3f %9.3f %9.3f' %
              (s['ref'], s['source_label'], s['metric'],
               s['mean'], s['median'], s['min'], s['max']))

    out = dict(rows=rows, diag=diag, summary=summary, coverage=summary_f,
               config=dict(
                   question='级联误差的机制：自动分期的 N2【总量】偏离，还是【边界位置】画错',
                   design='四方对照：技师位置 / 双向校准到技师总量 / 来源自报总量+睡眠内随机位置 / '
                          '技师总量+全窗口随机位置',
                   reads=dict(位置价值='F1(原样) − F1(源自报总量·睡眠内随机)',
                              总量价值='F1(校准) − F1(原样)',
                              残余差距='F1(技师位置) − F1(校准)'),
                   seed=int(SEED), windows=WINDOWS,
                   sources=[dict(key=k, label=v) for k, v, _ in CAL_SRCS],
                   arms=[dict(key=k, algorithm=g, generation=n, label=l)
                         for k, g, n, l in ARMS],
                   note='随机对照保持段长分布，只随机化位置；校准只动段落边缘，不动内部；'
                        'shuf_src 用来源自报总量以保证「一定放得进自己的睡眠区」'))
    pj = os.path.join(RESDIR, 'C2_N2校准与位置对照_汇总%s.json' % (a.tag or ''))
    with open(pj, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    print('\n汇总 JSON -> %s' % pj)


if __name__ == '__main__':
    main()
