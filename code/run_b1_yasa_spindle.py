#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""B1 · YASA 纺锤检测 —— 论文一纺锤波主线的第一个选手

角色：YASA 的纺锤检测是「阈值 + 包络/频谱」家族的代表，也是最常用的非深度学习方案，
因此它同时承担两个作用：
  1. 作为 B 臂的第一个结果，验证整条纺锤管线通不通；
  2. 作为「深度学习是否真的必要」的天然对照下界。

统一口径（与分期臂 A1-A6 一致，这是横评的前提）
    信号：load_dreams_spindle 出来的 100 Hz / 0.3-35 Hz 带通 / 50 Hz 陷波 / 单位 μV
    分期：DREAMS 自带的 5 s 技师 hypnogram（已映射为 YASA 编码，N4 并入 N3），
          上采样到样本级交给 hypno 参数 —— 不经过 30 s 重采样，避免信息损失。

【三条实测数据缺陷】均由本轮诊断发现，论文「数据局限」一节必须写
  1. 专家 1（vis1）标注在 ~1000 s 处截断（8 个终点 879-997 s）。
     -> 用 vis1 时评估窗口只能取前 1000 s，否则后 800 s 真纺锤全被算成误报。
  2. 专家 2（vis2）的标注时长「全部是 1.00 s」（8 个 excerpt 逐个核对，唯一值数=1）。
     -> 它只标了起点，结束时刻是假的。可用于「起点级」匹配，**不可用于时长/起止误差**。
  3. vis2 只有 excerpt1-6。

【要跑的两个维度】
  include 口径：N1N2N3（YASA 默认） vs N2only（只在 N2 期，论文焦点）
  参数组      ：default / widefreq / loose —— 这一维就是「参数稳健性」的第一批数据。
                实测：excerpt1 上 default 只检出 30 个，widefreq 47 个，loose 167 个，
                而专家 1 标了 52 个、专家 2 标了 115 个 —— 只改参数，检出数差 5 倍。

评估判据（事件级，重叠匹配；允许一对多，事件检测文献通行做法）
    TP_det = 与任一参考事件区间有重叠的检测事件；FP = 其余检测事件
    TP_ref = 被任一检测事件重叠到的参考事件；  FN = 其余参考事件
    recall = TP_ref/(TP_ref+FN)   precision = TP_det/(TP_det+FP)
    另报「每小时误报数」「每小时漏检数」，不受总时长影响。

用法：
    python run_b1_yasa_spindle.py                 # 全跑（8 excerpt × 2 include × 3 参数组）
    python run_b1_yasa_spindle.py --limit 2       # 先跑 2 个
    python run_b1_yasa_spindle.py --cfg default   # 只跑某一个参数组
"""

import argparse
import json
import os
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
OUTRES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
LOGDIR = os.path.join(HERE, '_运行日志')

sys.path.insert(0, HERE)
import load_dreams_spindle as LD   # noqa: E402

REFS = ['vis1', 'vis2', 'auto']
INCLUDES = [((1, 2, 3), 'N1N2N3'), ((2,), 'N2only')]
PARAM_SETS = [
    ('default', dict()),
    ('widefreq', dict(freq_sp=(11, 16))),
    ('loose', dict(freq_sp=(10, 16),
                   thresh={'rel_pow': 0.1, 'corr': 0.5, 'rms': 1.0})),
]


# ── 检测 ───────────────────────────────────────────────────────────────
def detect(l, include=(1, 2, 3), pkw=None):
    """跑 YASA 纺锤检测，返回 (Nx2 事件数组, 检出总数)。失败时抛异常由上层捕获。"""
    import yasa
    sp = yasa.spindles_detect(l['x'], sf=l['fs'], hypno=l['hypno_s'],
                              include=include, verbose=False, **(pkw or {}))
    if sp is None:
        return np.zeros((0, 2), dtype='float64')
    df = sp.summary()
    if df is None or len(df) == 0:
        return np.zeros((0, 2), dtype='float64')
    return np.column_stack([df['Start'].to_numpy(float), df['End'].to_numpy(float)])


# ── 事件级评估 ─────────────────────────────────────────────────────────
def match_events(det, ref):
    """重叠匹配，返回 dict(tp_det, fp, tp_ref, fn)。"""
    n_d, n_r = len(det), len(ref)
    if n_d == 0 and n_r == 0:
        return dict(tp_det=0, fp=0, tp_ref=0, fn=0)
    hit_d = np.zeros(n_d, dtype=bool)
    hit_r = np.zeros(n_r, dtype=bool)
    for i in range(n_d):
        s, e = det[i]
        m = (ref[:, 0] < e) & (ref[:, 1] > s)
        if m.any():
            hit_d[i] = True
            hit_r |= m
    return dict(tp_det=int(hit_d.sum()), fp=int((~hit_d).sum()),
                tp_ref=int(hit_r.sum()), fn=int((~hit_r).sum()))


def _ratios(m):
    tp_d, fp, tp_r, fn = m['tp_det'], m['fp'], m['tp_ref'], m['fn']
    rec = tp_r / (tp_r + fn) if (tp_r + fn) else float('nan')
    pre = tp_d / (tp_d + fp) if (tp_d + fp) else float('nan')
    f1 = (2 * pre * rec / (pre + rec)) if (pre and rec and (pre + rec)) else float('nan')
    return rec, pre, f1


def evaluate_one(i, include, ptag, pkw):
    l = LD.load_excerpt(i)
    t0 = time.time()
    try:
        det = detect(l, include=include, pkw=pkw)
        err = ''
    except Exception as e:
        det = np.zeros((0, 2), dtype='float64')
        err = '%s: %s' % (type(e).__name__, e)
    row = dict(i=i, lead=l['lead'], fs_raw=l['fs_raw'], params=ptag,
               include=list(include), n_det_all=int(len(det)),
               sec=round(time.time() - t0, 2), err=err, ref={})
    for k in REFS:
        ref_all = l['events'][k]
        if ref_all is None:
            row['ref'][k] = None
            continue
        w0, w1 = l['valid'][k]
        dw = LD.in_window(det, w0, w1)
        rw = LD.in_window(ref_all, w0, w1)
        m = match_events(dw, rw)
        rec, pre, f1 = _ratios(m)
        hrs = (w1 - w0) / 3600.0
        row['ref'][k] = dict(
            window=[w0, w1], hours=round(hrs, 4),
            n_det=int(len(dw)), n_ref=int(len(rw)),
            tp_det=m['tp_det'], fp=m['fp'], tp_ref=m['tp_ref'], fn=m['fn'],
            recall=rec, precision=pre, f1=f1,
            fp_per_hour=(m['fp'] / hrs) if hrs else float('nan'),
            miss_per_hour=(m['fn'] / hrs) if hrs else float('nan'),
            det_per_hour=(len(dw) / hrs) if hrs else float('nan'),
        )
    return row


# ── 汇总 ───────────────────────────────────────────────────────────────
def _agg(rows, ref):
    sub = [r for r in rows if r['ref'].get(ref)]
    if not sub:
        return None
    tp_d = sum(r['ref'][ref]['tp_det'] for r in sub)
    fp = sum(r['ref'][ref]['fp'] for r in sub)
    tp_r = sum(r['ref'][ref]['tp_ref'] for r in sub)
    fn = sum(r['ref'][ref]['fn'] for r in sub)
    hrs = sum(r['ref'][ref]['hours'] for r in sub)
    rec, pre, f1 = _ratios(dict(tp_det=tp_d, fp=fp, tp_ref=tp_r, fn=fn))
    return dict(n_excerpt=len(sub), hours=round(hrs, 3),
                n_det=tp_d + fp, n_ref=tp_r + fn, tp_det=tp_d, fp=fp,
                tp_ref=tp_r, fn=fn, recall=rec, precision=pre, f1=f1,
                fp_per_hour=fp / hrs if hrs else float('nan'),
                miss_per_hour=fn / hrs if hrs else float('nan'),
                det_per_hour=(tp_d + fp) / hrs if hrs else float('nan'),
                ref_per_hour=(tp_r + fn) / hrs if hrs else float('nan'))


def summarise(rows):
    out = {}
    for inc, itag in INCLUDES:
        for ptag, _ in PARAM_SETS:
            sub = [r for r in rows if tuple(r['include']) == inc and r['params'] == ptag]
            if not sub:
                continue
            key = '%s|%s' % (ptag, itag)
            out[key] = {
                'params': ptag, 'include': itag,
                'overall': {k: _agg(sub, k) for k in REFS},
                'by_lead': {lead: {k: _agg([r for r in sub if r['lead'] == lead], k)
                                   for k in REFS}
                            for lead in sorted(set(r['lead'] for r in sub))},
            }
    return out


# ── 输出 ───────────────────────────────────────────────────────────────
def _f(x, n=3):
    if x is None:
        return '-'
    if isinstance(x, float) and (np.isnan(x) or np.isinf(x)):
        return '-'
    return ('%.' + str(n) + 'f') % x


def print_matrix(summ):
    """核心表：参数组 × include 口径 × 参考源 -> recall / precision / F1。"""
    print()
    print('=' * 104)
    print('核心表（pooled）：只改参数或 include 口径，指标怎么动')
    print('=' * 104)
    h = '%-10s %-8s %-6s | %7s %7s %7s | %8s %8s %8s' % (
        '参数组', 'include', '参考', 'recall', 'precis', 'F1', '检出/h', '参考/h', '误报/h')
    print(h)
    print('-' * len(h))
    for inc, itag in INCLUDES:
        for ptag, _ in PARAM_SETS:
            d = summ.get('%s|%s' % (ptag, itag))
            if not d:
                continue
            for k in REFS:
                v = d['overall'][k]
                if not v:
                    continue
                print('%-10s %-8s %-6s | %7s %7s %7s | %8s %8s %8s' % (
                    ptag, itag, k, _f(v['recall']), _f(v['precision']), _f(v['f1']),
                    _f(v['det_per_hour'], 1), _f(v['ref_per_hour'], 1),
                    _f(v['fp_per_hour'], 1)))
            print('-' * len(h))


def print_detail(rows):
    print()
    print('=' * 116)
    print('逐 excerpt 明细')
    print('=' * 116)
    h = '%-4s %-7s %-9s %-8s %5s %5s | %7s %7s %7s | %8s %8s' % (
        'exc', '导联', '参数组', 'include', 'n_det', 'n_ref', 'recall', 'precis', 'F1',
        '检出/h', '误报/h')
    print(h)
    print('-' * len(h))
    for r in rows:
        for k in REFS:
            v = r['ref'][k]
            if not v:
                continue
            print('%-4d %-7s %-9s %-8s %5d %5d | %7s %7s %7s | %8s %8s' % (
                r['i'], r['lead'], r['params'],
                'N1N2N3' if tuple(r['include']) == (1, 2, 3) else 'N2only',
                v['n_det'], v['n_ref'], _f(v['recall']), _f(v['precision']), _f(v['f1']),
                _f(v['det_per_hour'], 1), _f(v['fp_per_hour'], 1)))
        if r['err']:
            print('     !! excerpt%d %s 出错：%s' % (r['i'], r['params'], r['err']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--cfg', default=None, help='只跑某个参数组（default/widefreq/loose）')
    ap.add_argument('--tag', default='')
    ap.add_argument('--no-write', action='store_true')
    a = ap.parse_args()

    idx = list(range(1, LD.N_EXCERPT + 1))
    if a.limit:
        idx = idx[:a.limit]
    psets = [p for p in PARAM_SETS if (a.cfg is None or p[0] == a.cfg)]
    if not psets:
        raise SystemExit('未知参数组 %r' % a.cfg)

    rows = []
    t_start = time.time()
    for inc, itag in INCLUDES:
        for ptag, pkw in psets:
            for i in idx:
                r = evaluate_one(i, inc, ptag, pkw)
                rows.append(r)
                print('  完成 excerpt%d  %-9s %-7s  检出 %3d  (%.1fs)%s' % (
                    i, ptag, itag, r['n_det_all'], r['sec'],
                    ('  出错：' + r['err']) if r['err'] else ''))
                sys.stdout.flush()

    summ = summarise(rows)
    print('\n总耗时 %.1f 分钟' % ((time.time() - t_start) / 60))
    print_matrix(summ)
    print_detail(rows)

    if not a.no_write:
        os.makedirs(OUTRES, exist_ok=True)
        os.makedirs(LOGDIR, exist_ok=True)
        sfx = ('_' + a.tag) if a.tag else ''
        jp = os.path.join(OUTRES, 'B1_YASA纺锤_汇总%s.json' % sfx)
        cp = os.path.join(OUTRES, 'B1_YASA纺锤_逐excerpt%s.csv' % sfx)
        with open(jp, 'w', encoding='utf-8') as f:
            json.dump({'rows': rows, 'summary': summ,
                       'config': {
                           'signal': '100 Hz / 0.3-35 Hz bandpass / 50 Hz notch / uV',
                           'hypno': 'DREAMS 5 s 技师标注 -> YASA 编码 (N4->N3), 上采样到样本级',
                           'match': 'overlap-based, one-to-many allowed',
                           'vis1_window': 'only first 1000 s (annotation truncated)',
                           'vis2_caveat': 'duration fixed at 1.00 s in source data',
                           'params': {p[0]: {k: str(v) for k, v in p[1].items()}
                                      for p in PARAM_SETS}}},
                      f, ensure_ascii=False, indent=1)
        with open(cp, 'w', encoding='utf-8-sig') as f:
            f.write('excerpt,lead,params,include,ref,window_s,n_det,n_ref,tp_det,fp,'
                    'tp_ref,fn,recall,precision,f1,det_per_hour,fp_per_hour,miss_per_hour\n')
            for r in rows:
                itag = 'N1N2N3' if tuple(r['include']) == (1, 2, 3) else 'N2only'
                for k in REFS:
                    v = r['ref'][k]
                    if not v:
                        continue
                    f.write('%d,%s,%s,%s,%s,%g-%g,%d,%d,%d,%d,%d,%d,%s,%s,%s,%s,%s,%s\n' % (
                        r['i'], r['lead'], r['params'], itag, k,
                        v['window'][0], v['window'][1], v['n_det'], v['n_ref'],
                        v['tp_det'], v['fp'], v['tp_ref'], v['fn'],
                        _f(v['recall'], 4), _f(v['precision'], 4), _f(v['f1'], 4),
                        _f(v['det_per_hour'], 3), _f(v['fp_per_hour'], 3),
                        _f(v['miss_per_hour'], 3)))
        print()
        print('已写出 %s' % jp)
        print('已写出 %s' % cp)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
