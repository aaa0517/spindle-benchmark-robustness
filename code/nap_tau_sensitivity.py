#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""nap_tau_sensitivity.py —— NAP 臂 onset 匹配阈值 τ 敏感性（复用检测缓存，不重跑检测）

背景：§3.7 主口径 τ = 0.5 s（与 §3.6 专家间一致性同口径）。NAP 标注为 onset-only，
匹配容差是口径选择之一，须检验四臂排序是否依赖单一容差。
本脚本对 τ = 0.3 / 0.5 / 1.0 s 三档重算 pooled F1：
  - 检出事件全部来自 03_输出结果/.../NAP_外部验证/_det_*.json 缓存；
  - 参考起点来自 D:/NAP_ext/annotations 标注文件（onset-only）；
  - 聚合口径与 run_nap_arms.py 完全一致（pooled 计数求和 + 排除无参考记录）。

【输出】03_输出结果/03_结果表与图表/NAP_外部验证/nap_tau_sensitivity.csv
"""
import os
import re
import sys
import glob
import json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from run_nap_arms import parse_annotation, n2_intervals, in_intervals, OUT

NAP = r'D:\NAP_ext'
ANN = os.path.join(NAP, 'annotations')

TAUS = [0.3, 0.5, 1.0]
ARMS = ['sumo', 'spindler', 'yasa', 'ospn']
CHANNELS = ['C3', 'C4', 'Cz', 'Fz']


def onset_hits(det_onsets, ref_onsets, tau):
    """与 run_nap_arms.onset_match 同一套贪心一对一，只返回命中数。"""
    det = sorted(float(t) for t in det_onsets)
    used = np.zeros(len(det), dtype=bool)
    hits = 0
    for r in sorted(float(t) for t in ref_onsets):
        best, bestd = -1, tau + 1e-9
        for i, d in enumerate(det):
            if used[i]:
                continue
            dd = abs(d - r)
            if dd <= bestd:
                best, bestd = i, dd
        if best >= 0:
            used[best] = True
            hits += 1
    return hits


def main():
    # 1) 从检测缓存文件名重建 记录×通道 清单（不依赖 raw/ 是否还在）
    det_files = sorted(glob.glob(os.path.join(OUT, '_det_*.json')))
    recs = {}   # stem -> ann path
    for p in det_files:
        stem = os.path.basename(p)[len('_det_'):-len('.json')]
        stem = stem.rsplit('_', 1)[0]           # 去掉尾部通道名
        if stem in recs:
            continue
        m = re.match(r'(suj\d+)_l(\d)nap_day(\d)', stem)
        if not m:
            continue
        sj, day = m.group(1), m.group(3)
        cand = [q for q in glob.glob(os.path.join(ANN, '%s_nap_day%s*' % (sj, day)))
                if q.endswith('.txt')]
        if cand:
            recs[stem] = cand[0]
    print('缓存覆盖记录 %d 条、检出文件 %d 个' % (len(recs), len(det_files)))

    # 2) 组装 (rec, ch, arm, inc) -> {det_on, ref_on}
    per = {}
    for p in det_files:
        base = os.path.basename(p)[len('_det_'):-len('.json')]
        stem, ch = base.rsplit('_', 1)
        if stem not in recs or ch not in CHANNELS:
            continue
        ann = parse_annotation(recs[stem])
        n2iv = n2_intervals(ann['stage'])
        sp_all = sorted(ann['spindle_onset'])
        sp_n2 = [t for t in sp_all if in_intervals(t, n2iv)]
        with open(p, 'r', encoding='utf-8') as f:
            dets = json.load(f)
        for arm in ARMS:
            if arm not in dets:
                continue
            ev = np.asarray(dets[arm], dtype=np.float64).reshape(-1, 2)
            for inc, r_on in (('all', sp_all), ('N2only', sp_n2)):
                if inc == 'all':
                    d_on = [float(s) for s, _ in ev]
                else:
                    d_on = [float(s) for s, _ in ev if in_intervals(s, n2iv)]
                per[(stem, ch, arm, inc)] = dict(det_on=d_on, ref_on=list(map(float, r_on)))

    # 3) 排除无参考记录（与主脚本同口径：任一行 n_ref>0 即保留该记录）
    ok = {k[0] for k, v in per.items() if v['ref_on']}
    print('有效记录（n_ref>0）%d 条' % len(ok))

    # 4) 三档 τ × pooled 聚合
    rows = []
    for tau in TAUS:
        agg = {}
        for (rec, ch, arm, inc), v in per.items():
            if rec not in ok:
                continue
            h = onset_hits(v['det_on'], v['ref_on'], tau)
            a = agg.setdefault((arm, ch, inc), [0, 0, 0])
            a[0] += len(v['det_on'])
            a[1] += len(v['ref_on'])
            a[2] += h
        for (arm, ch, inc), (nd, nr, h) in sorted(agg.items()):
            prec = h / nd if nd else float('nan')
            rec_ = h / nr if nr else float('nan')
            f1 = 2 * prec * rec_ / (prec + rec_) if (prec and rec_ and (prec + rec_)) else 0.0
            rows.append(dict(tau=tau, arm=arm, ch=ch, include=inc,
                             n_det=nd, n_ref=nr, hits=int(h),
                             precision=round(prec, 4), recall=round(rec_, 4),
                             f1=round(f1, 4)))

    import pandas as pd
    df = pd.DataFrame(rows)
    out_csv = os.path.join(OUT, 'nap_tau_sensitivity.csv')
    df.to_csv(out_csv, index=False, encoding='utf-8-sig')
    print('已写出', out_csv)

    # 5) 摘要：每 τ×口径 打印四臂排序
    lines = []
    for tau in TAUS:
        lines.append('tau = %.1f s' % tau)
        for inc in ('all', 'N2only'):
            lines.append('  [%s]' % inc)
            for ch in CHANNELS:
                s = df[(df.tau == tau) & (df.include == inc) & (df.ch == ch)]
                s = s.sort_values('f1', ascending=False)
                line = '   %-3s ' % ch + ' > '.join(
                    '%s %.3f' % (a, f) for a, f in zip(s.arm, s.f1))
                lines.append(line)
    report = '\n'.join(lines)
    print('\n===== 排序摘要 =====')
    print(report)
    with open(os.path.join(OUT, 'nap_tau_sensitivity_report.txt'), 'w',
              encoding='utf-8') as f:
        f.write(report + '\n')


if __name__ == '__main__':
    main()
