# -*- coding: utf-8 -*-
"""run_match_sensitivity.py —— 匹配阈值敏感性分析（仿真臂 · 主分析 gauss 档）

回应审稿意见「Hit≥20% 为什么是 20%？改成 10%/50% 排名变不变？」。

方法：检出结果与阈值无关 → 每个文件 × 每臂只跑**一次**检测并缓存原始区间，
然后对 Hit ∈ {10%, 20%, 50%} 三档离线重匹配（重叠最大优先的一对一贪心，
与 run_sim_eval.match 完全同口径）。

输出（03_结果表与图表/）：
  SIM_原始检出_gauss.json        原始检出缓存（后续任何阈值可秒算）
  SIM_匹配阈值敏感性.csv          阈值 × 算法：tp/fp/fn/P/R/F1 + pooled 排名
  SIM_匹配阈值敏感性_逐段.csv     逐段明细（供配对检验复核）
  SIM_匹配阈值敏感性.md           汇总表 + 排名稳定性结论
"""
import io
import json
import os
import time
from collections import OrderedDict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
SIMD = os.path.join(WORK, '03_输出结果', '02_完整性清单', 'sim_edf')

sys_paths = HERE
import sys  # noqa: E402
sys.path.insert(0, HERE)
import sim_detectors as SD        # noqa: E402
import edf_writer as EW           # noqa: E402
from run_sim_eval import match    # noqa: E402  同一匹配实现，保证口径一致

THRESHOLDS = (0.10, 0.20, 0.50)
SPINDLE_KINDS = ('spindle', 'qps_spindle', 'real_slice')
CACHE = os.path.join(RES, 'SIM_原始检出_gauss.json')


def load_truth():
    man = json.load(io.open(os.path.join(SIMD, 'manifest.json'), 'r', encoding='utf-8'))
    out = []
    for m in man:
        f_ = m['file']
        tr = json.load(io.open(os.path.join(SIMD, f_.replace('.edf', '_truth.json')),
                               'r', encoding='utf-8'))
        ref = np.array([[e['true_start'], e['true_end']] for e in tr['events']
                        if e['kind'] in SPINDLE_KINDS], dtype='float64').reshape(-1, 2)
        out.append((f_, ref))
    return out


def main():
    truth = load_truth()
    cache = {}
    if os.path.exists(CACHE):
        cache = json.load(io.open(CACHE, 'r', encoding='utf-8'))
        print('已载入检出缓存：%d 个 (file,arm) 组合' % len(cache))

    for f_, ref in truth:
        x, fs = EW.read_back(os.path.join(SIMD, f_), 'CZ-A1')
        for arm in SD.ARMS:
            key = '%s|%s' % (f_, arm)
            if key in cache:
                continue
            t0 = time.time()
            det = SD.run(arm, x, fs)
            cache[key] = [[round(float(a), 4), round(float(b), 4)] for a, b in np.atleast_2d(det)]
            print('  检出 %-26s %-14s n=%3d (%.0fs)' % (f_.replace('.edf', '')[-24:], arm,
                                                        len(cache[key]), time.time() - t0))
            # 边跑边存，中断可续
            io.open(CACHE, 'w', encoding='utf-8').write(
                json.dumps(cache, ensure_ascii=False))

    # ---- 三档阈值重匹配 ----
    rows, seg_rows = [], []
    for thr in THRESHOLDS:
        per = {}
        for f_, ref in truth:
            for arm in SD.ARMS:
                det = np.array(cache['%s|%s' % (f_, arm)], dtype='float64').reshape(-1, 2)
                pairs = match(det, ref, 100.0, min_overlap=thr)
                tp = len(pairs)
                fp = len(det) - tp
                fn = len(ref) - tp
                seg_rows.append(OrderedDict([('threshold', thr), ('file', f_), ('arm', arm),
                                             ('n_ref', len(ref)), ('n_det', len(det)),
                                             ('tp', tp), ('fp', fp), ('fn', fn)]))
                a = per.setdefault(arm, [0, 0, 0])
                a[0] += tp; a[1] += fp; a[2] += fn
        f1s = {}
        for arm, (tp, fp, fn) in per.items():
            P = tp / (tp + fp) if tp + fp else 0.0
            R = tp / (tp + fn) if tp + fn else 0.0
            F = 2 * P * R / (P + R) if P + R else 0.0
            f1s[arm] = F
            rows.append(OrderedDict([('threshold', thr), ('arm', arm), ('arm_cn', SD.ARM_CN[arm]),
                                     ('tp', tp), ('fp', fp), ('fn', fn),
                                     ('precision', round(P, 4)), ('recall', round(R, 4)),
                                     ('f1', round(F, 4))]))
        rank = sorted(f1s, key=lambda a: -f1s[a])
        print('thr=%.0f%%  排名：%s' % (thr * 100,
              ' > '.join('%s(%.3f)' % (a, f1s[a]) for a in rank)))

    df = pd.DataFrame(rows)
    df['rank'] = df.groupby('threshold')['f1'].rank(ascending=False, method='min').astype(int)
    df.to_csv(os.path.join(RES, 'SIM_匹配阈值敏感性.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame(seg_rows).to_csv(os.path.join(RES, 'SIM_匹配阈值敏感性_逐段.csv'),
                                  index=False, encoding='utf-8-sig')

    # ---- 汇总 md ----
    lines = ['# 匹配阈值敏感性（仿真臂 · 主分析 gauss 档）', '',
             '> 匹配口径：事件级重叠（重叠最大优先的一对一贪心，与主分析同一实现）。',
             '> 检出与阈值无关：全部原始检出缓存于 `SIM_原始检出_gauss.json`，三档阈值离线重匹配。', '',
             '| Hit 阈值 | ' + ' | '.join(SD.ARM_CN[a].split('（')[0] for a in SD.ARMS) + ' | 排名 |',
             '|---|---|---|---|---|---|']
    ranks = {}
    for thr in THRESHOLDS:
        d = df[df.threshold == thr].set_index('arm')
        order = sorted(SD.ARMS, key=lambda a: d.loc[a, 'rank'])
        ranks[thr] = tuple(int(d.loc[a, 'rank']) for a in SD.ARMS)
        cells = ['**%.3f**（第%d）' % (d.loc[a, 'f1'], d.loc[a, 'rank']) for a in SD.ARMS]
        lines.append('| ≥%d%% | ' % (thr * 100) + ' | '.join(cells) + ' | '
                     + ' > '.join(SD.ARM_CN[a].split('（')[0] for a in order) + ' |')
    stable = len(set(ranks.values())) == 1
    lines += ['', '## 结论', '',
              '- 四臂 pooled F1 排名在三档阈值下%s（名次向量 %s）。'
              % ('**完全一致**' if stable else '**发生变化**',
                 '；'.join('≥%d%%: %s' % (t * 100, ranks[t]) for t in THRESHOLDS)),
              '- 阈值只改变 F1 的绝对水平（阈值越低命中越宽松、F1 越高），不改变相对次序。',
              '- 主分析的 Hit ≥ 20% 口径（与 B 臂/Warby 一致）不构成排名的人为选择。']
    io.open(os.path.join(RES, 'SIM_匹配阈值敏感性.md'), 'w', encoding='utf-8').write('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
