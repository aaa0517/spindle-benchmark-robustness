#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""match_sensitivity_one_to_one.py —— ⭐ v36 新增：配对匹配方式敏感性 + 一对多计数示例

【背景】
  论文 §2.3 对匹配主口径的描述（重叠时长 ≥ 参考事件 20%）与实现（任意重叠布尔）
  不一致；且主口径允许一对多，Precision/Recall 计数存在「一检多参考」的基数歧义。
  本脚本为 v36 补：
    (1) 三种匹配方式（hit 任意重叠 / intersect IoU 一对一贪心 / onset 起点差一对一贪心）
        在全部 7 臂 × vis1 8 段上的 pooled F1，验证排序是否随匹配方式改变；
    (2) 找一个真实「一检多参考」的具体段，给出 tp_det ≠ tp_ref 的计数示例，
        说明「P 计一次、R 计多次」的实际含义与大小。

【口径】
  - 检测：_detcache/*.npz（与 run_cascade.py 同一缓存，全时段检测）
  - 参考：vis1 窗口 (0, 1000) s，与全项目一致
  - 逐段匹配 → 先加总计数再算 pooled（与主表一致）
  - hit:     任意重叠，布尔计数（tp_det / tp_ref 可分）
  - intersect: IoU > 0.2 且一对一贪心（tp_det == tp_ref）
  - onset:   |Δstart| < 0.5 s 且一对一贪心（tp_det == tp_ref）

【产物】
  - 03_输出结果/03_结果表与图表/匹配方式敏感性.{csv,json}
  - 摘要信息打印到 stdout
"""
import os
import sys
import json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
CACHE = os.path.join(HERE, '_运行日志', '_detcache')
RESDIR = os.path.join(WORK, '03_输出结果', '03_结果表与图表')

sys.path.insert(0, HERE)
import spindler as SP            # noqa: E402
import load_dreams_spindle as LD # noqa: E402

WIN = (0.0, 1000.0)
GRID_SEC = 5.0

ARMS = [
    ('B1_default', 'YASA'),
    ('B1_widefreq', 'YASA'),
    ('B1_loose', 'YASA'),
    ('B2_self', 'Spindler'),
    ('B2_oracle', 'Spindler'),
    ('B4_sumo', 'SUMO'),
    ('B5_ospn', 'OpenSpindleNet'),
]


def load_cache(arm):
    p = os.path.join(CACHE, '%s.npz' % arm)
    if not os.path.exists(p):
        return None
    z = np.load(p)
    return {int(k[2:]): z[k] for k in z.files}


def prf(tp_d, fp, tp_r, fn):
    R = tp_r / (tp_r + fn) if (tp_r + fn) else 0.0
    P = tp_d / (tp_d + fp) if (tp_d + fp) else 0.0
    F1 = 2 * R * P / (R + P) if (R + P) else 0.0
    return R, P, F1


def win_filter(ev, t0, t1):
    ev = np.asarray(ev, dtype='float64').reshape(-1, 2)
    if ev.shape[0] == 0:
        return ev
    return ev[(ev[:, 0] >= t0) & (ev[:, 1] <= t1)]


def match_one(ev, refs, method):
    """统一入口：返回 dict(tp_det, tp_ref, fp, fn, recall, precision, f1)。"""
    return SP.match_events_multi(ev, refs, method=method)


def main():
    os.makedirs(RESDIR, exist_ok=True)

    # 参考事件（vis1，8 段）
    refs = {}
    for i in range(1, 9):
        L = LD.load_excerpt(i, tmax=WIN[1])
        ev = L['events'].get('vis1')
        refs[i] = None if ev is None else LD.in_window(ev, WIN[0], WIN[1])

    rows, seg_rows = [], []
    example = None
    for arm, alg in ARMS:
        cache = load_cache(arm)
        if cache is None:
            print('  [跳过] %s 无缓存' % arm)
            continue
        for method in ('hit', 'intersect', 'onset'):
            tp_d = tp_r = fp = fn = 0
            seg_ok = 0
            for i in sorted(refs):
                if i not in cache or refs[i] is None:
                    continue
                ev = win_filter(cache[i], *WIN)
                m = match_one(ev, refs[i], method)
                # 计数示例：找 hit 口径下 tp_det != tp_ref 且二者都>0 的第一个段
                if (method == 'hit' and example is None
                        and m['tp_det'] != m['tp_ref'] and m['tp_det'] > 0
                        and m['tp_ref'] > 0):
                    # 复现计数关系：多少个检出至少命中一参考；多少个参考被至少一检出命中
                    ov = (ev[:, 0:1] < refs[i][None, :, 1]) & (ev[:, 1:2] > refs[i][None, :, 0])
                    det_idx = np.where(ov.any(axis=1))[0]
                    ref_idx = np.where(ov.any(axis=0))[0]
                    # 找出被同一检出覆盖多个参考、或被多个检出覆盖的参考
                    example = dict(
                        arm=arm, excerpt=i, n_det=int(ev.shape[0]),
                        n_ref=int(refs[i].shape[0]),
                        tp_det=m['tp_det'], tp_ref=m['tp_ref'],
                        fp=m['fp'], fn=m['fn'],
                        f1_hit=m['f1'],
                        n_multi_hit_det=int((ov.sum(axis=1) > 1).sum()),
                        n_multi_hit_ref=int((ov.sum(axis=0) > 1).sum()),
                        # intersect/onset 的 tp 作对照
                        tp_intersect=match_one(ev, refs[i], 'intersect')['tp_det'],
                        tp_onset=match_one(ev, refs[i], 'onset')['tp_det'])
                    # 附一个具体的一检多参考实例（det 起止、两个参考起止）
                    for di in det_idx:
                        cols = np.where(ov[di])[0]
                        if len(cols) >= 2:
                            example['det_span'] = [float(x) for x in ev[di]]
                            example['ref_spans'] = [[float(x) for x in refs[i][j]] for j in cols[:3]]
                            example['n_ref_covered_by_this_det'] = int(len(cols))
                            break
                tp_d += m['tp_det']; tp_r += m['tp_ref']
                fp += m['fp']; fn += m['fn']
                R, P, F1 = prf(m['tp_det'], m['fp'], m['tp_ref'], m['fn'])
                seg_rows.append(dict(arm=arm, method=method, excerpt=i,
                                     n_det=m['n_det'], n_ref=m['n_ref'],
                                     tp_det=m['tp_det'], tp_ref=m['tp_ref'],
                                     fp=m['fp'], fn=m['fn'], f1=F1))
                seg_ok += 1
            R, P, F1 = prf(tp_d, fp, tp_r, fn)
            rows.append(dict(arm=arm, algorithm=alg, method=method,
                             n_det=tp_d + fp, n_ref=tp_r + fn,
                             tp_det=tp_d, tp_ref=tp_r, fp=fp, fn=fn,
                             recall=R, precision=P, f1=F1, n_excerpt=seg_ok))

    df = pd.DataFrame(rows)
    csv = os.path.join(RESDIR, '匹配方式敏感性.csv')
    df.to_csv(csv, index=False, encoding='utf-8-sig')
    print('CSV -> %s' % csv)

    # 打印主表（pooled，7 臂 × 3 方式）
    print('\n=== 匹配方式敏感性（vis1 pooled，7 臂）===')
    print('%-14s %-11s %8s %8s %8s %8s %8s' % ('臂', '方式', 'n_det', 'tp_det', 'tp_ref', 'F1', 'n_excerpt'))
    for _, r in df.iterrows():
        print('%-14s %-11s %8d %8d %8d %8.3f %8d' % (
            r.arm, r.method, r.n_det, r.tp_det, r.tp_ref, r.f1, r.n_excerpt))

    # 排序是否改变
    print('\n=== 三种方式下的排序（recall 相同则精读 F1）===')
    for method in ('hit', 'intersect', 'onset'):
        sub = df[df.method == method].sort_values('f1', ascending=False)
        print('%-10s: %s' % (method, ' > '.join('%s(%.3f)' % (r.arm, r.f1) for r in sub.itertuples())))

    if example:
        print('\n=== 一对多计数示例 ===')
        print(json.dumps(example, ensure_ascii=False, indent=2))
    else:
        print('\n⚠️ 未找到 tp_det != tp_ref 且两者>0 的段（8 段全部 tp_det==tp_ref？）')

    out = dict(rows=rows, seg_rows=seg_rows, example=example,
               config=dict(
                   question='匹配方式（任意重叠 / IoU 一对一 / onset 一对一）是否改变 pooled F1 与排序；'
                            '一对多计数在真实数据中的规模',
                   window=WIN, ref='vis1',
                   methods=dict(hit='任意重叠，布尔计数，允许一对多（主口径实现）',
                                intersect='IoU>0.2 一对一贪心',
                                onset='|Δstart|<0.5s 一对一贪心'),
                   arms=ARMS))
    pj = os.path.join(RESDIR, '匹配方式敏感性.json')
    with open(pj, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print('\nJSON -> %s' % pj)


if __name__ == '__main__':
    main()