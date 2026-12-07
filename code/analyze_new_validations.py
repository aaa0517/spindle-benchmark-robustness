# -*- coding: utf-8 -*-
"""汇总两项新验证：DREAMS 真实专家标注 + 慢波注入；Sleep-EDF 纯背景机制。

输出一个可直接写入论文的 JSON 摘要，并在终端打印关键数。
"""
import io
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')

ARMS = ['YASA', 'Spindler', 'SUMO', 'OSPN']


def zero_cross(x, d):
    for i in range(len(d) - 1):
        if d[i] > 0 >= d[i + 1]:
            t = d[i] / (d[i] - d[i + 1])
            return float(x[i] + t * (x[i + 1] - x[i]))
    return None


def analyze_realref():
    p = os.path.join(RES, 'SIM_密集梯度_真实标注_逐条件.csv')
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p, encoding='utf-8-sig')

    def pooled(g):
        """pooled 口径：先加总 TP/检出/参考，再算 P、R、F1（与论文主表同式）。

        ⚠️ 不能用 pivot_table 默认的逐段平均：两者数值与方向都可能不同
           （实测 ALL 0× 的 SUMO：pooled .579 vs 逐段均值 .573；过零 0.29× vs 3.35×）。
        """
        nd, nr = int(g.n_det.sum()), int(g.n_ref.sum())
        tpd, tpr = int(g.tp_det.sum()), int(g.tp_ref.sum())
        P = tpd / nd if nd else 0.0
        R = tpr / nr if nr else 0.0
        return dict(f1=(2 * P * R / (P + R)) if (P + R) else 0.0,
                    P=P, R=R, n_det=nd, n_ref=nr)

    out = {}
    for scope, sub in [('ALL', df)] + [(ld, df[df.lead == ld])
                                      for ld in ('C3-A1', 'CZ-A1')]:
        if sub.empty:
            continue
        rows = {}
        for m in sorted(sub.x_real.unique()):
            g = sub[np.isclose(sub.x_real, m)]
            rows[float(m)] = {a: pooled(g[g.arm_short == a])['f1'] for a in ARMS}
        p1 = pd.DataFrame(rows).T.sort_index()
        if not set(ARMS).issubset(p1.columns):
            continue
        d = (p1['SUMO'] - p1['Spindler']).values
        zc = zero_cross(p1.index.values, d)
        base = p1.loc[0.0].sort_values(ascending=False).index.tolist()
        first = None
        for x in p1.index:
            if x <= 0:
                continue
            if p1.loc[x].sort_values(ascending=False).index.tolist() != base:
                first = float(x)
                break
        out[scope] = dict(
            n_excerpt=int(sub.excerpt.nunique()),
            f1_at_0x={k: round(float(p1.loc[0.0, k]), 3) for k in ARMS},
            order_at_0x=base,
            sumo_spindler_zero_cross=zc,
            first_flip=first,
            f1_by_density={str(float(x)): {k: round(float(p1.loc[x, k]), 3)
                                           for k in ARMS} for x in p1.index},
            n_ref_at_0x=int(sub[sub.x_real == 0].n_ref.sum()),
        )
    return out


def analyze_sleepedf():
    p = os.path.join(RES, 'SIM_密集梯度_SleepEDF纯背景_逐条件.csv')
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p, encoding='utf-8-sig')
    p1 = df.pivot_table(index=['seg', 'x_real'], columns='arm_short',
                        values='det_per_h')
    rel = pd.DataFrame(index=sorted(df.x_real.unique()), columns=ARMS,
                       dtype=float)
    for m in rel.index:
        for a in ARMS:
            vals = []
            for t in p1.index.get_level_values(0).unique():
                b = p1.loc[(t, 0.0), a]
                if b > 0:
                    vals.append(p1.loc[(t, m), a] / b)
            rel.loc[m, a] = np.mean(vals) if vals else np.nan
    return dict(n_seg=int(df.seg.nunique()),
                channel='Fpz-Cz',
                relative_to_0x={str(float(m)): {a: round(float(rel.loc[m, a]), 3)
                                                for a in ARMS} for m in rel.index})


def main():
    rr = analyze_realref()
    se = analyze_sleepedf()
    out = dict(realref=rr, sleepedf=se)
    p = os.path.join(RES, '新验证_20261204_汇总.json')
    with io.open(p, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('写出:', p)

    if rr:
        print('\n' + '=' * 90)
        print('A. DREAMS 真实专家标注 + 注入慢波（8 段，vis1 前 1000 s）')
        print('=' * 90)
        for scope, v in rr.items():
            print('  [%s] n=%d  n_ref=%d  0×序=%s  0×F1=%s' %
                  (scope, v['n_excerpt'], v['n_ref_at_0x'],
                   '>'.join(v['order_at_0x']),
                   ' '.join('%s=%.3f' % (a, v['f1_at_0x'][a]) for a in ARMS)))
            print('        SUMO-Spindler 过零=%s  首次名次变化=%s' %
                  ('-' if v['sumo_spindler_zero_cross'] is None
                   else '%.2f×' % v['sumo_spindler_zero_cross'],
                   '-' if v['first_flip'] is None else '%.2f×' % v['first_flip']))
            if scope == 'ALL':
                for m, d in v['f1_by_density'].items():
                    print('       %6s×  %s' % (m, ' '.join(
                        '%s=%.3f' % (a, d[a]) for a in ARMS)))
    else:
        print('\nA. 真实标注实验尚未产出')

    if se:
        print('\n' + '=' * 90)
        print('B. Sleep-EDF 独立库纯背景机制（%d 段，Fpz-Cz，相对 0× 检出数比）' % se['n_seg'])
        print('=' * 90)
        for m, d in se['relative_to_0x'].items():
            print('  %6s×  %s' % (m, ' '.join('%s=%.2f' % (a, d[a]) for a in ARMS)))
    else:
        print('\nB. Sleep-EDF 验证尚未产出')


if __name__ == '__main__':
    main()