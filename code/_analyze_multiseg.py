# -*- coding: utf-8 -*-
"""多段复测结果统计：翻转阈值分布 + 名次一致性。

回答三件事：
  1) 每段在 1× 处的名次是否与真实臂一致（SUMO > Spindler > OSPN > YASA）
  2) 每段何时第一次偏离 1× 名次（= 翻转阈值），离散分布有多宽
  3) 在「截止到某倍数」的口径下，名次一致段数占比随倍数怎么变
"""
import os
import json

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')

TRUE = ['SUMO', 'Spindler', 'OSPN', 'YASA']


def order_at(g, target):
    """取最接近 target 倍数的档，返回按 F1 降序的臂序。"""
    xs = np.unique(g.x_real.values)
    near = xs[np.argmin(np.abs(xs - target))]
    gg = g[np.isclose(g.x_real, near)].set_index('arm_short')['f1']
    return near, gg, gg.sort_values(ascending=False).index.tolist()


def main():
    df = pd.read_csv(os.path.join(RES, 'SIM_密集梯度_多段_逐条件.csv'),
                     encoding='utf-8-sig')
    sp = df[df.cond_kind == 'bg+sp'].copy()
    segs = sorted(sp.seg.unique())

    print('=' * 92)
    print('A. 各段在 1× 处的名次（真值 = 真实臂 SUMO > Spindler > OSPN > YASA）')
    print('=' * 92)
    base_ok = 0
    for t in segs:
        g = sp[sp.seg == t]
        near, gg, order = order_at(g, 1.0)
        mark = 'OK ' if order == TRUE else 'DIFF'
        base_ok += (order == TRUE)
        print('  %-16s x=%5.2f  %s  %s' % (
            t, near, mark, ' > '.join('%s(%.3f)' % (k, gg[k]) for k in order)))
    print('  → 1× 处与真实臂同序：%d/%d 段' % (base_ok, len(segs)))

    # 每段「首次偏离自身 1× 名次」的最小倍数
    print()
    print('=' * 92)
    print('B. 每段首次偏离「自身 1× 名次」的倍数（段内翻转点）')
    print('=' * 92)
    first = {}
    for t in segs:
        g = sp[sp.seg == t]
        _, _, o1 = order_at(g, 1.0)
        xs = np.unique(g.x_real.values)
        fi = None
        for x in xs:
            if x < 0.45:
                continue
            _, _, o = order_at(g, x)
            if o != o1:
                fi = (x, o)
                break
        first[t] = fi
        if fi is None:
            print('  %-16s 未翻转（至 x=%.1f）' % (t, xs.max()))
        else:
            print('  %-16s x=%6.2f  → %s' % (t, fi[0], ' > '.join(fi[1])))

    # 首次偏离「真实臂名次」的倍数
    print()
    print('=' * 92)
    print('C. 每段首次偏离「真实臂名次」的倍数（这才是可对外宣称的翻转阈值）')
    print('=' * 92)
    dev = {}
    for t in segs:
        g = sp[sp.seg == t]
        xs = np.unique(g.x_real.values)
        d0 = None
        for x in xs:
            _, _, o = order_at(g, x)
            if o != TRUE:
                d0 = x
                break
        dev[t] = d0
        print('  %-16s 首次偏离真值序 x=%s' %
              (t, '未偏离（全程）' if d0 is None else '%.2f' % d0))

    print()
    print('=' * 92)
    print('D. 名次一致段数 随「最高倍数」变化')
    print('=' * 92)
    table = []
    for cut in [1, 2, 4, 8, 16, 32, 64]:
        ok = 0
        tot = 0
        bad = []
        for t in segs:
            g = sp[sp.seg == t]
            sub = g[g.x_real <= cut * 1.0001]
            if sub.empty:
                continue
            near, gg, order = order_at(sub, sub.x_real.max())
            tot += 1
            if order == TRUE:
                ok += 1
            else:
                bad.append('%s@%.1fx' % (t.split('_')[0] + ':' + t.split('_')[1][1:], near))
        table.append(dict(cut=cut, ok=ok, tot=tot))
        print('  x ≤ %3d× : %d/%d 段同序%s' % (
            cut, ok, tot, ('   偏离: ' + ', '.join(bad)) if bad else ''))

    # 汇总 CSV
    out = pd.DataFrame(table)
    out.to_csv(os.path.join(RES, 'SIM_密集梯度_多段_名次一致性.csv'),
               index=False, encoding='utf-8-sig')
    with open(os.path.join(RES, 'SIM_密集梯度_多段_阈值分布.json'), 'w',
              encoding='utf-8') as f:
        json.dump(dict(first_dev_vs_1x={k: (None if v is None else v[0])
                                        for k, v in first.items()},
                       first_dev_vs_truth=dev,
                       n_seg=len(segs),
                       order_at_1x_matches_truth=base_ok),
                  f, ensure_ascii=False, indent=1)
    print('\n写出：SIM_密集梯度_多段_名次一致性.csv / SIM_密集梯度_多段_阈值分布.json')


if __name__ == '__main__':
    main()