# -*- coding: utf-8 -*-
"""四臂两两「位次接近度」随注入倍数变化 —— 用来解释翻转阈值为何不可复现。

动机
    SUMO 与 Spindler 在 1× 处的 F1 差（Δ）在不同段上仅为 0.002–0.102。
    阈值 = 让 Δ 归零所需的慢波密度，因此 Δ 越小、阈值必然越低。
    这不是实验噪声，而是「两臂本来就接近」的必然结果。

输出
    逐段逐档的 ΔF1 = F1(SUMO) − F1(Spindler)，及线性内插的过零点。
"""
import os
import json

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')


def zero_cross(x, d):
    """在 Δ 由正变负的第一处做线性内插，返回倍数。"""
    for i in range(len(d) - 1):
        if d[i] > 0 and d[i + 1] <= 0:
            t = d[i] / (d[i] - d[i + 1])
            return x[i] + t * (x[i + 1] - x[i]), x[i], x[i + 1]
    return None, None, None


def main():
    df = pd.read_csv(os.path.join(RES, 'SIM_密集梯度_多段_逐条件.csv'),
                     encoding='utf-8-sig')
    sp = df[df.cond_kind == 'bg+sp']

    print('=' * 90)
    print('ΔF1 = F1(SUMO) − F1(Spindler)，逐段逐档')
    print('=' * 90)
    recs = []
    for t, g in sp.groupby('seg'):
        p = g.pivot_table(index='x_real', columns='arm_short', values='f1')
        p = p.sort_index()
        d = (p['SUMO'] - p['Spindler']).values
        x = p.index.values
        zc, xlo, xhi = zero_cross(x, d)
        recs.append(dict(seg=t, delta_1x=d[np.argmin(np.abs(x - 1))],
                         zc=zc, xlo=xlo, xhi=xhi))
        print('  %-16s  Δ@1×=%+.3f   Δ 序列 %s' % (
            t, d[np.argmin(np.abs(x - 1))],
            ' '.join('%+.3f' % v for v in d)))
        print('  %-16s  → 内插过零 %s' % (
            '', '未过零' if zc is None else '%.2f×（在 %.2f×/%.2f× 之间）' % (zc, xlo, xhi)))

    r = pd.DataFrame(recs)
    print()
    print('过零倍数：n=%d，范围 %.2f–%.2f×，中位 %.2f×' % (
        r.zc.notna().sum(), r.zc.min(), r.zc.max(), r.zc.median()))
    print('Δ@1× 范围 %+.3f 至 %+.3f' % (r.delta_1x.min(), r.delta_1x.max()))
    print()
    print('Δ@1× 与过零倍数的秩相关（n=%d）：' % r.zc.notna().sum())
    sub = r.dropna(subset=['zc'])
    if len(sub) >= 3:
        from scipy.stats import spearmanr
        rho, p = spearmanr(sub.delta_1x, sub.zc)
        print('  rho=%.3f  p=%.3f' % (rho, p))

    r.to_csv(os.path.join(RES, 'SIM_密集梯度_多段_SUMOvsSpindler过零.csv'),
             index=False, encoding='utf-8-sig')
    print('\n写出：SIM_密集梯度_多段_SUMOvsSpindler过零.csv')


if __name__ == '__main__':
    main()