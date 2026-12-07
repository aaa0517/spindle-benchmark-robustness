# -*- coding: utf-8 -*-
"""单段（patient1 t16671.5，1800 s）密集梯度 vs 多段同名段：交叉核对 8.2×。

单段实验的阶梯里就有 8.1818×，与多段实验 patient6_t16240 的 8.1905× 数值几乎相同，
但这是两段不同的背景。此脚本把两边的逐档 F1 并排，看「翻转点重合」是不是巧合。
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')


def main():
    one = pd.read_csv(os.path.join(RES, 'SIM_慢波密集梯度_逐条件.csv'),
                      encoding='utf-8-sig')
    print('单段表列：', list(one.columns))
    print('单段 arm 取值：', one['arm'].unique() if 'arm' in one.columns else 'NA')

    arm_col = 'arm' if 'arm' in one.columns else 'arm_short'
    kind_col = 'cond_kind'
    sp = one[one[kind_col] == 'bg+sp']

    print()
    print('=' * 84)
    print('单段 patient1 t16671.5 (1800 s) 逐档 pooled F1')
    print('=' * 84)
    piv = sp.pivot_table(index='x_real', columns=arm_col, values='f1')
    print(piv.round(3).to_string())

    print()
    print('各档名次：')
    for x in piv.index:
        row = piv.loc[x].dropna()
        print('  x=%6.2f  %s' % (x, ' > '.join('%.3f' % row[k] for k in
                                              row.sort_values(ascending=False).index)))


if __name__ == '__main__':
    main()