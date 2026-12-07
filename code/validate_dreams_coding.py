# -*- coding: utf-8 -*-
"""用「事件的生理分布」反过来验证 DREAMS 分期编码映射。

原理（不依赖任何外部文档，纯用生理学事实）：
  · 睡眠纺锤（spindle）压倒性出现在 **N2**，偶见 N3，几乎不出现在 W/REM/N1；
  · K-复合波（K-complex）主要出现在 **N2**，其次 N3。

所以：把每个检出事件的 onset 换算成 epoch 下标，取该 epoch 的分期编码，
统计分布。**出现最多的那个编码就等于 N2**。这能独立地把映射钉死。

当前假设映射：5=W, 4=REM, 3=N1, 2=N2, 1=N3, 0=N4
"""

import io
import os
import sys
from collections import Counter, defaultdict

import numpy as np

EX = 'D:/1-学习（专业）/刘珊（论文，机器学习项目）/脑电分析/N2算法横评_文献集/论文一_工作区/01_数据集/dreams/extracted'
EPOCH = 5.0
L = []
P = L.append


def load_hyp(path):
    v = []
    for ln in io.open(path, encoding='utf-8'):
        ln = ln.strip()
        if not ln or ln.startswith('['):
            continue
        try:
            v.append(int(float(ln)))
        except ValueError:
            pass
    return np.array(v, dtype='int32')


def load_events(path):
    """读 onset/duration 两列文本，返回 [(onset, dur), ...]。"""
    ev = []
    for ln in io.open(path, encoding='utf-8'):
        ln = ln.strip()
        if not ln or ln.startswith('['):
            continue
        parts = ln.replace(',', ' ').split()
        if len(parts) < 1:
            continue
        try:
            on = float(parts[0])
            du = float(parts[1]) if len(parts) > 1 else 0.0
            ev.append((on, du))
        except ValueError:
            pass
    return ev


for db, pref in [('spindles', 'Visual_scoring1'), ('kcomplexes', 'Visual_scoring1')]:
    d = os.path.join(EX, db)
    if not os.path.isdir(d):
        continue
    P('===== %s =====' % db)
    # 每个 excerpt 一份 hypnogram，命名 Hypnogram_excerptN.txt
    hyps = sorted([f for f in os.listdir(d) if f.startswith('Hypnogram_excerpt')])
    agg_all = Counter()
    agg_sp = Counter()
    P('  %-28s %8s %8s   %s' % ('excerpt', '事件数', 'epoch数', '事件所在分期编码分布'))
    for hf in hyps:
        key = hf.replace('Hypnogram_excerpt', '').replace('.txt', '')
        hp = os.path.join(d, hf)
        hyp = load_hyp(hp)
        # 找到对应的标注文件
        cand = [f for f in os.listdir(d)
                if f.startswith(pref) and f.endswith('excerpt%s.txt' % key)]
        if not cand:
            continue
        ev = load_events(os.path.join(d, cand[0]))
        c = Counter()
        for on, du in ev:
            i = int(on // EPOCH)
            if 0 <= i < len(hyp):
                c[int(hyp[i])] += 1
        agg_all.update(c)
        agg_sp.update(Counter({k: v for k, v in c.items()}))
        P('  %-28s %8d %8d   %s' % (cand[0][:28], len(ev), len(hyp),
                                    {k: c[k] for k in sorted(c)}))
    P('')
    P('  汇总：事件所在 epoch 的编码分布 %s' % {k: agg_all[k] for k in sorted(agg_all)})
    tot = sum(agg_all.values())
    if tot:
        P('  占比：' + '  '.join('%d=%.1f%%' % (k, agg_all[k] * 100.0 / tot)
                                 for k in sorted(agg_all)))
        top = agg_all.most_common(1)[0][0]
        P('  >>> 事件最集中的编码 = %d' % top)
        P('  >>> 若生理假设成立（纺锤/K复合波主要在 N2），则该编码 = N2')
    P('')

# 补充：整段记录的编码占比（对照）
P('===== 对照：这些 excerpt 的分期编码总占比 =====')
d = os.path.join(EX, 'spindles')
tot_c = Counter()
for hf in sorted([f for f in os.listdir(d) if f.startswith('Hypnogram_excerpt')]):
    v = load_hyp(os.path.join(d, hf))
    tot_c.update(v.tolist())
s = sum(tot_c.values())
P('  ' + '  '.join('%d=%.1f%%' % (k, tot_c[k] * 100.0 / s) for k in sorted(tot_c)))
P('  合计 %d epoch' % s)

io.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '_运行日志', '_dreams_validate.log'),
        'w', encoding='utf-8').write('\n'.join(L) + '\n')
print('ok')
