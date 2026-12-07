# -*- coding: utf-8 -*-
"""反推 DREAMS hypnogram 的编码含义。

不用猜——用统计特征定位：
  · 清醒（W）必然在记录的**开头与结尾**富集；
  · REM 通常在**后半段**富集且呈周期性；
  · N3/N4（深睡）集中在**前半夜**；
  · 只有 1 个编码会出现在"整夜的第一段"。
"""

import io
import os
import sys
from collections import Counter, defaultdict

import numpy as np

D = 'D:/1-学习（专业）/刘珊（论文，机器学习项目）/脑电分析/N2算法横评_文献集/论文一_工作区/01_数据集/dreams/extracted/subjects'


def load_hyp(path):
    vals = []
    for ln in io.open(path, encoding='utf-8'):
        ln = ln.strip()
        if not ln or ln.startswith('['):
            continue
        try:
            vals.append(int(float(ln)))
        except ValueError:
            pass
    return np.array(vals, dtype='int32')


L = []
P = L.append
P('DREAMS hypnogram 编码反推')
P('')

subs = sorted([f for f in os.listdir(D) if f.startswith('subject') and f.endswith('.edf')],
              key=lambda x: int(x.replace('subject', '').replace('.edf', '')))
P('受试者 %d 名' % len(subs))
P('')

for tag in ['AASM', 'R&K']:
    P('=== %s ===' % tag)
    agg = Counter()
    first_cnt = Counter()            # 第 0 个 epoch 的取值
    last_cnt = Counter()
    frac_head = defaultdict(list)    # 前 10% 占比
    frac_tail = defaultdict(list)    # 末 10% 占比
    frac_firsthalf = defaultdict(list)
    n_ep_list = []
    for s in subs:
        sid = s.replace('.edf', '')
        p = os.path.join(D, 'Hypnogram%s_%s.txt' % (tag, sid))
        if not os.path.exists(p):
            continue
        v = load_hyp(p)
        n_ep_list.append(len(v))
        c = Counter(v.tolist())
        agg.update(c)
        first_cnt[int(v[0])] += 1
        last_cnt[int(v[-1])] += 1
        n = len(v)
        h = max(1, n // 10)
        for code in np.unique(v):
            code = int(code)
            frac_head[code].append(float((v[:h] == code).sum()) / h)
            frac_tail[code].append(float((v[-h:] == code).sum()) / h)
            frac_firsthalf[code].append(float((v[:n // 2] == code).sum()) / (n // 2))
    tot = sum(agg.values())
    P('  epoch 数：%d ~ %d（中位 %d）→ 每段 %s 秒'
      % (min(n_ep_list), max(n_ep_list), int(np.median(n_ep_list)),
         '5' if abs(np.median(n_ep_list) * 5 - 28840) < 5000 else '待定'))
    P('')
    P('  %-6s %9s %8s %10s %10s %12s %12s' %
      ('编码', '总epoch', '占比', '首epoch占比', '末epoch占比', '前10%富集', '后10%富集'))
    for code in sorted(agg):
        P('  %-6d %9d %7.2f%% %9.0f%% %10.0f%% %11.1f%% %11.1f%%' % (
            code, agg[code], agg[code] * 100.0 / tot,
            first_cnt.get(code, 0) * 100.0 / len(subs),
            last_cnt.get(code, 0) * 100.0 / len(subs),
            np.mean(frac_head[code]) * 100 if frac_head[code] else 0,
            np.mean(frac_tail[code]) * 100 if frac_tail[code] else 0))
    P('')
    # 相邻编码的转移矩阵（看谁和谁相邻 → 反映生理顺序）
    trans = defaultdict(int)
    for s in subs:
        sid = s.replace('.edf', '')
        p = os.path.join(D, 'Hypnogram%s_%s.txt' % (tag, sid))
        if not os.path.exists(p):
            continue
        v = load_hyp(p)
        for a, b in zip(v, v[1:]):
            if a != b:
                trans[(int(a), int(b))] += 1
    P('  最频繁的「切换对」(A->B 次数)：')
    for (a, b), c in sorted(trans.items(), key=lambda x: -x[1])[:12]:
        P('    %d -> %d : %d' % (a, b, c))
    P('')

io.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '_运行日志', '_dreams_code.log'),
        'w', encoding='utf-8').write('\n'.join(L) + '\n')
print('ok')
