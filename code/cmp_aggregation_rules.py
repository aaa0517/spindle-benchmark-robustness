# -*- coding: utf-8 -*-
"""量化「5 s → 30 s 聚合规则」到底差多少。

背景：
  DREAMS 分期是 5 s 一格，Sleep-EDF 是 30 s 一格。
  跨库比较必须把 6 个 5 s 合成 1 个 30 s。
  但 6 个格子的标签常常不一致 —— 此时"怎么合"就是一个纯粹人为的规则。
  本脚本用真实数据回答：不同规则下，分期分布与 N2 总量差多少。

  如果差得很少 → 这条决策不重要，随便定一个并声明即可。
  如果差得多 → 它就是一个必须做敏感性分析的一级方法学问题。

关键事实（决定了差异有多大）：
  6 个格子里要形成"多数"，至少需要 4 个相同（4/6 = 66.7%）。
  所以 3-3 平票、3-2-1、2-2-2 这些"无多数"情形并不罕见，
  平票怎么破，直接决定了最终分布。

规则集：
  A 严格多数，平票取「更深」
  B 严格多数，平票取「更浅」
  C 严格多数，平票取窗口首格
  D 取窗口首格（不投票）
  E 深度优先：窗口内只要出现 N3/N4 就整窗判为最深那一档
  F 取窗口时间中点那一格
"""

import io
import os
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.normpath(os.path.join(HERE, '..'))
SUBJ = os.path.join(BASE, '01_数据集', 'dreams', 'extracted', 'subjects')

WIN = 6          # 30 s / 5 s
NAME = {5: 'W', 4: 'R', 3: 'N1', 2: 'N2', 1: 'N3', 0: 'N4', -1: '未计分', -3: '未计分'}
# 深度序：数字越小越深（N4 最深）。W=5 最浅。
ORDER = {5: 0, 4: 1, 3: 2, 2: 3, 1: 4, 0: 5}


def load(fp):
    codes = []
    for ln in io.open(fp, encoding='utf-8', errors='replace'):
        ln = ln.strip()
        if not ln or ln.startswith('['):
            continue
        try:
            codes.append(int(ln))
        except ValueError:
            pass
    return codes


def windows(codes):
    """切成 30 s 窗；末尾不足 6 个的丢弃"""
    n = len(codes) // WIN
    return [codes[i * WIN:(i + 1) * WIN] for i in range(n)]


def vote(win, rule):
    valid = [c for c in win if c >= 0]
    if not valid:
        return -1
    cnt = Counter(valid)
    top = cnt.most_common()
    best_n = top[0][1]

    # 有唯一多数（>半数，即 >=4；或并列但其中一个 >6/2）
    winners = [c for c, n in cnt.items() if n == best_n]
    if best_n * 2 > len(valid) and len(winners) == 1:
        return winners[0]

    # ---- 无多数：按规则破平票 ----
    if rule == 'A':      # 更深
        return min(winners, key=lambda c: ORDER[c])
    if rule == 'B':      # 更浅
        return max(winners, key=lambda c: ORDER[c])
    if rule == 'C':      # 窗口首格（若首格不在候选里，退化为更深）
        for c in win:
            if c in winners:
                return c
        return min(winners, key=lambda c: ORDER[c])
    if rule == 'E':      # 深度优先（激进取深）
        return min(valid, key=lambda c: ORDER[c])
    return winners[0]


def agg_all(files, rule):
    out = Counter()
    for fp in files:
        for w in windows(load(fp)):
            if rule == 'D':
                out[w[0] if w[0] >= 0 else -1] += 1
            elif rule == 'F':
                out[w[WIN // 2] if w[WIN // 2] >= 0 else -1] += 1
            else:
                out[vote(w, rule)] += 1
    return out


def main():
    files = sorted(
        os.path.join(SUBJ, f) for f in os.listdir(SUBJ)
        if f.startswith('HypnogramAASM_subject') and f.endswith('.txt'))
    if not files:
        print('没找到 hypnogram，检查路径：%s' % SUBJ)
        return 1

    print('读入 %d 例（AASM 口径，5 s/格）' % len(files))

    # ---------- 1. 窗口内部一致性 ----------
    pat = Counter()
    n_win = 0
    for fp in files:
        for w in windows(load(fp)):
            valid = [c for c in w if c >= 0]
            n_win += 1
            if not valid:
                pat['全未计分'] += 1
                continue
            k = len(set(valid))
            m = Counter(valid).most_common(1)[0][1]
            if k == 1:
                pat['6格全同'] += 1
            elif m * 2 > len(valid):
                pat['有过半多数'] += 1
            elif m == 3:
                pat['3-3 平票'] += 1
            else:
                pat['2-2-2 或 3-2-1（无多数）'] += 1

    print('')
    print('=== 1. 一个 30 s 窗内 6 个 5 s 格子的标签一致性 ===')
    print('    总窗口数 %d' % n_win)
    for k in ['6格全同', '有过半多数', '3-3 平票', '2-2-2 或 3-2-1（无多数）', '全未计分']:
        v = pat.get(k, 0)
        print('    %-24s %7d  %6.2f%%' % (k, v, v * 100.0 / n_win))
    print('    >>> 需要"破平票"的窗口合计 %.2f%%'
          % ((pat.get('3-3 平票', 0) + pat.get('2-2-2 或 3-2-1（无多数）', 0))
             * 100.0 / n_win))
    print('    >>> 存在不一致的窗口合计 %.2f%%'
          % ((n_win - pat.get('6格全同', 0) - pat.get('全未计分', 0))
             * 100.0 / n_win))

    # ---------- 2. 各规则的分布 ----------
    print('')
    print('=== 2. 各规则下 30 s 分期分布 ===')
    rules = [('A 严格多数·平票取深', 'A'), ('B 严格多数·平票取浅', 'B'),
             ('C 严格多数·平票取首格', 'C'), ('D 直接取窗口首格', 'D'),
             ('E 深度优先(含N3即判深)', 'E'), ('F 取窗口中点格', 'F')]
    res = {}
    order = ['W', 'R', 'N1', 'N2', 'N3', 'N4', '未计分']
    print('    %-24s' % '规则' + ''.join('%8s' % s for s in order) + '%10s' % 'N2总epoch')
    for label, r in rules:
        c = agg_all(files, r)
        tot = sum(c.values())
        res[label] = c
        row = ''
        for s in order:
            code = [k for k, v in NAME.items() if v == s]
            v = sum(c.get(x, 0) for x in code)
            row += '%7.2f%%' % (v * 100.0 / tot)
        n2 = c.get(2, 0)
        print('    %-24s' % label + row + '%10d' % n2)

    # ---------- 3. 差异幅度 ----------
    print('')
    print('=== 3. 差异幅度（这才是决策依据）===')
    n2s = {k: v.get(2, 0) for k, v in res.items()}
    lo, hi = min(n2s.values()), max(n2s.values())
    print('    N2 总量：最小 %d（%s） → 最大 %d（%s）'
          % (lo, min(n2s, key=n2s.get), hi, max(n2s, key=n2s.get)))
    print('    相对差异 %.2f%%（%+.1f%% 相对最小值）'
          % ((hi - lo) * 100.0 / lo, (hi - lo) * 100.0 / lo))

    print('')
    print('    两两对比：N2 占比差（百分点）')
    labels = [l for l, _ in rules]
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            a, b = res[labels[i]], res[labels[j]]
            ta, tb = sum(a.values()), sum(b.values())
            da = a.get(2, 0) * 100.0 / ta
            db = b.get(2, 0) * 100.0 / tb
            flag = '  <<< 差得大' if abs(da - db) >= 1.0 else ''
            print('      %-22s vs %-22s  %+6.2f%s' % (labels[i], labels[j], da - db, flag))

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
