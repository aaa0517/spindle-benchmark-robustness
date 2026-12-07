# -*- coding: utf-8 -*-
"""探查 DREAMS 数据库解包后的真实结构。

不预设任何结构假设——先如实列出目录树、扩展名普查、每类文件的样本，
再对 .edf 用 edf_lib 读头、对文本标注文件窥探前若干行。
目的是把「这个库到底长什么样」变成事实，而不是猜测。
"""

import io
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edf_lib as E

HERE = os.path.dirname(os.path.abspath(__file__))
LOGDIR = os.path.join(HERE, '_运行日志')
DREAMS = os.path.normpath(os.path.join(HERE, '..', '01_数据集', 'dreams'))


def human(n):
    for u in ['B', 'KB', 'MB', 'GB']:
        if n < 1024 or u == 'GB':
            return '%.2f %s' % (n, u)
        n /= 1024.0


def main():
    L = []
    P = L.append
    P('DREAMS 解包结构探查')
    P('根目录 %s' % DREAMS)
    P('')

    if not os.path.isdir(DREAMS):
        P('目录不存在')
        io.open(os.path.join(LOGDIR, '_dreams_inspect.log'), 'w', encoding='utf-8').write(
            '\n'.join(L) + '\n')
        print('no dir')
        return

    # ---------- 1. 顶层内容
    P('=== 1. 顶层 ===')
    for fn in sorted(os.listdir(DREAMS)):
        p = os.path.join(DREAMS, fn)
        P('  %-40s %s' % (fn, human(os.path.getsize(p)) if os.path.isfile(p)
                          else '<DIR>'))
    P('')

    # ---------- 2. 全树普查
    ext_cnt = Counter()
    ext_size = defaultdict(int)
    depth_cnt = Counter()
    dirs = []
    files = []
    for root, dnames, fnames in os.walk(DREAMS):
        depth = root[len(DREAMS):].count(os.sep)
        if root != DREAMS:
            dirs.append(root)
            depth_cnt[depth] += 1
        for fn in fnames:
            p = os.path.join(root, fn)
            try:
                sz = os.path.getsize(p)
            except OSError:
                continue
            e = os.path.splitext(fn)[1].lower() or '(无扩展名)'
            ext_cnt[e] += 1
            ext_size[e] += sz
            files.append((p, e, sz))

    P('=== 2. 目录数 %d，文件数 %d，合计 %s ==='
      % (len(dirs), len(files), human(sum(s for _, _, s in files))))
    P('  扩展名普查：')
    for e, c in ext_cnt.most_common():
        P('    %-14s %6d 个   %10s' % (e, c, human(ext_size[e])))
    P('')

    # ---------- 3. 目录树（最多 3 层，每层最多 12 项）
    P('=== 3. 目录树（前 3 层）===')
    top = sorted(os.listdir(DREAMS))
    for t in top[:12]:
        p = os.path.join(DREAMS, t)
        if not os.path.isdir(p):
            continue
        P('  %s/' % t)
        subs = sorted(os.listdir(p))
        for s in subs[:12]:
            sp = os.path.join(p, s)
            if os.path.isdir(sp):
                n = sum(len(f) for _, _, f in os.walk(sp))
                P('    %s/   (%d 个文件)' % (s, n))
            else:
                P('    %s   %s' % (s, human(os.path.getsize(sp))))
        if len(subs) > 12:
            P('    ... 另有 %d 项' % (len(subs) - 12))
    P('')

    # ---------- 4. 每类扩展名给样本
    P('=== 4. 各类型样本文件 ===')
    by_ext = defaultdict(list)
    for p, e, s in files:
        by_ext[e].append((p, s))
    for e in ['(无扩展名)'] + [k for k, _ in ext_cnt.most_common() if k != '(无扩展名)']:
        lst = by_ext.get(e)
        if not lst:
            continue
        lst.sort()
        P('  --- %s（共 %d 个）---' % (e, len(lst)))
        for p, s in lst[:4]:
            P('    %s   %s' % (os.path.relpath(p, DREAMS), human(s)))
    P('')

    # ---------- 5. EDF 头
    P('=== 5. EDF 文件头（抽样）===')
    edfs = [p for p, e, _ in files if e == '.edf']
    if not edfs:
        P('  未发现 .edf')
    else:
        import numpy as _np
        step = max(1, len(edfs) // 6)
        for p in sorted(edfs)[::step][:6]:
            try:
                h = E.read_header(p)
                P('  %s' % os.path.relpath(p, DREAMS))
                P('     起始 %s %s  通道 %s' % (h['start_date'], h['start_time'], h['labels']))
                P('     采样 %s Hz  记录 %d x %s s  时长 %.2f h'
                  % ([round(x / h['record_duration'], 2) for x in h['n_samples_per_record']],
                     h['n_records'], h['record_duration'],
                     h['n_records'] * h['record_duration'] / 3600))
                P('     单位 %s  物理范围 %s ~ %s' % (h['phys_dims'], h['phys_mins'], h['phys_maxs']))
            except Exception as ex:
                P('     %s 读取失败: %r' % (os.path.basename(p), ex))
    P('')

    # ---------- 6. 文本标注文件窥探
    P('=== 6. 文本类文件内容窥探（前 6 行）===')
    txts = [p for p, e, _ in files if e in ('.txt', '.lab', '.ann', '.csv', '.tsv', '')]
    if not txts:
        P('  未发现疑似文本标注文件')
    for p in sorted(txts)[:6]:
        P('  ---- %s (%s) ----' % (os.path.relpath(p, DREAMS), human(os.path.getsize(p))))
        try:
            with io.open(p, 'r', encoding='utf-8', errors='replace') as f:
                for i, ln in enumerate(f):
                    if i >= 6:
                        break
                    P('      %s' % ln.rstrip()[:150])
        except Exception as ex:
            P('      读取失败 %r' % ex)
    P('')

    # ---------- 7. 命名规律
    P('=== 7. 命名规律（每类前 8 个文件名）===')
    for e in ext_cnt:
        lst = sorted(os.path.basename(p) for p, ee, _ in files if ee == e)
        P('  %-14s %s' % (e, lst[:8]))
    P('')

    io.open(os.path.join(LOGDIR, '_dreams_inspect.log'), 'w', encoding='utf-8').write(
        '\n'.join(L) + '\n')
    print('inspect done %d files' % len(files))


if __name__ == '__main__':
    main()
