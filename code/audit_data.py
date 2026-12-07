# -*- coding: utf-8 -*-
"""数据审计：把 Sleep-EDF 的可用性、对齐性、分期分布一次摸清。

重点回答四个问题：
  1. PSG 与 Hypnogram 的**起始时间是否一致**（不一致则 epoch 对齐全错）
  2. Hypnogram 比 PSG **长多少**（需截断多少 epoch）
  3. 每条的**分期分布**、睡眠时长、睡眠效率是否合理
  4. **N2 epoch 数量**（论文一只在 N2 上做事件检测，这个数是硬约束）

只读 PSG 头（不读数据），因此很快。
"""

import io
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import edf_lib as E

HERE = os.path.dirname(os.path.abspath(__file__))
LOGDIR = os.path.join(HERE, '_运行日志')
DATA = os.path.normpath(os.path.join(HERE, '..', '01_数据集'))
EPOCH = 30.0
STAGE_CODE = {'W': 0, '1': 1, '2': 2, '3': 3, '4': 4, 'R': 5, 'M': 6, '?': 7}


def hyp_index(d):
    idx = {}
    for fn in os.listdir(d):
        if fn.endswith('-Hypnogram.edf'):
            idx.setdefault(fn[:6], os.path.join(d, fn))
    return idx


def expand(events, n_epochs):
    codes = np.full(n_epochs, -1, dtype=np.int8)
    trunc = 0
    for onset, dur, text in events:
        st = E.normalize_stage(text)
        if st is None or st not in STAGE_CODE or not dur or dur <= 0:
            continue
        i0 = int(round(onset / EPOCH))
        i1 = i0 + int(round(dur / EPOCH))
        if i1 > n_epochs:
            trunc += i1 - n_epochs
            i1 = n_epochs
        if i0 >= n_epochs:
            continue
        codes[i0:i1] = STAGE_CODE[st]
    return codes, trunc


def main():
    rows = []
    for subset in ['sleep-cassette', 'sleep-telemetry']:
        d = os.path.join(DATA, 'sleep-edf', subset)
        if not os.path.isdir(d):
            continue
        hidx = hyp_index(d)
        for fn in sorted(os.listdir(d)):
            if not fn.endswith('-PSG.edf'):
                continue
            psg = os.path.join(d, fn)
            rec = fn.replace('-PSG.edf', '')
            hp = E.read_header(psg)
            n_ep = int(round(hp['n_records'] * hp['record_duration'] / EPOCH))
            hyp = hidx.get(fn[:6])
            r = {
                'subset': subset, 'rec': rec,
                'psg_start': '%s %s' % (hp['start_date'], hp['start_time']),
                'n_epochs_psg': n_ep,
                'psg_hours': round(n_ep * EPOCH / 3600, 2),
                'n_sig': hp['n_signals'],
                'labels': hp['labels'],
                'fs': [round(s, 3) if s else None for s in
                       [x / hp['record_duration'] for x in hp['n_samples_per_record']]],
                'hyp': os.path.basename(hyp) if hyp else '',
            }
            if hyp:
                hh = E.read_header(hyp)
                r['hyp_start'] = '%s %s' % (hh['start_date'], hh['start_time'])
                r['start_match'] = (r['hyp_start'] == r['psg_start'])
                ev = E.read_annotations(hyp, hh)
                r['n_tal'] = len(ev)
                r['hyp_epochs'] = int(round(sum((e[1] or 0) for e in ev) / EPOCH))
                codes, trunc = expand(ev, n_ep)
                r['truncated'] = trunc
                r['unscored'] = int((codes < 0).sum())
                c = Counter()
                for k, v in zip(*np.unique(codes, return_counts=True)):
                    c[int(k)] = int(v)
                r['counts'] = {str(k): v for k, v in sorted(c.items())}
                # 睡眠统计（只算有效睡眠期，用非 W 的跨度界定）
                valid = codes[codes >= 0]
                n = len(valid)
                if n:
                    asleep = int(((valid >= 1) & (valid <= 5)).sum())
                    r['tst_h'] = round(asleep * EPOCH / 3600, 2)
                    r['sleep_eff'] = round(asleep / float(n), 3)
                    nz = np.where((valid >= 1) & (valid <= 5))[0]
                    if len(nz):
                        r['sol_h'] = round(nz[0] * EPOCH / 3600, 2)
                    r['n2_epochs'] = int((valid == 2).sum())

                # ---- 按 §3.1 预处理口径裁剪：保留「首次入睡前 30 min ~ 末次醒来后 30 min」
                # 只算这段（卧床期），因为原始记录覆盖约 23 h 全天，不裁剪的话 W 会占 ~68%，
                # 直接拿去训练/评估会造成严重的类别不平衡，也不是临床关心的口径。
                sl = np.where((codes >= 1) & (codes <= 5))[0]
                if len(sl):
                    a = max(0, int(sl[0]) - 60)          # 60 epoch = 30 min
                    b = min(len(codes), int(sl[-1]) + 61)
                    tri = codes[a:b]
                    r['trim_epochs'] = int(len(tri))
                    r['inbed_h'] = round(len(tri) * EPOCH / 3600, 2)
                    tc = Counter()
                    for k, v in zip(*np.unique(tri, return_counts=True)):
                        tc[int(k)] = int(v)
                    r['trim_counts'] = {str(k): v for k, v in sorted(tc.items())}
                    tv = tri[tri >= 0]
                    if len(tv):
                        sl_n = int(((tv >= 1) & (tv <= 5)).sum())
                        r['trim_eff'] = round(sl_n / float(len(tv)), 3)
                        r['trim_n2'] = int((tv == 2).sum())
            rows.append(r)

    # ---------------- 汇总
    L = []
    P = L.append
    P('Sleep-EDF 数据审计  %s' % __import__('time').strftime('%Y-%m-%d %H:%M'))
    P('记录数 %d' % len(rows))
    P('')
    P('=== 1. 起始时间对齐 ===')
    mism = [r for r in rows if r.get('start_match') is False]
    n_chk = sum(1 for r in rows if 'start_match' in r)
    P('  可比对 %d 条，起始时间不一致 %d 条' % (n_chk, len(mism)))
    for r in mism[:10]:
        P('    ✗ %s  psg=%s  hyp=%s' % (r['rec'], r['psg_start'], r.get('hyp_start')))
    if not mism:
        P('  ✅ 全部一致 —— hypnogram 的 onset 可直接当作 PSG 的时间轴')

    P('')
    P('=== 2. Hypnogram 截断情况 ===')
    tr = [r for r in rows if 'truncated' in r]
    P('  需要截断的记录 %d / %d' % (sum(1 for r in tr if r['truncated'] > 0), len(tr)))
    if tr:
        tv = [r['truncated'] for r in tr]
        P('  截断 epoch：min=%d median=%d max=%d' % (min(tv), int(np.median(tv)), max(tv)))
        P('  未标注 epoch 合计 %d' % sum(r['unscored'] for r in tr))
        odd = [r for r in tr if r['unscored'] > 0]
        P('  仍有未标注的记录 %d 条%s' % (len(odd), '' if not odd else '  ← 需注意'))
        for r in odd[:8]:
            P('    ! %s 未标注 %d' % (r['rec'], r['unscored']))

    P('')
    P('=== 3. 通道与采样率 ===')
    sigpat = Counter(tuple(r['labels']) for r in rows)
    for k, v in sigpat.most_common():
        P('  [%d 条] %s' % (v, list(k)))
    fspat = Counter(tuple(r['fs']) for r in rows)
    for k, v in fspat.most_common():
        P('  [%d 条] %s' % (v, list(k)))

    P('')
    P('=== 4. 时长与分期分布 ===')
    hrs = [r['psg_hours'] for r in rows]
    P('  PSG 时长 h：min=%.2f median=%.2f max=%.2f  合计 %.1f h'
      % (min(hrs), float(np.median(hrs)), max(hrs), sum(hrs)))
    tst = [r['tst_h'] for r in rows if 'tst_h' in r]
    if tst:
        P('  睡眠时长 h：min=%.2f median=%.2f max=%.2f  合计 %.1f h'
          % (min(tst), float(np.median(tst)), max(tst), sum(tst)))
    se = [r['sleep_eff'] for r in rows if 'sleep_eff' in r]
    if se:
        P('  睡眠效率  ：min=%.3f median=%.3f max=%.3f'
          % (min(se), float(np.median(se)), max(se)))
    agg = Counter()
    for r in rows:
        for k, v in (r.get('counts') or {}).items():
            agg[int(k)] += v
    tot = sum(agg.values())
    if tot:
        P('  全库 epoch 分布（合计 %d epoch = %.0f h）：' % (tot, tot * EPOCH / 3600))
        inv = {v: k for k, v in STAGE_CODE.items()}
        for k in sorted(agg):
            P('    %-3s %8d  %6.2f%%' % (inv.get(k, k), agg[k], agg[k] * 100.0 / tot))

    P('')
    P('=== 4b. 按 §3.1 口径裁剪后（论文实际使用的分布）===')
    P('  裁剪规则：保留「首次入睡前 30 min ~ 末次醒来后 30 min」，其余首尾清醒丢弃')
    tri = [r for r in rows if 'trim_counts' in r]
    if tri:
        agg2 = Counter()
        for r in tri:
            for k, v in r['trim_counts'].items():
                agg2[int(k)] += v
        tot2 = sum(agg2.values())
        inv = {v: k for k, v in STAGE_CODE.items()}
        P('  裁剪后合计 %d epoch = %.0f h，平均每条 %.2f h（卧床期）'
          % (tot2, tot2 * EPOCH / 3600, tot2 * EPOCH / 3600 / len(tri)))
        for k in sorted(agg2):
            P('    %-3s %8d  %6.2f%%' % (inv.get(k, k), agg2[k], agg2[k] * 100.0 / tot2))
        te = [r['trim_eff'] for r in tri if 'trim_eff' in r]
        if te:
            P('  睡眠效率（裁剪后）：min=%.3f median=%.3f max=%.3f'
              % (min(te), float(np.median(te)), max(te)))
        ib = [r['inbed_h'] for r in tri if 'inbed_h' in r]
        if ib:
            P('  卧床期 h：min=%.2f median=%.2f max=%.2f'
              % (min(ib), float(np.median(ib)), max(ib)))
        n2b = sum(r.get('trim_n2', 0) for r in tri)
        P('  裁剪后 N2 epoch 合计 %d（%.1f h）' % (n2b, n2b * EPOCH / 3600))

    P('')
    P('=== 5. N2 epoch（论文一事件检测的硬约束）===')
    n2 = [r for r in rows if 'n2_epochs' in r]
    if n2:
        vals = [r['n2_epochs'] for r in n2]
        P('  有 N2 的记录 %d 条' % sum(1 for v in vals if v > 0))
        P('  每条 N2 epoch：min=%d median=%d max=%d  合计 %d（%.1f h）'
          % (min(vals), int(np.median(vals)), max(vals), sum(vals), sum(vals) * EPOCH / 3600))
        bad = [r for r in n2 if r['n2_epochs'] == 0]
        P('  N2 为 0 的记录 %d 条' % len(bad))

    P('')
    P('=== 6. 逐条明细（前 40 条）===')
    P('  %-13s %-8s %6s %6s %6s %6s %6s %6s %6s %6s' %
      ('记录', '起始', 'PSGep', 'hypEp', '截断', '未标', 'TST_h', '效率', 'N2ep', 'SOL_h'))
    for r in rows[:40]:
        c = r.get('counts') or {}
        P('  %-13s %-8s %6d %6s %6s %6s %6s %6s %6s %6s' % (
            r['rec'], r.get('psg_start', '')[0:8], r['n_epochs_psg'],
            r.get('hyp_epochs', '-'), r.get('truncated', '-'), r.get('unscored', '-'),
            r.get('tst_h', '-'), r.get('sleep_eff', '-'), r.get('n2_epochs', '-'),
            r.get('sol_h', '-')))

    io.open(os.path.join(LOGDIR, '_audit.log'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    with io.open(os.path.join(LOGDIR, '_audit.json'), 'w', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print('audit done, %d records' % len(rows))


if __name__ == '__main__':
    main()
