# -*- coding: utf-8 -*-
"""从 A 层存档读取数据，还原成可直接做实验的形式。

这是「存档层」与「处理层」之间的唯一接口。设计意图：
  - 存档层只存**无损原始 int16 + 头信息**，不存任何滤波/降采样结果；
  - 处理层（本文件）负责还原物理量、切 epoch、按需滤波降采样；
  - 因此换任何预处理口径都**不需要重新下载数据**，只需改这里的参数。

用法示例：
    python load_archive.py demo SC4001E0     # 打印一条记录的还原结果与 N2 片段
"""

import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LOGDIR = os.path.join(HERE, '_运行日志')
DATA = os.path.normpath(os.path.join(HERE, '..', '01_数据集'))

# 分期编码（与 make_archive.py 一致）
STAGE_CODE = {'W': 0, '1': 1, '2': 2, '3': 3, '4': 4, 'R': 5, 'M': 6, '?': 7}
CODE_STAGE = {v: k for k, v in STAGE_CODE.items()}
EPOCH_SEC = 30.0

MANIFEST = os.path.normpath(os.path.join(HERE, '..', '03_输出结果', '02_完整性清单', 'manifest_sleep-edf.json'))


def load_manifest(subset=None):
    """读 manifest（字典式 JSON），返回 {record: entry}。"""
    out = {}
    if not os.path.exists(MANIFEST):
        return out
    data = json.load(io.open(MANIFEST, encoding='utf-8'))
    for rel, e in data.items():
        if subset and e.get('subset') != subset:
            continue
        out[e['record']] = e
    return out


def load(npz_path, to_physical=True):
    """载入一条记录。

    返回 dict：
        signals   {通道名: np.ndarray}   —— to_physical=True 时为 float64 物理量(μV 等)，
                                           否则为原始 int16 数字化值（无损）
        fs        {通道名: 采样率}
        labels    通道名列表（顺序同原始 EDF）
        stage     每 30 s epoch 的分期字符数组，'' 表示未标注
        stage_code 同上，int8 编码，-1 表示未标注
        meta      起始时间、受试者、原始 SHA256 等
    """
    z = np.load(npz_path, allow_pickle=False)
    names = [str(x) for x in z['sig_names']]
    keys = [str(x) for x in z['sig_keys']]
    fss = [float(x) for x in z['fs']]
    pmin = z['phys_min']
    pmax = z['phys_max']
    dmin = z['dig_min']
    dmax = z['dig_max']

    sigs = {}
    fs = {}
    for i, (nm, k) in enumerate(zip(names, keys)):
        raw = z[k]
        if to_physical:
            a, b = float(pmin[i]), float(pmax[i])
            c, d = float(dmin[i]), float(dmax[i])
            if np.isnan(a) or np.isnan(b) or d == c:
                arr = raw.astype('float64')
            else:
                arr = (raw.astype('float64') - c) * (b - a) / (d - c) + a
        else:
            arr = raw
        sigs[nm] = arr
        fs[nm] = fss[i]

    codes = z['stage_codes'].astype('int8')
    stage = np.array([CODE_STAGE.get(int(c), '') if c >= 0 else '' for c in codes])

    meta = {
        'start': '%s %s' % (str(z['start_date']), str(z['start_time'])),
        'patient_id': str(z['patient_id']),
        'recording_id': str(z['recording_id']),
        'epoch_sec': float(z['epoch_sec']),
        'src_psg_sha256': str(z['src_psg_sha256']),
        'src_psg_name': str(z['src_psg_name']),
        'src_hyp_sha256': str(z['src_hyp_sha256']) if 'src_hyp_sha256' in z else '',
        'archive_version': str(z['archive_version']),
        'prefilter': [str(x) for x in z['prefilter']],
        'transducer': [str(x) for x in z['transducer']],
        'phys_dim': [str(x) for x in z['phys_dim']],
    }
    return {'signals': sigs, 'fs': fs, 'labels': names,
            'stage': stage, 'stage_code': codes, 'meta': meta}


def epoch_slice(rec, ch, i0, n, epoch_sec=EPOCH_SEC):
    """取通道 ch 从第 i0 个 epoch 起的 n 个 epoch（返回物理量 float64）。"""
    sig = rec['signals'][ch]
    fs = rec['fs'][ch]
    a = int(round(i0 * epoch_sec * fs))
    b = int(round((i0 + n) * epoch_sec * fs))
    return sig[a:b]


def collect_epochs(rec, chs, stages=('2',), trim=True, max_n=None):
    """按分期收集 epoch。

    参数：
        chs     需要的通道列表，例如 ['EEG Fpz-Cz', 'EEG Pz-Oz']
        stages  要保留的分期字符，例如 ('2',) 只取 N2；None 表示全部已标注
        trim    True 时按 §3.1 口径裁掉首尾 >30 min 的清醒（避免 W 淹没）
    返回 (X, y)：X 形状 (n_epoch, n_ch, n_sample)，y 形状 (n_epoch,)
    """
    codes = rec['stage_code']
    n_ep = len(codes)
    keep = np.ones(n_ep, dtype=bool)
    keep &= codes >= 0
    if stages:
        want = set(STAGE_CODE[s] for s in stages if s in STAGE_CODE)
        keep &= np.isin(codes, list(want))

    if trim:
        sl = np.where((codes >= 1) & (codes <= 5))[0]
        if len(sl):
            a = max(0, int(sl[0]) - 60)          # 30 min = 60 epoch
            b = min(n_ep, int(sl[-1]) + 61)
            keep[:a] = False
            keep[b:] = False

    idx = np.where(keep)[0]
    if max_n:
        idx = idx[:max_n]

    fs = rec['fs'][chs[0]]
    per = int(round(EPOCH_SEC * fs))
    X = np.empty((len(idx), len(chs), per), dtype='float32')
    for j, ch in enumerate(chs):
        s = rec['signals'][ch]
        for r, i in enumerate(idx):
            X[r, j] = s[i * per:(i + 1) * per]
    y = rec['stage'][idx]
    return X, y


def _demo(rec_id):
    man = load_manifest()
    if rec_id not in man:
        # 允许模糊匹配
        cand = [k for k in man if rec_id in k]
        if not cand:
            print('manifest 里找不到 %s；已索引 %d 条' % (rec_id, len(man)))
            return
        rec_id = cand[0]
    e = man[rec_id]
    path = os.path.join(DATA, e['npz'])
    rec = load(path)
    L = []
    P = L.append
    P('记录 %s  (%s)' % (rec_id, e['subset']))
    P('  起始 %s   受试者 %s' % (rec['meta']['start'], rec['meta']['patient_id']))
    P('  原始 PSG SHA256 %.16s...' % rec['meta']['src_psg_sha256'])
    P('  通道与采样率：')
    for nm in rec['labels']:
        s = rec['signals'][nm]
        P('    %-16s fs=%-6.1f n=%-9d 范围 [%.1f, %.1f] %s'
          % (nm, rec['fs'][nm], s.size, float(s.min()), float(s.max()),
             rec['meta']['phys_dim'][rec['labels'].index(nm)]))
    sc = rec['stage_code']
    P('  epoch 总数 %d' % len(sc))
    u, c = np.unique(sc, return_counts=True)
    P('  分期分布 %s' % {CODE_STAGE.get(int(k), int(k)): int(v) for k, v in zip(u, c)})

    chs = ['EEG Fpz-Cz', 'EEG Pz-Oz']
    X, y = collect_epochs(rec, chs, stages=('2',), trim=True)
    P('  N2 epoch（裁剪后）%d 条，X 形状 %s dtype=%s' % (len(y), X.shape, X.dtype))
    if len(y):
        P('  N2 片段幅度：Fpz-Cz 均值 %.2f μV RMS %.2f μV'
          % (float(X[:, 0, :].mean()), float(np.sqrt((X[:, 0, :] ** 2).mean()))))

    Xa, ya = collect_epochs(rec, chs, stages=None, trim=True)
    P('  全期别 epoch（裁剪后）%d 条：%s'
      % (len(ya), {k: int(v) for k, v in zip(*np.unique(ya, return_counts=True))}))

    io.open(os.path.join(LOGDIR, '_load_demo.log'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
    print('demo done')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'demo':
        _demo(sys.argv[2] if len(sys.argv) > 2 else 'SC4001E0')
    else:
        print(__doc__)
