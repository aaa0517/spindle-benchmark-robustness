#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""DREAMS 纺锤库装载器 —— 论文一纺锤波主线（B 臂）的共用数据入口

数据位置：01_数据集/dreams/extracted/spindles/
    8 个 excerpt，每个 1800 s（30 min）；5 s 分辨率 hypnogram；两位专家独立标注纺锤。

【三条实测硬约束】2026-10-03 逐个 EDF 核对，详见项目记忆
  1. 专家 1（vis1）的纺锤标注在 ~1000 s 处被截断
     （8 个终点实测：879 / 957 / 982 / 986 / 987 / 988 / 993 / 997 s），
     而 vis2 与 Automatic_detection 都覆盖到 ~1700-1800 s。
     -> 用 vis1 做参考时，评估窗口必须截到前 1000 s（见 VIS1_VALID_SEC），
        否则后 800 s 的真实纺锤会全部被算成误报，结论直接作废。
  2. vis2 只有 excerpt1-6，excerpt7 / 8 缺专家 2。
  3. 导联与采样率不统一：
       excerpt1 / 3          = C3-A1，100 Hz / 50 Hz（20 通道）
       excerpt2/4/5/6/7/8    = CZ-A1，200 Hz（28 通道）
     没有 C4-A1。两个电极位置不同，评估必须按导联分层，不能合并报告。

【编码换算】DREAMS 用 R&K 八级 -> YASA 用 AASM 五级，其中 N4 并入 N3：
    5=W->0   3=N1->1   2=N2->2   1=N3->3   0=N4->3   4=REM->4
  注意对比：Sleep-EDF 的 R&K 用字符 W/1/2/3/4/R，同一个「第四级」在两个库里编码不同。

【预处理的统一口径】信号一律过 preprocess.py（100 Hz / 0.3-35 Hz 带通 / 50 Hz 陷波），
  与分期臂 A1-A6 完全一致 —— 这是横评的前提，不能让各算法用自己的内部预处理。

用法：
    python load_dreams_spindle.py demo        # 打印 8 个 excerpt 概况
    python load_dreams_spindle.py demo 1      # 只打印 excerpt1
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
DATASETS = os.path.join(WORK, '01_数据集')
SDIR = os.path.join(DATASETS, 'dreams', 'extracted', 'spindles')

sys.path.insert(0, HERE)
import edf_lib as E          # noqa: E402
import preprocess as PP      # noqa: E402

# ── 常量 ───────────────────────────────────────────────────────────────
LEADS = ['C3-A1', 'CZ-A1']          # 中央区候选，按优先级
N_EXCERPT = 8
EXCERPT_SEC = 1800.0                # 每个 excerpt 固定 1800 s
EPOCH_5S = 5.0                      # DREAMS 分期分辨率
VIS1_VALID_SEC = 1000.0             # 专家 1 标注的可信窗口（其后被截断）
SRC = ['vis1', 'vis2', 'auto']      # 三个可取用的参考/对照来源

# DREAMS(R&K) -> YASA(AASM)；N4 并入 N3
DREAMS2YASA = {5: 0, 3: 1, 2: 2, 1: 3, 0: 3, 4: 4}
YASA_NAME = {0: 'WAKE', 1: 'N1', 2: 'N2', 3: 'N3', 4: 'REM'}
DREAMS_NAME = {5: 'W', 3: 'N1', 2: 'N2', 1: 'N3', 0: 'N4', 4: 'REM'}


# ── 标注读取 ───────────────────────────────────────────────────────────
def read_events(path):
    """读 DREAMS 事件标注：纯文本两列「起始秒 <TAB> 时长秒」，首行 [来源/导联]。

    返回 (表头, Nx2 数组[起始秒, 结束秒])；文件不存在时返回 (None, None)。
    """
    if not os.path.exists(path):
        return None, None
    lines = open(path, encoding='latin1').read().splitlines()
    head = lines[0].strip() if lines and lines[0].startswith('[') else ''
    ev = []
    for ln in lines[1:]:
        q = ln.split()
        if len(q) >= 2:
            try:
                s, d = float(q[0]), float(q[1])
            except ValueError:
                continue
            ev.append((s, s + d))
    arr = np.array(ev, dtype='float64').reshape(-1, 2)
    return head, arr


def read_hypno(path):
    """读 DREAMS 分期文件：首行 [Hypnogram]，其后每行一个编码（5 s 一个）。"""
    lines = open(path, encoding='latin1').read().splitlines()
    v = []
    for ln in lines[1:]:
        s = ln.strip()
        if not s:
            continue
        try:
            v.append(int(float(s)))
        except ValueError:
            pass
    return np.array(v, dtype='int64')


def hypno_to_yasa(codes):
    """DREAMS(R&K 八级) -> YASA(AASM 五级)。未知编码记为 -1（Artefact）。"""
    out = np.full(len(codes), -1, dtype='int64')
    for k, v in DREAMS2YASA.items():
        out[codes == k] = v
    return out


def hypno_upsample(codes5, n_samples, fs, epoch_sec=EPOCH_5S):
    """把 5 s 分辨率的分期展成样本级（YASA 的 hypno 参数接受这种形式）。

    这样做的好处：不必把 5 s 降到 30 s，避免一次无谓的信息损失和一次口径选择。
    """
    rep = int(round(epoch_sec * fs))
    up = np.repeat(codes5, rep)
    if len(up) < n_samples:
        up = np.concatenate([up, np.full(n_samples - len(up), -1, dtype='int64')])
    return up[:n_samples]


def stage_durations(codes5, epoch_sec=EPOCH_5S):
    """各期总时长（分钟）。"""
    tot = len(codes5) * epoch_sec
    out = {}
    for k, name in DREAMS_NAME.items():
        n = int((codes5 == k).sum())
        out[name] = n * epoch_sec / 60.0
    out['_total'] = tot / 60.0
    return out


# ── 主装载 ─────────────────────────────────────────────────────────────
def find_lead(header):
    for L in LEADS:
        if L in header['labels']:
            return L
    return None


def load_excerpt(i, tmax=None, do_preprocess=True, fs_out=PP.FS_TARGET, band=None):
    """装载一个 excerpt。

    参数
    ----
    i : int            1-8
    tmax : float|None  评估窗口上限（秒）。None = 用满 1800 s。
                       用 vis1 做参考时传 VIS1_VALID_SEC（1000.0）。
                       注意：**只影响返回的窗口字段，不裁信号** —— 信号始终全量滤波，
                       由下游在评估时按 `mask_in_window` 过滤检测结果，避免边缘效应。
    do_preprocess : bool  是否过统一滤波（默认 True）
    band : tuple|None  覆盖默认带通

    返回 dict，关键字段
    -------------------
    x        : μV, float32, 已统一滤波
    fs       : 采样率（默认 100.0）
    lead     : 'C3-A1' 或 'CZ-A1'
    x_raw, fs_raw : 未滤波的原始物理量，便于复算别的预处理
    hypno5   : DREAMS 原始编码（5 s 一个）
    hypno    : YASA 编码（5 s 一个）
    hypno_s  : 样本级 YASA 编码，可直接喂 yasa.spindles_detect(hypno=...)
    events   : {'vis1': Nx2 或 None, 'vis2': ..., 'auto': ...}  单位秒
    ev_head  : 各来源的表头（含导联，用于核对）
    valid    : {'vis1': (0,1000), 'vis2': (0,1800)|None, 'auto': (0,1800)}
    tmax     : 实际评估窗口上限
    """
    p = os.path.join(SDIR, 'excerpt%d.edf' % i)
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    h = E.read_header(p)
    lead = find_lead(h)
    if lead is None:
        raise ValueError('excerpt%d 找不到中央区导联（%s）' % (i, '/'.join(LEADS)))

    sig, fs_list = E.read_signals(p, h)
    j = h['labels'].index(lead)
    fs_raw = float(fs_list[j])
    phys = E.digital_to_physical(sig[lead], h['phys_mins'][j], h['phys_maxs'][j],
                                 h['dig_mins'][j], h['dig_maxs'][j])

    if do_preprocess:
        x, fs = PP.preprocess(phys, fs_raw, band=band or PP.BAND, fs_target=fs_out)
    else:
        x, fs = phys.astype('float32'), fs_raw

    codes5 = read_hypno(os.path.join(SDIR, 'Hypnogram_excerpt%d.txt' % i))
    yas5 = hypno_to_yasa(codes5)
    yas_s = hypno_upsample(yas5, len(x), fs)

    events, heads, valid = {}, {}, {}
    for k, fn in (('vis1', 'Visual_scoring1'), ('vis2', 'Visual_scoring2'),
                  ('auto', 'Automatic_detection')):
        hd, arr = read_events(os.path.join(SDIR, '%s_excerpt%d.txt' % (fn, i)))
        events[k], heads[k] = arr, hd
        if arr is None:
            valid[k] = None                      # 该 excerpt 没有这个来源
        elif k == 'vis1':
            valid[k] = (0.0, VIS1_VALID_SEC)     # 专家 1 截断在 1000 s
        else:
            valid[k] = (0.0, EXCERPT_SEC)

    return {
        'i': i,
        'lead': lead,
        'fs': fs,
        'fs_raw': fs_raw,
        'x': x,
        'x_raw': phys,
        'hypno5': codes5,
        'hypno': yas5,
        'hypno_s': yas_s,
        'events': events,
        'ev_head': heads,
        'valid': valid,
        'tmax': float(tmax) if tmax is not None else EXCERPT_SEC,
        'dur': len(x) / fs,
        'path': p,
    }


def load_all(tmax=None, **kw):
    return [load_excerpt(i, tmax=tmax, **kw) for i in range(1, N_EXCERPT + 1)]


def in_window(ev, t0, t1):
    """只保留完全落在 [t0, t1) 内的事件（按起始点判定，端点事件不算）。"""
    if ev is None or len(ev) == 0:
        return np.zeros((0, 2), dtype='float64')
    m = (ev[:, 0] >= t0) & (ev[:, 1] <= t1)
    return ev[m]


# ── 自检 ───────────────────────────────────────────────────────────────
def _demo(which=None):
    idx = [which] if which else list(range(1, N_EXCERPT + 1))
    print('DREAMS 纺锤库位于：%s' % SDIR)
    print()
    hdr = '%-4s %-7s %-7s %-6s %-6s %-7s %-7s %-7s %-7s' % (
        'exc', '导联', 'fs_raw', '时长', 'N2(min)', 'vis1', 'vis2', 'auto', 'N4(min)')
    print(hdr)
    print('-' * len(hdr))
    tot = {'vis1': 0, 'vis2': 0, 'auto': 0, 'n2': 0.0}
    for i in idx:
        r = load_excerpt(i)
        d = stage_durations(r['hypno5'])
        n1 = 0 if r['events']['vis1'] is None else len(r['events']['vis1'])
        n2 = 0 if r['events']['vis2'] is None else len(r['events']['vis2'])
        n3 = 0 if r['events']['auto'] is None else len(r['events']['auto'])
        print('%-4d %-7s %-7s %-6.0f %-6.1f %-7d %-7d %-7d %-7.1f' % (
            i, r['lead'], r['fs_raw'], r['dur'], d['N2'],
            n1, n2, n3, d['N4']))
        tot['vis1'] += n1
        tot['vis2'] += n2
        tot['auto'] += n3
        tot['n2'] += d['N2']
    print('-' * len(hdr))
    print('%-4s %-7s %-7s %-6s %-6.1f %-7d %-7d %-7d' % (
        '合计', '', '', '', tot['n2'], tot['vis1'], tot['vis2'], tot['auto']))
    print()
    print('提示：vis1 的 8 个标注终点全部在 ~1000 s 内 -> 用它做参考时评估窗口须截到 %.0f s'
          % VIS1_VALID_SEC)
    print('      vis2 缺 excerpt7/8；导联 C3-A1(excerpt1,3) 与 CZ-A1(其余 6 个) 必须分层报告')


if __name__ == '__main__':
    args = sys.argv[1:]
    if args and args[0] == 'demo':
        _demo(int(args[1]) if len(args) > 1 else None)
    elif args and args[0] == 'one':
        r = load_excerpt(int(args[1]))
        print('lead=%s fs=%.1f dur=%.1f s  事件数 %s' % (
            r['lead'], r['fs'], r['dur'],
            {k: (0 if v is None else len(v)) for k, v in r['events'].items()}))
    else:
        print(__doc__)
