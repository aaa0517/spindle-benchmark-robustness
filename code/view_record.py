# -*- coding: utf-8 -*-
"""看一眼 EDF / 归档数据到底长什么样——不开图形界面，直接出一张四联预览图。

用法（在本目录下）：
    python view_record.py                      # 列出所有可看的记录
    python view_record.py SC4001E0             # 出这张四联预览图（Sleep-EDF 归档）
    python view_record.py SC4001E0 --hours 1   # 频谱图只看前 1 小时
    python view_record.py --edf <某个.edf>      # 直接读原始 EDF（DREAMS 的也能读）

四联图内容：
    ① 整夜 hypnogram 阶梯图（睡眠结构一目了然）
    ② 开头 5 分钟原始波形 + 分期底色（看信号本身长什么样）
    ③ 一段 N2 的 30 秒放大（找纺锤/K 复合波）
    ④ 频谱图（δ/θ/α/σ 随时间怎么变）

输出：03_输出结果/03_结果表与图表/预览_<名字>.png
"""
import os
import sys
import io
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 中文字体：Windows 自带雅黑，避免图上全是方块
for _f in ('Microsoft YaHei', 'SimHei', 'PingFang SC'):
    if any(_f.lower() in f.name.lower() for f in font_manager.fontManager.ttflist):
        plt.rcParams['font.sans-serif'] = [_f]
        break
plt.rcParams['axes.unicode_minus'] = False

import edf_lib as E
import load_archive as LA

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
NPZ = os.path.join(WORK, '01_数据集', 'sleep-edf', '_npz')
OUTDIR = os.path.join(WORK, '03_输出结果', '03_结果表与图表')

# ⚠️ Sleep-EDF 的分期编码与 DREAMS 完全不同，别混！
#    Sleep-EDF 归档里存的是 R&K 原始码：W=0, N1=1, N2=2, N3=3, N4=4, REM=5, M=6, ?=7
#    → load_archive 读回来是字符 'W' / '1' / '2' / '3' / '4' / 'R' / 'M' / '?'
#    DREAMS（反推）：                 W=5, REM=4, N1=3, N2=2, N3=1, N4=0
RAW2NAME = {'W': 'W', '1': 'N1', '2': 'N2', '3': 'N3', '4': 'N4', 'R': 'REM',
            'M': 'M', '?': '?', '': ''}
LADDER = ['W', 'REM', 'N1', 'N2', 'N3', 'N4']
COLOR = {'W': '#8c9bab', 'REM': '#c0392b', 'N1': '#e8a33d',
         'N2': '#2e7fb8', 'N3': '#1f4e79', 'N4': '#12304a', 'M': '#b0b0b0', '?': '#d0d0d0'}

EPOCH = 30.0
# 项目统一口径：保留「首次入睡前 30 min ～ 末次醒来后 30 min」
TRIM_PAD_EP = 60


def trim_span(stage_named):
    """返回 (i0, i1) —— 项目统一裁剪口径下的切片范围。"""
    sl = [i for i, s in enumerate(stage_named) if s not in ('W', '', 'M', '?')]
    if not sl:
        return 0, len(stage_named)
    return max(0, sl[0] - TRIM_PAD_EP), min(len(stage_named), sl[-1] + 1 + TRIM_PAD_EP)


def dist(stage_named):
    c = {}
    for s in stage_named:
        c[s] = c.get(s, 0) + 1
    tot = sum(v for k, v in c.items() if k not in ('', 'M', '?'))
    if not tot:
        return '（无已标注段）'
    return ' | '.join('%s %.1f%%' % (k, 100.0 * c[k] / tot)
                      for k in LADDER if c.get(k))


def find_npz(rec):
    for sub in ('sleep-cassette', 'sleep-telemetry'):
        p = os.path.join(NPZ, sub, rec + '.npz')
        if os.path.exists(p):
            return p
    return None


def list_records():
    print('可看的 Sleep-EDF 记录（共 %d 条）：' % sum(
        len([f for f in os.listdir(os.path.join(NPZ, s)) if f.endswith('.npz')])
        for s in ('sleep-cassette', 'sleep-telemetry')))
    for sub in ('sleep-cassette', 'sleep-telemetry'):
        d = os.path.join(NPZ, sub)
        if not os.path.isdir(d):
            continue
        fs = sorted(f[:-4] for f in os.listdir(d) if f.endswith('.npz'))
        print('  %-16s %3d 条：%s ... %s' % (sub, len(fs), fs[0], fs[-1]))
    print('\n用法： python view_record.py <记录号，如 SC4001E0>')


def pick_eeg(labels):
    """挑两个 EEG 通道；优先 Fpz-Cz / Pz-Oz。"""
    eeg = [l for l in labels if 'EEG' in l.upper()]
    pri = [l for l in eeg if 'Fpz' in l or 'Pz' in l]
    ch = (pri + eeg)[:2]
    return ch


def plot_from_archive(rec, hours=2.0, out=None):
    p = find_npz(rec)
    if not p:
        print('找不到记录 %s（可用 python view_record.py 列出全部）' % rec)
        return None
    r = LA.load(p)
    meta = r['meta']
    stage = r['stage']
    stage_n = np.array([RAW2NAME.get(str(s), str(s)) for s in stage])
    n_ep = len(stage)
    dur_h = n_ep * EPOCH / 3600.0

    print('记录 %s   %s   受试者 %s' % (rec, meta['start'], meta['patient_id']))
    print('  通道 %d 个：%s' % (len(r['labels']), ', '.join(r['labels'])))
    print('  采样率：%s' % ', '.join('%s=%gHz' % (k, v) for k, v in r['fs'].items()))
    print('  epoch %d 个 × 30 s = %.2f 小时（整条 PSG）' % (n_ep, dur_h))
    print('  分期分布 · 全记录 ：%s' % dist(stage_n))
    i0, i1 = trim_span(stage_n)
    print('  分期分布 · 裁剪后 ：%s' % dist(stage_n[i0:i1]))
    print('  裁剪范围：第 %d ~ %d 个 epoch（%.2f ~ %.2f 小时）　'
          '→ 与 load_archive.collect_epochs(trim=True) 同一口径：'
          '首尾各留 30 min（60 epoch）以内的清醒'
          % (i0, i1, i0 * EPOCH / 3600.0, i1 * EPOCH / 3600.0))
    print('  来源 %s（SHA256 %s…）' % (meta['src_psg_name'], meta['src_psg_sha256'][:12]))

    chs = pick_eeg(r['labels'])
    ch = chs[0]
    sig = r['signals'][ch]
    fs = r['fs'][ch]

    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(4, 1, height_ratios=[1.5, 1.2, 1.0, 1.6], hspace=0.52)

    # ── ① 整夜 hypnogram ──
    ax = fig.add_subplot(gs[0])
    t = np.arange(n_ep) * EPOCH / 3600.0
    y = np.array([LADDER.index(s) if s in LADDER else np.nan for s in stage_n], dtype=float)
    ax.step(t, y, where='post', color='#1f4e79', lw=1.1)
    ax.set_yticks(range(len(LADDER)))
    ax.set_yticklabels(LADDER, fontsize=10)
    ax.set_ylim(len(LADDER) - 0.3, -0.7)
    ax.set_xlim(0, dur_h)
    ax.set_xlabel('卧床时间（小时）', fontsize=10)
    ax.set_title('① 整夜 hypnogram —— 技师人工判读的分期结果（这就是「参考答案」）',
                 fontsize=12, loc='left', color='#123049')
    ax.grid(alpha=0.25, axis='x')
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)

    # ── ② 开头 5 分钟波形 ──
    ax = fig.add_subplot(gs[1])
    show_min = 5.0
    n_show = min(int(show_min * 60 * fs), len(sig))
    tt = np.arange(n_show) / fs / 60.0
    # 两个通道各给一个垂直偏移，否则叠在一起分不清
    off = 6.0 * np.median([np.percentile(np.abs(r['signals'][c][:n_show] -
                                               np.median(r['signals'][c][:n_show])), 95)
                           for c in chs]) or 50.0
    for i, c in enumerate(chs):
        s = r['signals'][c][:n_show].astype('float64')
        s = s - np.median(s)
        ax.plot(tt, s - i * off, lw=0.5,
                color='#1f4e79' if i == 0 else '#a04000', alpha=0.9,
                label='%s(已下移)' % c if i else c)
    ax.set_xlim(0, tt[-1] if n_show else 1)
    ax.set_xlabel('时间（分钟）', fontsize=10)
    ax.set_ylabel('μV（通道间做了垂直错开）', fontsize=10)
    ax.legend(fontsize=8, loc='upper right', ncol=2, framealpha=0.9)
    ax.set_title('② 开头 5 分钟原始波形（两个 EEG 通道，只做了去中位数；'
                 '试次起始是清醒段很正常——技师从入睡才开始分期）',
                 fontsize=12, loc='left', color='#123049')
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    # 分期底色
    for k in range(int(show_min * 60 / EPOCH) + 1):
        if k < n_ep and stage_n[k] in COLOR:
            ax.axvspan(k * EPOCH / 60.0, (k + 1) * EPOCH / 60.0,
                       color=COLOR[stage_n[k]], alpha=0.10, zorder=0)

    # ── ③ 一段 N2 的 30 秒放大 ──
    ax = fig.add_subplot(gs[2])
    n2 = [i for i, s in enumerate(stage_n) if s == 'N2']
    seg = n2[len(n2) // 2] if n2 else 5
    a = int(seg * EPOCH * fs)
    b = a + int(EPOCH * fs)
    seg_sig = sig[a:b]
    seg_sig = seg_sig - seg_sig.mean()
    ts = np.arange(len(seg_sig)) / fs
    ax.plot(ts, seg_sig, lw=0.7, color='#1f4e79')
    ax.set_xlim(0, EPOCH)
    ax.set_xlabel('秒', fontsize=10)
    ax.set_ylabel('μV', fontsize=10)
    ax.set_title('③ %s 通道 · 第 %d 个 epoch（判为 N2）的 30 秒放大 —— 纺锤就长在这上面'
                 % (ch, seg), fontsize=12, loc='left', color='#123049')
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)

    # ── ④ 频谱图 ──
    # ⚠️ 从「裁剪起点」开始画，而不是从第 0 秒：很多记录开头几小时都是清醒，
    #    画前 2 小时等于画了一段清醒脑电，看不到睡眠结构。
    ax = fig.add_subplot(gs[3])
    t_start = int(i0 * EPOCH * fs)
    n_fft_sec = int(hours * 3600 * fs)
    seg_all = sig[t_start:t_start + n_fft_sec]
    if len(seg_all) < 4 * fs:
        seg_all = sig[:n_fft_sec] if n_fft_sec else sig
        t_start = 0
    nper = int(2.0 * fs)          # 2 秒窗
    f, tspec, Sxx = __import__('scipy.signal', fromlist=['spectrogram']).spectrogram(
        seg_all - seg_all.mean(), fs=fs, nperseg=nper, noverlap=nper // 2,
        scaling='density')
    keep = f <= 35
    # 对数刻度 + 分位数裁剪，否则全是黑
    P = 10 * np.log10(Sxx[keep] + 1e-12)
    vmin, vmax = np.percentile(P, [5, 99])
    im = ax.pcolormesh((tspec + t_start / fs) / 3600.0, f[keep], P, shading='auto',
                       cmap='magma', vmin=vmin, vmax=vmax, rasterized=True)
    cb = fig.colorbar(im, ax=ax, pad=0.012, aspect=14)
    cb.set_label('功率谱密度 (dB)', fontsize=9)
    for lo, hi, nm in ((0.3, 1, 'δ'), (4, 8, 'θ'), (8, 13, 'α'), (11, 16, 'σ')):
        ax.axhline(lo, color='w', lw=0.5, alpha=0.35)
        ax.text(-0.004, (lo + hi) / 2.0, nm, transform=ax.get_yaxis_transform(),
                ha='right', va='center', fontsize=9, color='#4a5b6c')
    ax.set_xlabel('卧床时间（小时）', fontsize=10)
    ax.set_ylabel('频率 (Hz)', fontsize=10)
    ax.set_title('④ 频谱图（从裁剪起点起 %.0f 小时，即第 %.2f ~ %.2f 小时）—— '
                 '深睡段低频（δ）变强，是睡眠结构在频域的样子'
                 % (hours, t_start / fs / 3600.0, (t_start / fs + len(seg_all) / fs) / 3600.0),
                 fontsize=12, loc='left', color='#123049')

    fig.suptitle('EDF 数据预览 · %s 　（%s ~ %s，共 %.1f 小时）'
                 % (rec, meta['start'], meta['patient_id'], dur_h),
                 fontsize=14, color='#12212f', y=0.975)

    os.makedirs(OUTDIR, exist_ok=True)
    out = out or os.path.join(OUTDIR, '预览_%s.png' % rec)
    fig.savefig(out, dpi=115, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('\n图已保存：%s' % out)
    return out


def plot_from_edf(path, hours=2.0, out=None):
    """直接读一个 .edf（DREAMS 的 excerpt 也能读）。

    DREAMS 的 excerpt EDF 里内嵌了 4 个元数据通道：hypnogram / hypnogram_aut /
    event_pneumo / event_neuro —— 所以分期标注不用外部 txt 就能拿到。
    """
    h = E.read_header(path)
    labels = h['labels']
    print('文件 %s   %s' % (os.path.basename(path),
                           os.path.getsize(path) / 1024 ** 2 and
                           '%.1f MB' % (os.path.getsize(path) / 1024 ** 2)))
    print('  版本 %s ｜ 受试者 %s ｜ 起始 %s %s'
          % (h['version'], h['patient_id'], h['start_date'], h['start_time']))
    print('  记录数 %s × %s 秒 ｜ 通道 %d 个' % (h['n_records'], h['record_duration'],
                                              h['n_signals']))
    for j, (lab, dim, pmin, pmax) in enumerate(zip(labels, h['phys_dims'],
                                                  h['phys_mins'], h['phys_maxs'])):
        print('    [%2d] %-28s %-10s 量程 %s ~ %s' % (j, lab, dim or '-', pmin, pmax))

    sigs, fss = E.read_signals(path, h)

    ev = []
    try:
        ev = E.read_annotations(path)
    except Exception as e:
        print('  注释(TAL)读取失败：%s' % e)
    if ev:
        print('  注释(TAL) %d 条，前 3 条：%s' % (len(ev), ev[:3]))

    keys = list(sigs.keys())
    # 选一个真正的脑电通道：优先带 CZ / C3 / C4 / Fz 的，否则第一个非注释通道
    eeg_k = None
    for k in keys:
        u = k.upper()
        if any(x in u for x in ('CZ-', 'C3-', 'C4-', 'FZ-', 'FPZ')) and 'ANNOT' not in u:
            eeg_k = k
            break
    if eeg_k is None:
        cand = [k for k in keys if 'ANNOT' not in k.upper() and 'HYPNO' not in k.upper()]
        eeg_k = cand[0] if cand else keys[0]
    i = keys.index(eeg_k)
    raw = sigs[eeg_k].astype('float64')
    phys = E.digital_to_physical(sigs[eeg_k], h['phys_mins'][i], h['phys_maxs'][i],
                                 h['dig_mins'][i], h['dig_maxs'][i])
    fs = fss[i] or 1.0

    fig, ax = plt.subplots(2, 1, figsize=(14, 6.8))
    n_show = min(int(5 * 60 * fs), len(phys))
    ax[0].plot(np.arange(n_show) / fs / 60.0, phys[:n_show], lw=0.5, color='#2c3e50')
    ax[0].set_title('① %s 开头 5 分钟（物理量，%s）' % (eeg_k, h['phys_dims'][i] or '?'),
                    fontsize=12, loc='left', color='#123049')
    ax[0].set_xlabel('分钟', fontsize=10)
    ax[0].set_ylabel(h['phys_dims'][i] or '', fontsize=10)
    for sp in ('top', 'right'):
        ax[0].spines[sp].set_visible(False)

    hyp = [k for k in keys if 'hypno' in k.lower() or 'stade' in k.lower()]
    if hyp:
        k = hyp[0]
        j = keys.index(k)
        # ⚠️ 必须换算成物理值：stade 通道的数字化值可能是 0~500，物理值才是 0~5 的分期码
        v = E.digital_to_physical(sigs[k], h['phys_mins'][j], h['phys_maxs'][j],
                                  h['dig_mins'][j], h['dig_maxs'][j])
        dt = 1.0 / (fss[j] or 1.0)
        vals = sorted(set(int(round(x)) for x in v))
        is_stage_code = bool(vals) and all(abs(x - round(x)) < 1e-6 for x in v) \
            and min(vals) >= 0 and max(vals) <= 5
        if is_stage_code:
            # 0~5 的整数 → 就是分期码；名称用 DREAMS 反推的映射
            # （5=W, 4=REM, 3=N1, 2=N2, 1=N3, 0=N4）。缺哪级属正常，不必连续。
            NAME = {0: '0 N4', 1: '1 N3', 2: '2 N2', 3: '3 N1', 4: '4 REM', 5: '5 W'}
            ax[1].step(np.arange(len(v)) * dt / 3600.0, v, where='post',
                       color='#1f4e79', lw=1.0)
            ax[1].set_yticks(range(6))
            ax[1].set_yticklabels([NAME[t] for t in range(6)], fontsize=9)
            ax[1].set_ylim(-0.4, 5.4)
            ttl = ('② 内嵌的分期通道「%s」—— 这就是「参考答案」，不用外部文件　'
                   '（码已换回物理值；本段实际出现：%s）'
                   % (k, ', '.join(NAME[t].split()[0] for t in vals)))
        else:
            ax[1].step(np.arange(len(v)) * dt / 3600.0, v, where='post',
                       color='#1f4e79', lw=1.0)
            ttl = '② 内嵌的分期通道「%s」（物理值）' % k
        ax[1].set_title(ttl, fontsize=12, loc='left', color='#123049')
        ax[1].set_xlabel('小时', fontsize=10)
        ax[1].set_ylabel('分期码', fontsize=10)
        ax[1].set_xlim(0, len(v) * dt / 3600.0)
    else:
        ax[1].axis('off')
        ax[1].text(0.5, 0.5, '本文件没有内嵌 hypnogram 通道（Sleep-EDF 的分期在另一个 Hypnogram.edf 里）',
                   ha='center', va='center', fontsize=12, color='#7a8fa3')
    for sp in ('top', 'right'):
        ax[1].spines[sp].set_visible(False)

    fig.suptitle('EDF 直读预览 · %s' % os.path.basename(path),
                 fontsize=14, color='#12212f', y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    os.makedirs(OUTDIR, exist_ok=True)
    out = out or os.path.join(
        OUTDIR, '预览_%s.png' % os.path.splitext(os.path.basename(path))[0])
    fig.savefig(out, dpi=115, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('\n图已保存：%s' % out)
    return out


if __name__ == '__main__':
    args = [a for a in sys.argv[1:]]
    hours = 2.0
    if '--hours' in args:
        i = args.index('--hours')
        hours = float(args[i + 1])
        del args[i:i + 2]
    if '--edf' in args:
        i = args.index('--edf')
        plot_from_edf(args[i + 1], hours)
    elif args:
        plot_from_archive(args[0], hours)
    else:
        list_records()
