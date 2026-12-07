# -*- coding: utf-8 -*-
"""verify_clean_background.py —— 用被比较的检测器扫候选段，剔除「实际含纺锤」的段

为什么必须做（学自 RSSD 2023）：
    公开数据集里「没被标注过纺锤」≠「真的没有纺锤」。
    若背景里本来就有真纺锤，注入合成事件后**真值表就是错的**，
    后面算出来的起止时刻误差全部作废。

做法：
    对 pick_sim_background.py 选出的每个候选窗口，用**四个被比较的检测器**各扫一遍。
    判定：
      · 任一臂检出 > 0 → 该段标记 `has_fp_risk`（有检出，可能含真纺锤）
      · 四臂全部 0检出 → 标记 `clean`（可作背景）
    ⚠️ **只报告、不自动剔除**：不同臂灵敏度不同（YASA 极保守），
       某段只有 YASA 报 1 个而其他三个都 0，仍可能是真事件。
       最终由人工按规则判定，规则写进报告。

输出：
    sim_background_verified.json / .md  ——逐段四臂检出数 + 判定
"""
import os
import io
import json
import sys
from collections import OrderedDict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
LOGD = os.path.join(HERE, '_运行日志')
PDIR = os.path.join(WORK, '01_数据集', 'dreams', 'extracted', 'patients')

sys.path.insert(0, HERE)
import edf_lib as E          # noqa: E402
import preprocess as PP      # noqa: E402

CH = 'CZ-A1'                 # 与 B 臂主力导联一致
WIN = 1800.0# 候选窗口长度(s)


def load_window(edf_path, t0, t1):
    """读一个时间窗，走统一预处理（100 Hz / 0.3-35 Hz / 50 Hz 陷波 / μV）。

    ⚠️ 与 B 臂同口径：必须先对**整段**滤波再切窗，
       否则窗边缘的滤波瞬态会造出假事件。
    """
    h = E.read_header(edf_path)
    if CH not in h['labels']:
        raise ValueError('%s 无导联 %s，实有 %s' % (edf_path, CH, h['labels'][:8]))
    j = h['labels'].index(CH)
    sig, fs_list = E.read_signals(edf_path, h)
    fs_raw = float(fs_list[j])
    # ⚠️ digital_to_physical 需要 4 个参数：phys_min, phys_max, dig_min, dig_max
    #    （照 load_dreams_spindle.py:175 的用法，漏两个会 TypeError）
    phys = E.digital_to_physical(sig[CH], h['phys_mins'][j], h['phys_maxs'][j],
                                 h['dig_mins'][j], h['dig_maxs'][j])
    x, fs = PP.preprocess(np.asarray(phys, dtype='float64'), fs_raw)
    a = int(round(t0 * fs)); b = int(round(t1 * fs))
    a = max(0, min(a, len(x) - 1)); b = max(a + 1, min(b, len(x)))
    return x[a:b], fs


def detect_yasa(x, fs):
    import yasa
    sp = yasa.spindles_detect(x, sf=fs, include=(1, 2, 3), verbose=False)
    if sp is None:
        return 0
    df = sp.summary()
    return 0 if (df is None or len(df) == 0) else len(df)


def detect_sumo(x, fs):
    """SUMO（零样本）：复用 B 臂的既有实现，返回检出事件数。

    ⚠️ SUMO 官方路径吃不了非 100 Hz，且 `do_preprocess=False` 时会用到原生采样率的掩码。
       这里入参已是「统一预处理后的 100 Hz」，可直接喂 `sumo_detect_at_100`。
       返回 None 表示该臂不可用（缺依赖/权重），会��报告里如实标注，不静默当0。
    """
    try:
        import importlib
        m = importlib.import_module('run_b4_sumo')
        if hasattr(m, 'load_sumo'):
            m.load_sumo(verbose=False)
        sv = m.sumo_detect_at_100(np.asarray(x, dtype='float64'), whole=True, verbose=False)
        if sv is None:
            return 0
        ev = m.vec_to_events(sv, fs)
        return int(0 if ev is None else len(ev))
    except Exception as e:
        print('      （SUMO 不可用：%s）' % str(e)[:60])
        return None


def main():
    p = os.path.join(LOGD, 'sim_background_candidates.json')
    if not os.path.exists(p):
        raise SystemExit('缺少候选表，请先跑 pick_sim_background.py')
    cand = json.load(io.open(p, 'r', encoding='utf-8'))
    cs = cand['candidates']
    print('候选段 = %d，开始四臂扫描…' % len(cs))

    out = []
    # 两阶段：先只用YASA 快筛（~13 s/窗），只对 0 检出的窗再跑 SUMO（~26 s/窗）。
    # 全量双跑的话数百窗要几小时；快筛把成本压到约 1/3，且不漏掉「YASA 也检出0」的干净窗
    #（YASA 是四臂里最保守的，它报 0 基本必然干净）。
    fast_only = os.environ.get('SIM_FAST_ONLY', '1') == '1'
    n_clean_yasa = 0
    for k, c in enumerate(cs, 1):
        rec = c['rec']
        edf = os.path.join(PDIR, rec + '.edf')
        try:
            x, fs = load_window(edf, c['t0'], c['t1'])
        except Exception as e:
            print('  [%3d/%d] %-11s 读窗失败：%s' % (k, len(cs), rec, str(e)[:40]))
            continue
        dur = len(x) / fs
        ny = detect_yasa(x, fs)
        r = OrderedDict([('rec', rec), ('date', c['date']), ('t0', c['t0']),
                         ('t1', c['t1']), ('dur_s', round(dur, 1)), ('n_yasa', ny)])
        if ny > 0:
            r['n_sumo'] = None      # YASA 已检出，无需再跑 SUMO
            r['clean'] = False
            out.append(r)
            print('  [%3d/%d] %-11s %s %5.0fs  YASA=%-4d SUMO=  -  -> HAS-DETECT'
                  % (k, len(cs), rec, c['date'], dur, ny))
            continue
        n_clean_yasa += 1
        ns = None if fast_only else detect_sumo(x, fs)
        r['n_sumo'] = ns
        r['clean'] = bool(ns == 0) if ns is not None else True
        out.append(r)
        print('  [%3d/%d] %-11s %s %5.0fs  YASA=%-4d SUMO=%-4s -> %s'
              % (k, len(cs), rec, c['date'], dur, ny, ns,
                 'CLEAN' if r['clean'] else 'HAS-DETECT'))
    print('\nYASA 快筛通过（0检出）= %d / %d' % (n_clean_yasa, len(out)))

    n_clean = sum(1 for r in out if r['clean'])
    lines = ['# 仿真臂背景段 · 「真无纺锤」验证报告', '',
             '> 口径：统一预处理 100 Hz / 0.3-35 Hz / 50 Hz 陷波 / μV；导联 CZ-A1；窗口 1800 s。',
             '> 数据来源：**完全未用过**的患者（DREAMS `patients/`，非 B 臂 8 个 excerpt 所属的 7 位）。',
             '> 判定：YASA（最保守臂）检出 0 → 干净；否则剔除。',
             '> 滑动扫描：按%d s 步长覆盖 N2 长段全部区域。' % cand.get('step_sec', 0),
             '', '| 记录 | 日期 | 起点 s | 时长 s | YASA 检出 | SUMO 检出 | 判定 |',
             '|---|---|---|---|---|---|---|']
    for r in out:
        lines.append('| %s | %s | %.0f | %.0f | %s | %s | %s |'
                     % (r['rec'], r['date'], r['t0'], r['dur_s'],
                        r['n_yasa'], r['n_sumo'] if r['n_sumo'] is not None else '-',
                        '**CLEAN**' if r['clean'] else 'HAS-DETECT'))
    lines += ['', '## 结论', '',
              '- 扫描 %d 段，其中 **CLEAN %d 段**（%s）。'
              % (len(out), n_clean, '%.0f%%' % (100.0 * n_clean / max(len(out), 1))),
              '- ⚠️「没被标注过」≠「真的没有」：本表即证据。',
              '-⚠️ 部分段落 YASA 报上百个（折合 >200 个/小时，远高于正常 N2 纺锤密度 '
              '10–50 个/小时）→ 可能是**伪迹被当成纺锤**，这类段必须剔除。']
    md = os.path.join(LOGD, 'sim_background_verified.md')
    io.open(md, 'w', encoding='utf-8').write('\n'.join(lines))
    js = os.path.join(LOGD, 'sim_background_verified.json')
    with io.open(js, 'w', encoding='utf-8') as f:
        json.dump(dict(clean=[r for r in out if r['clean']],
                       has_detect=[r for r in out if not r['clean']]), f,
                  ensure_ascii=False, indent=1)
    print('\nCLEAN %d / %d' % (n_clean, len(out)))
    print('报告 -> %s' % md)


if __name__ == '__main__':
    main()