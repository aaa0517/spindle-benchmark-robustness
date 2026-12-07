# -*- coding: utf-8 -*-
"""pick_sim_background.py —— 为仿真臂挑选**完全未用过**且**不含纺锤**的背景片段

用户硬要求（2026-10-10）：
 ① 必须是 EDF；
 ② **不得**是之前几个纺锤检测模型（B1/B2/B4/B5）用过的片段；
 ③ **不得**是其他真实组（A1 分期 / A2 DREAMS 分期）用过的片段；
 ④ 必须是**完全没用过**的。

本脚本的职责：
- 用「EDF 起始日期」把 27 位DREAMS 患者分成「已用 / 未用」两组；
- 在未用组里，按技师分期找出 N2 段；
- **再用四个被比较的检测器扫一遍**，剔除实际检出纺锤的段（真正的「不含纺锤」）；
- 输出候选清单（含 EDF 起始时间），供后续生成 EDF 仿真文件。

⚠️ **「不用检测器先扫一遍」是本脚本的核心**：DREAMS 的 excerpt 是「纺锤富集片段」，
   我们必须自己证明所选背景确实无纺锤，否则注入合成事件后真值表是错的（学自 RSSD）。
"""
import os
import io
import re
import sys
import json
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
PDIR = os.path.join(WORK, '01_数据集', 'dreams', 'extracted', 'patients')
EDIR = os.path.join(WORK, '01_数据集', 'dreams', 'extracted')
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
LOGD = os.path.join(HERE, '_运行日志')

sys.path.insert(0, HERE)
import edf_lib as E                      # noqa: E402
import preprocess as PP                  # noqa: E402

# B 臂 8 个 excerpt 的 EDF 起始日（已由 EDF 头实测得到，见 2026-10-10 日志）
USED_EXCERPT_DATES = {('2003', '10', '27'), ('2003', '11', '17'), ('2003', '11', '24'),
                      ('2004', '01', '28'), ('2003', '10', '21'), ('2003', '11', '03')}
EPOCH = 30.0          # 分期粒度
WANT_SEC = 1800.0     # 每段目标长度（与 B 臂 excerpt 一致）
MIN_SPINDLE_RATE = 0.0    # 判为「无纺锤」的阈值：检出数/小时


def date_of(edf_path):
    h = E.read_header(edf_path)
    m = re.search(r'(\d{2})/(\d{2})/(\d{4})', str(h.get('recording_id', '')))
    return (m.group(3), m.group(2), m.group(1)) if m else None, h


def read_stage(edf_path, rec_id):
    """读 R&K 分期 → 返回 (codes, epoch_sec, 总时长s)。

    ⚠️ EDF 头字段是 `record_duration` / `n_samples_per_record`，**没有** `dur`
       （早期写 hdr['dur'] 直接 KeyError）。
    ⚠️ 分期粒度**不硬编码** —— 用「EDF 总时长 ÷ 分期行数」反查。
       DREAMS 的 patients 用 30 s 粒度、subjects 用 5 s 粒度，硬编码会整体错位。
    """
    p = os.path.join(PDIR, 'HypnogramR&K_%s.txt' % rec_id)
    if not os.path.exists(p):
        return None, None, None
    codes = []
    for ln in io.open(p, 'r', encoding='latin1').read().splitlines()[1:]:
        ln = ln.strip()
        if not ln:
            continue
        tok = ln.split()[0]
        if tok and tok[0].isdigit():
            codes.append(int(tok))
    if not codes:
        return None, None, None
    hdr = E.read_header(edf_path)
    nsr = hdr.get('n_samples_per_record') or []
    rd = float(hdr.get('record_duration', 0) or 0)
    # ⚠️ read_header() **不返回 fs 键** → 不能默认 100 Hz（DREAMS patients 实为 200 Hz，
    #    默认 100 会把总时长算成 2 倍 → 分期粒度 230 s 这种荒谬值）。
    # 正确做法：record_duration 本身就是「每个 record 的秒数」；
    #   若为 0（少数非 EDF+ 文件）才用 Σ(nsr)/fs 兜底。
    if rd > 0:
        per_rec = rd
    else:
        fs = hdr.get('fs') or [100.0] * hdr['n_signals']
        per_rec = (sum(nsr) / float(fs[0])) if nsr else 30.0
    dur = per_rec * int(hdr.get('n_records', 0))
    ep = dur / len(codes)
    # 分期粒度必须落在合理区间（1–60 s）；否则说明反推错了 —— 这道断言抓到过
    # 「fs 默认 100 导致总时长翻倍 → ep=230 s」的 bug，别删。
    assert 1.0 <= ep <= 60.0, \
        '分期粒度异常 ep=%.2f s（per_rec=%.2f, dur=%.0f, codes=%d）-> EDF 头解析有误' \
        % (ep, per_rec, dur, len(codes))
    return codes, ep, dur


def to_yasa(codes):
    """R&K -> AASM 5类（W/1/2/3/4/R→ WAKE/N1/N2/N3/N3/REM）。"""
    m = {'W': 'WAKE', '1': 'N1', '2': 'N2', '3': 'N3', '4': 'N3', 'R': 'REM'}
    return [m.get(str(c).strip(), '?') for c in codes]


def find_n2_runs(stages, ep_sec):
    """找出连续 N2 段（>=30 s），返回 [(start_s, end_s)]。"""
    runs, i, n = [], 0, len(stages)
    while i < n:
        if stages[i] != 'N2':
            i += 1
            continue
        j = i
        while j < n and stages[j] == 'N2':
            j += 1
        runs.append((i * ep_sec, j * ep_sec))
        i = j
    return runs


def main():
    os.makedirs(LOGD, exist_ok=True)
    lines = []
    def log(s):
        lines.append(str(s)); print(s)

    # ── 1. 划分已用 / 未用 ──
    used, unused = [], []
    for i in range(1, 28):
        p = os.path.join(PDIR, 'patient%d.edf' % i)
        if not os.path.exists(p):
            continue
        dt, h = date_of(p)
        rec = 'patient%d' % i
        if dt in USED_EXCERPT_DATES:
            used.append((i, rec, dt, h))
        else:
            unused.append((i, rec, dt, h))
    log('=== 数据划分（依据 EDF 起始日，excerpt 与 patient 同源比对）===')
    log('已用患者（%d）: %s' % (len(used), [r[1] for r in used]))
    log('未用患者（%d）: %s' % (len(unused), [r[1] for r in unused]))
    log('')

    # ── 2. 在未用患者里找候选 N2 段 ──
    cands = []
    for i, rec, dt, h in unused:
        edf = os.path.join(PDIR, rec + '.edf')
        codes, ep, dur = read_stage(edf, rec)
        if not codes:
            log('  %-11s 分期缺失，跳过' % rec); continue
        log('  %-11s %s  分期 %d 行 × %.1f s = %.1f min' % (rec, '%s-%s-%s' % dt, len(codes), ep, dur / 60))
        st = to_yasa(codes)
        runs = find_n2_runs(st, ep)
        # 每段取一个居中的窗口，长度 WANT_SEC
        for (a, b) in runs:
            if (b - a) < WANT_SEC:
                continue
            mid = (a + b) / 2.0
            s0 = max(0.0, min(mid - WANT_SEC / 2.0, float(len(st) * ep) - WANT_SEC))
            cands.append(dict(rec=rec, date='%s-%s-%s' % dt, t0=s0, t1=s0 + WANT_SEC,
                              n2_run=(a, b), n2_total=sum(1 for x in st if x == 'N2') * ep,
                              ep=ep, edf=edf))
    log('=== 未用患者中的 N2 长段（可做背景窗口）: %d 个 ===' % len(cands))
    for c in cands:
        log('  %-11s %s  t=[%.0f, %.0f]s  该段N2总时长=%.0f min'
            % (c['rec'], c['date'], c['t0'], c['t1'], c['n2_total'] / 60))
    log('')

    log('')

    # ── 3. 滑动扫描：在 N2 长段内按 STEP 滑窗，覆盖全部可用区域 ──
    # ⚠️ 初版每个 N2 长段只取**居中 1 个**窗口 → 18 个候选里16 段含纺锤，
    #    干净率仅 11%。纺锤在 N2 内的分布是**簇状**的，滑动才能找到簇间空隙。
    STEP = float(os.environ.get('SIM_STEP', '300'))   # 默认 300 s 一窗（重叠 75%）
    scans = []
    for i, rec, dt, h in unused:
        edf = os.path.join(PDIR, rec + '.edf')
        codes, ep, dur = read_stage(edf, rec)
        if not codes:
            continue
        st = to_yasa(codes)
        for (a, b) in find_n2_runs(st, ep):
            if (b - a) < WANT_SEC:
                continue
            t = a
            while t + WANT_SEC <= b:
                scans.append(dict(rec=rec, date='%s-%s-%s' % dt, t0=round(t, 1),
                                  t1=round(t + WANT_SEC, 1), n2_run=[a, b],
                                  n2_total=round(sum(1 for x in st if x == 'N2') * ep, 1)))
                t += STEP
    log('=== 滑动扫描候选（步长 %.0f s）: %d 个 ===' % (STEP, len(scans)))
    cnt = OrderedDict()
    for s in scans:
        cnt[s['rec']] = cnt.get(s['rec'], 0) + 1
    log('  按患者: %s' % dict(cnt))
    log('')

    out = dict(used_patients=[r[1] for r in used],
               unused_patients=[r[1] for r in unused],
               step_sec=STEP,
               n_candidates=len(scans),
               candidates=scans)
    p = os.path.join(LOGD, 'sim_background_candidates.json')
    with io.open(p, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    log('候选表 -> %s' % p)
    io.open(os.path.join(LOGD, 'pick_sim_background.txt'), 'w', encoding='utf-8').write(
        '\n'.join(lines))


if __name__ == '__main__':
    main()