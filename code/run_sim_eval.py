# -*- coding: utf-8 -*-
"""run_sim_eval.py —— 仿真臂主评测：真值已知下的**绝对准确性**与**起止时刻误差**

⭐ 这是仿真臂唯一能给、真实数据永远给不了的指标：
   |t̂_start − t_start|、|t̂_end − t_end|（ms）

匹配口径与 B 臂一致：**事件级重叠匹配（Hit，允许一对多）**。
逐条匹配后统计：
  · 宏观（macro）：TP/FP/FN、precision/recall/F1、**总计数误差**
  · 微观（micro）：二值逐点掩码的 accuracy / precision / recall / F1
  · ⭐ **时序（timing）**：|Δstart|、|Δend|（ms）的中位数与分布
  · ⭐ **时长偏差**：检测时长 − 真实时长（RSSD 预��「普遍高估」可对照）

输出：
  03_输出结果/03_结果表与图表/SIM_逐段.csv / SIM_逐事件.csv / SIM_汇总.json / SIM_*.png
"""
import os
import io
import sys
import json
import time
from collections import OrderedDict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
# ⭐ 敏感性分析：`SIM_MODEL=qps` 读QPS 版产物、输出 SIM_QPS_*，
#    以便与主分析（gauss）逐项对照。
MODEL = os.environ.get('SIM_MODEL', 'gauss')
# ⭐ 三种真值来源：
#   gauss     → 参数化合成（高斯窗啁啹），主分析
#   qps       → 参数化合成（QPS 六参数），敏感性分析
#   real_slice→ **真实标注纺锤的切片**，用于排除「生成器形式偏向某些算法」的自证风险
# physio = 生理背景版（慢波按真实 N2 密度 0.7/min、幅度均值 45 μV 重铺），
# 与原版 gauss 并存；原版保留作「慢波主导背景」敏感性分析。
TAG = {'gauss': '', 'qps': 'QPS_', 'real_slice': 'REAL_',
       'physio': 'PHYSIO_'}[MODEL]
SIMD = os.path.join(WORK, '03_输出结果', '02_完整性清单',
                    {'gauss': 'sim_edf', 'qps': 'sim_edf_qps',
                     'real_slice': 'sim_edf_real',
                     'physio': 'sim_edf_physio'}[MODEL])
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')

sys.path.insert(0, HERE)
import sim_detectors as SD      # noqa: E402
import edf_writer as EW# noqa: E402
import spindler as SP            # noqa: E402

plt.rcParams['font.sans-serif'] = ['MS YaHei', 'SimHei', 'PingFang SC']
plt.rcParams['axes.unicode_minus'] = False

MIN_OVERLAP = 0.2   # 与 B 臂/Warby 一致：重叠 ≥20% 即判为命中


def match(det, ref, fs, min_overlap=MIN_OVERLAP):
    """事件级重叠匹配（Hit，允许一对多）。返回 [(ref_i, det_j, overlap)]。

    ⚠️⚠️ **每个检出只能匹配一个真值事件**（每个真值事件也只取一个检出）。
       初版只约束了「真值侧」，导致同一个检出被重复配给多个真值
       → 出现 `tp > n_det`、精确率 4.8（>1，数学上不可能）与 |Δstart|=136 s 的荒谬值。
       正确做法：按**重叠最大**做一对一贪心匹配。
    """
    pairs = []
    if len(det) == 0 or len(ref) == 0:
        return pairs
    cand = []
    for i, (r0, r1) in enumerate(ref):
        for j, (d0, d1) in enumerate(det):
            ov = min(r1, d1) - max(r0, d0)
            if ov <= 0:
                continue
            if ov / max(r1 - r0, 1e-9) >= min_overlap:
                cand.append((ov, i, j))
    # 贪心：重叠最大者优先，且每侧只用一次
    cand.sort(reverse=True)
    ri, di = set(), set()
    for ov, i, j in cand:
        if i in ri or j in di:
            continue
        ri.add(i); di.add(j)
        pairs.append((i, j, ov))
    return pairs


def main():
    os.makedirs(RES, exist_ok=True)
    man = json.load(io.open(os.path.join(SIMD, 'manifest.json'), 'r', encoding='utf-8'))
    seg_rows, ev_rows = [], []

    for m in man:
        f_ = m['file']
        x, fs = EW.read_back(os.path.join(SIMD, f_), 'CZ-A1')
        tr = json.load(io.open(os.path.join(SIMD, f_.replace('.edf', '_truth.json')),
                               'r', encoding='utf-8'))
        mask = np.load(os.path.join(SIMD, f_.replace('.edf', '_mask.npy')))
        SPINDLE_KINDS = ('spindle', 'qps_spindle', 'real_slice')
        ref = np.array([[e['true_start'], e['true_end']] for e in tr['events']
                        if e['kind'] in SPINDLE_KINDS], dtype='float64').reshape(-1, 2)
        n_ref = len(ref)
        dur = len(x) / fs

        for arm in SD.ARMS:
            t0 = time.time()
            try:
                det = SD.run(arm, x, fs)
                err = None
            except Exception as e:
                det = np.zeros((0, 2)); err = str(e)[:120]
            dt = time.time() - t0
            pairs = match(det, ref, fs)
            tp = len(pairs)
            fp = len(det) - tp
            fn = n_ref - tp
            # ⚠️ 一对一匹配必然满足 tp≤min(n_det,n_ref)。这条断言抓到过
            # 「同一检出被重复配给多个真值」→ tp>n_det、精确率>1 的荒谬结果。
            assert 0<= tp <= min(len(det), n_ref), \
                '匹配数越界 tp=%d n_det=%d n_ref=%d' % (tp, len(det), n_ref)
            assert fp >= 0 and fn >= 0, 'fp/fn 为负：%d/%d' % (fp, fn)
            P = tp / len(det) if len(det) else 0.0
            R = tp / n_ref if n_ref else 0.0
            F = 2 * P * R / (P + R) if (P + R) else 0.0

            # ⭐ 时序误差（只对匹配上的事件算）
            dstart = np.array([(det[j][0] - ref[i][0]) * 1000.0 for i, j, _ in pairs])
            dend = np.array([(det[j][1] - ref[i][1]) * 1000.0 for i, j, _ in pairs])
            abs_s = np.abs(dstart); abs_e = np.abs(dend)
            d_dur = np.array([(det[j][1] - det[j][0]) - (ref[i][1] - ref[i][0])
                              for i, j, _ in pairs]) * 1000.0

            # 微观（逐点）
            dv = np.zeros(len(x), dtype=bool)
            for a, b in det:
                dv[max(0, int(a * fs)):min(len(x), int(b * fs))] = True
            mv = mask.astype(bool)
            tp_p = int((dv & mv).sum()); fp_p = int((dv & ~mv).sum()); fn_p = int((~dv & mv).sum())
            mP = tp_p / (tp_p + fp_p) if (tp_p + fp_p) else 0.0
            mR = tp_p / (tp_p + fn_p) if (tp_p + fn_p) else 0.0
            mF = 2 * mP * mR / (mP + mR) if (mP + mR) else 0.0

            seg_rows.append(OrderedDict([
                ('file', f_), ('arm', arm), ('arm_cn', SD.ARM_CN[arm]),
                ('dur_s', round(dur, 1)), ('n_ref', n_ref), ('n_det', len(det)),
                ('tp', tp), ('fp', fp), ('fn', fn),
                ('precision', round(P, 4)), ('recall', round(R, 4)), ('f1', round(F, 4)),
                ('count_err', len(det) - n_ref),
                ('abs_start_ms', round(float(np.median(abs_s)), 1) if tp else None),
                ('abs_end_ms', round(float(np.median(abs_e)), 1) if tp else None),
                ('bias_start_ms', round(float(np.median(dstart)), 1) if tp else None),
                ('bias_end_ms', round(float(np.median(dend)), 1) if tp else None),
                ('dur_bias_ms', round(float(np.median(d_dur)), 1) if tp else None),
                ('micro_f1', round(mF, 4)),
                ('runtime_s', round(dt, 1)), ('error', err)]))
            print('  %-28s %-14s ref=%2d det=%3d F1=%.3f |Δstart|=%s |Δend|=%s%s'
                  % (f_.replace('.edf', '')[-24:], arm, n_ref, len(det), F,
                     ('%.0f ms' % np.median(abs_s)) if tp else '-',
                     ('%.0f ms' % np.median(abs_e)) if tp else '-',
                     ('  ERR:' + err) if err else ''))

            # 逐事件明细（含时序误差）—— 真值可逐条核对，这是仿真臂的核心优势
            for k, (i, j, ov) in enumerate(pairs):
                ev_rows.append(OrderedDict([
                    ('file', f_), ('arm', arm),
                    ('true_start', round(float(ref[i][0]), 3)),
                    ('true_end', round(float(ref[i][1]), 3)),
                    ('det_start', round(float(det[j][0]), 3)),
                    ('det_end', round(float(det[j][1]), 3)),
                    ('d_start_ms', round(float(dstart[k]), 1)),
                    ('d_end_ms', round(float(dend[k]), 1)),
                    ('overlap', round(float(ov), 3))]))

    # ---- 逐事件表 ----
    df_seg = pd.DataFrame(seg_rows)
    df_ev = pd.DataFrame(ev_rows)
    p_seg = os.path.join(RES, TAG + 'SIM_逐段.csv')
    p_ev = os.path.join(RES, TAG + 'SIM_逐事件.csv')
    df_seg.to_csv(p_seg, index=False, encoding='utf-8-sig')
    df_ev.to_csv(p_ev, index=False, encoding='utf-8-sig')
    print('\n逐段表 -> %s（%d 行）｜ 逐事件表 -> %s（%d 行）'
          % (p_seg, len(df_seg), p_ev, len(df_ev)))

    #汇总（pooled：先加总再算）
    summ = OrderedDict()
    for arm in SD.ARMS:
        d = df_seg[df_seg.arm == arm]
        if len(d) == 0:
            continue
        tp, fp, fn = int(d.tp.sum()), int(d.fp.sum()), int(d.fn.sum())
        P = tp / (tp + fp) if (tp + fp) else 0.0
        R = tp / (tp + fn) if (tp + fn) else 0.0
        F = 2 * P * R / (P + R) if (P + R) else 0.0
        w = d[d.tp > 0]
        summ[arm] = OrderedDict([
            ('arm_cn', SD.ARM_CN[arm]),
            ('n_seg', int(len(d))), ('n_ref', int(d.n_ref.sum())), ('n_det', int(d.n_det.sum())),
            ('tp', tp), ('fp', fp), ('fn', fn),
            ('precision', round(P, 4)), ('recall', round(R, 4)), ('f1', round(F, 4)),
            ('micro_f1', round(float(d.micro_f1.mean()), 4)),
            ('count_err_pct', round(100.0 * (d.n_det.sum() - d.n_ref.sum()) / max(d.n_ref.sum(), 1), 1)),
            ('med_abs_start_ms', float(w.abs_start_ms.median()) if len(w) else None),
            ('med_abs_end_ms', float(w.abs_end_ms.median()) if len(w) else None),
            ('med_bias_start_ms', float(w.bias_start_ms.median()) if len(w) else None),
            ('med_bias_end_ms', float(w.bias_end_ms.median()) if len(w) else None),
            ('med_dur_bias_ms', float(w.dur_bias_ms.median()) if len(w) else None),
            ('runtime_s', round(float(d.runtime_s.sum()), 1))])
    js = os.path.join(RES, TAG + 'SIM_汇总.json')
    with io.open(js, 'w', encoding='utf-8') as f:
        json.dump(summ, f, ensure_ascii=False, indent=1)

    # ---- 打印汇总表 ----
    lines = ['# 仿真臂汇总（真值已知 · 绝对准确性 + 起止时刻误差）', '',
             '> 匹配口径：事件级重叠 ≥ %d%%（Hit，允许一对多）—— 与 B 臂一致。' % int(MIN_OVERLAP * 100),
             '> 背景：完全未用过的 DREAMS 患者、**已验证真无纺锤**的 N2 段。',
             '> 真值：参数化生成，逐事件 start/end/f0/A 全部已知（真实数据给不了）。', '',
             '| 算法 | 检出/真值 | P | R | F1 | 逐点F1 | 计数误差 | \\|Δstart\\| | \\|Δend\\| | Δt̂时长 |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for arm, s in summ.items():
        f_ = lambda k, u='': ('%.0f %s' % (s[k], u)) if s.get(k) is not None else '-'
        lines.append('| %s | %d / %d | %.3f | %.3f | **%.3f** | %.3f | %+.0f%% | %s | %s | %s |'
                     % (s['arm_cn'], s['n_det'], s['n_ref'], s['precision'], s['recall'],
                        s['f1'], s['micro_f1'], s['count_err_pct'],
                        f_('med_abs_start_ms', 'ms'), f_('med_abs_end_ms', 'ms'),
                        f_('med_dur_bias_ms', 'ms')))
    lines += ['', '## 参照系（写论文必引）','',
              '- **人类专家之间**的纺锤起始时刻差：**0.167 ± 0.007 s**（SpindleNet 实测，15 名被试）',
              '- **真实数据上算法之间**：0.15–0.20 s 均值、0.11–0.15 s SD（Tsanas 2015，8 算法）',
              '- → 本表的 `|Δstart|` 若明显大于 0.167 s，说明该算法**连专家间一致性都达不到**。']
    md = os.path.join(RES, TAG + 'SIM_汇总.md')
    io.open(md, 'w', encoding='utf-8').write('\n'.join(lines))
    print('\n'.join(lines))
    print('\n-> %s' % js)
    _plot(df_seg)


def _plot(df):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=120)
    arms = [a for a in SD.ARMS if (df.arm == a).any()]
    cn = [SD.ARM_CN[a].split('（')[0] for a in arms]
    x = np.arange(len(arms))

    # pooled 口径算柱值（先加总再算）
    tp = [int(df[df.arm == a].tp.sum()) for a in arms]
    fp = [int(df[df.arm == a].fp.sum()) for a in arms]
    fn = [int(df[df.arm == a].fn.sum()) for a in arms]
    P = [t / (t + f) if t + f else 0 for t, f in zip(tp, fp)]
    R = [t / (t + f) if t + f else 0 for t, f in zip(tp, fn)]
    F = [2 * p * r / (p + r) if p + r else 0 for p, r in zip(P, R)]
    axes[0].bar(x - 0.25, P, .25, label='P', color='#2f6f9f')
    axes[0].bar(x, R, .25, label='R', color='#8fbcd8')
    axes[0].bar(x + 0.25, F, .25, label='F1', color='#b5651d')
    axes[0].set_xticks(x); axes[0].set_xticklabels(cn, fontsize=9)
    axes[0].set_ylabel('pooled'); axes[0].set_title('绝对检测性能（真值已知）', fontsize=11)
    axes[0].legend(fontsize=8); axes[0].grid(axis='y', alpha=.3)

    ds = [df[df.arm == a].abs_start_ms.dropna() for a in arms]
    axes[1].boxplot(ds, tick_labels=cn, showfliers=False)
    for i, d_ in enumerate(ds, 1):
        if len(d_):
            axes[1].plot([i] * len(d_), d_, 'k.', alpha=.35, markersize=3)
    axes[1].axhline(167, color='#a8442a', ls='--', lw=1.4)
    axes[1].text(0.55, 167, ' 专家间 167 ms', color='#a8442a', fontsize=8.5, va='bottom')
    axes[1].set_ylabel('|Δstart| (ms)')
    axes[1].set_title('⭐ 起止时刻误差 vs 专家间基线', fontsize=11)
    axes[1].grid(axis='y', alpha=.3)

    db = [df[df.arm == a].dur_bias_ms.dropna() for a in arms]
    axes[2].boxplot(db, tick_labels=cn, showfliers=False)
    axes[2].axhline(0, color='#333', lw=1)
    axes[2].set_ylabel('检测时长 − 真实时长 (ms)')
    axes[2].set_title('时长偏差（RSSD 预判为高估）', fontsize=11)
    axes[2].grid(axis='y', alpha=.3)

    fig.suptitle('仿真臂：真值已知下的绝对性能与时序精度', fontsize=12.5)
    fig.tight_layout()
    out = os.path.join(RES, TAG + 'SIM_绝对性能与时序误差.png')
    fig.savefig(out); plt.close(fig)
    print('图-> %s' % out)


if __name__ == '__main__':
    main()