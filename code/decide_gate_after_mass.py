# -*- coding: utf-8 -*-
# decide_gate_after_mass.py —— MASS-SS2 PSG 到位后的「一天判据」决策脚本
#
# 目的（用户 2026-11-05 拍板）：
#   伦理批下来、SS2 PSG 到手后，先花一天跑这个脚本，用结果决定后续投入：
#     判据 A（方法学路线）→ 数据集内容量、跨库泛化、专家上限
#     判据 B（人群路线）→ 检测器选择是否改变人群/生理层面结论
#   只有 B 出现「选择检测器会改变结论方向或显著性」时，才值得为「更高期刊」加投入。
#   B 不成立 → 论文定位为扎实的方法学工作（JBHI），不追更高。
#
# 现在还没数据 → 本脚本必须能在「数据缺失」时优雅退出，并给出可执行清单。
# 一旦 PSG 到位，只需保证 MASS_PSG_DIR 下有 EDF，即可跑通。
#
# 设计铁律：
#   1. 不对主臂改口径（DREAMS 主臂保持全时段 + vis1）
#   2. SS2 臂只用 C3-A1，方法/局限里显式声明「单导联，不与主臂数值直接对比」
#   3. 任何「人群结论」必须给出 95% CI；n=19 时 CI 很宽，必须如实呈现
#   4. 每个判据输出明确的 GO / NO-GO，不允许模棱两可
import os
import io
import sys
import json
import glob
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
# ⚠️ 标注是 **EDF 格式**（不是 txt）：01-02-0001 Spindles_E1/E2.edf + KComplexes_E1.edf + Base.edf
#    共 72 个文件（19 人 × 至多 4 类）
ANN = os.path.join(WORK, '01_数据集', 'MASS_SS2', 'Annotations')   # 标注（已有）
PSG = os.path.join(WORK, '01_数据集', 'mass_ss2_psg')      # PSG（待批，403）

ARMS = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']
CN = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler',
      'B4_SUMO': 'SUMO', 'B5_OSPN': 'OSPN'}


def check_assets():
    """清点现有资产，明确告诉用户「还差什么」。"""
    sp_ind = glob.glob(os.path.join(ANN, '**', '*Spindles_E*.edf'), recursive=True)
    have_ann = len(sp_ind) > 0
    edfs = glob.glob(os.path.join(PSG, '**', '*.edf'), recursive=True) if os.path.isdir(PSG) else []
    info = {
        'annotations_dir': ANN, 'annotations_present': have_ann,
        'n_spindle_ann': len(sp_ind),
        'psg_dir': PSG, 'psg_files': len(edfs),
        'ready': bool(have_ann and len(edfs) > 0),
    }
    return info


def gate_A(edfs):
    """判据 A：方法学路线 —— 这批数据能增加多少「可信度」。

    输出的是**可量化的事实**，不是结论：只有 n_subject、小时数、是否多段。
    """
    out = dict(n_file=len(edfs), total_hours=0.0, n_subject=set())
    for p in edfs:
        try:
            import edf_lib as E
            h = E.read_header(p)
            dur = float(h['n_records']) * float(h['record_duration']) / 3600.0
            out['total_hours'] += dur
            # 受试者标识从文件名或 patient_id 取（MASS 命名 0001_...）
            base = os.path.basename(p)
            sid = base.split('_')[0]
            out['n_subject'].add(sid)
        except Exception as e:
            out.setdefault('errors', []).append('%s: %s' % (os.path.basename(p), e))
    out['n_subject'] = len(out['n_subject'])
    return out


def gate_B_null_model():
    """判据 B 的**现在就能跑的替代版**：用 DREAMS 8 人检验「检测器选择是否改变人群层面结论」。

    为什么现在就能跑：人群层面结论不一定要 MASS 的年龄/认知变量，
    最小可行版本是「**检测器之间的一致性结构**」——若四个检测器给出的
    受试者排序高度相关（Spearman ρ 高），则换检测器不改变人群结论（NO-GO）；
    若相关性低，则换检测器会改变结论（GO，值得投入）。

    这条替代判据的价值：**不依赖任何外部变量**，8 人就够看方向（虽不足以定论）。
    """
    from scipy.stats import spearmanr
    files = {'B1_YASA': 'B1_YASA纺锤_逐excerpt.csv',
             'B2_Spindler': 'B2_Spindler_逐excerpt.csv',
             'B4_SUMO': 'B4_SUMO_逐excerpt.csv',
             'B5_OSPN': 'B5_OpenSpindleNet_逐excerpt.csv'}
    inc = {'B1_YASA': 'N1N2N3', 'B2_Spindler': 'all',
           'B4_SUMO': 'all', 'B5_OSPN': 'all'}
    f1c = {'B1_YASA': 'f1', 'B2_Spindler': 'f1_self', 'B4_SUMO': 'f1', 'B5_OSPN': 'f1'}
    # ⚠️ Spindler 的检出数叫 n_det_self（对应 f1_self），不是 n_det
    detc = {'B1_YASA': 'n_det', 'B2_Spindler': 'n_det_self',
            'B4_SUMO': 'n_det', 'B5_OSPN': 'n_det'}
    wide = {}
    for a in ARMS:
        d = pd.read_csv(os.path.join(RES, files[a]), encoding='utf-8-sig')
        d = d[(d['include'].astype(str) == inc[a]) & (d['ref'].astype(str) == 'vis1')]
        if 'window_s' in d.columns:
            d = d[d['window_s'].astype(str).str.replace(' ', '') == '0-1000']
        if 'params' in d.columns:
            d = d[d['params'].astype(str) == 'default']
        d['excerpt'] = d['excerpt'].astype(str)
        wide[a] = d.set_index('excerpt')[[f1c[a], detc[a]]].rename(
            columns={f1c[a]: a + '_f1', detc[a]: a + '_det'})
    df = pd.concat([wide[a] for a in ARMS], axis=1).dropna()
    assert len(df) == 8, '合并后 %d 行（应 8）' % len(df)

    rows = []
    for i in range(len(ARMS)):
        for j in range(i + 1, len(ARMS)):
            a, b = ARMS[i], ARMS[j]
            for metric in ('f1', 'det'):
                x, y = df[a + '_' + metric].values, df[b + '_' + metric].values
                rho, p = spearmanr(x, y)
                rows.append(dict(a=CN[a], b=CN[b], metric=metric,
                                 rho=float(rho), p=float(p)))
    return df, pd.DataFrame(rows)


def main():
    print('=' * 74)
    print('MASS-SS2 数据到位后的「一天判据」')
    print('=' * 74)
    info = check_assets()
    print('\n[资产清点]')
    print('  标注目录 : %s' % info['annotations_dir'])
    print('              → 纺锤标注文件 %d 个（%s）' % (info['n_spindle_ann'],
                                  '有' if info['annotations_present'] else '缺'))
    print('  PSG 目录 : %s  → %d 个 EDF' % (info['psg_dir'], info['psg_files']))
    print('  可执行判据 A/B : %s' % ('是' if info['ready'] else '**否（PSG 未到）**'))

    if not info['ready']:
        print('\n[阻塞] PSG 未到手，判据 A 无法执行（gate_A 需要 EDF 才能算时长）。')
        print('       判据 B 的「替代版」不依赖 PSG，现在就能跑 —— 见下方。')

    # ── 判据 B 替代版：不依赖 PSG，现在就能跑 ──
    print('\n' + '-' * 74)
    print('判据 B（替代版）：检测器选择是否改变受试者层面的排序结论')
    print('-' * 74)
    df, corr = gate_B_null_model()
    print('\n逐受试者（8 人）F1 与检出台数：')
    print(df.round(3).to_string())

    print('\n检出台数（n_det）的受试者间 Spearman ρ：')
    d = corr[corr['metric'] == 'det'].pivot(index='a', columns='b', values='rho')
    print(d.round(3).to_string())

    det_rho = corr[corr['metric'] == 'det']['rho'].values
    f1_rho = corr[corr['metric'] == 'f1']['rho'].values
    print('\n汇总：')
    print('  n_det 排序一致性 ρ：中位 %.3f，范围 %.3f ~ %.3f'
          % (np.median(det_rho), det_rho.min(), det_rho.max()))
    print('  F1    排序一致性 ρ：中位 %.3f，范围 %.3f ~ %.3f'
          % (np.median(f1_rho), f1_rho.min(), f1_rho.max()))

    # 判据阈值（先验设定，避免事后挑阈值）：
    #   ρ 中位 ≥ 0.8 → 换检测器基本不改变人群排序 → NO-GO（不必为人群路线加投入）
    #   0.5 ≤ ρ < 0.8 → 部分改变，需 MASS 19 人确认 → HOLD
    #   ρ < 0.5 → 改变显著 → GO
    rho_med = float(np.median(det_rho))
    if rho_med >= 0.8:
        verdict = 'NO-GO'
        reason = '检测器给出的受试者排序高度一致，换算法不改变人群结论'
    elif rho_med >= 0.5:
        verdict = 'HOLD'
        reason = '部分一致，需 MASS-SS2 19 人复核后才能定'
    else:
        verdict = 'GO'
        reason = '检测器给出的受试者排序差异大，换算法会改变人群结论'
    print('\n  ⭐ 判定（阈值先验设定：ρ≥0.8 NO-GO / 0.5–0.8 HOLD / <0.5 GO）：')
    print('     %s —— %s' % (verdict, reason))
    print('     ⚠️ n=8，本判定只作方向指示，不能作为最终结论；MASS 到位后必须重跑。')

    # 落盘
    out = dict(assets=info,
               gate_B_alt=dict(median_rho_det=rho_med, verdict=verdict, reason=reason,
                               n_subject=8,
                               caveat='n=8，仅方向指示；MASS-SS2 到位后须重跑'),
               f1_matrix=df.round(6).reset_index().to_dict('records'))
    p = os.path.join(RES, 'DECIDE_数据到位后判据.json')
    json.dump(out, io.open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    corr.to_csv(os.path.join(RES, 'DECIDE_检测器排序一致性.csv'),
                index=False, encoding='utf-8-sig')
    print('\n结果 -> %s' % p)
    return 0


if __name__ == '__main__':
    sys.exit(main())