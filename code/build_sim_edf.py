# -*- coding: utf-8 -*-
"""build_sim_edf.py —— G2：把 G1 合成事件注入「真无纺锤」真实背景，**写成新 EDF**

用户要求：仿真臂产物必须是 EDF；背景必须是**完全没用过**且**真无纺锤**的片段。

流程（G1 -> G2 -> EDF）：
    1. 读 `sim_background_final.json`（去重后的干净段，已验证 0 检出）
    2. 对每段：切原始背景 -> 走统一预处理（100 Hz / 0.3-35 Hz / 50 Hz 陷波 / μV）
    3. 用 `sim_generator.build_trial()` 生成事件表 -> `render()` 渲染
    4. **加性叠加**（保住真实 1/f 谱、伪迹、非平稳性）
    5. 连同 EOG/EMG 一起写成新 EDF（edfio 纯 Python 写，无需 C 编译器）
    6. 同时写**真值表** JSON：逐事件 start/end/f0/beta/A/sigma + 二值逐点掩码

⚠️ 为什么真值要同时给「事件表」和「二值掩码」（学自 RSSD）：
    事件表算macro（总数对不对）；二值掩码算 micro（逐点准不准）。缺一不可。
"""
import os
import io
import sys
import json
from collections import OrderedDict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
LOGD = os.path.join(HERE, '_运行日志')
PDIR = os.path.join(WORK, '01_数据集', 'dreams', 'extracted', 'patients')

# ⭐ 模型切换（**必须在 OUT 定义之前**）：`gauss` = 高斯窗调制啁啹正弦（主分析）；
#    `qps` = QPS 六参数二次正弦（Palliyali 2015）→ 用于**敏感性分析**，
#    排除「生成器形式偏向原子分解方法（Spindler）」的自证风险。
#    两模型共用同一随机种子与抽样逻辑 → 唯一变化是波形形式。
MODEL = os.environ.get('SIM_MODEL', 'gauss')
OUTDIR_NAME = 'sim_edf' if MODEL == 'gauss' else 'sim_edf_qps'
OUT = os.path.join(WORK, '03_输出结果', '02_完整性清单', OUTDIR_NAME)

sys.path.insert(0, HERE)
import edf_lib as E# noqa: E402
import preprocess as PP      # noqa: E402
import sim_generator as SG    # noqa: E402
import edf_writer as EW       # noqa: E402

CH = 'CZ-A1'
SEED = 20261010# 固定随机种子 → 可复现
N_TARGET = 55# 每段目标纺锤数（1800 s 约 55 个 ≈ 110/h，符合真实 N2 密度）
# 两种模型下纺锤事件的 kind 不同（'spindle' / 'qps_spindle'），统一在这里声明，
# ⚠️ 必须放模块级 —— 放循环内会让后面的 manifest 统计拿不到（NameError）。
SPINDLE_KINDS = ('spindle', 'qps_spindle')


def read_bg(rec, t0, t1):
    """读干净背景窗口（全段滤波后再切窗，避免窗边缘滤波瞬态造出假事件）。"""
    p = os.path.join(PDIR, rec + '.edf')
    h = E.read_header(p)
    j = h['labels'].index(CH)
    sig, fs_list = E.read_signals(p, h)
    fs_raw = float(fs_list[j])
    phys = E.digital_to_physical(sig[CH], h['phys_mins'][j], h['phys_maxs'][j],
                                 h['dig_mins'][j], h['dig_maxs'][j])
    x, fs = PP.preprocess(np.asarray(phys, dtype='float64'), fs_raw)
    a = max(0, int(round(t0 * fs)))
    b = max(a + 1, min(len(x), int(round(t1 * fs))))
    return x[a:b], fs


def main():
    p = os.path.join(LOGD, 'sim_background_final.json')
    if not os.path.exists(p):
        raise SystemExit('缺少 sim_background_final.json，请先跑 verify_clean_background.py 并去重')
    segs = json.load(io.open(p, 'r', encoding='utf-8'))
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)

    manifest = []
    for k, sg_ in enumerate(segs, 1):
        rec, t0, t1 = sg_['rec'], sg_['t0'], sg_['t1']
        try:
            bg, fs = read_bg(rec, t0, t1)
        except Exception as e:
            print('  [%d/%d] %-11s 读背景失败：%s' % (k, len(segs), rec, str(e)[:50]))
            continue
        dur = len(bg) / fs

        # ── G1：生成事件（种子按段编号派生 → 各段独立但可复现）──
        r = np.random.default_rng(SEED + 1000 * k)
        evs = SG.build_trial(r, t_lim=(20.0, dur - 20.0), n_target=N_TARGET,
                              model=MODEL)
        syn, n_syn, truth = SG.render(evs, fs, dur)

        # ── G2：加性叠加 ──
        mixed = bg + syn
        mixed = np.clip(mixed, -500.0, 500.0)   # 留余量，避免写入时被截幅

        # ── 真值：事件表 + 二值逐点掩码 ──
        mask = np.zeros(len(mixed), dtype=np.uint8)
        for e in truth:
            # ⚠️ 两种模型的 kind 不同（'spindle' / 'qps_spindle'），
            #    硬编码 `'spindle'` 会让 QPS 版的掩码**全为 0** 且不报错
            #    （踩过一次：逐点 F1 全部 0.000 才被发现）。
            if e['kind'] not in SPINDLE_KINDS:
                continue
            i0 = int(round(e['true_start'] * fs))
            i1 = int(round(e['true_end'] * fs))
            mask[i0:i1] = 1
        # 断言：掩码必须非空、且覆盖比例合理（纺锤占全段约 2–8%）
        frac = float(mask.mean())
        assert mask.sum() > 0, '真值掩码全为 0（kind 判断有误？）'
        assert 0.01 < frac < 0.15, '掩码占比 %.4f 不合理（纺锤应占 2–8%%）' % frac

        # ── 写 EDF ──
        prefix = 'sim' if MODEL == 'gauss' else 'simqps'
        name = '%s_%s_%s_t%d.edf' % (prefix, rec, sg_['date'], int(t0))
        path = os.path.join(OUT, name)
        EW.write_edf(path, {'CZ-A1': mixed}, fs, phys_range=(-500.0, 500.0),
                     patient_id='SIM_%s' % rec)

        tr = [dict(e, kind=e['kind']) for e in truth]
        tp = os.path.join(OUT, name.replace('.edf', '_truth.json'))
        with io.open(tp, 'w', encoding='utf-8') as f:
            json.dump(dict(seg=dict(rec=rec, date=sg_['date'], t0=t0, t1=t1, fs=fs,
                                    dur_s=dur, n_target=N_TARGET),
                           seed=SEED + 1000 * k, model=MODEL,
                           events=tr,
                           n_events=len(truth),
                           n_spindle=int(mask.sum()),
                           mask_density=float(mask.mean())),
                      f, ensure_ascii=False, indent=1)
        # 掩码另存 npy（体积小，评估时直接读）
        np.save(os.path.join(OUT, name.replace('.edf', '_mask.npy')), mask)

        bgp = float(np.abs(bg).max())
        spi = [e for e in truth if e['kind'] in SPINDLE_KINDS]
        manifest.append(dict(file=name, model=MODEL, rec=rec, date=sg_['date'], t0=int(t0), t1=int(t1),
                             fs=fs, dur_s=round(dur, 1),
                             bg_peak=round(bgp, 1),
                             n_events=len(truth), n_spindle=len(spi),
                             n_slow=sum(1 for e in truth if e['kind'] == 'slow_osc'),
                             n_kcomp=sum(1 for e in truth if e['kind'] == 'k_complex'),
                             mix_peak=round(float(np.abs(mixed).max()), 1)))
        print('  [%d/%d] %-11s t=%-6d %5.0fs  bg峰%5.1f → 混合峰%5.1f μV  '
              '事件%3d（纺锤%2d/慢振%2d/K复合%2d）'
              % (k, len(segs), rec, int(t0), dur, bgp,
                 float(np.abs(mixed).max()), len(truth), len(spi),
                 manifest[-1]['n_slow'], manifest[-1]['n_kcomp']))

    with io.open(os.path.join(OUT, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print('\n共写出 %d 个 EDF -> %s' % (len(manifest), OUT))
    tot = sum(m['n_spindle'] for m in manifest)
    print('合成纺锤事件总数 = %d' % tot)


if __name__ == '__main__':
    main()