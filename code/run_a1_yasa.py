# -*- coding: utf-8 -*-
"""A1 · YASA 自动睡眠分期 —— 管线体检员。

为什么第一个跑
--------------
YASA 是**预训练模型、零样本推理**，不需要训练、不需要划分数据集，
所以它是整条链的体检工具：如果它在 Sleep-EDF 上连 κ≈0.7 都到不了，
说明是**我们的预处理错了**，不是算法不行。它同时也是
「深度网络到底有没有必要」的天然对照。

⚠️ 关于「按被试划分」：A1 **不需要**。被试划分是为了防止可训练模型的数据泄漏
（`算法实现/README` 里那条头号致命错误），而 YASA 没有任何训练步骤，属于零样本推理，
在 197 条记录上直接评估即可。真正需要被试划分的是 A2–A6。

口径（全部来自 preprocess.py，本脚本不自己滤波）
----------------------------------------------
    输入   单通道 `EEG Fpz-Cz`，100 Hz，0.3–35 Hz 带通 + 50 Hz 陷波
    分段   30 s / epoch，无重叠
    裁剪   首次入睡前 30 min ～ 末次醒来后 30 min
    标签   参考 R&K 归并为 AASM 5 类：W→WAKE, 1→N1, 2→N2, 3&4→N3, R→REM（M/?/-1 不计入）

用法
----
    python run_a1_yasa.py                    # 全部 197 条
    python run_a1_yasa.py --limit 3          # 先跑 3 条试试（体检）
    python run_a1_yasa.py --records SC4001E0,ST7011J0
    python run_a1_yasa.py --limit 3 --no-write   # 只打印不落盘
"""

import argparse
import csv
import io
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

import load_archive as LA
import preprocess as PP

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
DATA = os.path.join(WORK, '01_数据集')
OUTTAB = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
LOGDIR = os.path.join(HERE, '_运行日志')

CH = 'EEG Fpz-Cz'
LABELS = ['WAKE', 'N1', 'N2', 'N3', 'REM']        # 固定顺序，图表与 CSV 都按它
L5 = 'N3'                                          # AASM 里 N3+N4 合并后的名字

# R&K 原始字符 → AASM 5 类
R2A = {'W': 'WAKE', '1': 'N1', '2': 'N2', '3': 'N3', '4': 'N3', 'R': 'REM'}
DROP = {'M', '?', ''}                              # 动动期 / 未标注：不计入


def map_ref(stage_chars):
    """参考标签 → AASM 5 类；不可用的返回 None（后续会被剔除）。"""
    return [R2A.get(str(s)) for s in stage_chars]


def _fmt(x, n=3):
    return '—' if x is None else ('%.' + str(n) + 'f') % x


def analyse_one(rec_id, entry, save_proba=False, trim=True):
    """跑一条记录，返回结果 dict。

    trim=False 时不做首尾裁剪 —— 专门用于「预处理口径敏感性」对照：
    同一算法、同一批数据，只改裁剪口径，κ 会差多少。
    """
    from sklearn.metrics import cohen_kappa_score, confusion_matrix

    rec = LA.load(os.path.join(DATA, entry['npz']))
    # ── 统一预处理（与其它八个臂完全同一份口径）──
    r = PP.preprocess_record(rec, CH, trim=trim)
    x, fs, codes = r['x'], r['fs'], r['codes']

    # ── 包成 mne Raw（YASA 只吃 mne.io.BaseRaw）──
    raw = PP.to_mne_raw(x[None, :], fs, [CH])

    meta = None
    pid = str(rec['meta'].get('patient_id', ''))
    # Sleep-EDF 的 patient_id 形如 'X F X Female_33yr'
    # ⚠️ 别只取末两位数字：有人年龄是 1 位数，取末两位会得到 0，
    #    而 YASA 会 assert 年龄必须在 0–120 之间 → 整条记录直接抛异常失败。
    #    （实测 SC4772G0 就是这么挂的：AssertionError('age must be between 0 and 120.')）
    try:
        digits = ''.join(c for c in pid.split('yr')[0] if c.isdigit())
        if digits:
            age = int(digits)
            if 0 <= age <= 120:
                meta = {'age': age, 'male': ('Male' in pid)}
    except Exception:
        meta = None

    import yasa
    t0 = time.time()
    sls = yasa.SleepStaging(raw, eeg_name=CH, metadata=meta)
    pred = sls.predict()
    # ⚠️ 坑（2026-10-02 实测，差点误判成「YASA 太慢」）：
    #    YASA 0.7 的 predict() 返回的是 `yasa.Hypnogram` **对象**，不是 ndarray。
    #    直接 np.asarray(hyp) 或 for v in hyp 会退化成逐元素调用 Hypnogram.__getitem__，
    #    而它每取一个元素都要新建一个完整 Hypnogram 对象（pandas 切片 + proba 切片 + Timedelta），
    #    841 个 epoch 就会「假死」几十分钟、CPU 满载 —— 看着像算不动，其实是在造对象。
    #    正确姿势：走 .hypno（pandas.Series）再取 numpy。真实计算只要十几秒。
    if hasattr(pred, 'hypno'):
        hyp = np.asarray(pred.hypno.to_numpy(), dtype=object)
    else:
        hyp = np.asarray(pred, dtype=object)
    dt = time.time() - t0

    # ── 对齐、筛掉参考里不可用的 epoch ──
    ref_all = map_ref(r['stage'])
    n = min(len(hyp), len(ref_all))
    hyp, ref_all = list(hyp[:n]), ref_all[:n]
    codes_n = codes[:n]
    keep = [i for i in range(n) if ref_all[i] in LABELS and str(hyp[i]) in LABELS]
    y_ref = [ref_all[i] for i in keep]
    y_pred = [str(hyp[i]) for i in keep]

    out = {'record': rec_id, 'subset': entry.get('subset', ''),
           'n_epoch': n, 'n_valid': len(keep), 'n_drop': n - len(keep),
           'sec': round(dt, 1), 'meta_used': meta}
    if len(set(y_ref)) >= 2:
        out['acc'] = float(np.mean([a == b for a, b in zip(y_ref, y_pred)]))
        out['kappa'] = float(cohen_kappa_score(y_ref, y_pred, labels=LABELS))
        cm = confusion_matrix(y_ref, y_pred, labels=LABELS)
        out['cm'] = cm.tolist()
        rs = cm.sum(axis=1)
        out['recall'] = {L: (float(cm[i, i]) / float(rs[i]) if rs[i] else None)
                         for i, L in enumerate(LABELS)}
        ps = cm.sum(axis=0)
        out['precision'] = {L: (float(cm[i, i]) / float(ps[i]) if ps[i] else None)
                            for i, L in enumerate(LABELS)}
    else:
        out['acc'] = out['kappa'] = None
        out['cm'] = None
        out['recall'] = out['precision'] = {}

    # 参考 vs 预测的分布（用于看「算法是不是只会预测大类」）
    for tag, arr in (('ref', y_ref), ('pred', y_pred)):
        u, c = np.unique(arr, return_counts=True)
        tot = max(1, len(arr))
        out['dist_' + tag] = {k: round(100.0 * v / tot, 1) for k, v in zip(u, c)}

    if save_proba:
        out['_y_ref'] = y_ref
        out['_y_pred'] = y_pred
        out['_codes'] = codes_n
        out['_i0'] = r['i0']
    return out


def aggregate(rows):
    """汇总：逐记录（按被试等权）与合并（按 epoch 等权）两套口径都报。"""
    from sklearn.metrics import cohen_kappa_score, confusion_matrix
    ok = [r for r in rows if r['kappa'] is not None]
    agg = {'n_record': len(rows), 'n_ok': len(ok)}
    if not ok:
        return agg
    k = [r['kappa'] for r in ok]
    a = [r['acc'] for r in ok]
    agg['kappa_mean_per_record'] = float(np.mean(k))
    agg['kappa_sd_per_record'] = float(np.std(k, ddof=1)) if len(k) > 1 else 0.0
    agg['kappa_median_per_record'] = float(np.median(k))
    agg['kappa_min'] = float(np.min(k)); agg['kappa_max'] = float(np.max(k))
    agg['acc_mean_per_record'] = float(np.mean(a))
    agg['acc_sd_per_record'] = float(np.std(a, ddof=1)) if len(a) > 1 else 0.0
    agg['sec_sum'] = float(sum(r['sec'] for r in rows))
    # 各期 recall / precision 的跨记录均值（只统计该期在参考里出现过的记录）
    for tag in ('recall', 'precision'):
        agg[tag + '_mean'] = {}
        agg[tag + '_n'] = {}
        for L in LABELS:
            v = [r[tag][L] for r in ok if r[tag].get(L) is not None]
            agg[tag + '_mean'][L] = float(np.mean(v)) if v else None
            agg[tag + '_n'][L] = len(v)
    # 合并口径（把全部 epoch 拼起来）
    y_ref = []; y_pred = []
    for r in ok:
        if '_y_ref' in r:
            y_ref += r['_y_ref']; y_pred += r['_y_pred']
    if y_ref:
        agg['kappa_pooled'] = float(cohen_kappa_score(y_ref, y_pred, labels=LABELS))
        agg['acc_pooled'] = float(np.mean([a_ == b_ for a_, b_ in zip(y_ref, y_pred)]))
        agg['cm_pooled'] = confusion_matrix(y_ref, y_pred, labels=LABELS).tolist()
    return agg


# ── 出图 ────────────────────────────────────────────────────────────────────
def _cn_font():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import font_manager, rcParams
    for nm in ('Microsoft YaHei', 'SimHei', 'PingFang SC'):
        if any(f.name == nm for f in font_manager.fontManager.ttflist):
            rcParams['font.sans-serif'] = [nm]
            break
    rcParams['axes.unicode_minus'] = False


def fig_confusion(agg, path):
    _cn_font()
    import matplotlib.pyplot as plt
    cm = np.asarray(agg['cm_pooled'], dtype='float64')
    cmn = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=150)
    im = ax.imshow(cmn, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(5)); ax.set_yticks(range(5))
    ax.set_xticklabels(LABELS); ax.set_yticklabels(LABELS)
    ax.set_xlabel('YASA 预测'); ax.set_ylabel('技师标注（参考标准）')
    ax.set_title('A1 · YASA 合并混淆矩阵（按行归一化）\n'
                 '全部 %d 条记录、%d 个 epoch   κ=%.3f   acc=%.3f'
                 % (agg['n_ok'], int(cm.sum()), agg['kappa_pooled'], agg['acc_pooled']),
                 fontsize=11)
    for i in range(5):
        for j in range(5):
            if cm[i, j]:
                ax.text(j, i, '%.2f\n%d' % (cmn[i, j], int(cm[i, j])), ha='center', va='center',
                        fontsize=8.5, color='white' if cmn[i, j] > 0.55 else '#20303f')
    fig.colorbar(im, ax=ax, fraction=0.045, label='占该参考期的比例')
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return path


def fig_examples(rows, path, n_show=3):
    """几条记录的 hypnogram 对比：黑=参考，红=YASA。"""
    _cn_font()
    import matplotlib.pyplot as plt
    sel = sorted([r for r in rows if r['kappa'] is not None], key=lambda r: -r['kappa'])
    if len(sel) >= 3:
        pick = [sel[0], sel[len(sel) // 2], sel[-1]]
    else:
        pick = sel
    ORDER = {'WAKE': 0, 'REM': 1, 'N1': 2, 'N2': 3, 'N3': 4}
    fig, axes = plt.subplots(len(pick), 1, figsize=(11, 2.1 * len(pick)), dpi=150, squeeze=False)
    for ax, r in zip(axes[:, 0], pick):
        yr = [ORDER.get(v, np.nan) for v in r['_y_ref']]
        yp = [ORDER.get(v, np.nan) for v in r['_y_pred']]
        ax.plot(yr, lw=1.6, color='#20303f', label='技师标注')
        ax.plot(yp, lw=1.6, color='#c0392b', alpha=0.85, label='YASA')
        ax.set_yticks([0, 1, 2, 3, 4]); ax.set_yticklabels(['W', 'REM', 'N1', 'N2', 'N3'], fontsize=8)
        ax.invert_yaxis()
        ax.set_title('%s（%s） κ=%.3f  acc=%.3f  n=%d epoch'
                     % (r['record'], r['subset'], r['kappa'], r['acc'], r['n_valid']), fontsize=9.5)
        ax.tick_params(labelsize=7.5); ax.grid(alpha=0.22, lw=0.5)
    axes[0, 0].legend(fontsize=8, loc='lower right', ncol=2)
    axes[-1, 0].set_xlabel('epoch 序号（每格 30 s）', fontsize=9)
    fig.suptitle('A1 · YASA vs 技师标注（上=最好 / 中=中位 / 下=最差）', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(path); plt.close(fig)
    return path


def fig_dist(agg, path):
    _cn_font()
    import matplotlib.pyplot as plt
    x = np.arange(5); w = 0.38
    ref = [agg['dist_ref_pooled'].get(L, 0) for L in LABELS]
    pre = [agg['dist_pred_pooled'].get(L, 0) for L in LABELS]
    fig, ax = plt.subplots(figsize=(7.4, 4.0), dpi=150)
    b1 = ax.bar(x - w / 2, ref, w, label='技师标注', color='#20303f')
    b2 = ax.bar(x + w / 2, pre, w, label='YASA', color='#c0392b')
    ax.set_xticks(x); ax.set_xticklabels(LABELS)
    ax.set_ylabel('占全部 epoch 的比例（%）')
    ax.set_title('A1 · YASA 是否只会「预测大类」？分期占比对照', fontsize=11)
    ax.legend(fontsize=9); ax.grid(axis='y', alpha=0.25, lw=0.5)
    for bs in (b1, b2):
        for b in bs:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, '%.1f' % b.get_height(),
                    ha='center', fontsize=8)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
    return path


# ── 主流程 ──────────────────────────────────────────────────────────────────
COLS = (['record', 'subset', 'n_epoch', 'n_valid', 'n_drop', 'acc', 'kappa', 'sec']
        + ['recall_' + L for L in LABELS] + ['precision_' + L for L in LABELS]
        + ['dist_ref_' + L for L in LABELS] + ['dist_pred_' + L for L in LABELS])


def _csv_row(r):
    return ([r.get('record'), r.get('subset'), r.get('n_epoch'), r.get('n_valid'), r.get('n_drop'),
             '' if r.get('acc') is None else round(r['acc'], 4),
             '' if r.get('kappa') is None else round(r['kappa'], 4), r.get('sec')]
            + ['' if r['recall'].get(L) is None else round(r['recall'][L], 4) for L in LABELS]
            + ['' if r['precision'].get(L) is None else round(r['precision'][L], 4) for L in LABELS]
            + [r.get('dist_ref', {}).get(L, '') for L in LABELS]
            + [r.get('dist_pred', {}).get(L, '') for L in LABELS])


def _work(job):
    """子进程入口：跑一条记录。异常不抛出，转成带 err 字段的结果，避免整批中断。"""
    rid, entry, trim = job
    try:
        return analyse_one(rid, entry, save_proba=True, trim=trim)
    except Exception as ex:
        return {'record': rid, 'subset': entry.get('subset', ''), 'kappa': None, 'acc': None,
                'n_epoch': 0, 'n_valid': 0, 'n_drop': 0, 'recall': {}, 'precision': {},
                'sec': 0.0, 'err': repr(ex)[:200]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0, help='只跑前 N 条（0=全部）')
    ap.add_argument('--records', type=str, default='', help='逗号分隔的指定记录号')
    ap.add_argument('--workers', type=int, default=4,
                    help='并行进程数。实测每个进程峰值约 3.5 GB，本机 31 GB 内存 → 4 是安全值')
    ap.add_argument('--no-write', action='store_true', help='只打印，不落盘')
    ap.add_argument('--no-trim', action='store_true',
                    help='不做首尾裁剪（整夜全长评估）—— 用于「预处理口径敏感性」对照')
    ap.add_argument('--tag', type=str, default='', help='输出文件名后缀，避免覆盖正式结果')
    a = ap.parse_args()
    trim = not a.no_trim

    man = LA.load_manifest()
    ids = sorted(man)
    if a.records:
        want = [s.strip() for s in a.records.split(',') if s.strip()]
        ids = [i for i in ids if i in want or any(i.startswith(w) for w in want)]
    if a.limit:
        ids = ids[:a.limit]

    tag = a.tag or ('_前%d条' % a.limit if a.limit else '')
    print('A1 · YASA 自动睡眠分期')
    print('  记录数 %d   通道 %s   预处理口径 100Hz / 0.3-35Hz / 30s' % (len(ids), CH))
    print('  YASA 为预训练零样本推理 → 无需训练、无需被试划分')
    print('  裁剪口径：%s' % ('首次入睡前 30 min ～ 末次醒来后 30 min' if trim
                            else '⚠️ 不裁剪（整夜全长）'))
    print('  并行 %d 进程\n' % a.workers, flush=True)

    os.makedirs(OUTTAB, exist_ok=True)
    os.makedirs(LOGDIR, exist_ok=True)
    csvp = os.path.join(OUTTAB, 'A1_YASA_逐记录%s.csv' % tag)

    # ── 增量落盘：每条跑完立刻追加一行，中途断了也不白跑 ──
    fh = None
    wcsv = None
    if not a.no_write:
        fh = io.open(csvp, 'w', encoding='utf-8-sig', newline='')
        wcsv = csv.writer(fh)
        wcsv.writerow(COLS)
        fh.flush()

    rows = []
    t_all = time.time()
    jobs = [(rid, man[rid], trim) for rid in ids]

    def handle(i, r):
        rows.append(r)
        if wcsv:
            wcsv.writerow(_csv_row(r))
            fh.flush()
        done = len(rows)
        el = time.time() - t_all
        eta = el / done * (len(ids) - done) if done else 0
        print('  %3d/%d  %-10s κ=%-6s acc=%-6s n=%-5d 用时 %5.1fs   已耗 %5.1f 分  余约 %5.1f 分'
              % (i, len(ids), r['record'], _fmt(r['kappa']), _fmt(r['acc']), r['n_valid'],
                 r['sec'], el / 60.0, eta / 60.0), flush=True)

    try:
        if a.workers <= 1:
            for i, j in enumerate(jobs, 1):
                handle(i, _work(j))
        else:
            ctx = mp.get_context('spawn')
            with ctx.Pool(a.workers) as pool:
                for i, r in enumerate(pool.imap_unordered(_work, jobs, chunksize=1), 1):
                    handle(i, r)
    except KeyboardInterrupt:
        print('\n⚠️ 被中断。已完成 %d 条，逐记录 CSV 已落盘，下面按已完成部分汇总。' % len(rows))

    if fh:
        fh.close()
    total = time.time() - t_all

    agg = aggregate(rows)
    # 合并口径的分期占比
    from collections import Counter
    cyr = Counter(); cyp = Counter()
    for r in rows:
        if '_y_ref' in r:
            cyr.update(r['_y_ref']); cyp.update(r['_y_pred'])
    tn = max(1, sum(cyr.values()))
    agg['dist_ref_pooled'] = {k: 100.0 * v / tn for k, v in cyr.items()}
    agg['dist_pred_pooled'] = {k: 100.0 * v / tn for k, v in cyp.items()}
    agg['wall_seconds'] = round(total, 1)
    agg['n_requested'] = len(ids)
    agg['channel'] = CH
    agg['workers'] = a.workers
    agg['trim'] = trim
    agg['preprocess'] = {'fs': PP.FS_TARGET, 'band': list(PP.BAND), 'notch': PP.NOTCH,
                         'epoch_sec': PP.EPOCH_SEC, 'trim_pad_epoch': PP.TRIM_PAD_EP}

    print('\n── 汇总（已完成 %d/%d 条）──────────────────────────' % (len(rows), len(ids)))
    if agg.get('n_ok'):
        print('  有效记录 %d/%d      总耗时 %.1f s（%.1f 分钟）'
              % (agg['n_ok'], agg['n_record'], total, total / 60))
        print('  逐记录 κ  均值 %.3f ± %.3f   中位 %.3f   范围 [%.3f, %.3f]'
              % (agg['kappa_mean_per_record'], agg['kappa_sd_per_record'],
                 agg['kappa_median_per_record'], agg['kappa_min'], agg['kappa_max']))
        print('  逐记录 acc 均值 %.3f ± %.3f' % (agg['acc_mean_per_record'], agg['acc_sd_per_record']))
        if 'kappa_pooled' in agg:
            print('  合并   κ %.3f   acc %.3f' % (agg['kappa_pooled'], agg['acc_pooled']))
        print('  各期 recall ：' + '  '.join('%s %s' % (L, _fmt(agg['recall_mean'][L]))
                                             for L in LABELS))
        print('  各期 参考占比：' + '  '.join('%s %.1f%%' % (L, agg['dist_ref_pooled'].get(L, 0))
                                              for L in LABELS))
        print('  各期 YASA占比：' + '  '.join('%s %.1f%%' % (L, agg['dist_pred_pooled'].get(L, 0))
                                              for L in LABELS))
        print('  体检判据：Sleep-EDF 上 κ 应 ≈0.7 以上 → %s'
              % ('✅ 通过' if agg['kappa_pooled'] >= 0.7 else
                 ('△ 偏低（%.2f），先查预处理' % agg['kappa_pooled'])))

    if a.no_write:
        print('\n--no-write：未落盘')
        return

    js = dict(agg)
    js['per_record'] = [{k: v for k, v in r.items() if not k.startswith('_')} for r in rows]
    jsp = os.path.join(OUTTAB, 'A1_YASA_汇总%s.json' % tag)
    io.open(jsp, 'w', encoding='utf-8').write(json.dumps(js, ensure_ascii=False, indent=1))

    figs = []
    if 'cm_pooled' in agg:
        figs.append(fig_confusion(agg, os.path.join(OUTTAB, 'A1_YASA_混淆矩阵%s.png' % tag)))
        figs.append(fig_examples(rows, os.path.join(OUTTAB, 'A1_YASA_示例分期对比%s.png' % tag)))
        figs.append(fig_dist(agg, os.path.join(OUTTAB, 'A1_YASA_分期占比%s.png' % tag)))

    print('\n已写出：')
    for p in [csvp, jsp] + figs:
        print('  %s  (%.1f KB)' % (p, os.path.getsize(p) / 1024.0))


if __name__ == '__main__':
    main()
