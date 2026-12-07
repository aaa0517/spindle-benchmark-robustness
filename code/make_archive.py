# -*- coding: utf-8 -*-
"""A 层归档：EDF -> 全保真 npz + manifest。

设计原则（见 README「分层归档策略」）：
  - **无损**：只搬 int16 数字化值，不滤波、不降采样、不丢通道。
  - **自描述**：physical_min/max、digital_min/max、单位、采样率、起始时间全存进去，
    任何人事后都能不依赖原始 EDF 把物理量还原出来。
  - **可追溯**：记录原始文件 SHA256 + 版本 + 日期，别人能校验"我用的是哪一版"。
  - **体积持平**：npz 不压缩时与 EDF 等大（EDF 本就是无压缩 int16），
    因此存档用 np.savez 而非 float32 转换。

⚠️ 两个实测出来的坑（务必保留这段逻辑）：
  1. **hypnogram 是游程编码的**：一条注释 (onset, dur, 'Sleep stage W') 覆盖 dur/30 个
     epoch，不是 1 个。必须先展开成逐 epoch 标签。
  2. **hypnogram 比 PSG 长**：Sleep-EDF 的 hypnogram 固定覆盖 86400 s（2880 epoch），
     而 PSG 只有 2650 epoch（79500 s）。多出来的尾部（通常是 6900 s 的 '?'）必须截掉，
     否则会对不上 PSG 长度。

用法：
    python make_archive.py bench              # 单条基准测试：比压缩率、验往返
    python make_archive.py run                # 全量转换
    python make_archive.py verify             # 抽样复验 npz 与原始 EDF 是否一致
"""

import hashlib
import io
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import edf_lib as E

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, '..', '01_数据集'))
LOGDIR = os.path.join(HERE, '_运行日志')
MANIDIR = os.path.normpath(os.path.join(HERE, '..', '03_输出结果', '02_完整性清单'))
NPZR = os.path.join(DATA, 'sleep-edf', '_npz')   # npz 实际落地目录
ARCH = DATA                                     # 清单里的 npz 字段以 01_数据集 为根
LOGF = os.path.join(LOGDIR, 'archive.log')
# manifest 用「字典式 JSON」而非追加式 jsonl：
#   ① 天然去重（同一个 npz 只保留最后一条）；
#   ② 允许「先归档后补数据」——早期缺 hypnogram 的条目可被重写覆盖。
MANIFEST = os.path.join(MANIDIR, 'manifest_sleep-edf.json')
MANIFEST_OLD = os.path.join(MANIDIR, 'manifest_sleep-edf.jsonl')

# 分期编码：与 R&K/AASM 原文一致，保留原始粒度（S3/S4 分开存，合并留给上层决定）
STAGE_CODE = {'W': 0, '1': 1, '2': 2, '3': 3, '4': 4, 'R': 5, 'M': 6, '?': 7}
CODE_STAGE = {v: k for k, v in STAGE_CODE.items()}
EPOCH_SEC = 30.0

_logf = None


def log(msg):
    global _logf
    if _logf is None:
        _logf = io.open(LOGF, 'a', encoding='utf-8')
    line = '[%s] %s' % (time.strftime('%H:%M:%S'), msg)
    _logf.write(line + '\n')
    _logf.flush()


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def safe(name):
    """把通道名转成合法的 npz 键名。"""
    out = []
    for c in name:
        out.append(c if (c.isalnum() or c in '_-') else '_')
    s = ''.join(out)
    while '__' in s:
        s = s.replace('__', '_')
    return s.strip('_') or 'sig'


def expand_hypnogram(events, n_epochs):
    """游程编码 -> 逐 epoch 标签。

    返回 (stage_codes int8[n_epochs], n_unscored, n_truncated)
    超出 n_epochs 的部分截掉（记数返回）。
    """
    codes = np.full(n_epochs, -1, dtype=np.int8)   # -1 = 未标注
    truncated = 0
    for onset, dur, text in events:
        st = E.normalize_stage(text)
        if st is None or st not in STAGE_CODE:
            continue
        if dur is None or dur <= 0:
            continue
        i0 = int(round(onset / EPOCH_SEC))
        n = int(round(dur / EPOCH_SEC))
        if n <= 0:
            continue
        i1 = i0 + n
        if i1 > n_epochs:
            truncated += i1 - n_epochs
            i1 = n_epochs
        if i0 >= n_epochs:
            continue
        codes[i0:i1] = STAGE_CODE[st]
    return codes, int((codes < 0).sum()), truncated


def build_one(psg_path, hyp_path, out_path, compress=False):
    """转换单条记录，返回 manifest 条目。"""
    t0 = time.time()
    hp = E.read_header(psg_path)
    sigs, fs = E.read_signals(psg_path, hp)

    # 总时长 = 数据记录数 × 每记录时长；epoch 数 = 总秒数 / 30
    total_sec = hp['n_records'] * hp['record_duration']
    n_epochs = int(round(total_sec / EPOCH_SEC))

    # --- hypnogram
    hyp_sha = None
    stage_codes = np.full(n_epochs, -1, dtype=np.int8)
    n_unscored = n_epochs
    n_trunc = 0
    hyp_events = []
    hyp_epochs_total = 0
    if hyp_path and os.path.exists(hyp_path):
        hh = E.read_header(hyp_path)
        hyp_events = E.read_annotations(hyp_path, hh)
        hyp_epochs_total = int(round(sum(
            (e[1] or 0) for e in hyp_events) / EPOCH_SEC))
        stage_codes, n_unscored, n_trunc = expand_hypnogram(hyp_events, n_epochs)
        hyp_sha = sha256_file(hyp_path)

    # --- 打包
    arrays = {}
    for lab in hp['labels']:
        if lab == 'EDF Annotations':
            continue
        arrays['sig__' + safe(lab)] = np.ascontiguousarray(sigs[lab])
    arrays['sig_names'] = np.array([l for l in hp['labels'] if l != 'EDF Annotations'])
    arrays['sig_keys'] = np.array(
        ['sig__' + safe(l) for l in hp['labels'] if l != 'EDF Annotations'])
    arrays['phys_dim'] = np.array(hp['phys_dims'])
    arrays['phys_min'] = np.array([x if x is not None else np.nan for x in hp['phys_mins']])
    arrays['phys_max'] = np.array([x if x is not None else np.nan for x in hp['phys_maxs']])
    arrays['dig_min'] = np.array([x if x is not None else -32768 for x in hp['dig_mins']])
    arrays['dig_max'] = np.array([x if x is not None else 32767 for x in hp['dig_maxs']])
    arrays['fs'] = np.array([x if x is not None else np.nan for x in fs], dtype='float64')
    arrays['transducer'] = np.array(hp['transducers'])
    arrays['prefilter'] = np.array(hp['prefilters'])
    arrays['n_samples_per_record'] = np.array(
        [x if x is not None else -1 for x in hp['n_samples_per_record']])
    arrays['record_duration'] = np.array(hp['record_duration'])
    arrays['n_records'] = np.array(hp['n_records'])
    arrays['n_header_bytes'] = np.array(hp['n_header_bytes'])
    arrays['version'] = np.array(hp['version'])
    arrays['patient_id'] = np.array(hp['patient_id'])
    arrays['recording_id'] = np.array(hp['recording_id'])
    arrays['start_date'] = np.array(hp['start_date'])
    arrays['start_time'] = np.array(hp['start_time'])
    arrays['epoch_sec'] = np.array(EPOCH_SEC)
    arrays['stage_codes'] = stage_codes
    arrays['stage_code_map'] = np.array([CODE_STAGE[i] for i in sorted(CODE_STAGE)])
    arrays['hyp_onsets'] = np.array([e[0] for e in hyp_events], dtype='float64')
    arrays['hyp_durs'] = np.array([(e[1] if e[1] is not None else np.nan)
                                   for e in hyp_events], dtype='float64')
    arrays['hyp_texts'] = np.array([e[2] for e in hyp_events])
    arrays['src_psg_sha256'] = np.array(sha256_file(psg_path))
    arrays['src_psg_name'] = np.array(os.path.basename(psg_path))
    if hyp_sha:
        arrays['src_hyp_sha256'] = np.array(hyp_sha)
        arrays['src_hyp_name'] = np.array(os.path.basename(hyp_path))
    arrays['archive_version'] = np.array('archive-v1')

    tmp = out_path + '.part'
    # ⚠️ np.savez 若传字符串，会在不以 .npz 结尾时自动追加 .npz，导致 .part 名对不上。
    #    传文件句柄即可精确控制落盘路径。
    with open(tmp, 'wb') as fh:
        if compress:
            np.savez_compressed(fh, **arrays)
        else:
            np.savez(fh, **arrays)
    os.replace(tmp, out_path)

    cnt = {}
    for c, n in zip(*np.unique(stage_codes, return_counts=True)):
        cnt[CODE_STAGE.get(int(c), str(int(c)))] = int(n)

    ent = {
        'subset': os.path.basename(os.path.dirname(psg_path)),
        'record': os.path.basename(psg_path).replace('-PSG.edf', ''),
        'npz': os.path.relpath(out_path, ARCH).replace('\\', '/'),
        'npz_bytes': os.path.getsize(out_path),
        'psg_bytes': hp['file_size'],
        'src_psg': os.path.basename(psg_path),
        'src_psg_sha256': str(arrays['src_psg_sha256']),
        'src_hyp': os.path.basename(hyp_path) if hyp_path else '',
        'src_hyp_sha256': hyp_sha or '',
        'channels': [str(x) for x in arrays['sig_names']],
        'fs': [float(x) for x in arrays['fs']],
        'total_sec': float(total_sec),
        'n_epochs_psg': int(n_epochs),
        'n_epochs_hyp_total': int(hyp_epochs_total),
        'n_epochs_truncated': int(n_trunc),
        'n_unscored': int(n_unscored),
        'stage_counts': cnt,
        'start': '%s %s' % (hp['start_date'], hp['start_time']),
        'patient_id': hp['patient_id'],
        'compress': bool(compress),
        'secs': round(time.time() - t0, 2),
        'created': time.strftime('%Y-%m-%dT%H:%M:%S'),
    }
    return ent


def build_hyp_index(d):
    """建立 PSG -> Hypnogram 的配对表。

    ⚠️ Sleep-EDF 的两类文件**命名后缀不同**，不能简单替换：
        SC4001E0-PSG.edf   ↔   SC4001EC-Hypnogram.edf
        SC4011E0-PSG.edf   ↔   SC4011EH-Hypnogram.edf
    即第 7 位字符不同（E0/EC、EH/EA/EG...），但**前 6 位受试者编号相同**。
    因此按前 6 字符做 key 匹配，而不是字符串替换。
    """
    idx = {}
    for fn in os.listdir(d):
        if fn.endswith('-Hypnogram.edf'):
            idx.setdefault(fn[:6], os.path.join(d, fn))
    return idx


def gen_paths():
    for subset in ['sleep-cassette', 'sleep-telemetry']:
        d = os.path.join(DATA, 'sleep-edf', subset)
        if not os.path.isdir(d):
            continue
        hyp_idx = build_hyp_index(d)
        for fn in sorted(os.listdir(d)):
            if not fn.endswith('-PSG.edf'):
                continue
            psg = os.path.join(d, fn)
            rec = fn.replace('-PSG.edf', '')
            hyp = hyp_idx.get(fn[:6])
            yield subset, rec, psg, hyp


def cmd_bench():
    """单条基准：测压缩率 + 往返一致性。"""
    subset, rec, psg, hyp = next(gen_paths())
    outs = []
    for comp in (False, True):
        out = os.path.join(LOGDIR, '_bench_%s.npz' % ('z' if comp else 'raw'))
        ent = build_one(psg, hyp, out, compress=comp)
        outs.append((comp, out, ent))
    lines = ['原始 PSG : %d B (%.2f MB)' % (os.path.getsize(psg), os.path.getsize(psg) / 1048576)]
    if hyp:
        lines.append('原始 HYP : %d B' % os.path.getsize(hyp))
    base = None
    for comp, out, ent in outs:
        b = os.path.getsize(out)
        if base is None:
            base = b
        lines.append('npz%s : %d B (%.2f MB)  相对原始 %+.2f%%  压缩=%s'
                     % ('_compressed' if comp else '_raw', b, b / 1048576,
                        (b - os.path.getsize(psg)) * 100.0 / os.path.getsize(psg), comp))
        lines.append('    通道 %s' % (ent['channels'],))
        lines.append('    采样率 %s' % (ent['fs'],))
        lines.append('    PSG epoch %d / hyp 总 %d / 截断 %d / 未标注 %d'
                     % (ent['n_epochs_psg'], ent['n_epochs_hyp_total'],
                        ent['n_epochs_truncated'], ent['n_unscored']))
        lines.append('    类别 %s' % (ent['stage_counts'],))
        lines.append('    耗时 %.2fs' % ent['secs'])

    # 往返一致性：npz 里的 int16 必须与直接读 EDF 完全相同
    lines.append('')
    lines.append('=== 往返一致性校验 ===')
    hp = E.read_header(psg)
    sigs, _ = E.read_signals(psg, hp)
    for comp, out, ent in outs:
        z = np.load(out, allow_pickle=False)
        ok = True
        for where, name in zip(ent['channels'], z['sig_keys']):
            if not np.array_equal(sigs[where], z[str(name)]):
                ok = False
                lines.append('    ✗ %s 不一致' % where)
        lines.append('    %s : 全部通道逐点一致 = %s'
                     % (os.path.basename(out), ok))
        # 物理量还原抽查
        i = ent['channels'].index('EEG Fpz-Cz') if 'EEG Fpz-Cz' in ent['channels'] else 0
        d = z[str(z['sig_keys'][i])][:5]
        phys = E.digital_to_physical(d, float(z['phys_min'][i]), float(z['phys_max'][i]),
                                     int(z['dig_min'][i]), int(z['dig_max'][i]))
        lines.append('      物理量抽查 %s -> %s %s'
                     % (d.tolist(), [round(float(x), 2) for x in phys],
                        str(z['phys_dim'][i])))
    io.open(os.path.join(LOGDIR, '_bench.log'), 'w', encoding='utf-8').write(
        '\n'.join(lines) + '\n')
    print('bench done')


def load_manifest():
    """读回 manifest 字典 {npz_rel: entry}；同时兼容旧 jsonl。"""
    ent = {}
    if os.path.exists(MANIFEST):
        try:
            ent = json.load(io.open(MANIFEST, encoding='utf-8'))
        except Exception:
            ent = {}
    if os.path.exists(MANIFEST_OLD):
        for ln in io.open(MANIFEST_OLD, encoding='utf-8'):
            ln = ln.strip()
            if not ln:
                continue
            try:
                e = json.loads(ln)
                ent[e['npz']] = e
            except Exception:
                pass
    return ent


def cmd_run():
    os.makedirs(NPZR, exist_ok=True)
    prev = load_manifest()
    n_ok = n_skip = n_fail = n_redo = 0
    tot_raw = tot_npz = 0
    for subset, rec, psg, hyp in gen_paths():
        rel = '%s/%s.npz' % (subset, rec)
        dest = os.path.join(NPZR, rel)
        old = prev.get(rel)
        if old and os.path.exists(dest):
            # ⚠️ 关键：若上次归档时**没有 hypnogram**、而现在有了，必须重做。
            #    否则「分期标注」会被永久跳过（曾踩此坑：PSG 先下完、hypnogram 后到）。
            if old.get('src_hyp') or not hyp:
                n_skip += 1
                if n_skip % 50 == 0:
                    log('跳过累计 %d 条' % n_skip)
                continue
            n_redo += 1
            log('重做 %s（上次缺 hypnogram，现已到位）' % rec)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        try:
            # 用压缩存档：实测省 31.6%（46.10 MB -> 31.54 MB），且 zlib 无损、
            # 往返逐点一致已校验。代价是每条多约 1.6 s（可接受）。
            ent = build_one(psg, hyp, dest, compress=True)
            prev[rel] = ent
            n_ok += 1
            tot_raw += ent['psg_bytes']
            tot_npz += ent['npz_bytes']
            if n_ok % 10 == 0 or n_ok <= 3:
                log('进度 OK=%d SKIP=%d REDO=%d FAIL=%d  最近 %s  %.2f MB -> %.2f MB  %.2fs'
                    % (n_ok, n_skip, n_redo, n_fail, rec, ent['psg_bytes'] / 1048576,
                       ent['npz_bytes'] / 1048576, ent['secs']))
            # 每 20 条落一次盘，避免中断丢进度
            if n_ok % 20 == 0:
                with io.open(MANIFEST, 'w', encoding='utf-8') as f:
                    json.dump(prev, f, ensure_ascii=False, indent=1)
        except Exception as ex:
            n_fail += 1
            log('失败 %s : %r' % (rec, ex))

    with io.open(MANIFEST, 'w', encoding='utf-8') as f:
        json.dump(prev, f, ensure_ascii=False, indent=1)
    log('完成 OK=%d SKIP=%d REDO=%d FAIL=%d  manifest 共 %d 条  本轮 原始 %.2f GB -> npz %.2f GB'
        % (n_ok, n_skip, n_redo, n_fail, len(prev),
           tot_raw / 1073741824, tot_npz / 1073741824))
    print('run done OK=%d SKIP=%d REDO=%d FAIL=%d' % (n_ok, n_skip, n_redo, n_fail))


def cmd_verify():
    """抽样复验：npz 的 int16 与重新读 EDF 逐点一致 + 原始 SHA256 一致。"""
    entries = sorted(load_manifest().values(), key=lambda e: e['record'])
    lines = []
    step = max(1, len(entries) // 15)
    sample = entries[::step]
    bad = 0
    no_hyp = 0
    for ent in sample:
        psg = os.path.join(DATA, 'sleep-edf', ent['subset'], ent['src_psg'])
        npz = os.path.join(DATA, ent['npz'])
        if not (os.path.exists(psg) and os.path.exists(npz)):
            lines.append('  跳过（缺文件）%s' % ent['record'])
            continue
        z = np.load(npz, allow_pickle=False)
        hp = E.read_header(psg)
        sigs, _ = E.read_signals(psg, hp)
        ok = True
        for name, key in zip(hp['labels'], z['sig_keys']):
            if name == 'EDF Annotations':
                continue
            if not np.array_equal(sigs[name], z[str(key)]):
                ok = False
        sha_ok = sha256_file(psg) == ent['src_psg_sha256']
        if not ent.get('src_hyp'):
            no_hyp += 1
        if not (ok and sha_ok):
            bad += 1
        lines.append('  %-22s int16一致=%-5s SHA256一致=%-5s hyp=%-26s 未标注=%-5d 类别=%s'
                     % (ent['record'], ok, sha_ok, ent.get('src_hyp') or '(无)', 
                        ent.get('n_unscored', -1), ent['stage_counts']))
    lines.append('')
    lines.append('复验 %d 条：异常 %d 条，缺 hypnogram %d 条（缺的需重跑 run 补齐）'
                 % (len(sample), bad, no_hyp))
    io.open(os.path.join(HERE, '_verify.log'), 'w', encoding='utf-8').write(
        '\n'.join(lines) + '\n')
    print('verify done bad=%d no_hyp=%d' % (bad, no_hyp))


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'run'
    if mode == 'bench':
        cmd_bench()
    elif mode == 'verify':
        cmd_verify()
    else:
        cmd_run()
