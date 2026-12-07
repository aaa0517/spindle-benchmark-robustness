# -*- coding: utf-8 -*-
"""纯 Python EDF / EDF+ 读取器（无编译依赖，只用 numpy）。

为什么自己写：
  - pyedflib 需要 C 编译器，本机装不上（failed-wheel-build）。
  - 全保真存档需要**精确控制**抽哪些头字段，自己解析最可靠。
  - EDF 格式本身很简单：256 字节主头 + ns×256 字节信号头 + int16 数据。

格式要点（EDF/EDF+ 规范）：
  主头 256 B：版本(8) 患者ID(80) 记录ID(80) 起始日期(8) 起始时间(8)
              头字节数(8) 保留(44) 数据记录数(8) 每记录时长秒(8) 信号数(4)
  信号头 ns×256 B：每字段按【信号顺序】连续排列（不是每个信号一整块）：
      label(16) transducer(80) phys_dim(8) phys_min(8) phys_max(8)
      dig_min(8) dig_max(8) prefilter(80) n_samples_per_record(8) reserved(32)
  数据区：按【记录】为外层、信号为内层交替存放，每样本 int16 小端。

EDF+ 注释：label == 'EDF Annotations' 的通道，内容是 TAL：
      onset(ascii)\x14 duration(ascii，可省)\x14 text\x14 ... \x00 填充
"""

import os
import struct
import numpy as np

HEADER_BYTES = 256
ANNO_LABEL = 'EDF Annotations'


def _txt(b):
    """把定长字节字段解成 str，去掉首尾空白与 NUL。"""
    return b.decode('latin-1').replace('\x00', ' ').strip()


def _num(s, cast=float):
    s = s.strip()
    if not s:
        return None
    return cast(s)


def read_header(path):
    """只读头（前 256 + ns*256 字节），不解码数据。返回 dict。"""
    with open(path, 'rb') as f:
        raw = f.read(HEADER_BYTES)
        if len(raw) < HEADER_BYTES:
            raise ValueError('文件过短，不是合法 EDF：%s' % path)

        version = _txt(raw[0:8])
        patient_id = _txt(raw[8:88])
        recording_id = _txt(raw[88:168])
        start_date = _txt(raw[168:176])
        start_time = _txt(raw[176:184])
        # 主头布局（务必按规范偏移，reserved 是 44 字节，占了 192..235）：
        #   0-7 version | 8-87 患者ID | 88-167 记录ID | 168-175 起始日期 | 176-183 起始时间
        #   184-191 头字节数 | 192-235 保留(44) | 236-243 数据记录数
        #   244-251 每记录时长秒 | 252-255 信号数
        n_header_bytes = _num(raw[184:192], int)
        n_records = _num(raw[236:244], int)
        record_duration = _num(raw[244:252], float)
        ns = _num(raw[252:256], int)
        if ns is None or ns <= 0:
            raise ValueError('主头信号数非法：%r' % raw[252:256])

        # 读信号头区（ns*256 字节）
        per = 256
        sig_raw = f.read(ns * per)
        if len(sig_raw) < ns * per:
            raise ValueError('信号头被截断：%s' % path)

    # ⚠️ 关键：EDF 信号头是【字段优先】排列，不是「每个信号一整块」。
    #    即：先连续放 ns 个 label(16B)，再连续放 ns 个 transducer(80B)，依此类推。
    #    总长 ns*256。按信号块偏移去读会整体错位（曾踩此坑）。
    FIELDS = [
        ('label', 16), ('transducer', 80), ('phys_dim', 8), ('phys_min', 8),
        ('phys_max', 8), ('dig_min', 8), ('dig_max', 8), ('prefilter', 80),
        ('nsamp', 8), ('reserved', 32),
    ]
    offsets = {}
    _off = 0
    for _name, _sz in FIELDS:
        offsets[_name] = (_off, _sz)
        _off += ns * _sz
    if _off != ns * per:
        raise ValueError('信号头字段布局不自洽：算出 %d，应为 %d' % (_off, ns * per))

    def field(name):
        """取某字段下全部 ns 个条目（字段优先布局）。"""
        base, sz = offsets[name]
        return [sig_raw[base + i * sz: base + i * sz + sz] for i in range(ns)]

    labels = [_txt(x) for x in field('label')]
    transducers = [_txt(x) for x in field('transducer')]
    phys_dims = [_txt(x) for x in field('phys_dim')]
    phys_mins = [_num(x) for x in field('phys_min')]
    phys_maxs = [_num(x) for x in field('phys_max')]
    dig_mins = [_num(x, int) for x in field('dig_min')]
    dig_maxs = [_num(x, int) for x in field('dig_max')]
    prefilters = [_txt(x) for x in field('prefilter')]
    nsamp = [_num(x, int) for x in field('nsamp')]

    if n_header_bytes is None:
        n_header_bytes = HEADER_BYTES + ns * per

    # EDF+ 会把记录ID里的子字段拆出来
    rec_id = recording_id
    plus = {}
    if 'EDF+' in version or 'EDF+' in recording_id:
        parts = recording_id.split(' ')
        if len(parts) >= 4:
            plus = {
                'code': parts[0],
                'sex': parts[1] if len(parts) > 1 else '',
                'birthdate': parts[2] if len(parts) > 2 else '',
                'subject_name': parts[3] if len(parts) > 3 else '',
                'extra': ' '.join(parts[4:]),
            }
    pat_id = patient_id
    if 'EDF+' in version and patient_id:
        pp = patient_id.split(' ')
        if len(pp) >= 3:
            plus.setdefault('patient_code', pp[0])
            plus.setdefault('patient_sex', pp[1])
            plus.setdefault('patient_birthdate', pp[2])
            plus.setdefault('patient_name', ' '.join(pp[3:]))

    return {
        'path': os.path.abspath(path),
        'version': version,
        'patient_id': pat_id,
        'recording_id': rec_id,
        'start_date': start_date,
        'start_time': start_time,
        'n_header_bytes': n_header_bytes,
        'n_records': n_records,
        'record_duration': record_duration,
        'n_signals': ns,
        'labels': labels,
        'transducers': transducers,
        'phys_dims': phys_dims,
        'phys_mins': phys_mins,
        'phys_maxs': phys_maxs,
        'dig_mins': dig_mins,
        'dig_maxs': dig_maxs,
        'prefilters': prefilters,
        'n_samples_per_record': nsamp,
        'edf_plus': plus,
        'file_size': os.path.getsize(path),
    }


def read_signals(path, header=None):
    """解出每个信号的 int16 原始数字化值（无损）。

    返回 {label: np.ndarray(int16)} 和采样率列表。
    注意数据区是【记录优先】交错存放，必须按记录重组。
    """
    h = header or read_header(path)
    ns = h['n_signals']
    nrec = h['n_records']
    nsamp = h['n_samples_per_record']
    if nrec is None or any(s is None for s in nsamp):
        raise ValueError('头里缺少记录数或每记录样本数')

    with open(path, 'rb') as f:
        f.seek(h['n_header_bytes'])
        blob = f.read()

    per_rec = sum(nsamp)
    need = per_rec * nrec * 2
    if len(blob) < need:
        raise ValueError('数据区被截断：期望 %d 字节，实得 %d' % (need, len(blob)))

    # 展平成 int16，再按 (nrec, ns, max_nsamp) 重组
    flat = np.frombuffer(blob[:need], dtype='<i2')
    # 用【下标】而非 label 作 key —— 重名通道（如多个 'EDF Annotations'）不会互相覆盖
    chunks = [[] for _ in range(ns)]
    pos = 0
    # 数据区是【记录优先】交错存放：外层记录、内层信号
    for _ in range(nrec):
        for j in range(ns):
            n = nsamp[j]
            chunks[j].append(flat[pos:pos + n])
            pos += n

    out = {}
    for j, lab in enumerate(h['labels']):
        parts = chunks[j]
        arr = np.concatenate(parts) if parts else np.zeros(0, dtype='<i2')
        # 重名通道加后缀，避免覆盖
        key = lab
        if key in out:
            k = 2
            while '%s#%d' % (lab, k) in out:
                k += 1
            key = '%s#%d' % (lab, k)
        out[key] = arr.astype('<i2', copy=False)

    fs = []
    for j in range(ns):
        d = h['record_duration'] or 0.0
        fs.append((nsamp[j] / d) if d else None)
    return out, fs


def digital_to_physical(digital, phys_min, phys_max, dig_min, dig_max):
    """按 EDF 规范把 int16 数字化值还原成物理量（μV 等）。"""
    if dig_max == dig_min:
        return digital.astype('float64')
    scale = (phys_max - phys_min) / (dig_max - dig_min)
    return (digital.astype('float64') - dig_min) * scale + phys_min


def parse_tal(raw_bytes):
    """解析 EDF+ 注释通道 -> [(onset, duration, text), ...]。

    实测格式（Sleep-EDF Hypnogram.edf，务必按这个来）：
        +0<15>30630<14>Sleep stage W<14><00>
         │  │       │  └── 注释文本
         │  │       └───── \\x14 分隔字段
         │  └───────────── \\x15 分隔 onset 与 duration
         └──────────────── onset
    即：**onset 和 duration 同在第一个字段内、用 \\x15 分开**；\\x14 分隔后续文本字段；
    每条 TAL 以 \\x00 结尾。同时也兼容规范里 `onset \\x14 dur \\x15 text` 的顺序。
    """
    txt = raw_bytes.decode('latin-1')
    events = []
    for record in txt.split('\x00'):
        if not record.strip('\x14\x15 '):
            continue
        fields = record.split('\x14')
        head = fields[0].strip()
        if not head:
            continue

        dur = None
        if '\x15' in head:
            a, b = head.split('\x15', 1)
            try:
                onset = float(a.strip())
            except ValueError:
                continue
            b = b.strip()
            if b:
                try:
                    dur = float(b)
                except ValueError:
                    dur = None
            texts = fields[1:]
        else:
            try:
                onset = float(head)
            except ValueError:
                continue
            texts = fields[1:]
            # 兼容规范顺序：duration 与 text 用 \x15 分开、位于第 1 个字段
            if texts and '\x15' in texts[0]:
                d, t = texts[0].split('\x15', 1)
                try:
                    dur = float(d.strip())
                    texts = [t] + list(texts[1:])
                except ValueError:
                    pass

        text = '\x14'.join(x.strip() for x in texts if x.strip())
        events.append((onset, dur, text))
    return events


# 分期标签归一化：把 'Sleep stage W' 之类收敛成单字符编码
_STAGE_MAP = {
    'W': 'W', 'WAKE': 'W',
    '1': '1', 'N1': '1', 'S1': '1',
    '2': '2', 'N2': '2', 'S2': '2',
    '3': '3', 'N3': '3', 'S3': '3',
    '4': '4', 'S4': '4',
    'R': 'R', 'REM': 'R',
    'M': 'M', 'MOVEMENT': 'M',
    '?': '?', 'UNKNOWN': '?', 'UNSCORED': '?',
}


def normalize_stage(text):
    """'Sleep stage W' -> 'W'；无法识别返回 None。"""
    if not text:
        return None
    t = text.strip()
    if t.lower().startswith('sleep stage'):
        t = t[len('sleep stage'):].strip()
    return _STAGE_MAP.get(t.upper())


def read_annotations(path, header=None):
    """读 EDF+ 注释（睡眠分期 hypnogram 就在这里）。"""
    h = header or read_header(path)
    labels = h['labels']
    anno_idx = [i for i, l in enumerate(labels) if l == ANNO_LABEL]
    if not anno_idx:
        return []
    sigs, _ = read_signals(path, h)
    raw = sigs.get(ANNO_LABEL)
    if raw is None:
        return []
    return parse_tal(raw.tobytes())
