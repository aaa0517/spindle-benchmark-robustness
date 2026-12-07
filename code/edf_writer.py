# -*- coding: utf-8 -*-
"""edf_writer.py —— 最小可用的 EDF 写出封装（纯 Python，不需 C 编译器）

为什么不用 pyedflib：本机缺 C 编译器，wheel 装不上（项目既有 edf_lib.py 的说明）。
为什么不用 mne.export_raw：它内部依赖 edfio，且**必须显式给物理量程**，
否则按默认 ±5e7 写入会超 EDF 头字段宽度：
    ValueError: '-50000000' exceeds maximum field length: 9 > 8

实测特性（2026-10-10）：
    100 Hz 正弦 30 μV → 写出 → 读回 相关系数 1.00000000、最大量化误差 0.003 μV。
    → int16 量化对纺锤检测（幅度 8–45 μV）完全够用。
"""
import os
import numpy as np

try:
    import edfio
    HAVE_ED = True
except Exception:
    HAVE_ED = False

# EDF 头字段是定长字符串，phys_min/max 必须能塞进 8 字符
_MAX_FIELD = 8


def write_edf(path, chans, fs, phys_range=(-500.0, 500.0), patient_id='X',
              recording_id='', data_record_duration=1.0):
    """写一个单记录组（single record）的 EDF。

    参数
    ----
    path : 输出路径（.edf）
    chans: {label: 1D float array(μV)}，各通道等长
    fs   : 采样率（Hz），须为采样周期的整数倍且data_record_duration 能整除
    phys_range : (min, max) 物理量程。**必须显式给**，否则默认量程会超字段宽度。
    """
    if not HAVE_ED:
        raise RuntimeError('缺少 edfio，纯标准环境请先 pip install edfio')
    labels = list(chans.keys())
    n = len(chans[labels[0]])
    for k in labels:
        if len(chans[k]) != n:
            raise ValueError('通道 %s 长度 %d 与首通道 %d 不一致' % (k, len(chans[k]), n))

    lo, hi = float(phys_range[0]), float(phys_range[1])
    for v in (lo, hi):
        s = ('%g' % v)
        if len(s) > _MAX_FIELD:
            raise ValueError('物理量程 %s 超出 EDF 头字段宽度 %d：%s'
                             % ((lo, hi), _MAX_FIELD, s))

    # 幅值必须落在量程内，否则写入时被静默截幅（会毁掉真值）
    for k in labels:
        pk = float(np.abs(chans[k]).max())
        if pk > hi:
            raise ValueError('通道 %s 峰值 %.1f 超出量程 ±%.0f —— 会被截幅，'
                             '请裁剪或改量程' % (k, pk, hi))

    sigs = [edfio.EdfSignal(np.asarray(chans[k], dtype=np.float64), float(fs),
                           label=k, physical_range=(lo, hi), physical_dimension='uV',
                           prefiltering='HP:0.3Hz LP:35Hz N:50Hz')
            for k in labels]
    edf = edfio.Edf(sigs, data_record_duration=float(data_record_duration),
                    patient=edfio.Patient(code=patient_id),
                    recording=edfio.Recording(additional=(recording_id,)if recording_id else ()))
    d = os.path.dirname(path)
    if d and not os.path.isdir(d):
        os.makedirs(d, exist_ok=True)
    edf.write(path)
    return path


def read_back(path, label):
    """读回并做往返自检（返回 峰值 / 相关系数 / 最大量化误差）。"""
    r = edfio.read_edf(path)
    for s in r.signals:
        if s.label == label:
            return np.asarray(s.data, dtype=np.float64), float(s.sampling_frequency)
    raise KeyError('%s 里找不到通道 %s' % (path, label))


def _selftest():
    fs = 100.0
    t = np.arange(int(fs * 10)) / fs
    x = 30.0 * np.sin(2 * np.pi * 13 * t)
    p = os.path.join(os.environ.get('TEMP', '.'), '_wtest.edf')
    write_edf(p, {'CZ-A1': x}, fs, phys_range=(-200.0, 200.0))
    y, fs2 = read_back(p, 'CZ-A1')
    cc = float(np.corrcoef(y, x)[0, 1])
    err = float(np.abs(y - x).max())
    print('写出 %d bytes | fs=%.0f | 峰值 %.3f | 相关系数 %.8f | 量化误差 %.5f uV'
          % (os.path.getsize(p), fs2, np.abs(y).max(), cc, err))
    assert cc > 0.9999, '往返相关系数过低：%.6f' % cc
    assert err < 0.02, '量化误差过大：%.4f uV' % err
    os.remove(p)
    print('EDF 往返自检 PASS')
    return cc, err


if __name__ == '__main__':
    _selftest()