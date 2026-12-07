#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""probe_yasa_proba.py —— 探针：确认 YASA SleepStaging 是否给出后验概率、形状如何。

只跑 excerpt1（100 Hz，最简单的一个），把结果写到 _运行日志/probe_yasa_proba.txt。
"""
import os
import sys
import io

import numpy as np
import scipy.signal as sps

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_a2_yasa_dreams as A2      # noqa: E402

OUT = os.path.join(HERE, '_运行日志', 'probe_yasa_proba.txt')
os.makedirs(os.path.dirname(OUT), exist_ok=True)


def main():
    buf = []

    def p(*a):
        s = ' '.join(str(x) for x in a)
        buf.append(s)
        print(s)

    want = ['C3-A1', 'CZ-A1']
    chans, fs, lead = A2.read_channels(1, want)
    p('excerpt1 lead=%s fs=%.1f' % (lead, fs))
    if fs < 80.0:
        n_out = int(round(len(chans[lead]) * A2.YASA_FS / fs))
        chans[lead] = sps.resample(chans[lead], n_out)
        fs = A2.YASA_FS
        p('upsampled -> %.1f' % fs)

    import mne
    import yasa
    p('yasa version =', getattr(yasa, '__version__', '?'))

    info = mne.create_info(ch_names=[lead], sfreq=fs, ch_types=['eeg'], verbose='ERROR')
    raw = mne.io.RawArray(chans[lead][None, :], info, verbose='ERROR')
    st = yasa.SleepStaging(raw, eeg_name=lead)
    st.fit()
    hyp = st.predict()
    p('hyp type =', type(hyp).__name__)

    p('has predict_proba =', hasattr(st, 'predict_proba'))
    if hasattr(st, 'predict_proba'):
        pr = st.predict_proba()
        p('proba type =', type(pr).__name__)
        try:
            p('proba shape =', pr.shape)
            p('proba columns =', list(pr.columns))
            p('proba index head =', list(pr.index[:4]))
        except Exception as e:
            p('shape/columns 取不到：', repr(e))
        arr = np.asarray(pr, dtype='float64')
        p('proba ndarray shape =', arr.shape)
        p('row sums (first 5) =', np.round(arr[:5].sum(axis=1), 4).tolist())
        p('first 3 rows =')
        for r in arr[:3]:
            p('   ', np.round(r, 4).tolist())
        try:
            cols = list(pr.columns)
        except Exception:
            cols = ['?'] * arr.shape[1]
        if 'N2' in cols:
            j = cols.index('N2')
            v = arr[:, j]
            p('P(N2): min=%.4f max=%.4f mean=%.4f' % (v.min(), v.max(), v.mean()))
            p('P(N2) 分位 =', np.round(np.percentile(v, [10, 25, 50, 75, 90]), 4).tolist())

    with io.open(OUT, 'w', encoding='utf-8') as f:
        f.write('\n'.join(buf))
    print('\n-> %s' % OUT)


if __name__ == '__main__':
    main()
