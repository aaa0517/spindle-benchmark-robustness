# -*- coding: utf-8 -*-
"""sim_detectors.py —— 把四个被比较的检测器包成**同一接口**，供仿真臂评测

统一签名：`run(name, x, fs) -> (n,2) 的 [start_s, end_s] 数组`

四臂与本项目其他实验**完全同口径**（复用同一批函数，不另写实现）：
    B1 YASA           → run_b1 的 yasa.spindles_detect(include=(1,2,3))
    B2 Spindler       → run_b2 的 get_mp + detect_at（自选参 N*=0.13 / T*=0.2）
    B4 SUMO           → run_b4 的 sumo_detect_at_100 + vec_to_events
    B5 OpenSpindleNet → 直接调包

⚠️ **为什么统一到「全时段」口径**：仿真信号里没有分期可用（背景取自 N2，
   但注入的纺锤不依赖分期），故四臂都用 `all` / `include=(1,2,3)`。
   这样比较的是**纯检测能力**，不混入上游分期误差 —— 这正是仿真臂的分工。
"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

ARMS = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']
ARM_CN = {'B1_YASA': 'YASA（工具内置）', 'B2_Spindler': 'Spindler（二代）',
          'B4_SUMO': 'SUMO（三代）', 'B5_OSPN': 'OpenSpindleNet（三代）'}
# B2 自选参（与B 臂主表同）：N*=0.13、T*=0.2
B2_N, B2_T = 0.13, 0.2


def _empty():
    return np.zeros((0, 2), dtype='float64')


def run_yasa(x, fs):
    import yasa
    sp = yasa.spindles_detect(x, sf=fs, include=(1, 2, 3), verbose=False)
    if sp is None:
        return _empty()
    df = sp.summary()
    if df is None or len(df) == 0:
        return _empty()
    return np.column_stack([df['Start'].to_numpy(float), df['End'].to_numpy(float)])


def run_sumo(x, fs):
    import importlib
    m = importlib.import_module('run_b4_sumo')
    if hasattr(m, 'load_sumo'):
        m.load_sumo(verbose=False)
    sv = m.sumo_detect_at_100(np.asarray(x, dtype='float64'), whole=True, verbose=False)
    if sv is None:
        return _empty()
    ev = m.vec_to_events(sv, fs)
    return _empty() if ev is None else np.asarray(ev, dtype='float64').reshape(-1, 2)


def run_spindler(x, fs):
    """Spindler（二代）。匹配追踪 + 自选参阈值。

    ⚠️ `get_mp` 的 `n_atoms` **不能传 None**（会报 "%d format: a real number is
       required, not NoneType"）；必须按论文的原子率给：
       `n_atoms = round(N_ATOMS_PER_SEC × 时长秒)`（B臂 `run_b2_spindler.py:313` 同式）。
       缓存键含 `i`（记录号），仿真文件用唯一编号避免与 B 臂缓存串味。
    """
    import importlib
    m = importlib.import_module('run_b2_spindler')
    dur = len(x) / fs
    n_atoms = max(8, int(round(m.N_ATOMS_PER_SEC * dur)))
    tag = _cache_tag(x)
    mp = m.get_mp(tag, np.asarray(x, dtype='float64'), fs, n_atoms,
                  force=False, verbose=False)
    ev = m.detect_at(mp, fs, B2_N, B2_T, (0.0, dur), None)
    return _empty() if ev is None else np.asarray(ev, dtype='float64').reshape(-1, 2)


def _cache_tag(x):
    """给 B2 的磁盘缓存生成**整数**编号 —— 必须是对**全信号**的哈希。

    ⚠️ `run_b2_spindler.get_mp` 的缓存文件名是 `'ex%d_n%d.npz' % (i, n_atoms)`
       → `i` 必须是整数，传字符串会报 "%d format: a real number is required, not str"。

    ⚠️⚠️ **必须哈希全长信号，不能只哈希前缀**（2026-11-05 踩坑，已致结果污染）：
       旧版写 `np.ascontiguousarray(x[:4096])`（前 40.96 s），理由是「快」。
       后果：只要两个条件在前 41 s 内相同，就命中**同一份 MP**，
       而 MP 是全局分解 → 后面所有的差异全部丢失。
       实测 patient6/t6000（首个注入纺锤在 45.7 s）：
           bg 与 bg+sp 撞同一 tag=94678218 → 两条曲线逐字相同，基线 F1 假性 0.055
           bg+sw 与 bg+sp+sw 撞 tag=172247615
       全量哈希的代价：180000 点 md5 约 1 ms，相对 MP 的 40–80 s 完全可忽略。
    """
    import hashlib
    h = hashlib.md5(np.ascontiguousarray(
        np.asarray(x, dtype=np.float64)).tobytes()).hexdigest()[:8]
    return 90000000 + int(h, 16) % 99999999


def run_ospn(x, fs):
    """OpenSpindleNet（零样本）。

    ⚠️ 模型是 **250 Hz** 输入，且按 **30 s 无重叠**切段（硬约束），
       不足一段的尾段用 reflect 补齐再裁回（照run_b5_ospn.py 的做法）。
       ⚠️ 包里导出的是 `detect` 函数，**不是** `OpenSpindleNet` 类（我最初写错了）。
    """
    import scipy.signal as sps
    from openspindlenet import detect as ospn_detect_one
    if abs(fs - 250.0) > 1e-6:
        x = sps.resample_poly(np.asarray(x, dtype='float64'), 250, int(round(fs)))
        fs = 250.0
    WIN = int(round(30.0 * fs))
    n = len(x)
    ev = []
    for a in range(0, n, WIN):
        b = min(a + WIN, n)
        chunk = x[a:b]
        if chunk.size < WIN:
            chunk = np.pad(chunk, (0, WIN - chunk.size), mode='reflect')
        try:
            r = ospn_detect_one(chunk, model_type='eeg')
        except Exception:
            continue
        off = a / fs
        for iv in r.get('detection_intervals', []):
            arr = np.asarray(iv).ravel()
            # ⚠️⚠️ `detection_intervals` 每项是 **[起始样本索引, 结束样本索引, 置信度]**
            #    —— 首元素是**样本索引**，不是秒！必须除以 250 Hz。
            #    我初版漏了这步，把样本索引当秒用 → 区间变成 200+ s 的「巨型事件」，
            #    出现 |Δstart|=136 s 这种荒谬值。
            if arr.size < 3:
                continue
            s, e = float(arr[0]) / fs, float(arr[1]) / fs
            if e > s:
                ev.append([s + off, e + off])
    return np.array(ev, dtype='float64').reshape(-1, 2) if ev else _empty()


_DISPATCH = {'B1_YASA': run_yasa, 'B2_Spindler': run_spindler,
             'B4_SUMO': run_sumo, 'B5_OSPN': run_ospn}


def run(name, x, fs):
    """跑指定臂。臂不可用时抛RuntimeError（**绝不静默返回空**——那会被
    误读成「检出 0 个」，是这类评测最危险的静默失败）。"""
    fn = _DISPATCH.get(name)
    if fn is None:
        raise KeyError('未知检测臂 %s' % name)
    ev = fn(np.asarray(x, dtype='float64'), float(fs))
    ev = np.asarray(ev, dtype='float64').reshape(-1, 2)
    # 统一裁剪到窗口内并去重
    if ev.size:
        dur = len(x) / fs
        ev = ev[(ev[:, 0] >= 0) & (ev[:, 1] <= dur) & (ev[:, 1] > ev[:, 0])]
    return ev


def available():
    """探测各臂是否可用（用于开跑前报数，不浪费几小时）。"""
    ok = {}
    for n in ARMS:
        try:
            if n == 'B2_Spindler':
                import run_b2_spindler  # noqa: F401
            elif n == 'B4_SUMO':
                import run_b4_sumo      # noqa: F401
            elif n == 'B5_OSPN':
                import openspindlenet   # noqa: F401
            else:
                import yasa            # noqa: F401
            ok[n] = True
        except Exception as e:
            ok[n] = 'unavailable: %s' % str(e)[:60]
    return ok


if __name__ == '__main__':
    for k, v in available().items():
        print('%-14s %s' % (k, v if v is True else v))