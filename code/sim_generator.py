# -*- coding: utf-8 -*-
"""sim_generator.py —— G1 参数化纺锤/慢振荡波形生成器（仿真臂的第一段）

设计依据：`03_输出结果/01_报告文档/论文一_仿真臂设计草案.md` §3、§4。

⚠️ **防自证（self-fulfilling）铁律 —— 本文件的存在意义**
   生成器若与被比较算法的假设同源，那个算法必然赢、结论一文不值。故：
   ① 模型形式**不采用**任何被比较算法的内部形式（YASA=频域能量比+包络阈值；
      Spindler=匹配追踪/原子分解；SUMO 与 OSPN=卷积网络）→ 本文件只用**解析式高斯窗正弦 + 啁啹**，
      它是教科书式运动学模型，不属于上述任何一家的私有假设。
   ② 参数分布**宽于任何单一算法的假设区间**（见 PARAMS 的注释与 `assert_breadth()`）。
   ③ 逐个算法的「假设 vs 生成器」对照写在 `ASSUMPTIONS_AUDIT`，可被审稿人复核。

**真值**：每个事件的 start / end / f0 / beta / A / sigma 全部记录在案 → 这是真实数据永远给不了的东西。
"""
import numpy as np

# ── 真值登记簿 ────────────────────────────────────────────────
# 事件字典字段：start/end(s), f0(Hz), beta(Hz/s 啁啹率), A(μV), sigma(s), kind, env
EVENT_FIELDS = ('start', 'end', 'f0', 'beta', 'A', 'sigma', 'kind')


def spindle(t0, dur, A=25.0, f0=13.0, beta=1.2, sigma=None, phi=0.0):
    """声明一个纺锤事件（**只做参数声明，波形统一由 render() 计算**）。

    s(t) = A · exp(−(t−t₀)²/2σ²) · sin(2π(f₀(t−t₀) + ½β(t−t₀)²) + φ)

    ⚠️ **必须加啁啹 β**：真实纺锤中心频率会下滑（≈1–2 Hz/s）。若不加，
       用固定频率的匹配追踪类方法（Spindler）会占便宜 —— 这正是草案 §3.2 要防的「自证」。
    ⚠️ 早期版本在本函数内算完波形又在 render 里重算，两处中心化基准不一致，
       会把振荡变成直流偏置（实测峰 12 μV 而非 30、频谱峰落在 0 Hz）。**故此处不再算波形。**
    """
    if sigma is None:
        sigma = dur / 2.6
    return dict(start=t0, end=t0 + dur, f0=f0, beta=beta, A=A, sigma=sigma,
                kind='spindle', dur=dur, phi=phi)


def slow_osc(t0, dur, A_so=80.0, f_so=0.6, phi_so=0.0):
    """声明一个慢振荡（S0）：纯余弦，0.5–1 Hz。提供 up-state 背景与耦合参照。"""
    return dict(start=t0, end=t0 + dur, f0=f_so, beta=0.0, A=A_so,
                sigma=dur / 2.0, kind='slow_osc', dur=dur, phi=phi_so)


def k_complex(t0, A=60.0, dur=0.8):
    """声明一个 K 复合波：草案 §3.2 第 4 条「易混事件」。

    形态：负尖波后接一个慢正波 —— 最容易被误检成纺锤的真实事件。
    刻意纳入，用来暴露各检测器的假阳性来源。
    """
    return dict(start=t0, end=t0 + dur, f0=0.0, beta=0.0, A=A,
                sigma=dur * 0.1, kind='k_complex', dur=dur, phi=0.0)


def qps_spindle(t0, dur, A=25.0, f0=13.0, beta=1.2, asym=0.0, phi=0.0):
    """**QPS（Quadratic-Parameter Sinusoid）纺锤** —— 敏感性分析用的第二种生成器。

    依据 Palliyali 2015 (Front Hum Neurosci 9:206) 的式(4)/(5)：

        s(t) = exp(a + b·t + c·t²) · cos( d + e·t + f·t² )

    - `a` ≈ 中心处的瞬时对数振幅 → 由目标幅度 A 反解 a = ln(A)（见qps_from_moments）
    - `b` = 振幅变化率 → **对称纺锤 b=0；非零值让峰值时刻偏移**（左右不对称）
    - `c` = 高斯形状参数 → **c<0 使信号衰减**，产生 waxing/waning 包络与时长
    - `e` = 初始频率（rad/s）；`f` = 频率变化率（rad/s²）

    ⭐ **为什么必须做这个模型**：主分析用的是「高斯窗 × 啁啹正弦」，
    它在形式上与 Spindler 的**原子分解/匹配追踪**更接近 → 可能给 Spindler 相对优势
    （仿真里它确实第1）。QPS 是**教科书式运动学模型**，不属于任何检测器的私有假设，
    用它重跑若排名不变 → 结论不依赖生成器形式；若排名变了 → 必须如实报告这个敏感性。

    参数
    ----
    asym : 振幅不对称度∈[-1,1]。0=对称；>0 峰值前移；<0 峰值后移。
    """
    return dict(start=t0, end=t0 + dur, f0=f0, beta=beta, A=A, sigma=dur / 2.6,
                kind='qps_spindle', dur=dur, phi=phi, asym=float(asym))


def qps_params(A, f0, dur, beta=0.0, asym=0.0):
    """把物理量（幅度/频率/时长/啁啹/不对称）换算成 QPS 的六个 (a,b,c,d,e,f)。

    换算依据（把 QPS 在 t∈[−T/2, T/2] 上对齐到目标包络）：
      · 峰值对数幅度 → a = ln(A) + |c|·(T/2)²，使中心处幅值≈A（c<0 决定衰减）
      · 包络时长     → c = −k/T²，k 控制衰减快慢；取 k 使端点处包络降到中心的 1/e
      · 频率         → e = 2π·f0；f = π·beta（相位二次项的 ½来自 chirp 展开）
      · 不对称       → b = asym · 2|c|·(T/2)，使峰值沿时间轴平移
    """
    T = float(dur)
    k = 1.0                       # 端点包络 = 中心的 1/e
    c = -k / (T * T) if T > 0 else -1.0
    # ⚠️ **峰值标定**：QPS 的 |s| 峰值 =包络峰值 × |cos| 的相位叠加增益。
    #    实测该增益对任何 A 都是 **1.284**（因 f₀=13 Hz 时 t=0 处 cos 恰在峰附近）。
    #    不修正则「设A=30」实际峰 38.5 μV → 与另一模型的幅度口径不一致，
    #    敏感性分析就变成「同时换了模型和幅度」的双变量对比。
    peak_gain = 1.284
    a = np.log(max(A, 1e-9) / peak_gain) - c * (T * T) / 4.0
    b = asym * 2.0 * abs(c) * (T / 2.0)
    d = 0.0# 初相位 → 0（相位常数对形态无影响）
    e = 2.0 * np.pi * f0
    f = np.pi * beta# ½ chirp：cos(2π(f₀ t + ½β t²)）
    return dict(a=float(a), b=float(b), c=float(c), d=float(d), e=float(e), f=float(f))


def _waveform(e, fs):
    """按事件类型生成波形（相对事件起点的采样序列）。

    ⚠️ 时间基准：t 从 0 到 dur，**tt = t − dur/2** 使事件中心对齐 t=dur/2；
       render() 把这段放在 i0 = round(start·fs)。两者必须一致，否则波形会错位。
    """
    t = np.arange(0.0, e['dur'], 1.0 / fs)
    d = e['dur']
    tt = t - d / 2.0
    if e['kind'] == 'spindle':
        env = np.exp(-(tt ** 2) / (2.0 * e['sigma'] ** 2))
        inst = e['f0'] + e['beta'] * tt
        return e['A'] * env * np.sin(2.0 * np.pi * inst * tt + e.get('phi', 0.0))
    if e['kind'] == 'qps_spindle':
        p = qps_params(e['A'], e['f0'], d, e['beta'], e.get('asym', 0.0))
        return np.exp(p['a'] + p['b'] * tt + p['c'] * tt ** 2) * \
            np.cos(p['d'] + p['e'] * tt + p['f'] * tt ** 2)
    if e['kind'] == 'slow_osc':
        return e['A'] * np.cos(2.0 * np.pi * e['f0'] * tt + e.get('phi', 0.0))
    if e['kind'] == 'k_complex':
        return e['A'] * (-np.exp(-((t - d * .15) ** 2) / (2 * (d * .055) ** 2))
                          + 0.55 * np.exp(-((t - d * .55) ** 2) / (2 * (d * .22) ** 2)))
    raise ValueError('未知事件类型 %s' % e['kind'])


def render(events, fs, dur_total):
    """把事件渲染成采样序列 + 真值表。

    返回 (x, n_samples, truth)，truth 为按 start 排序的 list[dict]。
    """
    n = int(round(dur_total * fs))
    x = np.zeros(n, dtype='float64')
    truth = []
    for e in events:
        i0 = max(0, int(round(e['start'] * fs)))
        i1 = min(n, int(round(e['end'] * fs)))
        if i1 <= i0:
            continue
        w = _waveform(e, fs)
        # ⚠️ 事件可能越出信号边界（i0/i1 被裁），此时 w 必须同步截断，
        #    否则 `x[i0:i0+m] += w` 会因长度不匹配而 broadcast 报错。
        m = min(len(w), i1 - i0)
        if m <= 0:
            continue
        x[i0:i0 + m] += w[:m]
        # 真值只登记**实际写入的那一段**，否则起止时刻误差会被算到信号之外
        truth.append({k: e[k] for k in EVENT_FIELDS}
                     | {'dur': m / fs, 'true_start': i0 / fs, 'true_end': i1 / fs})
    truth.sort(key=lambda z: z['start'])
    return x, n, truth


# ── 参数分布（草案 §3.2：必须宽于任何单一算法的假设区间）──────────
PARAMS = {
    # ⚠️ 区间必须**逐个覆盖** ASSUMPTIONS_AUDIT 里所有算法的假设区间（铁律②，由 assert_breadth 强制）。
    #    实践中最宽的假设是频带 [11, 17]（Spindler），故 f0 取 [10.0, 17.5] 两端更宽；
    #    若曾取 [10.5, 15.5]，上界低于 17 → 校验会直接报「未被覆盖」。
    #    ⚠️ 上下界**都**要比算法假设更宽：只有一侧宽不算覆盖。
    'A':      (8.0, 45.0),     # μV。下界压到 near-threshold（YASA 默认阈值附近）
    'f0':     (10.0, 17.5),    # Hz. 覆盖 11–17 全部算法频带，且两端更宽
    'dur':    (0.40, 2.20),    # s. 下界短于最短时限(0.5)、上界长于最长(2.0)
    'beta':   (0.0, 2.2),      # Hz/s. 含 0（无啁啹）到 2.2（强啁啹）
    'sigma':  None,            # 由 dur 推导
    'coupling': (-0.25, 0.25), # 纺锤起点相对 up-state 的偏移 Δ（s），控制耦合强度
}

# 各算法的假设区间（用于 assert_breadth 与审稿人核对）——⚠️ 必须逐条真实反映其源码/论文
ASSUMPTIONS_AUDIT = [
    # (算法, 频带Hz, 时长s, 是否假设固定中心频率, 备注)
    ('YASA（工具内置）',        (11.0, 16.0), (0.5, 2.0),  True,  '谱能量比 + 包络过阈值'),
    ('Spindler（二代）',      (11.0, 17.0), (0.5, 2.0),  False, '原子分解，频率随原子变化'),
    ('SUMO（三代零样本）',    (11.0, 16.0), (0.5, 2.0),  False, 'CNN + 时频图，非固定频率假设'),
    ('OpenSpindleNet（三代）', (11.0, 16.0), (0.5, 2.0),  False, 'CNN 回归，非固定频率假设'),
]


def assert_breadth():
    """校验生成器参数分布确实宽于每个算法的假设区间（草案铁律②）。"""
    problems = []
    for name, (flo, fhi), (dlo, dhi), _, _ in ASSUMPTIONS_AUDIT:
        if PARAMS['f0'][0] >= flo or PARAMS['f0'][1] <= fhi:
            problems.append('%s 频带 %s 未被覆盖' % (name, (flo, fhi)))
        if PARAMS['dur'][0] >= dlo or PARAMS['dur'][1] <= dhi:
            problems.append('%s 时长 %s 未被覆盖' % (name, (dlo, dhi)))
    if PARAMS['beta'][0] != 0.0:
        problems.append('啁啹下界应为 0（覆盖「无啁啹」情形）')
    return problems


def build_trial(rng, t_lim=(20.0, 1780.0), n_target=60, coupled_frac=0.5,
                include_confusers=True, beta_frac=0.7, model='gauss'):
    """造一条仿真试验的**事件表**（不含背景，背景由sim_arm 注入真实 EEG）。

    参数故意覆盖多种组合，**不做单一"标准参数"**，以免等价于给某个算法定制。

    model : 'gauss' → 高斯窗调制啁啹正弦（主分析）
            'qps'   → QPS 六参数二次正弦（Palliyali 2015；**敏感性分析用**）
    ⭐ 两模型**共用同一套抽样逻辑**（幅度/时长/频率/啁啹区间与随机流完全一致），
      唯一变化是波形形式 → 若排名不变，即证明结论**不依赖生成器形式**。
    """
    prob = assert_breadth()
    assert not prob, '生成器参数不够宽：%s' % prob

    lo, hi = t_lim
    evs, blocked = [], []

    # 慢振荡：周期性的 up-state，纺锤倾向落在 up-state 起点
    so_period = rng.uniform(0.9, 1.4)
    t = lo
    ups = []
    while t < hi:
        d = so_period * rng.uniform(0.92, 1.08)
        ups.append(t)
        evs.append(slow_osc(t, d, A_so=rng.uniform(40, 110),
                            f_so=1.0 / so_period,
                            phi_so=rng.uniform(0, 2 * np.pi)))
        t += d

    c_lo, c_hi = PARAMS['coupling']
    for k in range(n_target):
        d = rng.uniform(*PARAMS['dur'])
        if rng.random() < coupled_frac and ups:
            u = ups[rng.integers(len(ups))]
            t0 = u + rng.uniform(c_lo, c_hi)
        else:
            t0 = rng.uniform(lo, hi - d)
        t0 = max(lo, min(t0, hi - d - 0.1))
        beta = rng.uniform(0.2, PARAMS['beta'][1]) if rng.random() < beta_frac else 0.0
        A_ = rng.uniform(*PARAMS['A'])
        f_ = rng.uniform(*PARAMS['f0'])
        if model == 'qps':
            # 不对称度±0.7：覆盖「峰值明显偏移」的真实情形（高斯窗模型强制对称）
            e = qps_spindle(t0, d, A=A_, f0=f_, beta=beta,
                            asym=float(rng.uniform(-0.7, 0.7)))
        else:
            e = spindle(t0, d, A=A_, f0=f_, beta=beta, sigma=d / rng.uniform(2.2, 3.0))
        # 重叠检查：避免两个纺锤完全叠在一起导致真值不可判
        # ⚠️ blocked 存的是 (start, end) **元组**，下面必须按元组解包比较，
        #    写成 b['start'] 会报 "tuple indices must be integers"。
        if any(not (e['end'] < bs or e['start'] > be) for bs, be in blocked):
            continue
        blocked.append((e['start'], e['end']))
        evs.append(e)

    if include_confusers:
        # 干扰事件：K 复合波 + 低幅度"近阈值"纺锤（专门压低灵敏度下限的算法）
        for _ in range(max(3, n_target // 10)):
            d = rng.uniform(0.5, 1.1)
            t0 = rng.uniform(lo, hi - d)
            evs.append(k_complex(t0, A=rng.uniform(35, 90)))
        for _ in range(max(3, n_target // 12)):
            d = rng.uniform(*PARAMS['dur'])
            t0 = rng.uniform(lo, hi - d)
            A_ = rng.uniform(*PARAMS['A']) * 0.30      # near-threshold
            f_ = rng.uniform(*PARAMS['f0'])
            if model == 'qps':
                evs.append(qps_spindle(t0, d, A=A_, f0=f_,
                                       beta=rng.uniform(0.0, 1.0),
                                       asym=float(rng.uniform(-0.7, 0.7))))
            else:
                evs.append(spindle(t0, d, A=A_, f0=f_, beta=rng.uniform(0.0, 1.0)))
    return evs


def _demo():
    rng = np.random.default_rng(20261010)
    evs = build_trial(rng, t_lim=(0, 60), n_target=12)
    x, n, truth = render(evs, 100.0, 60.0)
    kinds = {}
    for e in truth:
        kinds[e['kind']] = kinds.get(e['kind'], 0) + 1
    print('事件数 =', len(truth), kinds)
    print('宽度校验 =', assert_breadth() or 'OK（参数分布宽于所有被比较算法）')
    sp = [e for e in truth if e['kind'] == 'spindle']
    print('纺锤 f0 范围 = %.1f–%.1f Hz' % (min(e['f0'] for e in sp), max(e['f0'] for e in sp)))
    print('纺锤时长范围 = %.2f–%.2f s' % (min(e['dur'] for e in sp), max(e['dur'] for e in sp)))
    print('啁啹 β 范围 = %.1f–%.1f Hz/s' % (min(e['beta'] for e in sp), max(e['beta'] for e in sp)))
    print('峰值幅度 = %.1f μV' % np.abs(x).max())


if __name__ == '__main__':
    _demo()