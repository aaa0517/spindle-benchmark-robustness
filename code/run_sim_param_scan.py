# -*- coding: utf-8 -*-
"""run_sim_param_scan.py —— 参数扫描曲面：偏离真值多远时性能开始崩？

⭐ 这是仿真臂相对真实数据臂的**独有优势**：
   真实数据只能「扰动参数看指标稳不稳」（没有参照，属无锚点的稳健性检查）；
   **仿真臂知道真值参数**，因此能回答一个真问题：
   >把检测阈值调离「恰好适配真值」的位置多远，性能会开始崩？

两个自由参数（Spindler / A7 这类「匹配追踪 + 阈值」方法都有同款）：
  · N = 保留的原子数密度（个/秒）—— 决定「能看到多细的结构」
  · T = 归一化阈值（0–1，>T 判为事件）

输出：
  SIM_参数扫描_NT.csv / .png（曲面 + 等高线 + 崩落边界）
"""
import os
import io
import sys
import json
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
SIMD = os.path.join(WORK, '03_输出结果', '02_完整性清单', 'sim_edf')
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')

sys.path.insert(0, HERE)
import edf_writer as EW      # noqa: E402
import spindler as SP# noqa: E402
import run_b2_spindler as B2 # noqa: E402
from run_sim_eval import match  # noqa: E402  复用同一匹配口径
from sim_detectors import _cache_tag  # noqa: E402  整数缓存标签（%d 格式要求）

plt.rcParams['font.sans-serif'] = ['MS YaHei', 'SimHei', 'PingFang SC']
plt.rcParams['axes.unicode_minus'] = False

N_REF, T_REF = 0.13, 0.20   # B 臂自选参（真值「适配点」）
# ⚠️ 网格**必须包含自选参本身**，否则「自选参处 F1」会是 nan（踩过一次）。
#    以自选参为中心按步长 0.02 / 0.05 向两侧展开 → 必然含 N_REF / T_REF。
N_GRID = np.round(N_REF + np.arange(-12, 10) * 0.01, 3)  # 0.01..0.22，22 个（含 0.13）
T_GRID = np.round(T_REF + np.arange(-3, 13) * 0.05, 3)   # 0.05..0.80，16 个（含 0.20）
assert N_REF in set(N_GRID), 'N 网格未含自选参 %.2f' % N_REF
assert T_REF in set(T_GRID), 'T 网格未含自选参 %.2f' % T_REF
D_N, D_T = 0.01, 0.05# 网格步长（用于把归一化距离换算成「偏了几个步长」）
# 用几段做扫描（每段跑一次匹配追踪，14×17=238 次检测；匹配追踪只跑一次并缓存）
N_SEG = 3
F1_CRIT = 0.50# 判「开始崩」的 F1 阈值


def main():
    man = json.load(open(os.path.join(SIMD, 'manifest.json'), 'r', encoding='utf-8'))
    segs = man[:N_SEG]
    rows = []
    for m in segs:
        f_ = m['file']
        x, fs = EW.read_back(os.path.join(SIMD, f_), 'CZ-A1')
        # ⚠️ io.open(path, 'r', 'utf-8') 第二个参数是**模式**不是编码 → 用内置 open
        tr = json.load(open(os.path.join(SIMD, f_.replace('.edf', '_truth.json')),
                             'r', encoding='utf-8'))
        SK = ('spindle', 'qps_spindle')
        ref = np.array([[e['true_start'], e['true_end']] for e in tr['events']
                        if e['kind'] in SK], dtype='float64').reshape(-1, 2)
        n_ref = len(ref)
        dur = len(x) / fs
        n_atoms = max(8, int(round(B2.N_ATOMS_PER_SEC * dur)))
        t0 = time.time()
        # ⚠️ `get_mp` 的缓存名是 'ex%d_n%d.npz' % (i, n_atoms) → **i 必须是整数**。
        #    复用 sim_detectors._cache_tag（内容哈希转整数 + 大偏移，避开与 B 臂记录号冲突）。
        tag = _cache_tag(np.asarray(x, dtype='float64'))
        mp = B2.get_mp(tag, np.asarray(x, dtype='float64'), fs,
                       n_atoms, force=False, verbose=False)
        t_mp = time.time() - t0
        print('  %s 匹配追踪 %.1fs（%d 原子），真值 %d 个'
              % (f_.replace('.edf', '')[-22:], t_mp, n_atoms, n_ref))

        for N in N_GRID:
            k = min(int(round(N * dur)), len(mp['amp']))
            recon = SP.reconstruct(mp, k, mp['n'])
            for T in T_GRID:
                ev = SP.detect_from_recon(recon, fs, T)
                ev = np.asarray(ev, dtype='float64').reshape(-1, 2)
                ev = ev[(ev[:, 0] >= 0) & (ev[:, 1] <= dur) & (ev[:, 1] > ev[:, 0])] \
                    if ev.size else ev
                pairs = match(ev, ref, fs)
                tp = len(pairs)
                fp = len(ev) - tp
                fn = n_ref - tp
                assert 0 <= tp <= min(len(ev), n_ref), '匹配越界 tp=%d' % tp
                P = tp / len(ev) if len(ev) else 0.0
                R = tp / n_ref if n_ref else 0.0
                F = 2 * P * R / (P + R) if (P + R) else 0.0
                ast = np.median([abs(ev[j][0] - ref[i][0]) for i, j, _ in pairs]) * 1000 \
                    if tp else None
                rows.append(dict(file=f_, N=float(N), T=float(T), n_ref=n_ref,
                                 n_det=len(ev), tp=tp, fp=fp, fn=fn,
                                 P=round(P, 4), R=round(R, 4), F1=round(F, 4),
                                 abs_start_ms=(round(float(ast), 1) if ast else None),
                                 is_ref=(abs(N - N_REF) < 1e-9 and abs(T - T_REF) < 1e-9)))
        print('    网格 %d×%d = %d 检测完成' % (len(N_GRID), len(T_GRID),
                                          len(N_GRID) * len(T_GRID)))
        break   # ⭐ 匹配追踪昂贵 → 只用第一段做曲面（这是「曲面形状」的示例，不是最终统计）

    df = pd.DataFrame(rows)
    p = os.path.join(RES, 'SIM_参数扫描_NT.csv')
    df.to_csv(p, index=False, encoding='utf-8-sig')
    print('\n-> %s（%d 行）' % (p, len(df)))
    _surface(df)
    _falloff(df)


def _surface(df):
    # ⚠️⚠️ pandas 里 `df.T` 是**转置方法**，不是 T 列！必须用 df['T']
    piv = df.pivot_table(index='T', columns='N', values='F1')
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), dpi=120)
    NN, TT = np.meshgrid(piv.columns.values, piv.index.values)
    Z = piv.values

    im = axes[0].contourf(NN, TT, Z, levels=np.linspace(0, 1, 21), cmap='viridis')
    plt.colorbar(im, ax=axes[0])
    cs = axes[0].contour(NN, TT, Z, levels=[0.3, 0.5, 0.7, 0.9], colors='w', linewidths=.9)
    axes[0].clabel(cs, inline=True, fontsize=8)
    axes[0].plot(N_REF, T_REF, 'r*', ms=15, label='B 臂自选参')
    axes[0].set_xlabel('N（原子数密度 /s）'); axes[0].set_ylabel('T（归一化阈值）')
    axes[0].set_title('F1 曲面（等高线 0.3/0.5/0.7/0.9）', fontsize=11)
    axes[0].legend(fontsize=8)

    # 沿 T 方向看「阈值灵敏度」：固定 N=N_REF
    row = piv.loc[:, N_REF] if N_REF in piv.columns else piv.iloc[:, len(piv.columns) // 2]
    axes[1].plot(row.index, row.values, 'o-', color='#2f6f9f', label='N = %.2f' % N_REF)
    axes[1].axhline(F1_CRIT, color='#a8442a', ls='--', lw=1.3)
    axes[1].text(row.index[0], F1_CRIT + .02, 'F1 = 0.50', color='#a8442a', fontsize=8.5)
    axes[1].axvline(T_REF, color='#666', ls=':', lw=1.2)
    axes[1].set_xlabel('T（归一化阈值）'); axes[1].set_ylabel('F1')
    axes[1].set_title('阈值灵敏度：偏离自选参多远开始崩？', fontsize=11)
    axes[1].legend(fontsize=8); axes[1].grid(alpha=.3)

    # F1 沿「离自选参的距离」
    d = np.sqrt(((df['N'] - N_REF) / D_N) ** 2 + ((df['T'] - T_REF) / D_T) ** 2)
    tmp = df.assign(dist=d)
    # ⚠️ 不用海象运算符（:=）—— 易错且与旧版本不兼容
    g = tmp.groupby(pd.cut(tmp['dist'], bins=12), observed=True).agg(
        F1=('F1', 'mean'), dist=('dist', 'mean')).dropna()
    axes[2].plot(g['dist'].values, g['F1'].values, 'o-', color='#b5651d')
    axes[2].axhline(F1_CRIT, color='#a8442a', ls='--', lw=1.3)
    axes[2].set_xlabel('离自选参的归一化距离'); axes[2].set_ylabel('平均 F1')
    axes[2].set_title('性能随「偏离程度」的衰减', fontsize=11)
    axes[2].grid(alpha=.3)

    fig.suptitle('参数扫描曲面：真值已知时，检测参数偏离多远会失效', fontsize=12.5)
    fig.tight_layout()
    out = os.path.join(RES, 'SIM_参数扫描_NT.png')
    fig.savefig(out); plt.close(fig)
    print('图-> %s' % out)


def _falloff(df):
    """量化「偏离多远崩」：找F1 掉到 0.5 时的距离。"""
    d = np.sqrt(((df['N'] - N_REF) / D_N) ** 2 + ((df['T'] - T_REF) / D_T) ** 2)
    df = df.assign(dist=d)
    ok = df[df['F1'] >= F1_CRIT]
    bad = df[df['F1'] < F1_CRIT]
    d_crit = float(bad.dist.min()) if len(bad) else None
    # ⭐ 按 N 做单变量剖面：定位「从哪一档开始崩」（比二维距离更好解释）
    prof = df.groupby('N').agg(F1=('F1', 'mean'), P=('P', 'mean'), R=('R', 'mean'),
                               det=('n_det', 'mean'), ref=('n_ref', 'first'))
    prof = prof.reset_index().sort_values('N')
    # ⚠️ 升序扫描，遇到第一个崩的即停 → 得到的是「崩落的上边界」（N 的最小崩溃档）
    n_break = None
    for _, r in prof.iterrows():
        if r['F1'] < F1_CRIT:
            n_break = float(r['N'])
            break
    lines = ['# 参数扫描：偏离真值适配点多远时性能崩', '',
             '> 自选参（N=%.2f, T=%.2f）即 B 臂主表所用值；F1 崩落阈值 %.2f。' % (N_REF, T_REF, F1_CRIT),
             '> 方法：固定真值信号，只改检测参数 → 仿真臂独有（真实数据没有「真值参数」可偏离）。', '']
    lines.append('- **F1 ≥ %.2f 的参数域**：%d / %d 组合（%.0f%%）'
                 % (F1_CRIT, len(ok), len(df), 100.0 * len(ok) / max(len(df), 1)))
    if n_break is not None:
        lines.append('- **按 N 单变量的崩落点：N < %.2f**（自选参 N=%.2f，即再降 %.0f%% 即失效）'
                     % (n_break, N_REF, 100 * (1 - n_break / N_REF)))
    if d_crit is not None:
        lines.append('- 二维网格上「开始崩」的最小距离：**%.1f 个网格步长**（步长 N=%.2f、T=%.2f）'
                     % (d_crit, D_N, D_T))
    # ⭐ 单变量剖面表
    lines += ['', '## N 的单变量剖面（T 取网格中位数）', '',
              '| N（原子密度/s） | F1 | P | R | 平均检出数 | 判定 |', '|---|---|---|---|---|---|']
    # ⚠️ 网格点数为偶数时，中位数落在两点之间、**不在网格上** → 取最接近的实际网格点
    Tmed = float(T_GRID[np.argmin(np.abs(T_GRID - np.median(T_GRID)))])
    sub = df[np.isclose(df['T'], Tmed)].sort_values('N')
    for _, r in sub.iterrows():
        lines.append('| %.2f%s | %.3f | %.3f | %.3f | %.1f | %s |'
                     % (r['N'], ' ←自选参' if abs(r['N'] - N_REF) < 1e-9 else '',
                        r['F1'], r['P'], r['R'], r['n_det'],
                        '达标' if r['F1'] >= F1_CRIT else '**崩**'))
    # T 的单变量剖面
    lines += ['', '## T 的单变量剖面（N 取网格中位数）', '',
              '| T（归一化阈值） | F1 | P | R | 平均检出数 | 判定 |', '|---|---|---|---|---|---|']
    Nmed = float(N_GRID[np.argmin(np.abs(N_GRID - np.median(N_GRID)))])
    sub2 = df[np.isclose(df['N'], Nmed)].sort_values('T')
    for _, r in sub2.iterrows():
        lines.append('| %.2f%s | %.3f | %.3f | %.3f | %.1f | %s |'
                     % (r['T'], ' ←自选参' if abs(r['T'] - T_REF) < 1e-9 else '',
                        r['F1'], r['P'], r['R'], r['n_det'],
                        '达标' if r['F1'] >= F1_CRIT else '**崩**'))
    # ⚠️ `df.T` 是转置方法、`df.N` 会被当成转置结果 → 一律用 df['N'] / df['T']
    best = df.loc[df['F1'].idxmax()]
    f_ref = float(df[df.is_ref]['F1'].iloc[0]) if df.is_ref.any() else float('nan')
    lines += ['', '## 解读', '',
              '- 自选参处 F1 = %.3f；全网格最优 F1 = %.3f（在 N=%.2f, T=%.2f）'
              % (f_ref, float(df['F1'].max()), float(best['N']), float(best['T'])),
              '→ 若 F1 只在**很小**的参数邻域内达标，说明该检测器**对参数非常敏感**，',
              '  「换个参数就崩」是真实风险，必须报告参数网格而非单点结果。',
              '→ 这正是仿真臂相对真实数据臂的增量价值：真实数据上无法定义「偏离多远算崩」。']
    md = os.path.join(RES, 'SIM_参数扫描_偏离多远崩.md')
    io.open(md, 'w', encoding='utf-8').write('\n'.join(lines))
    print('\n'.join(lines[4:]))
    print('-> %s' % md)


if __name__ == '__main__':
    main()