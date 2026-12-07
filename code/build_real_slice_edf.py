# -*- coding: utf-8 -*-
# build_real_slice_edf.py —— 第三种真值来源：**真实纺锤切片**注入
#
# ⭐ 为什么必须做（回应「仿真自证风险」）：
#   主仿真臂与敏感性分析臂（高斯窗 / QPS）**都是参数化合成**，
#   形式上都可能与某些被比较算法的假设邻近（尤其原子分解/匹配追踪类方法）。
#   换生成器只能缓解、不能消除这一疑虑。
#   → 第三条路：**从真实记录裁出经专家标注的真实纺锤**，原样叠到干净背景上。
#     事件本身是**真实人脑纺锤**，不经过任何数学模型，只有「出现位置」是人为设定的。
#
# 与前两臂的差别（一句话）：
#   主仿真臂= 参数化事件 + 真实背景→ 事件非真
#   敏感性臂 = 另一套参数化事件 + 真实背景 → 事件非真、形式不同
#   **本臂 = 真实事件切片 + 真实背景   → 事件为真**
#
# ⚠️ 必须交代的三点（否则结论会被误读）：
#   1. 「切片」会截断事件前后的基线，注入后事件边缘比真实纺锤更"干净"；
#   2. 切片来源与背景来源是**不同患者**（避免同一段内既当背景又当事件源）；
#   3. 真实纺锤的幅度与形态分布**不由本文控制**，因此本臂不能替代前两臂，
#      而是与它们构成「事件真伪」这一维度上的三点对照。
import os
import io
import sys
import json
from collections import Counter, deque
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)

import edf_lib as E                    # noqa: E402
import preprocess as PP                # noqa: E402
import edf_writer as EW                # noqa: E402
import load_dreams_spindle as LD       # noqa: E402
import build_sim_edf as BS             # noqa: E402

CH = 'CZ-A1'
SEED = 20261012
N_PER_SEG = 55          # 每段注入事件数（与主仿真臂一致，便于逐项对照）
PRE_PAD = 1.0           # 切片起点前保留的基线（秒）
POST_PAD = 0.5# 切片终点后保留的基线（秒）
MIN_GAP = 3.0           # 事件间最小间隔（秒）
VIS1_VALID = 1000.0     # vis1 标注的有效范围（~1000 s 处被官方截断）

OUT = os.path.join(WORK, '03_输出结果', '02_完整性清单', 'sim_edf_real')


def collect_real_events():
    """扫 8 个 excerpt，收集 vis1 标注的真实纺锤。

    返回 {i: dict(lead=中央导联, events=[(start,end), ...])}。
    ⚠️ 只取 vis1（Visual_scoring1）—— vis2 只标了起点无时长（见项目铁律），
       auto 是检测器输出不能当真值。
    """
    pool = {}
    for i in range(1, 9):
        p = os.path.join(LD.SDIR, 'excerpt%d.edf' % i)
        t = os.path.join(LD.SDIR, 'Visual_scoring1_excerpt%d.txt' % i)
        if not (os.path.exists(p) and os.path.exists(t)):
            continue
        h = E.read_header(p)
        lead = LD.find_lead(h)
        if lead is None:
            continue
        head, arr = LD.read_events(t)
        if arr is None or len(arr) == 0:
            continue
        arr = arr[arr[:, 1] <= VIS1_VALID]     # vis1 在 ~1000 s 被截断
        if len(arr):
            pool[i] = dict(lead=lead,
                           events=[(float(a), float(b)) for a, b in arr])
    return pool


def load_signal(i, lead):
    """读并预处理第 i 段的中央导联信号（只读一次，缓存）。"""
    p = os.path.join(LD.SDIR, 'excerpt%d.edf' % i)
    h = E.read_header(p)
    sig, fs_list = E.read_signals(p, h)
    j = h['labels'].index(lead)
    fs_raw = float(fs_list[j])
    phys = E.digital_to_physical(sig[lead], h['phys_mins'][j], h['phys_maxs'][j],
                                 h['dig_mins'][j], h['dig_maxs'][j])
    x, _fs = PP.preprocess(np.asarray(phys, dtype='float64'), fs_raw)
    return x


def build_segment(m, pool, sig_cache, rng, queue, pool_lead):
    """构造一个混合信号：干净背景 + N 个真实纺锤切片。

    ⭐⭐ 抽样设计（2026-10-13 重做，回应审稿核查）：
      旧版每个背景段固定从单一源段 excerpt2 抽 54 个 → 7 段共 378 次注入
      却只用了 60 个唯一事件（平均复用 6.3 次），与正文「取 355 个」不符。
      新版：**全局事件池 = 8 个 excerpt 的全部 vis1 事件（≤1000 s，355 个）**，
      统一洗牌后按序消费；池耗尽才重新洗牌 → 378 次注入中 355 个事件各用 1 次、
      约 23 个复用第 2 次，**事件源覆盖全部 8 位受试者**。
    """
    rec, t0, t1 = m['rec'], float(m['t0']), float(m['t1'])

    # 背景
    bg, fs = BS.read_bg(rec, t0, t1)
    n = len(bg)
    mixed = bg.copy()
    mask = np.zeros(n, dtype=np.uint8)
    truth = []

    # 先把背景按事件间隔切成槽位，再往槽位里放切片 —— 保证互不重叠且分布自然
    n_slots = int((n / fs) / (MIN_GAP + 2.0))
    if n_slots > N_PER_SEG:
        n_slots = N_PER_SEG
    if n_slots == 0 or not pool:
        return None
    slot_pos = np.linspace(int(2 * fs), n - int(4 * fs), n_slots).astype(int)

    last_end = -1
    filled = 0
    _dbg = Counter()
    for slot in slot_pos:
        if filled >= n_slots:
            break
        # ⚠️ 每个 slot 限试 8 个事件：gap 判定只依赖 pos（slot 固定 → pos 固定），
        #   同一 slot 反复重试必然同样失败，且会烧光全局尝试预算（实测踩过）
        for _try in range(8):
            if not queue:                       # 全局池耗尽 → 重新洗牌（允许复用）
                order = rng.permutation(len(pool))
                queue.extend(int(k) for k in order)
            k = queue.popleft()
            src_i, s0, s1 = pool[k]
            if src_i not in sig_cache:
                sig_cache[src_i] = load_signal(src_i, pool_lead[src_i])
            xsig = sig_cache[src_i]
            a = int(round((s0 - PRE_PAD) * fs))
            b = int(round((s1 + POST_PAD) * fs))
            a = max(0, a); b = min(len(xsig), b)
            if b - a < int(0.3 * fs):
                _dbg['too_short'] += 1; continue
            ev_start_in_seg = int(round(PRE_PAD * fs))  # 事件起点在切片内的偏移
            ev_len = int(round((s1 - s0) * fs))
            pos = int(slot) - ev_start_in_seg
            if pos < 0:
                _dbg['neg'] += 1; continue
            if pos + ev_len > n or pos + (b - a) > n:
                _dbg['oob'] += 1; continue
            if pos < last_end + int(MIN_GAP * fs):      # 与上一个事件太近则跳过
                _dbg['gap'] += 1; break                 # 该 slot 已无望 → 换下一个 slot
            mixed[pos:pos + (b - a)] += xsig[a:b]
            mask[pos + ev_start_in_seg: pos + ev_start_in_seg + ev_len] = 1
            truth.append(dict(kind='real_slice',
                              true_start=(pos + ev_start_in_seg) / fs,
                              true_end=(pos + ev_start_in_seg + ev_len) / fs,
                              dur=float((s1 - s0)),
                              src_excerpt=int(src_i), src_t=float(s0)))
            last_end = pos + ev_start_in_seg + ev_len
            filled += 1
            break
    print('   [dbg] filled=%d/%d reasons=%s' % (filled, n_slots, dict(_dbg)))

    if not truth:
        return None
    return dict(mixed=mixed, fs=fs, mask=mask, truth=truth, rec=rec,
                t0=int(t0), t1=int(t1))


def main():
    from collections import deque, Counter
    pool = collect_real_events()
    if not pool:
        print('没有可用事件池，退出')
        return 1
    tot = sum(len(v['events']) for v in pool.values())
    print('事件池：%d 段，vis1 标注共 %d 个真实纺锤（%.0f s 有效窗内）'
          % (len(pool), tot, VIS1_VALID))
    for k in sorted(pool):
        print('   excerpt%d  导联 %-6s  %4d 个' % (k, pool[k]['lead'],
                                       len(pool[k]['events'])))
    pool_lead = {k: v['lead'] for k, v in pool.items()}
    # ⭐ 全局事件池：8 个 excerpt 的全部 vis1 事件打平（跨段统一抽样）
    events_all = [(k, float(s0), float(s1))
                  for k in sorted(pool) for (s0, s1) in pool[k]['events']]
    print('全局事件池：%d 个（8 个 excerpt 合计）' % len(events_all))

    mm_path = os.path.join(WORK, '03_输出结果', '02_完整性清单',
                           'sim_edf', 'manifest.json')
    man = json.load(io.open(mm_path, 'r', encoding='utf-8'))
    if isinstance(man, dict):
        man = man.get('files', [])

    rng = np.random.default_rng(SEED)
    sig_cache = {}
    os.makedirs(OUT, exist_ok=True)
    manifest = []
    total_ev = 0

    order = rng.permutation(len(events_all))
    queue = deque(int(x) for x in order)

    for m in man:
        out = build_segment(m, events_all, sig_cache, rng, queue, pool_lead)
        if out is None:
            print('  %s 跳过（无可用槽位）' % m.get('rec'))
            continue
        name = 'simreal_%s_t%d.edf' % (out['rec'], out['t0'])
        EW.write_edf(os.path.join(OUT, name), {CH: out['mixed']}, out['fs'])
        np.save(os.path.join(OUT, name.replace('.edf', '_mask.npy')), out['mask'])
        # ⚠️ 真值 json **必须包含 events 数组**（评测脚本 run_sim_eval 只读这个字段）；
        #    缺了它不会报错，只会让「参考事件数=0」→ F1 全0（静默失败）。
        for e in out['truth']:
            e.setdefault('kind', 'real_slice')
            e.setdefault('start', e['true_start'])
            e.setdefault('end', e['true_end'])
        json.dump(dict(file=name, rec=out['rec'], t0=out['t0'], t1=out['t1'],
                       fs=out['fs'], model='real_slice',
                       n_events=len(out['truth']),
                       n_spindle=len(out['truth']),
                       mask_density=float(out['mask'].mean()),
                       events=out['truth'],
                       note='事件为 vis1 标注的真实纺锤切片（加性叠加）；'
                            '事件自全局 8-excerpt 池统一抽样'),
                  io.open(os.path.join(OUT, name.replace('.edf', '_truth.json')),
                          'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        # 断言：真值事件数 > 0 且掩码非空 —— 这类失败不会报错，只会静默产出 0
        assert len(out['truth']) > 0 and out['mask'].sum() > 0, \
            '%s 真值或掩码为空' % name
        manifest.append(dict(file=name, rec=out['rec'], model='real_slice',
                             n_events=len(out['truth']),
                             src_excerpts=sorted({e['src_excerpt'] for e in out['truth']})))
        total_ev += len(out['truth'])
        print('  %s  注入 %2d 个真实切片  掩码密度 %.3f'
              % (name, len(out['truth']), out['mask'].mean()))

    # ⚠️ 断言：这类脚本最危险的失败是「静默产出 0 个事件 / 空掩码」
    assert total_ev > 0, '未注入任何事件'
    json.dump(manifest, io.open(os.path.join(OUT, 'manifest.json'), 'w',
                                encoding='utf-8'), ensure_ascii=False, indent=1)

    # ⭐ 复用统计（写进论文 §5.9 的数字来源）
    all_used = [(e['src_excerpt'], round(float(e['src_t']), 3))
                for m in manifest
                for e in json.load(io.open(os.path.join(
                    OUT, m['file'].replace('.edf', '_truth.json')),
                    encoding='utf-8'))['events']]
    uniq = len(set(all_used))
    use_cnt = Counter(all_used)                      # 键 = (excerpt, src_t) 单事件
    per_ex = Counter(src for src, _ in all_used)     # 键 = excerpt 总用量
    stats = dict(total_injected=len(all_used), unique_events=uniq,
                 max_reuse_per_event=max(use_cnt.values()),
                 reuse_hist={str(k): v for k, v in sorted(Counter(use_cnt.values()).items())},
                 n_pool=len(events_all),
                 per_excerpt_usage={str(k): v for k, v in sorted(per_ex.items())})
    json.dump(stats, io.open(os.path.join(OUT, 'sampling_stats.json'), 'w',
                             encoding='utf-8'), ensure_ascii=False, indent=1)
    print('\n共 %d 段、%d 个切片（唯一事件 %d，单事件最大复用 %d 次）-> %s'
          % (len(manifest), len(all_used), uniq, max(use_cnt.values()), OUT))
    print('各 excerpt 事件总用量：', dict(sorted(per_ex.items())))
    return 0


if __name__ == '__main__':
    sys.exit(main())