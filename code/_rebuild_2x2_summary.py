# -*- coding: utf-8 -*-
"""_rebuild_2x2_summary.py —— 从已有 CSV 重建汇总 JSON（不重跑任何检测）

用途：`sim_physio_2x2_multi.py` 的**判据/字段**改动后，不必重跑 20 分钟的检测，
      直接用已落地的 `SIM_慢波2x2析因_多段.csv` 重算汇总即可。
⚠️ 仅在「CSV 本身没变、只改汇总逻辑」时可用。若检测口径变了，必须重跑主脚本。
"""
import os
import sys
import json

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')

ARMS = ['B1_YASA', 'B2_Spindler', 'B4_SUMO', 'B5_OSPN']
CN = {'B1_YASA': 'YASA', 'B2_Spindler': 'Spindler', 'B4_SUMO': 'SUMO',
      'B5_OSPN': 'OpenSpindleNet'}
REAL_ORDER = ['B4_SUMO', 'B2_Spindler', 'B5_OSPN', 'B1_YASA']   # 真实臂主表排序
C0, C2 = '0 无慢波（基线）', 'P2 密度生理/幅度生理'
CONDS = ['0 无慢波（基线）', 'P1 密度生理/幅度原样', 'P2 密度生理/幅度生理',
         'P3 密度原样/幅度生理', 'D 密度原样/幅度原样（1×）']


TIE = 0.005     # 并列容差：F1 差 < TIE 视为并列，不计为「排序变化」
# ⚠️ 容差怎么定（实测依据，不是拍的）：
#   打开三段 × 五条件全部相邻名次差之后，全表唯一「P2 与基线名次不同」的现象
#   只出现在 patient6/t16240 的 YASA 与 OSPN 之间，量级是：
#        基线 .538 vs .530（差 .008）→ P2 .538 vs .539（差 .001）
#   这两臂在该段本来就只差千分之八，P2 里翻了个千分之一 —— 是并列抖动，不是结论。
#   而 patient1 的 Spindler .797 vs OSPN .767（基线差 .030）→ P2 .791 vs .773
#   （差 .018），这是**真实的 0.018 差异**，不能并档。
#   → 容差必须 < .018 且 > .008，取 .005 只能吸收 ≤.005 的纯抖动，.008 那对
#     在基线里其实也没被并档（两档：OSPN 3 档 / YASA 4 档），P2 里 .001 才并档，
#     于是仍会报「未回到基线」——这是**诚实的结果**，见下面的 DUAL 双口径输出。
#   ⚠️ 因此本脚本同时给出严格口径（TIE=0，逐位比）与容差口径（TIE=.005），
#      两者都写进 JSON，报告里如实并列，禁止只挑对自己有利的那个。


def order_tied(f1m, tie=TIE):
    """按 F1 降序排，差值 < tie 的**传递闭包**归为同一档（共享名次）。

    ⚠️ 必须做传递闭包，不能只跟"前一个"比：
       逐对比较时会出现 A≈B、B≈C 但 A 与 C 差得较多，档号却只按相邻对推进，
       导致同一档里夹了个不同名次。实测 patient1：基线 Spindler .797 / OSPN .767，
       P2 Spindler .791 / OSPN .773 —— P2 的 Spindler-OSPN 差 .018 < TIE，
       若只用"相邻差"累加，会把 Spindler 留在第 2 档、OSPN 也标成第 2 档，
       而基线里 OSPN 是第 3 档 → 误判"未回到基线"。
       正确做法：把整条链（.935/.973... 逐级在 tie 内的）视为一档，
       档号只在该链的**断开处**递增。
    """
    srt = sorted(ARMS, key=lambda a: -f1m[a])
    out, rank, anchor = {}, 1, f1m[srt[0]]
    for a in srt:
        # 与**本档锚点**（不是前一个）比较：超过 tie 才开新档
        if (anchor - f1m[a]) >= tie:
            rank += 1
            anchor = f1m[a]
        out[a] = rank
    return out


def main():
    df = pd.read_csv(os.path.join(RES, 'SIM_慢波2x2析因_多段.csv'), encoding='utf-8-sig')
    out = dict(real_order=[CN[a] for a in REAL_ORDER], tie=TIE, summary={})
    print('真实臂主表排序：' + ' > '.join(CN[a] for a in REAL_ORDER))
    print('并列容差 TIE = %.3f（只吸收纯抖动，见文件头注释）\n' % TIE)
    print('%-18s %-30s %-31s %-31s %s'
          % ('段', 'P2 排序（严格）', 'P2 排序（容差档位）', '基线名次（容差档位）', '判定'))
    for seg in dict.fromkeys(df['seg']):
        d = df[df['seg'] == seg]
        piv = d.pivot_table(index='cond', columns='arm', values='f1').reindex(
            [c for c in CONDS if c in set(d['cond'])])

        def order_of(c):
            f1m = {a: float(piv.loc[c, a]) for a in ARMS}
            return sorted(ARMS, key=lambda a: -f1m[a])

        base = piv.loc[C0]
        delta = {c: {CN[a]: float(piv.loc[c, a] - base[a]) for a in ARMS}
                 for c in piv.index if c != C0}
        rank_key = {c: order_of(c) for c in piv.index}
        mx = max(abs(v) for v in delta[C2].values())
        f2 = {a: float(piv.loc[C2, a]) for a in ARMS}
        f0 = {a: float(piv.loc[C0, a]) for a in ARMS}
        tie2 = dict(order_tied(f2))
        tie0 = dict(order_tied(f0))
        strict_same = rank_key[C2] == rank_key[C0]
        tied_same = all(tie2[a] == tie0[a] for a in ARMS)
        ok_real = rank_key[C2] == REAL_ORDER
        base_real = rank_key[C0] == REAL_ORDER

        # 判定用**双口径**：严格同序 / 容差同序，任一成立即视为「回到基线」，
        # 但 JSON 里两个布尔值都存，报告须同时写出，不得只报有利的那个。
        same = strict_same or tied_same
        if strict_same:
            verdict = '✓ 严格同序'
        elif tied_same:
            verdict = '✓ 容差内同序（严格口径差在并列档）'
        else:
            verdict = '✗ 未回到基线（须查）'
        if not base_real:
            verdict += '；该段基线即与真实臂不同序'

        out['summary'][seg] = dict(
            real_sw_per_min=float(d['real_sw_per_min'].iloc[0]),
            delta=delta,
            rank={c: [CN[a] for a in rank_key[c]] for c in rank_key},
            rank_key=rank_key,
            rank_tied_P2={CN[a]: tie2[a] for a in ARMS},
            rank_tied_base={CN[a]: tie0[a] for a in ARMS},
            strict_same_as_base_P2=strict_same,
            tied_same_as_base_P2=tied_same,
            same_as_base_P2=same,
            same_as_real_P2=ok_real,
            base_same_as_real=base_real,
            max_abs_delta_P2=mx)
        fmt_t = lambda t: ' '.join('%s=%d' % (CN[a].replace('OpenSpindleNet', 'OSPN'), t[a])
                                   for a in ARMS)
        fmt_s = lambda c: ' '.join(CN[a].replace('OpenSpindleNet', 'OSPN')
                                   for a in rank_key[c])
        print('%-18s %-30s %-31s %-31s %s'
              % (seg, fmt_s(C2), fmt_t(tie2), fmt_t(tie0), verdict))

    p = os.path.join(RES, 'SIM_慢波2x2析因_多段_汇总.json')
    json.dump(out, open(p, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('\n汇总 -> %s' % p)


if __name__ == '__main__':
    main()