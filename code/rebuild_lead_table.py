# -*- coding: utf-8 -*-
"""rebuild_lead_table.py —— 按导联分层重算 pooled F1（C3-A1 / CZ-A1）

⚠️ 2026-10-12 重写：各臂汇总 JSON 的 summary 结构已不一致
  （B1 = default|N1N2N3 且自带 by_lead；B2/B4/B5 = vis1/vis2），
  旧版按统一 KEY 取数已失效。新版改为**逐臂定位逐段计数**后自行合并：
  · B1：summary['default|N1N2N3']['by_lead']（B1 脚本已算好，直接用）
  · B2：rows[i]['vis1']['all']['A_self_selected']（tp_det/tp_ref/n_det/n_ref）
  · B4/B5：rows[i]['vis1']['all']['metrics']（同上四计数）
  合并方式 = pooled（计数先加总再算 P/R/F1），与主表口径一致。
输出：LEAD_核对.json + 控制台表格（主表 CSV 仍以 build_main_table.py 为准，
本脚本用于交叉核对导联分层数字）。
"""
import os
import io
import json

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')

ARMS = [('B1_YASA纺锤', 'YASA'),
        ('B2_Spindler', 'Spindler'),
        ('B4_SUMO', 'SUMO'),
        ('B5_OpenSpindleNet', 'OpenSpindleNet')]


def rows_of(stem):
    p = os.path.join(RES, '%s_汇总.json' % stem)
    d = json.load(io.open(p, 'r', encoding='utf-8'))
    return d['rows'], d['summary']


def counts_of(stem, rows):
    """返回 {excerpt_i: (tp_det, tp_ref, n_det, n_ref)} —— 逐臂适配取数路径。"""
    out = {}
    if stem == 'B1_YASA纺锤':
        # B1 行内无 hit 计数，直接用其自带 by_lead（见 main）
        return None
    for r in rows:
        if stem == 'B2_Spindler':
            m = r['vis1']['all']['A_self_selected']
        else:
            m = r['vis1']['all']['metrics']
        out[int(r['i'])] = (m['tp_det'], m['tp_ref'], m['n_det'], m['n_ref'])
    return out


def pooled(cells):
    tp_det = sum(c[0] for c in cells)
    tp_ref = sum(c[1] for c in cells)
    n_det = sum(c[2] for c in cells)
    n_ref = sum(c[3] for c in cells)
    P = tp_det / n_det if n_det else float('nan')
    R = tp_ref / n_ref if n_ref else float('nan')
    F1 = 2 * P * R / (P + R) if (P + R) else float('nan')
    return dict(n_det=n_det, n_ref=n_ref, tp_det=tp_det, tp_ref=tp_ref,
                precision=round(P, 3), recall=round(R, 3), f1=round(F1, 3))


def main():
    r0, _ = rows_of('B1_YASA纺锤')
    leads = {int(r['i']): r.get('lead', '?') for r in r0}
    print('=== 逐段导联（数据自报）===')
    for i in sorted(leads):
        print('  excerpt%d  %s' % (i, leads[i]))
    n_c3 = sum(1 for v in leads.values() if v == 'C3-A1')
    print('  → C3-A1 %d 段 / CZ-A1 %d 段' % (n_c3, len(leads) - n_c3))

    print('\n=== 按导联分层的 pooled F1（重算，vis1/全时段口径）===')
    table = {}
    for stem, cn in ARMS:
        rows, summ = rows_of(stem)
        table[cn] = {}
        if stem == 'B1_YASA纺锤':
            bl = summ['default|N1N2N3'].get('by_lead', {})
            for lead in ('C3-A1', 'CZ-A1'):
                m = bl.get(lead)
                table[cn][lead] = (dict(f1=round(m['f1'], 3)) if m and 'f1' in m
                                   else None)
        else:
            cnt = counts_of(stem, rows)
            for lead in ('C3-A1', 'CZ-A1'):
                ids = [i for i, ld in leads.items() if ld == lead and i in cnt]
                table[cn][lead] = pooled([cnt[i] for i in ids]) if ids else None
        print('  %-15s C3-A1 %s ｜ CZ-A1 %s'
              % (cn, table[cn]['C3-A1'], table[cn]['CZ-A1']))

    json.dump({'leads': leads, 'table': table},
              io.open(os.path.join(RES, 'LEAD_核对.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=1)
    print('-> LEAD_核对.json')


if __name__ == '__main__':
    main()
