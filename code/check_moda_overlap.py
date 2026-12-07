# -*- coding: utf-8 -*-
"""check_moda_overlap.py —— 核对 MASS-SS2 受试者是否出现在 MODA 训练集中

## 为什么必须做这件事

SUMO（B4 臂）是 **Slim U-Net，训练于 MODA 数据集**（Kaulen et al., Sci Rep 12:7686, 2022）。
而 **MODA 的 180 名受试者全部取自 MASS**。

MASS-SS2 是 MASS 的子集（19 人）。**若 SS2 的受试者出现在 MODA 中，
那么在 MASS 上评估 SUMO 就等于在训练集上测试** —— 这是能直接拒稿的问题。

本脚本把「推断」变成「实测」：下载 MODA 官方受试者名单，与 SS2 的 19 个编号逐一比对。

## 数据来源
https://raw.githubusercontent.com/klacourse/MODA_GC/master/input/8_MODA_primChan_180sjt.txt

## 用法
    python check_moda_overlap.py            # 下载并比对，打印 + 导出 CSV
    python check_moda_overlap.py --cached   # 用本地已下载的名单

⚠️ 铁律留痕：结论里凡是「N/N 人重叠」这类数字，都必须由本脚本现场算出，
   不能手抄 —— 手抄的数字会在后续报告里静默漂移。
"""
import argparse
import csv
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.normpath(os.path.join(HERE, '..'))
RES = os.path.join(WORK, '03_输出结果', '03_结果表与图表')
ANN = os.path.join(WORK, '01_数据集', 'MASS_SS2', 'Annotations')
CACHE = os.path.join(HERE, '_cache_moda_sjt.txt')

URL = ('https://raw.githubusercontent.com/klacourse/MODA_GC/master/'
       'input/8_MODA_primChan_180sjt.txt')


def load_moda(use_cache=False):
    """返回 {受试者编号: MODA 所用通道}。"""
    if use_cache and os.path.exists(CACHE):
        txt = open(CACHE, encoding='utf-8').read()
        print('[cache] %s' % CACHE)
    else:
        req = urllib.request.Request(URL, headers={'User-Agent': 'Mozilla/5.0'})
        txt = urllib.request.urlopen(req, timeout=60).read().decode('utf-8')
        open(CACHE, 'w', encoding='utf-8').write(txt)
        print('[download] %s' % URL)
    out = {}
    for line in txt.splitlines():
        p = line.strip().split('\t')
        if len(p) >= 2 and p[0].endswith('.edf'):
            out[p[0].replace('.edf', '')] = p[1]
    return out


def load_ss2():
    """返回 SS2 的 19 个受试者编号（从标注文件名解析）。"""
    if not os.path.isdir(ANN):
        sys.exit('找不到标注目录: %s' % ANN)
    return sorted({f.split(' ')[0] for f in os.listdir(ANN)})


def load_dual():
    """返回有双专家标注的受试者集合（读已有的一致性 CSV，避免重算）。"""
    p = os.path.join(RES, 'MASS_SS2_双专家一致性_20261104.csv')
    if not os.path.exists(p):
        return None
    with open(p, encoding='utf-8-sig') as fh:
        return {r['sub'] for r in csv.DictReader(fh)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cached', action='store_true', help='用本地缓存的 MODA 名单')
    args = ap.parse_args()

    moda = load_moda(args.cached)
    ss2 = load_ss2()
    dual = load_dual()

    # ── 硬校验：数字对不上说明上游数据变了，必须停下来 ──
    assert len(moda) == 180, 'MODA 名单应为 180 人，实际 %d' % len(moda)
    assert len(ss2) == 19, 'MASS-SS2 应为 19 人，实际 %d' % len(ss2)

    inter = sorted(set(ss2) & set(moda))
    clean = sorted(set(ss2) - set(moda))

    print()
    print('MODA 受试者 %d 人 | MASS-SS2 %d 人' % (len(moda), len(ss2)))
    print('SS2 ∩ MODA = %d / %d' % (len(inter), len(ss2)))

    rows = []
    for s in ss2:
        rows.append(dict(subject=s,
                         in_moda='YES' if s in moda else 'no',
                         moda_channel=moda.get(s, ''),
                         has_dual='YES' if (dual and s in dual) else 'no'))

    if dual:
        d_in = sorted(dual & set(moda))
        d_out = sorted(dual - set(moda))
        print('双专家 %d 人：其中 %d 人在 MODA 内、%d 人干净'
              % (len(dual), len(d_in), len(d_out)))
        print('  干净的双专家受试者: %s' % d_out)
        print()
        print('★ 在 MASS 上评估 SUMO 时，可用双专家受试者仅 %d 人' % len(d_out))
        if len(d_out) < 5:
            print('  → n < 5，做不了推断统计，只能当个案并明写来源')

    # ── 派生结论的硬校验（防止后续报告手抄漂移）──
    assert len(inter) == 14, 'SS2∩MODA 应为 14，实际 %d' % len(inter)
    assert len(clean) == 5, 'SS2\\MODA 应为 5，实际 %d' % len(clean)

    p = os.path.join(RES, 'CHECK_MODA_与SS2重叠.csv')
    with open(p, 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=['subject', 'in_moda', 'moda_channel',
                                           'has_dual'])
        w.writeheader()
        w.writerows(rows)
    print()
    print('明细 -> %s' % p)
    print()
    print('不在 MODA 的 SS2 受试者（可安全用于四臂）: %s' % clean)


if __name__ == '__main__':
    main()