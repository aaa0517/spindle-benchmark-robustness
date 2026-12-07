# -*- coding: utf-8 -*-
"""为 DREAMS 已解压数据生成完整性清单（SHA256 + 体积 + 结构摘要）。

为什么要做这件事：
  分层归档里，A 层（永久）不是「再存一份副本」，而是「能证明我用的到底是哪一版数据」。
  对 DREAMS 而言，解压出来的 EDF 就是官方原件本身（bsdtar 逐字节还原），
  所以真正需要永久保存的是**清单**：每个文件的 SHA256 + 字节数 + 下载来源，
  几百 KB，却能在若干年后证明数据未被改动、也能在换机器时校验重下的副本。

输出：
  archive/manifest_dreams.json   —— 结构化清单（供脚本读）
  archive/manifest_dreams.txt    —— 人可读，形如 sha256  <TAB>  size  <TAB>  path
"""

import hashlib
import io
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.normpath(os.path.join(HERE, '..'))
DREAMS = os.path.join(BASE, '01_数据集', 'dreams')
ARCHIVE = os.path.join(BASE, '03_输出结果', '02_完整性清单')
OUT_J = os.path.join(ARCHIVE, 'manifest_dreams.json')
OUT_T = os.path.join(ARCHIVE, 'manifest_dreams.txt')

# 下载来源（写进清单，便于日后追溯）
SOURCE = {
    'portal': 'DREAMS Sleep Database (Kemp / Van Someren / Roessen / Van Dijk)',
    'files': {
        'DatabaseSubjects.rar': 1095949755,
        'DatabasePatients.rar': 1662269001,
        'DatabaseSpindles.rar': 47193215,
        'DatabaseKcomplexes.rar': 46387323,
        'DatabaseArtifacts.rar': 51133321,
    },
    'license': 'CC BY-NC-ND（ND 限制演绎作品再分发）',
}

CHUNK = 4 * 1024 * 1024


def sha256(p, tries=4):
    """读文件算 SHA256。Windows 下刚解压完的文件可能被杀软临时占用，
    会抛 PermissionError —— 这属于瞬时状态，退避重试即可，不要当成数据损坏。"""
    for i in range(tries):
        try:
            h = hashlib.sha256()
            with open(p, 'rb') as f:
                while True:
                    b = f.read(CHUNK)
                    if not b:
                        break
                    h.update(b)
            return h.hexdigest()
        except PermissionError:
            if i == tries - 1:
                raise
            time.sleep(1.5 * (i + 1))


def kind_of(name):
    l = name.lower()
    if l.endswith('.edf'):
        return 'edf'
    if l.startswith('hypnogram') or 'hypnogram' in l:
        return 'hypnogram'
    if l.startswith('visual_scoring'):
        return 'expert_scoring'
    if l.startswith('automatic_detection'):
        return 'auto_detection'
    if l.endswith('.txt'):
        return 'txt'
    return 'other'


def main():
    if not os.path.isdir(DREAMS):
        print('未找到 DREAMS 目录：%s' % DREAMS)
        return 1

    os.makedirs(ARCHIVE, exist_ok=True)

    recs = []
    failed = []
    t0 = time.time()
    n = 0
    total = 0
    for root, dirs, files in os.walk(DREAMS):
        dirs[:] = [d for d in dirs if d not in ('.', '..')]
        for f in sorted(files):
            p = os.path.join(root, f)
            # 跳过 rar / part —— 属于 C 层（可清理），不进永久清单
            if f.lower().endswith(('.rar', '.part', '.tmp')):
                continue
            rel = os.path.relpath(p, DREAMS).replace('\\', '/')
            try:
                sz = os.path.getsize(p)
                dg = sha256(p)
            except OSError as e:
                # 清单漏文件比报错更危险（后续清理要靠它做依据），故记为失败
                print('  ✘ 读取失败 %s : %s' % (rel, e))
                failed.append((rel, str(e)))
                continue
            recs.append({
                'path': rel,
                'bytes': sz,
                'sha256': dg,
                'kind': kind_of(f),
            })
            total += sz
            n += 1
            if n % 25 == 0:
                print('  已处理 %d 个文件，累计 %.2f GB' % (n, total / 1073741824.0))

    # 按数据集分组统计（路径形如 extracted/subjects/xxx.edf → 取 subjects）
    grp = {}
    for r in recs:
        parts = r['path'].split('/')
        top = parts[1] if len(parts) > 2 and parts[0] == 'extracted' else parts[0]
        g = grp.setdefault(top, {'files': 0, 'bytes': 0,
                                 'edf': 0, 'txt': 0})
        g['files'] += 1
        g['bytes'] += r['bytes']
        if r['kind'] == 'edf':
            g['edf'] += 1
        elif r['kind'] != 'other':
            g['txt'] += 1

    doc = {
        'generated': time.strftime('%Y-%m-%d %H:%M:%S'),
        'root': DREAMS,
        'source': SOURCE,
        'n_files': len(recs),
        'total_bytes': total,
        'n_failed': len(failed),
        'failed': failed,
        'groups': grp,
        'files': recs,
    }

    with io.open(OUT_J, 'w', encoding='utf-8') as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1)

    with io.open(OUT_T, 'w', encoding='utf-8') as fh:
        fh.write('# DREAMS 完整性清单  生成 %s\n' % doc['generated'])
        fh.write('# 来源：%s\n' % SOURCE['portal'])
        fh.write('# 许可：%s\n' % SOURCE['license'])
        fh.write('# 共 %d 个文件，合计 %.2f GB\n' % (len(recs), total / 1073741824.0))
        fh.write('# sha256<TAB>bytes<TAB>path\n')
        for r in recs:
            fh.write('%s\t%d\t%s\n' % (r['sha256'], r['bytes'], r['path']))

    print('')
    print('清单已写出：')
    print('  %s  (%.1f KB)' % (OUT_J, os.path.getsize(OUT_J) / 1024.0))
    print('  %s  (%.1f KB)' % (OUT_T, os.path.getsize(OUT_T) / 1024.0))
    print('')
    print('%-12s %6s %6s %6s %12s' % ('数据集', '文件', 'EDF', '文本', '体积'))
    for k in sorted(grp):
        g = grp[k]
        print('%-12s %6d %6d %6d %9.2f GB'
              % (k, g['files'], g['edf'], g['txt'], g['bytes'] / 1073741824.0))
    print('')
    print('合计 %d 个文件，%.2f GB，耗时 %.1f s'
          % (len(recs), total / 1073741824.0, time.time() - t0))
    if failed:
        print('')
        print('!! 有 %d 个文件未能入清单，清单不完整，请勿据此清理原始包：' % len(failed))
        for rel, err in failed:
            print('   - %s : %s' % (rel, err))
        return 2
    print('清单完整，可用于归档与后续校验。')
    return 0


if __name__ == '__main__':
    sys.exit(main())
