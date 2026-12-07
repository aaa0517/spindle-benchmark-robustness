# -*- coding: utf-8 -*-
"""按正文首次引用顺序重排参考文献编号（GB/T 7714 顺序编码制）。
用法: python reorder_refs.py <论文md路径>
"""
import re, sys

path = sys.argv[1]
t = open(path, encoding='utf-8').read()

# ---- 分离文献表 ----
m = re.search(r'^# 参考文献\s*$', t, re.M)
assert m, '找不到 参考文献 标题'
head, refs_part = t[:m.end()], t[m.end():]

# ---- 解析文献表条目 ----
entries = {}   # old_no -> 行内容（去掉 [n] 前缀）
for mm in re.finditer(r'^\[(\d+)\]\s*(.*)$', refs_part, re.M):
    entries[int(mm.group(1))] = mm.group(2).rstrip()

# ---- 解析正文引用（body = head 去掉文献表前已含全部正文）----
body = head
token_re = re.compile(r'\[(\d+)(?:-(\d+))?(?:,(\d+)(?:-(\d+))?)*\]')
# 更通用: 找所有 [..] 引用 token
toks = []
for mm in re.finditer(r'\[([\d,\-]+)\]', body):
    s = mm.group(1)
    nums = []
    for part in s.split(','):
        part = part.strip()
        if '-' in part:
            a, b = part.split('-')
            nums.extend(range(int(a), int(b) + 1))
        elif part:
            nums.append(int(part))
    toks.append((mm.start(), mm.end(), mm.group(0), nums))

# 校验: 正文引用的编号都在文献表
missing = sorted({n for _, _, _, nums in toks for n in nums} - set(entries))
if missing:
    print('正文引用但文献表缺失:', missing); sys.exit(1)
unused = sorted(set(entries) - {n for _, _, _, nums in toks for n in nums})
if unused:
    print('文献表有但正文未引用(将删除):', unused)

# ---- 按首现顺序分配新编号 ----
order = []  # old_no 按首现顺序
for _, _, _, nums in toks:
    for n in nums:
        if n not in order:
            order.append(n)
for n in unused:
    order.append(n)  # 未引用的排最后（正常应为空）
newno = {old: i + 1 for i, old in enumerate(order)}
print('新旧映射:', {k: newno[k] for k in sorted(newno)})

# ---- 两阶段替换正文 ----
# 阶段1: 按位置倒序把每个 token 换成占位符 ⟦⟧（保留区间/组合结构）
new_body = body
for start, end, tok, nums in sorted(toks, key=lambda x: -x[0]):
    s = tok[1:-1]
    def rep(mo):
        part = mo.group(0)
        if '-' in part:
            a, b = part.split('-')
            return f'{newno[int(a)]}-{newno[int(b)]}'
        return str(newno[int(part)])
    s2 = re.sub(r'\d+(?:-\d+)?', rep, s)
    new_body = new_body[:start] + '\x01' + s2 + '\x02' + new_body[end:]
# 阶段2: 占位符还原为 [..]
new_body = re.sub(r'\x01([\d,\-]+)\x02', r'[\1]', new_body)

# ---- 重建文献表（按新编号顺序）----
lines = ['# 参考文献', '']
for old in order:
    lines.append(f'[{newno[old]}] {entries[old]}')
new_refs = '\n'.join(lines) + '\n'

out = new_body + new_refs
open(path, 'w', encoding='utf-8').write(out)
print('已重排并写回:', path)
