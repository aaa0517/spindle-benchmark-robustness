# -*- coding: utf-8 -*-
"""
插入 fig12/fig14 后重排第 5 章图号（一次性脚本）。

原状态：图 5-1..5-7 已有；fig11(密集梯度)=图5-8、fig13(三版本)=图5-9；
本轮补插 fig12(机制链) 于 5.13.2 之后，暂记为 图5-8 → 造成重号；
再补插 fig14(2x2多段) 于 5.13.5 之后，暂记为 图5-10。

目标顺序（按正文出现次序）：
  图 5-1..5-7    不变
  图 5-8   = fig12 机制链（5.13.2）
  图 5-9   = fig11 密集梯度（原 5-8）
  图 5-10  = fig14 2x2 多段（新增）
  图 5-11  = fig13 三版本对照（原 5-9）

注意：正文中已有「图 5-8(c)」这类引用（指密集梯度图），须一并跟随改到 5-9。
采用「临时占位 → 统一回填」两阶段，避免串行撞号。
"""
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
DOC = HERE.parent / "03_输出结果" / "04_论文正式稿" / "论文一_全文_v1.md"

txt = DOC.read_text(encoding="utf-8")
orig_len = len(txt)

# ---------- 第一阶段：把需要移动的旧编号换成唯一占位符 ----------
# 顺序很重要：先把旧 5-9（三版本）标走，再把旧 5-8（密集梯度）标走
assert txt.count("图 5-9") == 2, f"图 5-9 应恰为 2 处（图注+引用），实为 {txt.count('图 5-9')}"
txt = txt.replace("图 5-9", "@@FIG_OLD_5_9@@")

# 图 5-8 现有两处以上：一处是刚插入的 fig12（新），其余是 fig11（旧 5-8）
# 用图片路径精确定位，避免把 fig12 误标
n_fig11 = txt.count("figs/fig11_慢波密集梯度.png")
assert n_fig11 == 1, "fig11 引用应唯一"

i_fig11 = txt.find("figs/fig11_慢波密集梯度.png")
# 该行形如 ![图 5-8](figs/fig11_...)，把这一行的图号换成占位符
line_start = txt.rfind("\n", 0, i_fig11) + 1
line_end = txt.find("\n", i_fig11)
line = txt[line_start:line_end]
assert "图 5-8" in line, f"fig11 所在行未含 图 5-8：{line}"
txt = txt[:line_start] + line.replace("图 5-8", "@@FIG_OLD_5_8_PIC@@") + txt[line_end:]

# 该图的图注行（以 <p><em> 或 ** 开头，含「密集梯度」）
m = re.search(r"(?m)^.*?图 5-8　慢波密度的密集梯度.*$", txt)
assert m, "密集梯度的图注行未找到"
txt = txt[:m.start()] + m.group(0).replace("图 5-8", "@@FIG_OLD_5_8_CAP@@") + txt[m.end():]

# 正文中对密集梯度图的引用「图 5-8(c)」等
n_ref = len(re.findall(r"图 5-8(?![　])", txt))
print(f"正文中「图 5-8」残留引用 {n_ref} 处 → 一并归入旧 5-8")
txt = re.sub(r"图 5-8(?![　])", "@@FIG_OLD_5_8_REF@@", txt)

# ---------- 第二阶段：回填新编号 ----------
# 注意：占位符里已含「图」字的前后文，需连「图」一起替换
txt = txt.replace("图 @@FIG_OLD_5_8_PIC@@", "图 5-9")
txt = txt.replace("图 @@FIG_OLD_5_8_CAP@@", "图 5-9")
txt = txt.replace("图 @@FIG_OLD_5_8_REF@@", "图 5-9")
txt = txt.replace("图 @@FIG_OLD_5_9@@", "图 5-11")

# 刚插入的 fig12 保持 图 5-8；fig14 稍后插入为 图 5-10

DOC.write_text(txt, encoding="utf-8")
print(f"已写入：{DOC}")
print(f"字符数 {orig_len} → {len(txt)}")

# ---------- 校验 ----------
nums = sorted({int(x) for x in re.findall(r"图 5-(\d+)", txt)})
print(f"第 5 章图号现状：{nums}")
assert "@@" not in txt, "残留占位符"