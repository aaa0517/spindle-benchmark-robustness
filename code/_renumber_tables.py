# -*- coding: utf-8 -*-
"""
修正论文正式稿中的表号缺陷（一次性脚本，2026-11-06 终版）。

体检发现的编号问题：
  1. 第 1 章：表 1-0 排在 表 1-1 之前 → 改为 1-1(偏差总表) / 1-2(原 1-1)
  2. 第 2 章：表 2-4 重复（训练集接触表 / 生成器防自证规则）→ 后者改 2-5，其后 2-5→2-6
  3. 第 3 章：原序列 3-1, 3-0, 3-2..3-5, 3-7（缺 3-6）→ 重排为 3-1..3-7 连续
      3-0→3-2, 3-2→3-3, 3-3→3-4, 3-4→3-5, 3-5→3-6, 3-7→3-7(不变)
  4. 表 8-1 位于「数据、伦理与代码可用性声明」下、全文无第 8 章 → 改 表 D-1
  5. 交叉引用错误：第 233 行「主表（表 3-2）」实指主表 → 表 3-1

实现要点：用「一次性映射表 + 单遍正则替换」，避免串行替换的中间态撞号
（串行替换会让刚写入的编号被下一轮再次改走）。
"""
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
DOC = HERE.parent / "03_输出结果" / "04_论文正式稿" / "论文一_全文_v1.md"

txt = DOC.read_text(encoding="utf-8")
orig_len = len(txt)

# ========== 前置校验：确认原稿的真实序列 ==========
before = re.findall(r"表 (\d+-[0-9]+)", txt)
ch3_before = sorted({x for x in before if x.startswith("3-")})
print(f"第 3 章原序列：{ch3_before}")
assert "3-0" in ch3_before and "3-6" not in ch3_before, \
    f"假设不成立：原稿应有 3-0 且缺 3-6，实测 {ch3_before}"
assert txt.count("表 1-0") == 1 and txt.count("表 1-1") >= 1, "第 1 章假设不成立"
assert txt.count("表 8-1") == 1, "表 8-1 应恰为 1 处"

# ========== 一次性映射表（旧号 → 新号） ==========
# 注意：Chapter 1 是「互换」，必须同时映射，不能串行
MAPPING = {
    # 第 1 章
    "1-0": "1-1",   # 两类评价偏差总表 → 1-1
    "1-1": "1-2",   # 原 1-1 顺延为 1-2
    # 第 2 章
    "2-5": "2-6",   # 各臂假设区间覆盖表顺延
    # 第 3 章
    "3-0": "3-2",
    "3-2": "3-3",
    "3-3": "3-4",
    "3-4": "3-5",
    "3-5": "3-6",
    # 3-1 主表不变；3-7 NAP 表不变（补上原缺的 3-6 后自然连续）
    # 声明章节
    "8-1": "D-1",
}

# 2-4 的第三处（生成器防自证规则表）单独处理：必须在映射替换「之后」执行，
# 否则刚写入的 2-5 会被映射再次改走（2-5→2-6）。此处只记录目标位置，稍后处理。
i_first = txt.find("表 2-4")
i_second = txt.find("表 2-4", i_first + 1)
i_third = txt.find("表 2-4", i_second + 1)
assert i_first > 0 and i_second > 0 and i_third > 0, "表 2-4 应出现 3 次"
# 用一个不会被映射命中的临时占位符标记第三处
PLACEHOLDER = "@@TBL_2_5_PENDING@@"
txt = txt[:i_third] + PLACEHOLDER + txt[i_third + len("表 2-4"):]

# ========== 单遍正则替换 ==========
pat = re.compile(r"表 (\d+-[0-9]+)")
counts = {}


def _sub(m: re.Match) -> str:
    old = m.group(1)
    new = MAPPING.get(old, old)
    counts[(old, new)] = counts.get((old, new), 0) + 1
    return f"表 {new}"


txt = pat.sub(_sub, txt)

# 映射完成后，把占位符回填为 表 2-5
assert PLACEHOLDER in txt, "占位符丢失"
txt = txt.replace(PLACEHOLDER, "表 2-5")
print("  第 3 处 表 2-4 → 表 2-5（生成器防自证规则表，映射后回填）")

print("\n[替换统计]")
for (old, new), n in sorted(counts.items()):
    flag = "" if old == new else "  ← 改"
    print(f"  表 {old} → 表 {new}  ({n} 处){flag}")

# ========== 交叉引用修正：主表实为 表 3-1 ==========
old_ref = "| 主表（表 3-3）**相邻名次的最小 F1 差** |"
assert txt.count(old_ref) == 1, "「主表（表 3-3）」未唯一命中"
txt = txt.replace(old_ref, "| 主表（表 3-1）**相邻名次的最小 F1 差** |")
print("\n  交叉引用：「主表（表 3-3）」→「主表（表 3-1）」")

# ========== 校验 ==========
print("\n[校验]")
assert re.search(r"表 \d+-0(?![0-9])", txt) is None, "残留 0 号表"
assert re.search(r"表 8-[0-9]", txt) is None, "残留表 8-x"
assert txt.count("表 D-1") == 1, "表 D-1 应恰为 1 处"
assert txt.count("**表 2-4") == 1, "表 2-4 表标题应唯一"
assert txt.count("**表 2-5") == 1, "表 2-5 表标题应唯一"
assert txt.count("**表 2-6") == 1, "表 2-6 表标题应唯一"

for ch in ["1", "2", "3", "4", "5", "6"]:
    body = re.findall(rf"表 {ch}-(\d+)", txt)
    if not body:
        continue
    nums = sorted({int(x) for x in body})
    expect = list(range(1, max(nums) + 1))
    assert nums == expect, f"第 {ch} 章表号不连续：{nums}（应为 {expect}）"
    print(f"  第 {ch} 章表号连续：{nums}")

# 每张表的标题行数量应等于该章最大号（一表一标题）
for ch in ["1", "2", "3", "4", "5", "6"]:
    heads = re.findall(rf"\*\*表 {ch}-(\d+)", txt) + re.findall(rf"^表 {ch}-(\d+)", txt, re.M)
    nums = sorted({int(x) for x in heads})
    if nums:
        assert nums == list(range(1, max(nums) + 1)), f"第 {ch} 章表标题不连续：{nums}"
print("  各章表标题（加粗 + 裸标题行）均连续")

DOC.write_text(txt, encoding="utf-8")
print(f"\n已写入：{DOC}")
print(f"字符数 {orig_len} → {len(txt)}")