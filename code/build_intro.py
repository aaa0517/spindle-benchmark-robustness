# -*- coding: utf-8 -*-
"「」论文一「引言骨架」文档生成：Markdown 主稿 + 单文件 HTML。「」"
import json, os, html, re

ROOT = r"D:/1-学习（专业）/刘珊（论文，机器学习项目）/脑电分析/N2算法横评_文献集"
WORK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_运行日志")
items = json.load(open(os.path.join(WORK, "final.json"), encoding="utf-8"))
by = {it["doi"].lower(): it for it in items}

def cite(doi, short):
    it = by.get(doi.lower())
    if not it: return f"({short})"
    return f"({short}, {it['year']})"

def ref_html(doi):
    it = by.get(doi.lower())
    if not it: return ""
    return it

# ============ 引言骨架的五段结构 ============
SECTIONS = [
    dict(
        no="①", title="现象与意义：为什么必须测准 N2 期的微结构",
        goal="把读者的注意力从「睡眠很重要」快速收窄到「N2 期的纺锤/慢振荡必须被准确刻画」。",
        paras=[
            "**写作要点**：不要从「睡眠对健康很重要」这种大而无当的句子开头。直接从 N2 期是"
            "**唯一同时承载纺锤（spindle）与慢振荡（slow oscillation）两种关键微结构的期段**切入——"
            "这既是生理事实，也是你后续所有方法学讨论的立足点。"",
            "**要交代的三件事**：① 纺锤主要分布在 N2；② 纺锤与慢振荡/涟漪的耦合被广泛认为与"
            "记忆巩固相关（给 1–2 篇高被引机制文献做锚）；③ 因此「能不能准确检测、准确分期」"
            "**直接决定**了所有下游结论的可靠性——这是把「现象重要性」转化为「方法学必要性」的关键一步。"",
            "**可引文献**：De Gennaro & Ferrara 的纺锤总览（被引 946）、"
            "以及纺锤功能综述（被引 629）——这两篇是稳妥的背景引用，审稿人不会挑刺。"",
        ],
        refs=["10.1053/smrv.2002.0252", "10.1016/j.neubiorev.2010.12.003"],
        status="已获全文 / 摘要",
    ),
    dict(
        no="②", title="现状：算法已经很多，且各走各的路",
        goal="承认领域已有大量工作，但强调这些工作**彼此之间不可比**。",
        paras=[
            "**写作要点**：这一段要先「扬」后「抑」。先承认自动分期与事件检测已经取得长足进展"
            "（可举 2–3 个代表：AttnSleep、SleepTransformer、SpindleNet 等），"
            "再指出它们**各自优化自己的目标**，没有共同的衡量尺子。"",
            "**必须点出的差异维度**：数据集不同（Sleep-EDF / MASS / SHHS / 自建）·"
            "分期口径不同（R&K vs AASM）· 评价指标不同（accuracy / F1 / κ / 事件级 F1）·"
            "**参数设置自由度大**（纺锤检测普遍有 3–5 个自由参数）。"",
            "**写作技巧**：这一段每提一个算法，紧跟着提它在什么数据、用什么指标、"
            "参数怎么定的——**让「不可比」这件事从罗列中自己浮现出来**，而不是你直接断言。"",
        ],
        refs=["10.1109/tnsre.2021.3076234", "10.1109/tbme.2022.3147187",
              "10.1088/1741-2552/ab0933", "10.1016/j.artmed.2007.04.003"],
        status="摘要 / 全文",
    ),
    dict(
        no="③", title="缺口：有人指出过这个问题，但没人解决",
        goal="**这是全篇最关键的一段**——证明这不是你无中生有，而是已被领域点名、却悬而未决的问题。",
        paras=[
            "**核心论据（已找到，务必原样引用）**："
            "Frontiers in Systems Neuroscience 2026 那篇共识法涟漪检测论文，摘要中明确写着"
            "「**Despite the relevance of SWRs, no standardized criterion for their automatic "
            "detection has been established.**」（尽管 SWR 极为重要，其自动检测**尚无标准化判据**）。"",
            "**另一条平行论据**：Spindler（J Neural Eng 2018）指出，**大多数现有方法通过"
            "「优化与专家标签的一致度」来选参数**，作者主张应改以**「参数稳定性」**为准——"
            "这等于承认了「当前参数选择缺乏客观依据」这一事实。"",
            "**写法建议**：把这两条并列写出，形成「**问题被两篇独立的、方法学定位不同的论文"
            "分别指出过**「的态势，冲击力远大于只引一篇。然后一句转折："
            "「**然而，据我们所知，尚无研究系统性地建立这样一套横评框架**」——这就是你的缺口声明。"",
            "**审稿人一定会问**：「你说没人做，那这 27 篇里有没有做过类似比较的？」"
            "→ 准备答案：做过「两三个方法的小规模比较」（如编号 21、24 那类），"
            "但**没有跨方法家族、跨数据集、跨评价指标的系统横评**。这个区分必须在文中说清。"",
        ],
        refs=["10.3389/fnsys.2026.1822457", "10.1088/1741-2552/aadc1c",
              "10.3389/fnhum.2015.00052", "10.1109/tnsre.2020.2964597"],
        status="★ 已有全文或摘要",
    ),
    dict(
        no="④", title="深层原因：绝对精度被「人类天花板」锁死",
        goal="解释**为什么单纯追求更高 accuracy 是死路**，从而论证必须换一套衡量框架。",
        paras=[
            "**核心论据（已找到，务必原样引用）**：SLEEP 2020 那篇 Expert-level 自动分期论文，"
            "摘要中写明「**Performance on all datasets was comparable to the inter-rater "
            "agreement of human sleep staging experts (Cohen's kappa ~ 0.75 ± 0.11)**」"
            "——算法性能已经**追平人类专家之间的一致性**。"",
            "**由此推出的关键结论**：既然「标准答案」本身就带着不确定性（专家之间 κ 只有 0.75），"
            "那么**算法再准也超不过标注本身的可靠性**。→ **继续优化 accuracy 的边际收益极低**。"",
            "**补充论据（来自你已有的睡眠微结构学习指南）**：专家一致性分期限差异极大——"
            "整体 κ 0.7–0.8，但 **N1 只有 0.3–0.5**，N3/REM 最高约 0.8。"
            "→ 这解释了为什么「逐帧准确率」这个指标本身就不稳。"",
            "**转折句**：既然绝对精度有上限，那么**真正有价值的问题就变成了"
            "「不同方法之间的差异从何而来、这种差异是否稳健」**——这直接引出你的研究目标。"",
        ],
        refs=["10.1093/sleep/zsaa112", "10.1109/tcbb.2019.2912955"],
        status="★ 摘要（全文待获取）",
    ),
    dict(
        no="⑤", title="本研究：建立横评框架（研究目标与贡献）",
        goal="承接上文，把"缺口 + 天花板"转化为**一个具体、可执行的研究设计**。",
        paras=[
            "**研究目标（建议表述）**："
            "系统性地比较 N2 期（及相关微结构事件）**主流检测/分期算法在统一框架下的表现**，"
            "并**量化「方法选择」与「参数选择」分别对结论的影响有多大**。"",
            "**三条可落地的比较主线**（这三条就是你此前立项逻辑里的内容，直接搬过来）："
            "① **口径敏感性**——换分期口径（R&K 的 III+IV 合并 ↔ AASM 的 N3）结论是否翻转；"
            "② **参数稳健性**——扰动检测算法的 3–5 个自由参数，看指标稳不稳；"
            "③ **评价体系升级**——不止报逐帧 accuracy，统一加 **Bland–Altman（区分系统偏差与随机误差）"
            "+ 每期总时长误差（分钟）+ Cohen's κ** 三件套。"",
            "**贡献声明（Contribution）的写法**："
            "① 提出一套可复用的横评协议；"
            "② 给出跨方法家族、跨数据集的实证比较结果；"
            "③ 量化「参数自由度」对结论稳定性的影响，为领域提供参数选择建议。"",
            "**⚠️ 这里必须先做决定的两件事**："
            "**(a) 用哪些公开数据集**——Sleep-EDF / MASS / SHHS / CAP Sleep 的标注口径差异需先摸清；"
            "**(b) 横评对象锁定哪几个算法**——建议每个「家族」各取代表（如分期：CSP 类 vs CNN 类 vs "
            "Transformer 类；事件检测：阈值法 vs 机器学习 vs 深度学习），不必全收。"",
        ],
        refs=["10.1088/1741-2552/aadc1c", "10.3389/fnsys.2026.1822457"],
        status="待定稿",
    ),
]

# ================= Markdown 主稿 =================
md = ["# 论文一 · 引言骨架（研究框架草案）", "",
      "> 主题：**N2 期（及相关微结构）检测/分期算法的统一横评框架**"",
      "> 收录文献：`脑电分析/N2算法横评_文献集/` 共 27 篇 ｜ 生成日期：2026-09-28"",
      "> ⚠️ 本文是**骨架**：给出每段该写什么、用什么论据、引哪几篇。**不是成稿**。「, 」"",
      "---", ""]

for s in SECTIONS:
    md += [f"## {s['no']} {s['title']}", "",
           f"**这一段的任务**：{s['goal']}", ""]
    for p in s["paras"]:
        md += [p, ""]
    md += ["**本节引用**："]
    for d in s["refs"]:
        it = by.get(d.lower())
        if it:
            md += [f"- [{it['year']}] *{it['title']}* — {it['journal']} (IF {it.get('if_jcr')}), DOI: {it['doi']}"]
        else:
            md += [f"- DOI: {d}"]
    md += ["", "---", ""]

md += ["## 附录：27 篇文献按用途速查", "", "| # | 分组 | 题目 | 年份 | IF | 全文 |", "|---|---|---|---|---|---|"]
for n, it in enumerate(sorted(items, key=lambda x: (x["cat"], x["year"] or 0)), 1):
    md += [f"| {n} | {it['cat'].split('_')[1]} | {it['title'][:70]} | {it['year']} | "
           f"{it.get('if_jcr') or '—'} | {'✅' if it.get('pdf_status')=='有' else '❌'} |"]
md += ["", "---", "",
       "## 写作提示（给你的四条）「, 」"",
       "1. **不要先写摘要，最后写**。摘要必须等全文结论出来才能写准。"",
       "2. **引言里出现的每一个「没人做过」的断言，都必须配一篇文献说「有人提过」**——这是方法学论文的立身之本。"",
       "3. **数字要标来源**。本文里所有 κ 值、准确率都来自具体论文摘要，写正文时把出处标到句末。"",
       "4. **先定数据集，再定算法**。因为"用哪个数据集"会决定"哪些算法能跑"（标注口径、通道数、采样率都可能不兼容）。", ""]

md_path = os.path.join(ROOT, "论文一_引言骨架.md")
open(md_path, "w", encoding="utf-8").write("\n".join(md))
print("已生成:", md_path)

# ================= 单文件 HTML =================
def refcard(d):
    it = by.get(d.lower())
    if not it: return ""
    ok = it.get("pdf_status") == "有"
    return f"""
      <div class="ref">
        <div class="rt">{html.escape(it['title'])}</div>
        <div class="rm">{html.escape(str(it['journal']))} · {it['year']} · IF {it.get('if_jcr') or '—'}
          · 被引 {it.get('cites')} · <span class="{'yes' if ok else 'no'}">{'✅ 已有全文' if ok else '❌ 待获取'}</span></div>
        <div class="rd">DOI: {html.escape(it['doi'])}</div>
      </div>"""

def sec_html(s):
    paras = "".join(f"<p>{p}</p>" for p in s["paras"])
    refs = "".join(refcard(d) for d in s["refs"])
    return f"""
    <section class="sec">
      <div class="sh"><span class="no">{s['no']}</span><h2>{html.escape(s['title'])}</h2></div>
      <div class="goal"><b>这一段的任务：</b>{html.escape(s['goal'])}</div>
      <div class="body">{paras}</div>
      <div class="refs"><div class="rl">本节引用</div>{refs}</div>
    </section>"""

secs = "".join(sec_html(s) for s in SECTIONS)

rows = "".join(
    f"<tr><td>{n}</td><td>{html.escape(it['cat'].split('_')[1])}</td>"
    f"<td>{html.escape(it['title'])}</td><td>{it['year']}</td>"
    f"<td>{it.get('if_jcr') or '—'}</td><td>{'✅' if it.get('pdf_status')=='有' else '❌'}</td></tr>"
    for n, it in enumerate(sorted(items, key=lambda x: (x["cat"], x["year"] or 0)), 1))

HTML = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>论文一 · 引言骨架</title>
<style>
:root{{--bg:#f7f8fa;--card:#fff;--bd:#e3e6ea;--tx:#1c1f23;--mut:#6b7280;
--blue:#185fa5;--teal:#0f6e56;--amber:#854f0b;--red:#a32d2d;--pur:#534ab7;}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--tx);
font:15px/1.8 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}}
.wrap{{max-width:1080px;margin:0 auto;padding:36px 24px 80px}}
h1{{font-size:27px;margin:0 0 10px}}
.sub{{color:var(--mut);font-size:14px;margin-bottom:8px}}
.warn{{background:#fdf6e9;border:1px solid #f0e0c0;border-left:4px solid var(--amber);
border-radius:9px;padding:13px 17px;font-size:13.6px;margin:20px 0 30px}}
.sec{{background:var(--card);border:1px solid var(--bd);border-radius:12px;
padding:22px 25px;margin-bottom:20px}}
.sh{{display:flex;align-items:center;gap:11px;margin-bottom:12px;
padding-bottom:12px;border-bottom:2px solid #eef2f7}}
.sh .no{{background:var(--blue);color:#fff;font-weight:700;font-size:15px;
width:32px;height:32px;border-radius:9px;display:flex;align-items:center;justify-content:center;flex:none}}
.sh h2{{font-size:17.5px;margin:0;line-height:1.5}}
.goal{{background:#eef5fb;border-radius:8px;padding:10px 15px;font-size:13.8px;
color:#1a4f7a;margin-bottom:15px}}
.body p{{margin:0 0 12px;font-size:14.5px}}
.refs{{margin-top:18px;padding-top:14px;border-top:1px dashed var(--bd)}}
.rl{{font-size:12.5px;color:var(--mut);margin-bottom:9px;letter-spacing:.04em}}
.ref{{background:#fafbfc;border:1px solid #eef0f3;border-radius:9px;
padding:11px 14px;margin-bottom:8px}}
.rt{{font-size:13.8px;font-weight:600;line-height:1.55;margin-bottom:4px}}
.rm{{font-size:12.3px;color:var(--mut)}}
.rd{{font-size:11.5px;color:#9aa3ad;margin-top:3px;word-break:break-all}}
.yes{{color:var(--teal);font-weight:600}} .no{{color:var(--red);font-weight:600}}
h2.big{{font-size:19px;margin:36px 0 15px;padding-left:11px;border-left:4px solid var(--teal)}}
table{{width:100%;border-collapse:collapse;background:var(--card);
border:1px solid var(--bd);border-radius:10px;overflow:hidden;font-size:13.2px}}
th{{background:#eef2f7;text-align:left;padding:9px 11px;font-size:12.8px}}
td{{padding:8px 11px;border-top:1px solid var(--bd);vertical-align:top;line-height:1.55}}
.tips{{background:#fff;border:1px solid var(--bd);border-left:4px solid var(--pur);
border-radius:9px;padding:16px 20px;font-size:14px}}
.tips li{{margin-bottom:9px}}
</style></head><body><div class="wrap">

<h1>论文一 · 引言骨架</h1>
<div class="sub">主题：N2 期（及相关微结构）检测 / 分期算法的<strong>统一横评框架</strong></div>
<div class="sub">文献集：<code>脑电分析/N2算法横评_文献集/</code> 共 27 篇 ｜ 生成 2026-09-28</div>

<div class="warn">
<b>⚠️ 这是骨架，不是成稿。</b>它告诉你<strong>每一段该干什么、用什么论据、引哪几篇</strong>。
成稿需要你确认两件事后才能动笔：<strong>①用哪些公开数据集 ②横评对象锁定哪几个算法</strong>。
</div>

{secs}

<h2 class="big">附录 · 27 篇文献速查</h2>
<table><thead><tr><th>#</th><th>分组</th><th>题目</th><th>年</th><th>IF</th><th>全文</th></tr></thead>
<tbody>{rows}</tbody></table>

<h2 class="big">写作提示</h2>
<div class="tips"><ol>
<li><b>不要先写摘要，最后写。</b>摘要必须等全文结论出来才能写准。</li>
<li><b>引言里每一个"没人做过"的断言，都要配一篇文献说"有人提过"</b>——这是方法学论文的立身之本。</li>
<li><b>数字要标来源。</b>本文所有 κ 值、准确率都来自具体论文摘要，写正文时标到句末。</li>
<li><b>先定数据集，再定算法。</b>因为"用哪个数据集"会决定"哪些算法能跑"——标注口径、通道数、采样率都可能不兼容。</li>
</ol></div>

</div></body></html>"""

hp = os.path.join(ROOT, "论文一_引言骨架.html")
open(hp, "w", encoding="utf-8").write(HTML)
print("已生成:", hp)
