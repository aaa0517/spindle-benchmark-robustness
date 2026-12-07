# Figure and Table Plan (JBHI submission)

**实测版式**：IEEE 期刊双栏模板，Letter，版心 7.25″×9.25″，正文 10 pt Times。
**当前排出来 11 页**（Figure 6 张 + Table 5 个 + 正文 6,235 词 + 30 条参考文献）。JBHI 免费区间是 8–12 页，故尚有约 1 页余量。

## Figures（正文 6 张）

| EN | 内容 | 尺寸（in） | 来源 |
|---|---|---|---|
| Fig. 1 | Pooled F1 against expert annotation（n = 8，逐段分布 + P–R） | 7.25 × 2.2 通栏 | fig1_main_result.png |
| Fig. 2 | Two experts scoring the same excerpt（三处波形） | 7.25 × 2.2 通栏 | fig3_expert_disagreement.png |
| Fig. 3 | Error propagated from automated staging（三来源 F1 / ΔF1 / 可达率） | 7.25 × 2.2 通栏 | fig2_cascade.png |
| Fig. 4 | Why one F1 cannot carry the conclusion（构成 / P–R / 误报率） | 7.25 × 2.2 通栏 | fig4_f1_composition.png |
| Fig. 5 | Dose–response and dense gradient（去掉单段 8.2× 竖线） | 7.25 × 2.2 通栏 | fig5_dose_response.png |
| Fig. 6 | Dense gradient（阈值带 = 6 段 1.6–8.0×） | 7.25 × 2.2 通栏 | fig6_dense_gradient.png |
| Fig. 7 | Three versions and rank restoration | 7.25 × 2.2 通栏 | fig7_three_versions.png |

> 2026-12-04 图号按正文出现顺序重排；全部为英文重绘，无中文残留。阈值表述统一改为「段特异 1.6–8.0×（中位 4.0×）」，不再把单段 8.2× 写成普适阈值。

**移入 S1（原 Fig. 2 / Fig. 7，需出英文版）**

- 原 Fig. 2 逐段 F1 + 中位数 CI + Holm p 矩阵（中文图 3-2）→ 数字已由 Table III（逐段分布）与 S1 配对检验表承载，图仅重复呈现。
- 原 Fig. 7 三背景 2×2 析因（中文图 5-9）→ S1 已有对应表；结论在正文 V-D 文字中保留。

## Tables（正文 5 个，已写入）

| EN | 内容 | 来源 |
|---|---|---|
| Table I | The four compared pipelines | 表 2-2 |
| Table II | Training-set exposure across DREAMS / MASS / MODA | 表 2-4 |
| Table III | Pooled F1, excerpt-level distribution | 表 3-3 |
| Table IV | Same detections scored against vis1 and vis2 | 表 3-5 |
| Table V | NAP pooled F1 across four derivations | 表 3-6 |

**规划中但尚未写入正文、建议直接进 S1**：配对检验（表 3-4）、级联四问（表 4-1）、剂量-反应（表 5-5 系）、密集梯度拐点（表 5-10）、三版本对照（表 5-11）。正文靠文字与 6 张图承载，避免回到 13–14 页。

## 待办（投稿前必须完成）

1. **正文补图表引用**：目前全文没有 "Fig. N" / "Table N" 任何 callout，需在首次论述处插入（约 60–100 词，当前余量足以容纳）。
2. **Fig. 1 新绘**；其余 5 张从中文图重制为英文标注。
3. **S1 英文版**：把移出的 2 张图与 5 张表并入英文 Supplementary。
4. 图注已按 ≤50 词起草，见 `_build_ieee_docx.py` 中 `CAPTIONS`。
