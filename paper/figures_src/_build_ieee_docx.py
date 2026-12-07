# -*- coding: utf-8 -*-
"""
把英文稿按 IEEE 期刊（JBHI 所用 Transactions 模板）版式排成 docx，用于真实页数测量。
版式：Letter 8.5x11；上下边距 0.75/1.0 in，左右 0.625 in -> 版心 7.25 x 9.25 in
     双栏（栏宽 3.5 in，间距 0.25 in）；正文 10 pt Times 两端对齐首行缩进 0.2 in
     标题 24 pt；作者 11 pt；摘要 9 pt 加粗；章节标题 10 pt 小型大写居中；
     参考文献 8 pt 悬挂缩进；表 8 pt。
用法：python _build_ieee_docx.py [--figs] [--out 文件名.docx]
"""
import io, os, re, sys

import numpy as np
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

HERE = os.path.dirname(os.path.abspath(__file__))
EN_DIR = os.path.join(HERE, '..', '03_输出结果', '04_论文正式稿', '_英译', 'v2_20261202')
EN_DIR = os.path.abspath(EN_DIR)
FILES = ['01_front_intro.md', '02_methods.md', '03_results_ab.md',
         '04_results_c.md', '05_discussion_conclusion.md', '06_references.md']

FONT = 'Times New Roman'
TEXT_W = 7.25   # inch
COL_W = 3.5

# 正文 6 图（Fig 2 逐段分布+Holm 矩阵、Fig 7 2x2 析因移入 S1，其数据由 Table 3/5 与 S1 表承载）
FIG_AFTER = {
    '### A. Main result and its statistical support': [1],
    '### D. Replacing the annotator': [2],
    '### B. Four questions, four answers': [3],
    '### C. What the initial version showed, and why it could not be believed': [4],
    '### D. Four validity tests': [5],
    '### G. Two dimensions that real-data benchmarking cannot reach': [7],
}

# 图插在某个正文段首的段落之前（双栏 IEEE 里比插在小标题后更不容易被切）
FIG_BEFORE_PARA = {
    'Dense gradient (Fig. 5).': [6],
}

CAPTIONS = {
    1: 'Fig. 1. Pooled F1 against expert annotation on eight DREAMS excerpts. (a) Boxes show the excerpt-level distribution (n = 8), dots the individual excerpts, and the number above each box the pooled F1 quoted in the text; pooled and excerpt-level averaging differ and are not interchangeable. (b) Per-excerpt precision-recall positions with iso-F1 contours.',
    2: 'Fig. 2. Two experts scoring the same excerpt (CZ-A1). (a) Unambiguous region: both mark the same two events, onsets within 0.06 and 0.15 s. (b) Dense region: expert 1 marks six events, expert 2 accepts two. (c) Borderline region: a 12 Hz burst counted as spindle by one expert only.',
    3: 'Fig. 3. Error propagated from automated staging. (a) F1 of the same detectors under technician and two automated staging sources. (b) Change relative to the unrestricted floor; negative values mean staging made the detector worse. (c) Measured F1 against the attainability ceiling F1max = 2f/(1+f). The ceiling is lowered by the admitted mask, so the loss is not evidence of degraded detection.',
    4: 'Fig. 4. Why a single F1 cannot carry the conclusion. Panels (a)-(b): real-data arm (DREAMS vis1, Table IV condition); the initial controlled arm discussed in V-C is shown in Fig. 7. (a) Hits, false alarms and misses by pipeline. (b) Precision-recall positions; YASA reaches precision 1.000 by reporting almost nothing. (c) Background-only false-positive rate across seven segments (box = interquartile range, line = median, dots = segments, label = mean), separating pipelines by two orders of magnitude that F1 alone conceals.',
    5: 'Fig. 5. Dose-response and dense gradient. (a) Adding slow oscillations collapses F1 for YASA and SUMO while Spindler F1 barely moves even though it loses 30% of true spindles, a composition change hidden by F1. (b) Extending the density axis shows three distinct response shapes rather than a common decline; the ranking reversal is analysed in Fig. 6.',
    6: 'Fig. 6. Dense gradient. (a) F1 versus injected density. (b) Change relative to each pipeline’s own no-slow-wave baseline; the green band marks the real N2 density range and the grey band the +/-0.02 tolerance. (c) Background-only false-positive rate. (d) Rank migration. The red band spans the reversal threshold measured on six spindle-free background segments (1.6-8.0x) and the orange markers give the crossing obtained with the expert reference (0.3x pooled over eight excerpts, 4.8x on the two C3-A1 excerpts); the threshold is therefore segment-dependent rather than a single value. Both multipliers are anchored to their own no-slow-wave baseline (red band: spindle-free backgrounds; orange: excerpts retaining real spindles) and are comparable within, not across, their references.',
    7: 'Fig. 7. Three versions of the controlled arm. The initial version displaced SUMO to third; the physiological version restores it to first, and its rank column coincides with the real-data arm position by position.',
}

FIG_AREAS = {1: 16.0, 2: 16.0, 3: 16.0, 4: 6.8, 5: 6.8, 6: 16.0, 7: 16.0}

# 真图文件（--realfigs 模式）；全部为英文重绘图
FIG_FILES = {
    1: 'fig1_main_result.png',
    2: 'fig2_expert_disagreement.png',
    3: 'fig2_cascade.png',
    4: 'fig4_f1_composition.png',
    5: 'fig5_dose_response.png',
    6: 'fig6_dense_gradient.png',
    7: 'fig7_three_versions.png',
}
REAL_FIGS = False  # 由命令行 --realfigs 置位


# ---------- 低层工具 ----------
def set_cols(sect, num, space_twips=360):
    sectPr = sect._sectPr
    cols = sectPr.find(qn('w:cols'))
    if cols is None:
        cols = OxmlElement('w:cols')
        sectPr.append(cols)
    cols.set(qn('w:num'), str(num))
    cols.set(qn('w:space'), str(space_twips))


def setup_page(sect):
    sect.page_width = Inches(8.5)
    sect.page_height = Inches(11)
    sect.top_margin = Inches(0.75)
    sect.bottom_margin = Inches(1.0)
    sect.left_margin = Inches(0.625)
    sect.right_margin = Inches(0.625)
    sect.header_distance = Inches(0.5)
    sect.footer_distance = Inches(0.5)


def para(doc, text='', size=10, bold=False, italic=False, align='just',
         indent=0.0, before=0, after=0, smallcaps=False, space_exact=None):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = Pt(space_exact) if space_exact else 1.0
    pf.first_line_indent = Inches(indent)
    pf.left_indent = Inches(0)
    pf.alignment = {'just': WD_ALIGN_PARAGRAPH.JUSTIFY,
                    'center': WD_ALIGN_PARAGRAPH.CENTER,
                    'left': WD_ALIGN_PARAGRAPH.LEFT}[align]
    if text:
        add_runs(p, text, size, bold, italic, smallcaps)
    return p


def add_runs(p, text, size=10, bold=False, italic=False, smallcaps=False):
    """支持 **bold**、*italic* 与 `code` 内联标记。

    ⚠️ 单星号斜体必须单独处理：原实现只认 `**bold**`，导致 34 个段落里的
       `*Dimension 1 ...*` 以原始星号印在 PDF 上（2026-12-04 发现）。
       顺序上先切 `**...**`，再在每个片段内切 `*...*`，避免把加粗标记拆开。
    """
    text = text.replace('`', '')
    for seg in re.split(r'(\*\*[^*]+\*\*)', text):
        if not seg:
            continue
        if seg.startswith('**') and seg.endswith('**'):
            r = p.add_run(seg[2:-2])
            r.font.name = FONT
            r.font.size = Pt(size)
            r.font.bold = True
            r.font.italic = italic
            r.font.small_caps = smallcaps
            continue
        for sub in re.split(r'(\*[^*]+\*)', seg):
            if not sub:
                continue
            it = italic
            ss = sub
            if len(sub) > 2 and sub.startswith('*') and sub.endswith('*'):
                ss = sub[1:-1]
                it = True
            r = p.add_run(ss)
            r.font.name = FONT
            r.font.size = Pt(size)
            r.font.bold = bold
            r.font.italic = it
            r.font.small_caps = smallcaps
        r._element.rPr.rFonts.set(qn('w:eastAsia'), FONT)


ROMAN = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X']


def style_table(doc, rows, caption):
    """8 pt 表格，题注在表上方（IEEE 风格 TABLE N）。"""
    if caption:
        para(doc, caption, size=8, smallcaps=True, align='center', before=6, after=3)
    ncol = max(len(r) for r in rows)
    t = doc.add_table(rows=len(rows), cols=ncol)
    t.style = 'Table Grid'
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = True
    # IEEE 表格内边距很窄，收紧以免行数被撑高
    tblPr = t._tbl.tblPr
    mar = OxmlElement('w:tblCellMar')
    for side in ('left', 'right'):
        el = OxmlElement('w:%s' % side)
        el.set(qn('w:w'), '40')
        el.set(qn('w:type'), 'dxa')
        mar.append(el)
    tblPr.append(mar)
    for i, r in enumerate(rows):
        for j in range(ncol):
            cell = t.cell(i, j)
            cell.text = ''
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            txt = r[j] if j < len(r) else ''
            txt = re.sub(r'\*\*', '', txt)
            run = p.add_run(txt)
            run.font.name = FONT
            run.font.size = Pt(8)
            run.font.bold = (i == 0)
            run._element.rPr.rFonts.set(qn('w:eastAsia'), FONT)
    return t


def fig_placeholder(doc, no, caption, area_in2):
    """放图：--realfigs 用真图等比缩放（列宽 3.4 in，限高 3.2 in）；
    否则用面积等效占位图。两种模式都保留图注。"""
    from PIL import Image
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.0
    if REAL_FIGS:
        png = os.path.join(EN_DIR, 'figs_en', FIG_FILES[no])
        if not os.path.exists(png):
            raise FileNotFoundError(png)
        iw, ih = Image.open(png).size
        w = 3.4
        h = w * ih / iw
        # 高校正高图（>2.2 in）改走切条分块：整块图放不进本栏剩余空间时会整块
        # 跳到下一栏顶部，本栏底部留下大段空白（Fig. 2 曾造成 ~250 pt 空栏）。
        # fig_placeholders 内部对 ≤2.2 in 的图会回落到本函数，不会递归。
        if h > 2.2:
            fig_placeholders(doc, no, caption, area_in2)
            return
        if h > 3.2:            # 限高，防溢出栏宽
            h = 3.2
            w = h * iw / ih
        p.add_run().add_picture(png, width=Inches(w), height=Inches(h))
    else:
        h = min(area_in2 / 3.4, 8.6)
        ph = os.path.join(HERE, '_figph_%d.png' % no)
        if not os.path.exists(ph):
            make_ph_png(ph, 3.4, h, 'Fig. %d' % no)
        p.add_run().add_picture(ph, width=Inches(3.4))
    para(doc, caption, size=8, align='just', after=6)


def make_ph_png(path, w, h, label):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(w, h), dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    ax.add_patch(plt.Rectangle((0.01, 0.01), 0.98, 0.98, fill=False,
                               edgecolor='#888888', lw=1.0, ls='--'))
    ax.text(0.5, 0.5, label + '\n(figure placeholder)', ha='center', va='center',
            fontsize=10, color='#666666')
    fig.savefig(path)
    plt.close(fig)


def fig_placeholders(doc, no, caption, area_in2, n_slice=2):
    """把一张图切成 n 段竖条顺序插入，每段各自独立成块。

    单段大图（4 in 高）在双栏 IEEE 版式里会超出栏底余量，Word 会先硬切一刀，
    下半截跑到下一栏顶部成为没有图注的残块（Fig. 5 曾出现）。切成两段后每段
    ≤2.2 in，单块口径放得下，不再被切断。
    """
    from PIL import Image
    png = os.path.join(EN_DIR, 'figs_en', FIG_FILES[no])
    if not os.path.exists(png):
        raise FileNotFoundError(png)
    im = Image.open(png)
    iw, ih = im.size
    full_w = 3.4
    full_h = full_w * ih / iw
    if full_h <= 2.2:
        fig_placeholder(doc, no, caption, area_in2)
        return
    parts = max(2, int(np.ceil(full_h / 2.2)))
    tmp = os.path.join(HERE, '_split_%d' % no)
    os.makedirs(tmp, exist_ok=True)
    step = int(np.ceil(ih / parts))
    segs = []
    for k in range(parts):
        top = k * step
        bot = min(ih, top + step)
        if bot - top < 8:
            continue
        sp = os.path.join(tmp, 's%d.png' % k)
        # 段间留 6 px 重叠，避免面板标题被切掉
        lo = max(0, top - (3 if k else 0))
        im.crop((0, lo, iw, bot)).save(sp)
        segs.append(sp)
    for k, sp in enumerate(segs):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(3 if k == 0 else 1)
        p.paragraph_format.space_after = Pt(1 if k < len(segs) - 1 else 2)
        p.paragraph_format.line_spacing = 1.0
        p.add_run().add_picture(sp, width=Inches(full_w))
    # 图注必须与最后一个图条同段：单独成段时 Word 与图条之间会出现分栏点
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.keep_with_next = False
    p.paragraph_format.keep_together = True
    add_runs(p, caption, size=8)


def build(with_figs, out_path):
    doc = Document()
    # 默认样式
    st = doc.styles['Normal']
    st.font.name = FONT
    st.font.size = Pt(10)
    st.element.rPr.rFonts.set(qn('w:eastAsia'), FONT)
    st.paragraph_format.space_after = Pt(0)
    st.paragraph_format.line_spacing = 1.0

    sect0 = doc.sections[0]
    setup_page(sect0)
    set_cols(sect0, 1)

    # 读入并拼接
    raw = []
    for f in FILES:
        raw.append(io.open(os.path.join(EN_DIR, f), encoding='utf-8').read())
    text = '\n\n'.join(raw)

    tbl_no = 0
    fig_no = 0
    pending_caption = None   # md 中 **Table N.** 段作为题注，避免与自动编号重复

    lines = text.split('\n')
    i = 0
    in_refs = False

    first_body = True
    while i < len(lines):
        ln = lines[i].rstrip()
        s = ln.strip()
        if not s or s == '---':
            i += 1
            continue

        # 表格块
        if s.startswith('|'):
            block = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                block.append(lines[i].strip())
                i += 1
            rows = []
            for b in block:
                cells = [c.strip() for c in b.strip('|').split('|')]
                if all(re.fullmatch(r':?-{2,}:?', c) for c in cells if c):
                    continue
                rows.append(cells)
            if rows:
                tbl_no += 1
                if pending_caption:
                    cap = None          # 表题已在独立段落按 IEEE 样式输出
                    pending_caption = None
                else:
                    cap = 'TABLE %s' % ROMAN[tbl_no - 1] if tbl_no <= 10 else 'TABLE %d' % tbl_no
                style_table(doc, rows, cap)
            continue

        # md 表题：按 IEEE 样式（8 pt 小型大写居中）输出，并暂存给表格避免重复
        if re.match(r'^\*\*Table [IVX]+\.\*\*', s):
            pending_caption = s
            para(doc, s.replace('**', ''), size=8, smallcaps=True,
                 align='center', before=6, after=3)
            i += 1
            continue

        # 标题
        if s.startswith('# '):
            if first_body:
                para(doc, s[2:].strip(), size=24, align='center', before=0, after=10)
                first_body = False
            i += 1
            continue

        if s.startswith('**Authors:**'):
            para(doc, s.replace('**Authors:**', '').strip(), size=11, align='center', after=4)
            # 单位行
            para(doc, 'School of Medicine, University of Electronic Science and Technology of China, Chengdu, China',
                 size=9, italic=True, align='center', after=8)
            # 进入双栏
            sect1 = doc.add_section(WD_SECTION.CONTINUOUS)
            setup_page(sect1)
            set_cols(sect1, 2)
            i += 1
            continue

        # 章节标题
        if s.startswith('## '):
            t = s[3:].strip()
            in_refs = t.lower().startswith('references')
            if t.lower() == 'abstract':
                para(doc, '', size=6, space_exact=4)
            para(doc, t, size=10, smallcaps=True, align='center', before=8, after=3)
            i += 1
            continue

        if s.startswith('### '):
            para(doc, s[4:].strip(), size=10, italic=True, align='left', before=5, after=2)
            if with_figs and s in FIG_AFTER:
                for n in FIG_AFTER[s]:
                    fig_placeholders(doc, n, CAPTIONS.get(n, 'Fig. %d.' % n), FIG_AREAS.get(n, 16.0))
            i += 1
            continue

        # 摘要正文（Abstract 段：9 pt 加粗，带 Abstract— 引导）
        if s.startswith('Sleep spindle benchmarks conventionally'):
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            r = p.add_run('Abstract\u2014')
            r.font.name = FONT; r.font.size = Pt(9); r.font.bold = True
            r = p.add_run(s)
            r.font.name = FONT; r.font.size = Pt(9); r.font.bold = True
            i += 1
            continue

        if s.startswith('**Index Terms**') or s.startswith('Index Terms'):
            txt = re.sub(r'^\**Index Terms\**\s*[—-]*\s*', '', s).strip()
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            r = p.add_run('Index Terms\u2014')
            r.font.name = FONT; r.font.size = Pt(9); r.font.bold = True; r.font.italic = True
            r = p.add_run(txt)
            r.font.name = FONT; r.font.size = Pt(9); r.font.bold = True; r.font.italic = True
            i += 1
            continue

        # 参考文献条目
        if in_refs and re.match(r'^\[\d+\]', s):
            p = doc.add_paragraph()
            pf = p.paragraph_format
            pf.left_indent = Inches(0.18)
            pf.first_line_indent = Inches(-0.18)
            pf.space_after = Pt(0)
            pf.line_spacing = 1.0
            pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            add_runs(p, s, size=8)
            i += 1
            continue

        # 普通段落
        if with_figs:
            key = s.lstrip('*').strip()[:40]
            for pat, ns in FIG_BEFORE_PARA.items():
                if key.startswith(pat[:40]):
                    for n in ns:
                        fig_placeholders(doc, n, CAPTIONS.get(n, 'Fig. %d.' % n),
                                         FIG_AREAS.get(n, 16.0))
        para(doc, s, size=10, indent=0.2, align='just')
        i += 1

    doc.save(out_path)
    return out_path


def measure(path):
    import win32com.client as w
    app = w.Dispatch('Word.Application')
    app.Visible = False
    app.DisplayAlerts = 0
    d = app.Documents.Open(os.path.abspath(path), ReadOnly=False)
    pages = d.ComputeStatistics(2)   # wdStatisticPages
    words = d.ComputeStatistics(0)   # wdStatisticWords
    chars = d.ComputeStatistics(3)
    pdf = os.path.splitext(os.path.abspath(path))[0] + '.pdf'
    try:
        d.ExportAsFixedFormat(pdf, 17)
    except Exception as e:
        pdf = 'EXPORT_FAIL: %s' % e
    d.Close(False)
    try:
        app.Quit()
    except Exception:
        pass
    return pages, words, chars, pdf


if __name__ == '__main__':
    REAL_FIGS = '--realfigs' in sys.argv
    with_figs = ('--figs' in sys.argv) or REAL_FIGS
    tag = 'withfigs_real' if REAL_FIGS else ('withfigs' if with_figs else 'textonly')
    out = os.path.join(EN_DIR, 'IEEE_JBHI_main_%s.docx' % tag)
    build(with_figs, out)
    p, wc, ch, pdf = measure(out)
    print('FILE   :', out)
    print('PAGES  :', p)
    print('WORDS  :', wc)
    print('PDF    :', pdf)
