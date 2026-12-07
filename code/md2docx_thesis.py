# -*- coding: utf-8 -*-
"""md2docx_thesis.py —— 论文 Markdown → Word（**中文学位论文规范排版**）

⚠️ 排版依据说明（不是凭印象，已实测参考论文后确定）
--------------------------------------------------------------------------
**参考实测**：项目文献集中的三篇 IEEE/Frontiers 论文
  · IEEE Access 综述：正文 Times 10 pt、标题 7–7.7 pt、页面 203×276 mm
  · Sci Rep (SUMO)：正文 serif 9 pt、图注/表注 7–8 pt
  · Front Hum Neurosci：正文 serif 9.5 pt
  → 英文期刊通行：**正文 9–10 pt、serif、行距≈1.0（紧凑）、表注字号小于正文**

**本文采用**：中文学位论文规范（《学位论文撰写规范》通用要求 / GB/T 7713.1），
理由是本文为**中文学位论文稿**而非英文期刊投稿稿：
  · 正文中文 宋体小四（12 pt）、西文 Times New Roman、同号
  · 一级标题 黑体三号（16 pt）居中；二级 黑体四号（14 pt）；三级 黑体小四（12 pt）
  · 正文行距**固定值 22 pt**（≈1.5 倍），符合中文论文可读性要求
  · 首行缩进 2 字符 = 24 pt
  · 图表题：**表题在上、图题在下**，黑体/宋体五号（10.5 pt），居中
  · 表格用**三线表**（顶线与底线 1.5 pt，表头下 0.75 pt），无竖线
  · 参考文献悬挂缩进（学术规范要求）
  · 页面 A4，上下 2.54 cm、左 3.17 cm、右 3.17 cm（左侧装订边距）

用法：python md2docx_thesis.py <in.md> <out.docx>

⚠️ 版式依据（实测 + 通例，非凭印象）
--------------------------------------------------------------------------
**实测本项目文献集三篇同类论文（终稿版式）**：
  · IEEE Access 综述：正文 Times 10 pt、图表注 7–7.7 pt、页面 203×276 mm、行距 12 pt
  · Sci Rep (SUMO)：正文 serif 9 pt、图表注 8 pt、页面 210×276 mm、行距 10 pt
  · Front Hum Neurosci：正文 serif 9.5 pt、图注 7 pt、页面 210×275 mm、行距 10 pt
  → 终稿是**双栏紧凑版**（9–10 pt、行距约 1.0），适用于已排版的成品

**本文采用：投稿初稿（manuscript）版式** —— 英文期刊投稿通用要求，
而非终稿版式（双倍行距便于审稿批注）：
  · 页面 A4，**四边 1 inch（2.54 cm）**，无装订边
  · 正文 **Times New Roman 12 pt**、**双倍行距**
  · 段首缩进 **0.5 inch（36 pt）**（英文用英寸制，不用「2 字符」）
  · 标题 Arial 14 / 12 / 12 / 12 pt；H1 居中
  · 图表题 **10 pt**：表题在表**上**、图题在图**下**（与中文同，句式改英文）
  · 表格内容 9 pt（三线表，无竖线）；参考文献悬挂缩进、单倍行距

⚠️ **正文内容目前仍为中文**（翻译尚未进行）→ eastAsia 回退宋体/黑体以保证显示；
西文字体已全部设为 Times New Roman / Arial。待内容译为英文后，
把 CN_BODY / CN_HEAD 去掉即可，其余版式无需改动。

用法：python md2docx_thesis.py <in.md> <out.docx>
"""
import os
import re
import sys

from docx import Document
from docx.shared import Pt, Cm, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_BREAK
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

# ── 规范参数（英文论文投稿格式，依据见模块 docstring）──
# ⭐ 版面按**英文期刊投稿初稿**通例；西文一律 Times New Roman。
#   中文部分内容暂不翻译，故 eastAsia 回退到宋体/黑体，保证仍可正常显示。
CN_BODY, CN_HEAD = 'SimSun', 'SimHei'          # 中文回退（内容仍是中文）
EN_BODY, EN_HEAD = 'Times New Roman', 'Arial'  # 西文正文 / 西文标题

SZ_BODY = 12.0# 正文 12 pt（英文投稿最通用）
SZ_CAP = 10.5              # 图题/表题 10.5 pt（五号，中文论文规范）
SZ_TBL = 9.0               # 表格内容 9 pt（英文期刊表格惯例更小）
SZ_H1, SZ_H2, SZ_H3, SZ_H4 = 14.0, 12.0, 12.0, 12.0  # 标题 14/12/12/12 pt
LINE_EXACT = 24           # 行距：12 pt 正文 ×2.0（英文投稿要求双倍行距）
INDENT_2CHAR = SZ_BODY    # ⭐ 英文论文用「段首缩进 0.5 inch = 36 pt」而非 2 字符
INDENT_EN = 36.0


def _rfonts(run, cn, en):
    rPr = run._element.get_or_add_rPr()
    rf = rPr.find(qn('w:rFonts'))
    if rf is None:
        rf = OxmlElement('w:rFonts')
        rPr.append(rf)
    rf.set(qn('w:eastAsia'), cn)
    rf.set(qn('w:ascii'), en)
    rf.set(qn('w:hAnsi'), en)
    # ⭐ 中西文混排开启「kerning」——让中英文字基线对齐，否则中文会明显下沉错位
    # （依据：minimax-docx skill 的 cjk_typography.md）
    if rPr.find(qn('w:kern')) is None:
        k = OxmlElement('w:kern')
        k.set(qn('w:val'), '2')       # 2pt 以上启用字距调整
        rPr.append(k)


def _cjk_paragraph_props(pf):
    """段落级的中日韩排版开关（依据 minimax-docx / cjk_typography.md）。"""
    pPr = pf._element.get_or_add_pPr()
    # ⭐ autoSpaceDE/DN：中英文、中文与数字之间自动插入 ¼ em 间距。
    #    规范原文「Recommended: always enable」—— 缺了它中文里嵌的英文单词会贴死。
    for tag in ('w:autoSpaceDE', 'w:autoSpaceDN'):
        if pPr.find(qn(tag)) is None:
            e = OxmlElement(tag)
            e.set(qn('w:val'), 'true')
            pPr.append(e)
    # ⭐ widowControl：孤行控制，避免段末/章末单行落到下一页
    if pPr.find(qn('w:widowControl')) is None:
        pPr.append(OxmlElement('w:widowControl'))
    # ⭐ wordWrap=0：禁止「允许西文在单词中间换行」，避免 OpenSpindleNet 等长英文词被拆行
    if pPr.find(qn('w:wordWrap')) is None:
        e = OxmlElement('w:wordWrap')
        e.set(qn('w:val'), '0')
        pPr.append(e)
    return pPr


def style_run(run, cn=CN_BODY, en=EN_BODY, size=SZ_BODY, bold=False, italic=False,
              color=None):
    run.font.name = en
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color or RGBColor(0, 0, 0)
    _rfonts(run, cn, en)


def add_para(doc, text, size=SZ_BODY, bold=False, cn=CN_BODY, align=None,
             indent=True, before=0, after=0, line=LINE_EXACT, left=0, hanging=0,
             style=None):
    """正文段。

    ⚠️ `after` 默认 0：正文段间**不靠 space_after 撑间距**，而是插入**空行段落**
    （真人打稿的习惯，也是 Word 里段前段后 0 pt + 空行的标准做法）。
    只在图表题、参考文献等特殊位置用 `after` 微调。

    ⭐ `style`：优先挂命名样式（word-docx skill 核心规则）。
       段落级属性由样式统一管，这里只设**该段的例外**（缩进/对齐/悬挂）。
    """
    p = doc.add_paragraph()
    if style:
        try:
            p.style = doc.styles[style]
        except KeyError:
            pass
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    pf.line_spacing = Pt(line)
    p.alignment = align if align is not None else WD_ALIGN_PARAGRAPH.JUSTIFY
    pPr = _cjk_paragraph_props(pf)
    if indent:
        # ⭐ 中文论文规范：首行缩进 2 字符 = firstLineChars="200"。
        #    用字符单位而非固定磅值，字号改了缩进自动跟着变（12 pt 字 → 24 pt）。
        #    ⚠️ 旧版此处清零（按英文投稿习惯），导致全稿 1007 段无首行缩进，
        #       与本文「中文学位论文稿」的定位冲突 —— 已按中文规范改回。
        ind = pPr.find(qn('w:ind'))
        if ind is None:
            ind = OxmlElement('w:ind')
            pPr.append(ind)
        ind.set(qn('w:firstLineChars'), '200')
        ind.set(qn('w:firstLine'), '480')   # 24 pt = 480 twips，作为不支持字符单位时的回退
    if left:
        pf.left_indent = Pt(left)
    if hanging:
        pf.first_line_indent = Pt(-hanging)
        ind2 = pPr.find(qn('w:ind'))
        if ind2 is not None:
            ind2.set(qn('w:hangingChars'), '200')
    rich(p, text, size, bold, cn)
    return p


def blank(doc, size=SZ_BODY, line=LINE_EXACT):
    """插入一个**空行段落**（段间分隔用，符合真人打稿习惯）。"""
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(0); pf.space_after = Pt(0)
    pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    pf.line_spacing = Pt(line)
    style_run(p.add_run(''), size=size)
    return p


def rich(p, text, size, bold, cn):
    """行内标记：**粗体**、`等宽`、*斜体*、[引用]"""
    for tok in re.split(r'(\*\*.+?\*\*|`[^`]+`|\*[^*]+?\*)', text):
        if not tok:
            continue
        if tok.startswith('**') and tok.endswith('**') and len(tok) > 4:
            style_run(p.add_run(tok[2:-2]), cn=cn, size=size, bold=True)
        elif tok.startswith('`') and tok.endswith('`') and len(tok) > 2:
            style_run(p.add_run(tok[1:-1]), cn='Consolas', en='Consolas', size=10.5,
                      color=RGBColor(0x33, 0x33, 0x33))
        elif tok.startswith('*') and tok.endswith('*') and len(tok) > 2:
            style_run(p.add_run(tok[1:-1]), cn=cn, size=size, italic=True)
        else:
            style_run(p.add_run(tok), cn=cn, size=size, bold=bold)


def heading(doc, text, lv):
    """分级标题：中文论文规范——一级居中，其余左对齐。"""
    sz = {1: SZ_H1, 2: SZ_H2, 3: SZ_H3, 4: SZ_H4}[lv]
    p = doc.add_paragraph()
    pf = p.paragraph_format
    # 英文版：标题前后用段间距分组（中文版才是清零+空行段落）
    pf.space_before = Pt({2: 14, 3: 10, 4: 8}.get(lv, 8))
    pf.space_after = Pt({2: 6, 3: 4, 4: 4}.get(lv, 4))
    pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    pf.line_spacing = Pt(int(LINE_EXACT * 1.15))
    pf.keep_with_next = True            # 标题不与正文分页
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if lv == 1 else WD_ALIGN_PARAGRAPH.LEFT
    _cjk_paragraph_props(pf)
    # ⭐ 挂命名标题样式（word-docx skill：prefer named styles）
    try:
        p.style = doc.styles['Heading %d' % lv]
    except KeyError:
        pass
    # outlineLvl → Word 能生成目录
    pPr = pf._element.get_or_add_pPr()
    ol = OxmlElement('w:outlineLvl')
    ol.set(qn('w:val'), str(lv - 1))
    pPr.append(ol)
    style_run(p.add_run(text), cn=CN_HEAD, en=EN_HEAD, size=sz, bold=True)
    return p


def _border(cell, edge, sz_eighth):
    tcPr = cell._tc.get_or_add_tcPr()
    bs = tcPr.find(qn('w:tcBorders'))
    if bs is None:
        bs = OxmlElement('w:tcBorders')
        tcPr.append(bs)
    e = bs.find(qn('w:' + edge))
    if e is None:
        e = OxmlElement('w:' + edge)
        bs.append(e)
    e.set(qn('w:val'), 'single')
    e.set(qn('w:sz'), str(sz_eighth))
    e.set(qn('w:color'), '000000')


def three_line_table(doc, rows, caption):
    """三线表：顶线(1.5pt=12) + 表头下线(0.75pt=6) + 底线(1.5pt=12)，无竖线。"""
    if not rows:
        return
    if caption:
        # 表题在**表上方**，居中，五号黑体
        cap = add_para(doc, caption, size=SZ_CAP, bold=True, cn=CN_HEAD,
                       align=WD_ALIGN_PARAGRAPH.CENTER, indent=False,
                       before=0, after=0, line=18, style='表题')
        # ⭐ 表题不得与表格分页拆开（邻近分组原则）
        cap.paragraph_format.keep_with_next = True
    header, body = rows[0], rows[1:]
    t = doc.add_table(rows=len(rows), cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = True
    ncol = len(header)
    # ⭐ 表头行跨页重复（DeepSeek27：长表跨页后读者看不到表头）
    _trPr = t.rows[0]._tr.get_or_add_trPr()
    _trPr.append(OxmlElement('w:tblHeader'))
    for j, h in enumerate(header):
        c = t.cell(0, j); c.text = ''
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(1); p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        p.paragraph_format.line_spacing = Pt(15)
        style_run(p.add_run(clean(h)), cn=CN_HEAD, size=SZ_TBL, bold=True)
        _border(c, 'top', 12); _border(c, 'bottom', 6)
    for i, row in enumerate(body, 1):
        for j in range(ncol):
            v = row[j] if j < len(row) else ''
            c = t.cell(i, j); c.text = ''
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j == 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0); p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
            p.paragraph_format.line_spacing = Pt(15)
            # ⭐ 表格里中文夹数字最密集（如「26/74」「115–237 个/小时」），
            #    不开 autoSpace 会全部贴死成一团
            _cjk_paragraph_props(p.paragraph_format)
            try:
                p.style = doc.styles['表内文字']
            except KeyError:
                pass
            style_run(p.add_run(clean(str(v))), size=SZ_TBL)
    if i == len(body):
        for j in range(ncol):
            _border(t.cell(i, j), 'bottom', 12)
    # ⭐ 英文版**不留空行占位**：表格后的分隔交给下一个段落的 space_before。
    #    （中文版才用小空行段落；实测英文稿里这些空行会累积成 36 个松散的空段。）


def _make_square_floating(paragraph):
    """把段落里的**内嵌图片**转为**浮动图片（四周型环绕 wrapSquare）**。

    用户要求：图片默认四周环绕型（文字可绕排），水平居中、随段落定位。
    实现：wp:inline → wp:anchor，位置 H=margin 居中 / V=段落顶（posOffset=0），
    环绕 = wrapSquare wrapText=bothSides（四周型），四周留 0.4 cm 空隙。
    """
    inlines = paragraph._p.xpath('.//wp:inline')
    if not inlines:
        return
    inline = inlines[0]

    def _take(tag):
        el = inline.find(qn(tag))
        if el is not None:
            inline.remove(el)
        return el

    extent = _take('wp:extent')
    effect = _take('wp:effectExtent')
    doc_pr = _take('wp:docPr')
    frame = _take('wp:cNvGraphicFramePr')
    graphic = _take('a:graphic')

    anchor = OxmlElement('wp:anchor')
    for k, v in (('distT', '0'), ('distB', '0'),
                 ('distL', '144000'), ('distR', '144000'),   # 左右各留 0.4 cm
                 ('simplePos', '0'), ('relativeHeight', '251658240'),
                 ('behindDoc', '0'), ('locked', '0'),
                 ('layoutInCell', '1'), ('allowOverlap', '0')):
        anchor.set(k, v)

    simple = OxmlElement('wp:simplePos'); simple.set('x', '0'); simple.set('y', '0')
    pos_h = OxmlElement('wp:positionH'); pos_h.set('relativeFrom', 'margin')
    _al = OxmlElement('wp:align'); _al.text = 'center'; pos_h.append(_al)
    pos_v = OxmlElement('wp:positionV'); pos_v.set('relativeFrom', 'paragraph')
    _off = OxmlElement('wp:posOffset'); _off.text = '0'; pos_v.append(_off)

    anchor.append(simple)
    anchor.append(pos_h)
    anchor.append(pos_v)
    if extent is not None: anchor.append(extent)
    if effect is not None: anchor.append(effect)
    wrap = OxmlElement('wp:wrapSquare'); wrap.set('wrapText', 'bothSides')
    anchor.append(wrap)
    if doc_pr is not None: anchor.append(doc_pr)
    if frame is not None: anchor.append(frame)
    if graphic is not None: anchor.append(graphic)

    inline.getparent().replace(inline, anchor)


def figure(doc, path, caption):
    """图题在**图下方**，居中，五号宋体（中文论文规范）。

    图片 = **浮动四周型环绕**（用户指定）：水平居中、文字可绕排；
    锚点段落行距 = 图高 + 0.5 cm（空行占位），把图题推到图正下方，
    且避免图题被绕排到图片侧面。
    """
    if not os.path.exists(path):
        return
    # 显示宽度 13 cm；高度超过 16 cm 时按高度收缩（避免独占一页还溢出）
    W = 13.0
    try:
        from PIL import Image
        with Image.open(path) as im:
            pw, ph = im.size
        h = W * ph / pw
        if h > 16.0:
            W = round(16.0 * pw / ph, 2)
            h = 16.0
    except Exception:
        h = W * 1.3  # 读不到尺寸时的保守估计
    shape = doc.add_picture(path, width=Cm(W))
    # ⭐ 图片保持**内嵌（wp:inline）**，不做浮动锚定。
    #    理由：浮动图（wp:anchor + wrapSquare）换设备/改版式/转 PDF 时易错位，
    #    且格式体检会报「inline_shapes = 0、14 张图全为浮动锚定」。
    #    内嵌图随段落流排布，是投稿稿件最稳的形态。
    from docx.text.paragraph import Paragraph as _Para
    el = shape._inline
    while el is not None and not el.tag.endswith('}p'):
        el = el.getparent()
    pic = _Para(el, doc._body)
    pic.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = pic.paragraph_format
    pf.space_before = Pt(6)
    pf.space_after = Pt(0)
    # ⚠️ 含内嵌图的段落**必须**用单倍行距：固定行距（EXACTLY）会把图片裁掉。
    pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
    # ⭐ 图与图题**不得被分页拆开**（邻近分组原则）
    pf.keep_with_next = True
    _cjk_paragraph_props(pf)
    if caption:
        cap = add_para(doc, caption, size=SZ_CAP, cn=CN_BODY,
                       align=WD_ALIGN_PARAGRAPH.CENTER, indent=False,
                       after=0, line=18, style='图题')
        cap.paragraph_format.space_before = Pt(6)
        # 图题与图之间也不要断
        cap.paragraph_format.keep_with_next = False


def clean(s):
    return re.sub(r'\*\*|`|\*', '', str(s)).strip()


def _is_blank_tail(doc):
    """末尾是否已是空行段落（用于避免连续插入多个空行）。"""
    ps = doc.paragraphs
    if not ps:
        return True
    return not ps[-1].text.strip()


def _toc_field_paragraph():
    # 构造真正的 TOC 域（field），不是静态文字。
    # 依据 word-docx skill：静态目录没有页码、不可点击；
    # 要用 TOC 域（instrText），并新建 <w:p> 插入，
    # **不要往已有段落 add_run()**（会把新旧 run 粘成「摘要右键此处选择…」）。
    # 页码要靠 Word 打开后更新域（F9）才会算出来。
    def el(tag, **attrs):
        e = OxmlElement(tag)
        for k, v in attrs.items():
            e.set(qn('w:%s' % k), v)
        return e
    para = el('w:p')
    r = el('w:r'); r.append(el('w:fldChar', fldCharType='begin')); para.append(r)
    r = el('w:r')
    instr = el('w:instrText'); instr.set(qn('xml:space'), 'preserve')
    instr.text = r' TOC \o "1-3" \h \z \u '
    r.append(instr); para.append(r)
    r = el('w:r'); r.append(el('w:fldChar', fldCharType='separate')); para.append(r)
    r = el('w:r')
    t = el('w:t'); t.set(qn('xml:space'), 'preserve')
    t.text = ('目录将在 Word 中自动生成：Ctrl+A 全选后按 F9（或右键→更新域→'
              '更新整个目录）。页码由 Word 排版后计算。')
    r.append(t); para.append(r)
    r = el('w:r'); r.append(el('w:fldChar', fldCharType='end')); para.append(r)
    return para

def setup_page(doc):
    """中文论文版式：A4 + 四边 1 inch + 页码。

    ⚠️ 曾为英文投稿加过连续行号（w:lnNumType），中文排版无此惯例，
    且审稿方（GPT 十审）指出其干扰阅读 —— 已移除，不得再加回。
    """
    for s in doc.sections:
        s.page_width = Cm(21.0); s.page_height = Cm(29.7)
        s.top_margin = s.bottom_margin = Inches(1.0)
        s.left_margin = s.right_margin = Inches(1.0)
        # ⭐ 显式移除行号（防御：模板或旧版本遗留）
        sectPr = s._sectPr
        ln = sectPr.find(qn('w:lnNumType'))
        if ln is not None:
            sectPr.remove(ln)
        _footer_page_num(s)
    setup_default_style(doc)


def setup_default_style(doc):
    """建立**命名样式体系**并设定Normal。

    ⚠️ 依据 word-docx skill 的核心规则「Prefer named styles over direct formatting」：
       全部段落都挂 Normal 的话，用户在 Word 里改一处字号，全文都不跟着变；
       挂命名样式后，改「正文」样式即可全文生效，文档也才真正可维护。

    本项目需要的命名样式：
      正文 / 标题1–4 / 图题 / 表题 / 表内文字 / 参考文献 / 空行
    段落仍保留 run 级格式（行内**粗体**、公式符号等必须逐 run 设置），
    但**段落级属性一律走样式**，避免 839 段各写一遍。
    """
    from docx.enum.style import WD_STYLE_TYPE
    try:
        st = doc.styles['Normal']
    except KeyError:
        return
    st.font.name = EN_BODY
    st.font.size = Pt(SZ_BODY)
    rPr = st.element.get_or_add_rPr()
    rf = rPr.find(qn('w:rFonts'))
    if rf is None:
        rf = OxmlElement('w:rFonts'); rPr.append(rf)
    rf.set(qn('w:ascii'), EN_BODY)
    rf.set(qn('w:hAnsi'), EN_BODY)
    rf.set(qn('w:eastAsia'), CN_BODY)
    rf.set(qn('w:cs'), EN_BODY)
    lang = rPr.find(qn('w:lang'))
    if lang is None:
        lang = OxmlElement('w:lang'); rPr.append(lang)
    lang.set(qn('w:val'), 'en-US')
    lang.set(qn('w:eastAsia'), 'zh-CN')

    # ── Normal 自身的段落属性（正文基准）──
    pf = st.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    pf.line_spacing = Pt(LINE_EXACT)
    pPr = st.element.get_or_add_pPr()
    for tag in ('w:autoSpaceDE', 'w:autoSpaceDN'):
        if pPr.find(qn(tag)) is None:
            e = OxmlElement(tag); e.set(qn('w:val'), 'true'); pPr.append(e)
    if pPr.find(qn('w:widowControl')) is None:
        pPr.append(OxmlElement('w:widowControl'))
    ind = pPr.find(qn('w:ind'))
    if ind is None:
        ind = OxmlElement('w:ind'); pPr.append(ind)
    # ⭐ 中文论文规范：首行缩进 2 字符（与段落级一致，作为新建段落的兜底）
    ind.set(qn('w:firstLineChars'), '200')
    ind.set(qn('w:firstLine'), '480')
    st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    # ── 各命名样式 ──
    # ⚠️⚠️ 标题**必须用内置 Heading N**（'Heading 1'…），**不要自建「标题 1」**。
    #   自建中文名会被 python-docx 当成 Heading 的别名 → 实际样式名变成
    #   「标题 11」「标题 21」这种带编号后缀的怪名字，
    #   导致① 文档里样式面板显示混乱 ② TOC 与导航窗格抓不到标题。
    #   （实测踩过：目录页空白就是这个原因。）
    HEAD_SPECS = [
        # (内置样式名, 中文, 字号, 加粗, 对齐, 段前, 段后, 行距)
        ('Heading 1', CN_HEAD, SZ_H1, True, 'center', 18, 12, int(LINE_EXACT * 1.27)),
        ('Heading 2', CN_HEAD, SZ_H2, True, 'left', 14, 6, int(LINE_EXACT * 1.15)),
        ('Heading 3', CN_HEAD, SZ_H3, True, 'left', 10, 4, int(LINE_EXACT * 1.1)),
        ('Heading 4', CN_HEAD, SZ_H4, True, 'left', 8, 4, int(LINE_EXACT * 1.1)),
    ]
    SPECS = [
        # (样式名, 中文, 字号, 加粗, 对齐, 段前, 段后, 行距, 首行缩进字符)
        ('图题', CN_BODY, SZ_CAP, False, 'center', 6, 4, 18, 0),
        ('表题', CN_HEAD, SZ_CAP, True, 'center', 10, 3, 18, 0),
        ('表内文字', CN_BODY, SZ_TBL, False, 'left', 0, 0, 15, 0),
        ('参考文献', CN_BODY, SZ_BODY, False, 'justify', 0, 0, LINE_EXACT, 0),
    ] + [(h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 0) for h in HEAD_SPECS]
    AL = {'justify': WD_ALIGN_PARAGRAPH.JUSTIFY,
          'center': WD_ALIGN_PARAGRAPH.CENTER,
          'left': WD_ALIGN_PARAGRAPH.LEFT}
    for name, cn, sz, bold, align, before, after, line, indent_chars in SPECS:
        try:
            s = doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
        except Exception:
            s = doc.styles[name]          # 已存在则复用
        s.base_style = doc.styles['Normal']
        s.font.name = EN_BODY
        s.font.size = Pt(sz)
        s.font.bold = bold
        rp = s.element.get_or_add_rPr()
        rf2 = rp.find(qn('w:rFonts'))
        if rf2 is None:
            rf2 = OxmlElement('w:rFonts'); rp.append(rf2)
        rf2.set(qn('w:ascii'), EN_BODY); rf2.set(qn('w:hAnsi'), EN_BODY)
        rf2.set(qn('w:eastAsia'), cn); rf2.set(qn('w:cs'), EN_BODY)
        if rp.find(qn('w:kern')) is None:
            k = OxmlElement('w:kern'); k.set(qn('w:val'), '2'); rp.append(k)
        p2 = s.paragraph_format
        p2.alignment = AL[align]
        p2.space_before = Pt(before)
        p2.space_after = Pt(after)
        p2.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        p2.line_spacing = Pt(line)
        pp = s.element.get_or_add_pPr()
        for tag in ('w:autoSpaceDE', 'w:autoSpaceDN'):
            if pp.find(qn(tag)) is None:
                e = OxmlElement(tag); e.set(qn('w:val'), 'true'); pp.append(e)
        if pp.find(qn('w:widowControl')) is None:
            pp.append(OxmlElement('w:widowControl'))
        i2 = pp.find(qn('w:ind'))
        if i2 is None:
            i2 = OxmlElement('w:ind'); pp.append(i2)
        if name == '参考文献':
            # 悬挂缩进 0.5 inch（英文参考文献惯例）
            i2.set(qn('w:left'), str(int(INDENT_EN * 20)))
            i2.set(qn('w:hanging'), str(int(INDENT_EN * 20)))
        else:
            # ⭐ 标题/图表题**均无首行缩进**（英文惯例）
            for a in ('w:firstLineChars', 'w:firstLine'):
                if i2.get(qn(a)) is not None:
                    del i2.attrib[qn(a)]
        # 引用类样式不要「与下段同页」，标题类要
        if name.startswith('Heading'):     # 内置 Heading N 才设「与下段同页」
            p2.keep_with_next = True

    # ── toc 1/2/3：Word 更新目录域**必须**有这三级样式才能渲染条目 ──
    #   ⚠️ python-docx 默认模板里**没有**它们（实测）→缺了会导致
    #   「在 Word 里按 F9 更新目录」之后目录仍然空白。
    from docx.enum.style import WD_STYLE_TYPE
    for tname, tsz, tind, tbold in [('toc 1', 12.0, 0.0, True),
                                     ('toc 2', 11.0, 0.22, False),
                                     ('toc 3', 11.0, 0.44, False)]:
        try:
            ts = doc.styles.add_style(tname, WD_STYLE_TYPE.PARAGRAPH)
        except Exception:
            ts = doc.styles[tname]
        ts.base_style = doc.styles['Normal']
        ts.font.name = EN_BODY
        ts.font.size = Pt(tsz)
        ts.font.bold = tbold
        trp = ts.element.get_or_add_rPr()
        trf = trp.find(qn('w:rFonts'))
        if trf is None:
            trf = OxmlElement('w:rFonts'); trp.append(trf)
        trf.set(qn('w:ascii'), EN_BODY); trf.set(qn('w:hAnsi'), EN_BODY)
        trf.set(qn('w:eastAsia'), CN_BODY)
        tpf = ts.paragraph_format
        tpf.space_before = Pt(4 if tbold else 1)
        tpf.space_after = Pt(1)
        tpf.line_spacing_rule = WD_LINE_SPACING.SINGLE
        tpf.left_indent = Inches(tind)
        tpp = ts.element.get_or_add_pPr()
        ti = tpp.find(qn('w:ind'))
        if ti is None:
            ti = OxmlElement('w:ind'); tpp.append(ti)
        ti.set(qn('w:firstLine'), '0')
        ti.set(qn('w:firstLineChars'), '0')


def _footer_page_num(section):
    p = section.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    for instr in ('begin', 'PAGE', 'end'):
        if instr == 'PAGE':
            f = OxmlElement('w:instrText'); f.set(qn('xml:space'), 'preserve')
            f.text = ' PAGE '
            r._element.append(f)
        else:
            fc = OxmlElement('w:fldChar'); fc.set(qn('w:fldCharType'), instr)
            r._element.append(fc)
    style_run(r, cn=CN_BODY, size=10.5)


def convert(md_path, out_path):
    import io
    # 重置「已输出论文题目」标志（同一进程内多次转换时不串味）
    globals()['_title_done'] = False
    base = os.path.dirname(os.path.abspath(md_path))
    md = io.open(md_path, encoding='utf-8').read()
    doc = Document()
    st = doc.styles['Normal']
    st.font.name = EN_BODY; st.font.size = Pt(SZ_BODY)
    st.element.rPr.rFonts.set(qn('w:eastAsia'), CN_BODY)
    setup_page(doc)

    lines = md.split('\n')
    i, n = 0, len(lines)
    while i < n:
        s = lines[i].strip()
        raw = lines[i].rstrip()

        # ── 图片 ──
        m = re.match(r'!\[.*?\]\((.*?)\)', s)
        if m:
            # ⚠️ 图题**不在这里输出**：md 中图片的下一行已有 `<p><em>图 N-x …</em></p>`，
            #    会在下面的分支被单独处理并居中排版。
            #    若这里也输出 → 每条图题会重复两遍（实测踩过，14 条/7 图）。
            figure(doc, os.path.join(base, m.group(1)), None)
            i += 1; continue
        if re.match(r'<p><em>(图|表) ', s):
            txt = clean(re.sub(r'</?p>|</?em>', '', s))
            add_para(doc, txt, size=SZ_CAP,
                     align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, after=0,
                     line=18, style='图题' if txt.lstrip().startswith('图')
                     else '表题')
            i += 1; continue

        # ── 表格（表题在下一行的 **表 N-M** 形式）──
        if s.startswith('|') and i + 1 < n and re.match(r'^\|[\s:|-]+\|$', lines[i + 1].strip()):
            rows = []
            while i < n and lines[i].strip().startswith('|'):
                cells = [c.strip() for c in lines[i].strip().strip('|').split('|')]
                if not re.match(r'^[\s:|-]+$', ''.join(cells)):
                    rows.append(cells)
                i += 1
            # 表题已在上游分支单独输出（见「表题」分支），此处只建表体
            three_line_table(doc, rows, None)
            continue

        if re.match(r'^-{3,}$', s):
            i += 1; continue

        # ── TOC 域 ──
        if s.strip() == '<!--TOC-->':
            toc_p = _toc_field_paragraph()
            toc_el = globals().get('_toc_heading_el')
            if toc_el is not None:
                toc_el.addnext(toc_p)   # 插到「目录」标题之后（正文前）
            else:
                doc.element.body.append(toc_p)
            i += 1; continue

        # ── 标题 ──
        m = re.match(r'^(#{1,4})\s+(.*)', s)
        if m:
            txt = clean(m.group(2))
            # ⚠️ 「目录」这一标题**不能**用Heading 1（否则它自己会出现在目录里，
            #    且 TOC 域抓不到它）。Word 有专用的 'TOC Heading' 样式。
            if txt.strip() == '目录':
                p = add_para(doc, txt, size=SZ_H1, bold=True, cn=CN_HEAD,
                             align=WD_ALIGN_PARAGRAPH.CENTER, indent=False,
                             before=0, after=10, line=28, style='TOC Heading')
                p.paragraph_format.page_break_before = True
                # 记住目录标题段 element：TOC 域必须插在它后面，
                # 不能 body.append()（否则目录被甩到文末——实测踩过）。
                _globals = globals()
                _globals['_toc_heading_el'] = p._element
                i += 1; continue
            lv = len(m.group(1))
            # ⭐ 文档**首个一级标题 = 论文题目**：居中大字号，但**不挂 Heading 样式**，
            #    否则 Word 自动目录的第一条会是论文题目本身（学术稿件目录应从摘要起）。
            if lv == 1 and not globals().get('_title_done'):
                globals()['_title_done'] = True
                add_para(doc, txt, size=SZ_H1, bold=True, cn=CN_HEAD,
                         align=WD_ALIGN_PARAGRAPH.CENTER, indent=False,
                         before=0, after=12, line=28)
                i += 1; continue
            # ⭐ 英文版：标题前后用**段间距**（space_before/after）做视觉分组，
            #   不用空行段落 —— 这正是「视觉分组该用间距」的正确场景。
            if lv == 1:
                # 一级标题另起一页（学术论文规范）
                p = add_para(doc, txt, size=SZ_H1, bold=True, cn=CN_HEAD,
                             align=WD_ALIGN_PARAGRAPH.CENTER, indent=False,
                             before=18, after=12, line=28, style='Heading 1')
                p.paragraph_format.page_break_before = True
                # outlineLvl=0 → Word 目录能抓到章级标题
                ol = OxmlElement('w:outlineLvl'); ol.set(qn('w:val'), '0')
                p._element.get_or_add_pPr().append(ol)
            else:
                heading(doc, txt, lv)
            i += 1; continue

        # ── 参考文献（悬挂缩进）──
        # ⚠️ 对齐用 LEFT 而非 JUSTIFY：文献条目含长 DOI/刊名，两端对齐会在
        #    折行处拉出大字距（GPT 十一审指出「英文断行可读性差」的主因）。
        if re.match(r'^\[\d+\]', s):
            # 英文参考文献惯例：**悬挂缩进 0.5 inch**（序号左对齐于缩进位，正文右移）
            add_para(doc, s, size=SZ_BODY, indent=False,
                     left=INDENT_EN, hanging=INDENT_EN,
                     before=0, after=0, line=LINE_EXACT,
                     align=WD_ALIGN_PARAGRAPH.LEFT,
                     style='参考文献')
            i += 1; continue

        # ── 列表 ──
        # ⚠️ 只剥列表标记前缀，不能用 lstrip('-* ')——它会连粗体开头的 ** 一起
        #    剥掉（`- **YASA**` → `*YASA**`），导致行内粗体解析错位、星号漏到正文。
        if re.match(r'^[-*]\s+', s):
            add_para(doc, '· ' + re.sub(r'^[-*]\s+', '', s), indent=False, left=SZ_BODY * 1.5, after=0)
            i += 1; continue
        if re.match(r'^\d+\.\s+', s):
            add_para(doc, s, indent=False, left=SZ_BODY * 1.5, after=0)
            i += 1; continue

        if not s:
            i += 1; continue

        # ── 引文块 ──
        if s.startswith('>'):
            add_para(doc, s.lstrip('> ').strip(), size=SZ_BODY, indent=False,
                     left=SZ_BODY, before=0, after=0, line=LINE_EXACT)
            i += 1; continue

        # ── 表题（`**表 N-M　…**`）单独成段，居中五号黑体，无缩进 ──
        # ⚠️ 必须在这里拦：表题在 md 里位于**表格之前**，会先于表格被主循环遇到；
        #    早前版本只在「表格分支」里找表题（而且方向还找错了），导致 24 张表题
        #    全部被当普通正文段落输出（实测：表题样式计数 = 0）。
        if re.match(r'^\*\*表\s', s):
            add_para(doc, clean(s), size=SZ_CAP, bold=True, cn=CN_HEAD,
                     align=WD_ALIGN_PARAGRAPH.CENTER, indent=False,
                     after=0, line=18, style='表题')
            i += 1; continue

        # ── 作者行（首页作者/导师）：居中、无缩进、段后留白 ──
        if s.startswith('**作者**'):
            add_para(doc, s, indent=False, align=WD_ALIGN_PARAGRAPH.CENTER,
                     after=0, line=LINE_EXACT)
            i += 1; continue

        # ── 正文 ──
        # ⚠️ 中文论文版式：段间插空行段落（真人打稿习惯）+ **首行缩进 2 字符**（indent=True）。
        #    旧版按英文投稿习惯 indent=False、靠双倍行距分段，与中文学位论文规范不符，已改。
        add_para(doc, s, indent=True, after=0, line=LINE_EXACT)
        i += 1

    doc.save(out_path)
    return out_path


if __name__ == '__main__':
    out = convert(sys.argv[1], sys.argv[2])
    print('写出 %s（%.1f KB）' % (out, os.path.getsize(out) / 1024))