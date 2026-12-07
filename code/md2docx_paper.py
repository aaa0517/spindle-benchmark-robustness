# -*- coding: utf-8 -*-
"""md2docx_paper.py —— 论文 Markdown → Word (.docx)，带图表与学术排版

用法：python md2docx_paper.py <输入.md> <输出.docx> [--title "标题"]

排版目标：**投稿稿**样式
  · 正文 宋体/Times New Roman 小四（12 pt），1.5 倍行距，首行缩进 2 字符
  · 标题  黑体，章 16pt / 节 14pt / 小节 12.5pt
  · 表格  三线表风格（顶线、底线 + 标题下横线），居中
  · 图片  居中 + 图题在图下（宋体 五号 居中）
  · 公式/代码  等宽字体灰底
"""
import os
import re
import sys

from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

BODY_FONT_CN = '宋体'
HEAD_FONT_CN = '黑体'
BODY_FONT_EN = 'Times New Roman'


def set_run(run, cn=BODY_FONT_CN, en=BODY_FONT_EN, size=12, bold=False, italic=False):
    run.font.name = en
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = RGBColor(0, 0, 0)
    # 中文字形需单独指定 eastAsia
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn('w:rFonts'))
    if rFonts is None:
        rFonts = OxmlElement('w:rFonts')
        rPr.append(rFonts)
    rFonts.set(qn('w:eastAsia'), cn)
    rFonts.set(qn('w:ascii'), en)
    rFonts.set(qn('w:hAnsi'), en)


def para(doc, text, size=12, bold=False, cn=BODY_FONT_CN, align=None,
         indent_first=True, space_before=0, space_after=4, line=1.5):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    pf.line_spacing = line
    if align is not None:
        p.alignment = align
    else:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if indent_first:
        pf.first_line_indent = Pt(size * 2)
    _rich(p, text, size, bold, cn)
    return p


def _rich(p, text, size, bold, cn):
    """处理 **粗体**、`等宽`、*斜体* 标记。"""
    # 顺序切分：粗体 > 等宽 > 斜体
    for tok in re.split(r'(\*\*.+?\*\*|`[^`]+`|\*[^*]+?\*)', text):
        if not tok:
            continue
        if tok.startswith('**') and tok.endswith('**') and len(tok) > 4:
            r = p.add_run(tok[2:-2]); set_run(r, cn=cn, size=size, bold=True)
        elif tok.startswith('`') and tok.endswith('`') and len(tok) > 2:
            r = p.add_run(tok[1:-1])
            set_run(r, cn='Consolas', en='Consolas', size=size - 1)
            r.font.color.rgb = RGBColor(0x44, 0x44, 0x44)
        elif tok.startswith('*') and tok.endswith('*') and len(tok) > 2:
            r = p.add_run(tok[1:-1]); set_run(r, cn=cn, en='Times New Roman', size=size)
            r.italic = True
        else:
            r = p.add_run(tok); set_run(r, cn=cn, size=size, bold=bold)


def heading(doc, text, level):
    sz = {1: 16, 2: 14, 3: 12.5, 4: 12}[level]
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt({1: 18, 2: 14, 3: 10, 4: 8}[level])
    pf.space_after = Pt({1: 12, 2: 8, 3: 6, 4: 4}[level])
    pf.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
    pf.line_spacing = 1.3
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run(text)
    set_run(r, cn=HEAD_FONT_CN, en='Times New Roman', size=sz, bold=True)
    return p


def _set_cell_border(cell, **kw):
    """按边设置单元格边框（用于三线表）。"""
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    borders = tcPr.find(qn('w:tcBorders'))
    if borders is None:
        borders = OxmlElement('w:tcBorders')
        tcPr.append(borders)
    for edge in ('top', 'bottom', 'left', 'right'):
        if edge in kw:
            e = borders.find(qn('w:' + edge))
            if e is None:
                e = OxmlElement('w:' + edge)
                borders.append(e)
            for k, v in kw[edge].items():
                e.set(qn('w:' + k), str(v))


def table(doc, rows, caption=None):
    if not rows:
        return
    header, body = rows[0], rows[1:]
    t = doc.add_table(rows=len(rows), cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = True
    for j, h in enumerate(header):
        c = t.cell(0, j)
        c.text = ''
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(re.sub(r'\*\*', '', h).strip())
        set_run(r, cn=HEAD_FONT_CN, size=9.5, bold=True)
        _set_cell_border(c, top=dict(val='single', sz=12, color='000000'),
                        bottom=dict(val='single', sz=6, color='000000'))
    for i, row in enumerate(body, 1):
        for j, v in enumerate(row[:len(header)]):
            c = t.cell(i, j)
            c.text = ''
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j == 0 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            r = p.add_run(re.sub(r'\*\*|`', '', str(v)).strip())
            set_run(r, size=9.5)
        if i == len(body):
            for j in range(len(header)):
                _set_cell_border(t.cell(i, j), bottom=dict(val='single', sz=12, color='000000'))
    if caption:
        p = para(doc, caption, size=9.5, cn=BODY_FONT_CN,
                 align=WD_ALIGN_PARAGRAPH.CENTER, indent_first=False, space_before=3)
        for r_ in p.runs:
            r_.font.size = Pt(9.5)


def image(doc, path, caption=None):
    if not os.path.exists(path):
        return
    doc.add_picture(path, width=Cm(15.5))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if caption:
        para(doc, caption, size=9.5, align=WD_ALIGN_PARAGRAPH.CENTER,
             indent_first=False, space_before=2, space_after=8)


def convert(md_path, out_path, title=None):
    base = os.path.dirname(os.path.abspath(md_path))
    md = io_open(md_path)
    doc = Document()
    st = doc.styles['Normal']
    st.font.name = BODY_FONT_EN
    st.font.size = Pt(12)
    st.element.rPr.rFonts.set(qn('w:eastAsia'), BODY_FONT_CN)
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(2.8)
        s.top_margin = s.bottom_margin = Cm(2.5)

    lines = md.split('\n')
    i = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        s = ln.strip()

        # 图片
        m = re.match(r'!\[(.*?)\]\((.*?)\)', s)
        if m:
            cap = None
            if i + 2 < len(lines) and re.match(r'<p><em>图 ', lines[i + 2].strip()):
                cap = re.sub(r'</?p>|</?em>', '', lines[i + 2].strip())
            image(doc, os.path.join(base, m.group(2)), cap)
            i += 1
            continue
        # 图片题注单独一行
        if re.match(r'<p><em>图 ', s):
            para(doc, re.sub(r'</?p>|</?em>', '', s), size=9.5,
                 align=WD_ALIGN_PARAGRAPH.CENTER, indent_first=False)
            i += 1
            continue

        # 表格
        if s.startswith('|') and i + 1 < len(lines) and re.match(r'^\|[\s:|-]+\|$', lines[i + 1].strip()):
            rows = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                cells = [c.strip() for c in lines[i].strip().strip('|').split('|')]
                if not re.match(r'^[\s:|-]+$', lines[i].strip().strip('|').replace('|', '')):
                    rows.append(cells)
                i += 1
            cap = None
            if i < len(lines) and re.match(r'\*\*表\s', lines[i].strip()):
                cap = lines[i].strip().strip('*')
                i += 1
            table(doc, rows, cap)
            continue

        # 分隔线
        if re.match(r'^-{3,}$', s):
            i += 1
            continue

        # 标题
        m = re.match(r'^(#{1,4})\s+(.*)', s)
        if m:
            lv = len(m.group(1))
            txt = re.sub(r'\*\*|`', '', m.group(2)).strip()
            if lv == 1 and title and not doc.paragraphs:
                para(doc, title, size=18, bold=True, cn=HEAD_FONT_CN,
                     align=WD_ALIGN_PARAGRAPH.CENTER, indent_first=False, space_after=14)
            else:
                heading(doc, txt, lv)
            i += 1
            continue

        # 列表
        m = re.match(r'^[-*]\s+(.*)', s)
        if m:
            para(doc, '· ' + m.group(1), size=12, indent_first=False, space_after=2)
            i += 1
            continue
        if re.match(r'^\d+\.\s+', s):
            para(doc, s, size=12, indent_first=False, space_after=2)
            i += 1
            continue

        # 空行
        if not s:
            i += 1
            continue

        # 引文块（>开头）
        if s.startswith('>'):
            para(doc, s.lstrip('> '), size=11, cn=BODY_FONT_CN,
                 indent_first=False, space_after=4)
            i += 1
            continue

        # 正文
        para(doc, s, size=12, indent_first=not s.startswith('**'))
        i += 1

    doc.save(out_path)
    return out_path


def io_open(p):
    import io
    return io.open(p, encoding='utf-8').read()


if __name__ == '__main__':
    src = sys.argv[1]
    dst = sys.argv[2]
    ttl = None
    if '--title' in sys.argv:
        ttl = sys.argv[sys.argv.index('--title') + 1]
    out = convert(src, dst, ttl)
    print('写出 %s（%.1f KB）' % (out, os.path.getsize(out) / 1024))