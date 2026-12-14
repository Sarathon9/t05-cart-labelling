"""Render the JBI manuscript from markdown to a submission-ready .docx.

No pandoc on this machine, so the conversion is explicit: headings, inline
bold/italic/superscript, pipe tables, and the line-numbering / page-number
furniture Elsevier expects. Formatting only -- the script never edits wording.

Usage:  python manuscript/build_docx.py
"""

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

SRC = Path(r"D:\t05\manuscript\manuscript_jbi.md")
OUT = Path(r"D:\t05\manuscript\manuscript_jbi.docx")

BODY_FONT = "Times New Roman"
BODY_SIZE = Pt(12)
TABLE_SIZE = Pt(9)

INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|\^[^\^]+\^|`[^`]+`)")


def add_runs(par, text, base_bold=False, size=None):
    """Split a line into bold / italic / superscript / monospace runs."""
    text = text.replace("\\*", "*")
    for part in INLINE.split(text):
        if not part:
            continue
        bold = base_bold
        italic = False
        sup = False
        mono = False
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            part, bold = part[2:-2], True
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            part, italic = part[1:-1], True
        elif part.startswith("^") and part.endswith("^") and len(part) > 2:
            part, sup = part[1:-1], True
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            part, mono = part[1:-1], True
        run = par.add_run(part)
        run.bold = bold
        run.italic = italic
        if sup:
            run.font.superscript = True
        if mono:
            run.font.name = "Consolas"
            run.font.size = Pt(11)
        elif size is not None:
            run.font.size = size


def style_paragraph(par, spacing=2.0, before=0, after=0, align=None):
    pf = par.paragraph_format
    pf.line_spacing = spacing
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    if align is not None:
        par.alignment = align


def add_line_numbers(section):
    """Continuous line numbering, inserted where the schema allows it."""
    sectPr = section._sectPr
    ln = OxmlElement("w:lnNumType")
    ln.set(qn("w:countBy"), "1")
    ln.set(qn("w:restart"), "continuous")
    ln.set(qn("w:distance"), "360")
    cols = sectPr.find(qn("w:cols"))
    if cols is not None:
        cols.addprevious(ln)
    else:
        sectPr.append(ln)


def add_page_number(section):
    par = section.footer.paragraphs[0]
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    run = OxmlElement("w:r")
    txt = OxmlElement("w:t")
    txt.text = "1"
    run.append(txt)
    fld.append(run)
    par._p.append(fld)


def repeat_header(row):
    trPr = row._tr.get_or_add_trPr()
    el = OxmlElement("w:tblHeader")
    el.set(qn("w:val"), "true")
    trPr.append(el)


def build_table(doc, rows, width_total_cm):
    ncols = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=ncols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for i, cells in enumerate(rows):
        for j in range(ncols):
            cell = table.cell(i, j)
            text = cells[j] if j < len(cells) else ""
            par = cell.paragraphs[0]
            style_paragraph(par, spacing=1.0)
            add_runs(par, text, base_bold=(i == 0), size=TABLE_SIZE)
    repeat_header(table.rows[0])
    doc.add_paragraph()


def parse_table_row(line):
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [c.strip() for c in line.split("|")]


def is_separator(line):
    s = line.strip().strip("|")
    return bool(s) and set(s) <= set("-:| ") and "-" in s


def main():
    if not SRC.exists():
        sys.exit(f"source not found: {SRC}")
    lines = SRC.read_text(encoding="utf-8").split("\n")

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = BODY_SIZE
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)

    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    for attr in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(sec, attr, Cm(2.54))
    add_line_numbers(sec)
    add_page_number(sec)

    i = 0
    n = len(lines)
    first_paragraph = True
    while i < n:
        raw = lines[i]
        line = raw.rstrip()
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped.startswith("|") and i + 1 < n and is_separator(lines[i + 1]):
            rows = [parse_table_row(stripped)]
            i += 2
            while i < n and lines[i].strip().startswith("|"):
                rows.append(parse_table_row(lines[i]))
                i += 1
            build_table(doc, rows, 16)
            continue

        if stripped == "---":
            i += 1
            continue

        if stripped.startswith("### "):
            par = doc.add_paragraph()
            style_paragraph(par, spacing=1.0, before=10, after=4)
            add_runs(par, stripped[4:], base_bold=True)
            i += 1
            continue

        if stripped.startswith("## "):
            par = doc.add_paragraph()
            style_paragraph(par, spacing=1.0, before=14, after=6)
            add_runs(par, stripped[3:], base_bold=True)
            i += 1
            continue

        if stripped.startswith("# "):
            par = doc.add_paragraph()
            style_paragraph(par, spacing=1.0, before=0, after=10)
            for run in ():
                pass
            add_runs(par, stripped[2:], base_bold=True)
            par.runs[0].font.size = Pt(16)
            i += 1
            continue

        if stripped.startswith("- "):
            par = doc.add_paragraph(style="List Bullet")
            style_paragraph(par, spacing=2.0, before=0, after=0)
            add_runs(par, stripped[2:])
            i += 1
            continue

        par = doc.add_paragraph()
        style_paragraph(par, spacing=2.0, before=0, after=0)
        add_runs(par, stripped)
        first_paragraph = False
        i += 1

    doc.save(OUT)
    print(f"written: {OUT}")
    print(f"paragraphs: {len(doc.paragraphs)} | tables: {len(doc.tables)}")


if __name__ == "__main__":
    main()
