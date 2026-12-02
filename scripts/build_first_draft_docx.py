"""Build the formatted Word draft from reports/first_paper_draft.md."""
from pathlib import Path
import re

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports" / "first_paper_draft.md"
OUTPUT = ROOT / "reports" / "MessWise_First_Draft.docx"


def shade(cell, color):
    props = cell._tc.get_or_add_tcPr()
    fill = OxmlElement("w:shd")
    fill.set(qn("w:fill"), color)
    props.append(fill)


def set_repeat_table_header(row):
    props = row._tr.get_or_add_trPr()
    repeat = OxmlElement("w:tblHeader")
    repeat.set(qn("w:val"), "true")
    props.append(repeat)


def prevent_row_split(row):
    props = row._tr.get_or_add_trPr()
    no_split = OxmlElement("w:cantSplit")
    props.append(no_split)


def add_inline(paragraph, text):
    # Handle the draft's simple Markdown bold/italic conventions.
    parts = re.split(r"(\*\*.*?\*\*|\*[^*]+\*)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("*") and part.endswith("*"):
            run = paragraph.add_run(part[1:-1])
            run.italic = True
        else:
            paragraph.add_run(part.replace("\\(", "").replace("\\)", "").replace("`", ""))


def add_table(document, lines):
    rows = [[x.strip() for x in line.strip().strip("|").split("|")] for line in lines]
    rows = [row for row in rows if not all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in row)]
    table = document.add_table(rows=1, cols=len(rows[0]))
    table.style = "Table Grid"
    table.autofit = True
    for row_index, values in enumerate(rows):
        cells = table.rows[0].cells if row_index == 0 else table.add_row().cells
        for cell, value in zip(cells, values):
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.space_before = Pt(1)
            add_inline(p, value)
            for run in p.runs:
                run.font.name = "Times New Roman"
                run.font.size = Pt(8.2)
                if row_index == 0:
                    run.bold = True
            if row_index == 0:
                shade(cell, "E7F0E9")
        if row_index == 0:
            set_repeat_table_header(table.rows[0])
        prevent_row_split(table.rows[row_index])
    document.add_paragraph().paragraph_format.space_after = Pt(2)


def main():
    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.27), Inches(11.69)
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.7)
    section.left_margin = Inches(0.85)
    section.right_margin = Inches(0.85)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.08
    for style_name, size, color in [("Heading 1", 14, "1E5631"), ("Heading 2", 11.5, "1E5631")]:
        style = doc.styles[style_name]
        style.font.name = "Arial"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.space_before = Pt(10)
        style.paragraph_format.space_after = Pt(4)

    title_done = False
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith("|_") or (line.startswith("|") and "|" in line[1:]):
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i])
                i += 1
            add_table(doc, block)
            continue
        if line.startswith("# "):
            text = line[2:]
            if not title_done:
                p = doc.add_paragraph(style="Normal")
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_after = Pt(10)
                run = p.add_run(text)
                run.font.name = "Arial"
                run.font.size = Pt(20)
                run.font.bold = True
                run.font.color.rgb = RGBColor(25, 50, 38)
                title_done = True
            else:
                doc.add_heading(text, level=1)
            i += 1
            continue
        if line.startswith("## "):
            doc.add_heading(line[3:], level=1)
            i += 1
            continue
        if line.startswith("### "):
            doc.add_heading(line[4:], level=2)
            i += 1
            continue
        if line.startswith("> "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.right_indent = Inches(0.25)
            p.paragraph_format.space_after = Pt(4)
            for run in p.add_run(line[2:]),:
                run.italic = True
                run.font.size = Pt(9)
                run.font.color.rgb = RGBColor(80, 90, 84)
            i += 1
            continue
        if re.match(r"^\d+\. ", line):
            p = doc.add_paragraph()
            number, content = line.split(". ", 1)
            p.paragraph_format.left_indent = Inches(0.2)
            p.paragraph_format.first_line_indent = Inches(-0.2)
            p.add_run(f"{number}. ")
            add_inline(p, content)
            i += 1
            continue
        if line.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            add_inline(p, line[2:])
            i += 1
            continue
        p = doc.add_paragraph()
        add_inline(p, line)
        i += 1

    doc.core_properties.title = "MessWise First Research Draft"
    doc.core_properties.subject = "Food preparation, waste monitoring, and surplus allocation decision support"
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
