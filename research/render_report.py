"""Render the project report from its Markdown source and generated figures."""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

from matplotlib import get_data_path
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

NAVY = colors.HexColor("#172949")
TEAL = colors.HexColor("#066e71")
GREY = colors.HexColor("#52627b")


def register_fonts():
    folder = Path(get_data_path()) / "fonts" / "ttf"
    for name, suffix in (("DejaVu", ""), ("DejaVu-Bold", "-Bold"), ("DejaVu-Italic", "-Oblique")):
        pdfmetrics.registerFont(TTFont(name, str(folder / f"DejaVuSans{suffix}.ttf")))
    pdfmetrics.registerFontFamily(
        "DejaVu",
        normal="DejaVu",
        bold="DejaVu-Bold",
        italic="DejaVu-Italic",
        boldItalic="DejaVu-Bold",
    )


def style(name, **kwargs):
    return ParagraphStyle(
        name,
        fontName=kwargs.pop("fontName", "DejaVu"),
        textColor=kwargs.pop("textColor", NAVY),
        **kwargs,
    )


def inline(text):
    tokens = re.split(r"(\[[^\]]+\]\(https?://[^)]+\)|\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text)
    rendered = []
    for token in tokens:
        link = re.fullmatch(r"\[([^\]]+)\]\((https?://[^)]+)\)", token)
        if link:
            label, url = link.groups()
            rendered.append(
                f'<a href="{html.escape(url)}" color="#066e71">{html.escape(label)}</a>'
            )
        elif token.startswith("**") and token.endswith("**"):
            rendered.append(f"<b>{html.escape(token[2:-2])}</b>")
        elif len(token) > 2 and token.startswith("*") and token.endswith("*"):
            rendered.append(f"<i>{html.escape(token[1:-1])}</i>")
        elif token.startswith("`") and token.endswith("`"):
            rendered.append(html.escape(token[1:-1]))
        else:
            rendered.append(html.escape(token))
    return "".join(rendered)


def decorator(canvas, doc):
    width, height = letter
    canvas.setTitle(doc.title)
    canvas.setAuthor("MFE 230D course project")
    canvas.setFillColor(TEAL)
    canvas.setFont("DejaVu-Bold", 7.5)
    canvas.drawString(doc.leftMargin, height - 35, "MFE 230D  /  DERIVATIVES FINAL PROJECT")
    canvas.setStrokeColor(colors.HexColor("#cbd8df"))
    canvas.line(doc.leftMargin, height - 44, width - doc.rightMargin, height - 44)
    canvas.line(doc.leftMargin, 43, width - doc.rightMargin, 43)
    canvas.setFont("DejaVu", 7.5)
    canvas.setFillColor(GREY)
    canvas.drawString(doc.leftMargin, 28, "DEEP BSDE PRICING WITH MLP AND KAN NETWORKS")
    canvas.drawRightString(width - doc.rightMargin, 28, str(doc.page))


def report(source, target):
    register_fonts()
    manuscript = source.read_text().strip()
    doc = SimpleDocTemplate(
        str(target),
        title=manuscript.splitlines()[0].removeprefix("# "),
        pagesize=letter,
        rightMargin=49,
        leftMargin=49,
        topMargin=60,
        bottomMargin=52,
    )
    title = style("title", fontSize=26, leading=31, fontName="DejaVu-Bold", spaceAfter=10)
    section = style(
        "section",
        fontSize=15,
        leading=20,
        fontName="DejaVu-Bold",
        spaceBefore=13,
        spaceAfter=7,
        keepWithNext=True,
    )
    sub = style(
        "sub",
        fontSize=11,
        leading=15,
        fontName="DejaVu-Bold",
        spaceBefore=10,
        spaceAfter=5,
        keepWithNext=True,
    )
    body = style("body", fontSize=9.3, leading=12.5, spaceAfter=7, alignment=TA_LEFT)
    lead = style("lead", fontSize=10.8, leading=15.2, spaceAfter=10)
    item = style(
        "item", fontSize=9.3, leading=12.5, spaceAfter=4, leftIndent=14, firstLineIndent=-14
    )
    caption = style(
        "caption", fontSize=8.6, leading=12, spaceBefore=4, spaceAfter=5, fontName="DejaVu-Bold"
    )
    note = style("note", fontSize=7.8, leading=11, spaceAfter=10, textColor=GREY)
    reference = style("reference", fontSize=8.0, leading=11, spaceAfter=3)
    cell = style("cell", fontSize=8.0, leading=11)
    header = style(
        "header", fontSize=8.0, leading=11, fontName="DejaVu-Bold", textColor=colors.white
    )
    figure_value = style("figure_value", fontSize=17, leading=21, fontName="DejaVu-Bold")
    figure_text = style("figure_text", fontSize=8.0, leading=11, textColor=GREY)
    story = []
    in_references = False
    blocks = re.split(r"\n\s*\n", manuscript)
    index = 0
    while index < len(blocks):
        block = blocks[index]
        index += 1
        if block == "<!-- pagebreak -->":
            story.append(PageBreak())
        elif block.startswith("<!-- stats -->"):
            # Headline numbers: "- **value** what it measures", two to a row.
            cells = []
            for line in block.splitlines()[1:]:
                value, text = re.fullmatch(r"- \*\*([^*]+)\*\* (.+)", line).groups()
                colour = TEAL if len(cells) % 2 == 0 else NAVY
                cells.append(
                    [
                        Paragraph(
                            f'<font color="{colour.hexval()}">{inline(value)}</font>', figure_value
                        ),
                        Paragraph(inline(text), figure_text),
                    ]
                )
            rows = [cells[start : start + 2] for start in range(0, len(cells), 2)]
            box = Table(rows, colWidths=[doc.width / 2] * 2, hAlign="LEFT")
            box.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eef5f5")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 10),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                        ("TOPPADDING", (0, 0), (-1, -1), 7),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                    ]
                )
            )
            story.extend([box, Spacer(1, 9)])
        elif block.startswith("# "):
            story.append(Paragraph(inline(block[2:]), title))
        elif block.startswith("## "):
            in_references = block == "## References"
            story.append(Paragraph(inline(block[3:]), section))
        elif block.startswith("### "):
            story.append(Paragraph(inline(block[4:]), sub))
        elif block.startswith("> "):
            # The lead: the section's finding, stated before the evidence.
            text = " ".join(line.removeprefix("> ") for line in block.splitlines())
            story.append(Paragraph(inline(text), lead))
        elif block.startswith("|"):
            raw = [line.strip("| ").split("|") for line in block.splitlines()]
            cooked = [
                [Paragraph(inline(item.strip()), header if row == 0 else cell) for item in cells]
                for row, cells in enumerate(raw)
                if row != 1
            ]
            count = len(cooked[0])
            widths = [doc.width * 0.31] + [doc.width * 0.69 / (count - 1)] * (count - 1)
            table = Table(cooked, colWidths=widths, hAlign="LEFT", repeatRows=1)
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                        (
                            "ROWBACKGROUNDS",
                            (0, 1),
                            (-1, -1),
                            [colors.HexColor("#eef5f5"), colors.white],
                        ),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("TOPPADDING", (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ]
                )
            )
            story.extend([table, Spacer(1, 7)])
        elif block.startswith("Figure ") and index < len(blocks) and blocks[index].startswith("!["):
            # A figure is its finding (above), the image, and a note on what is plotted (below).
            path = source.parent / re.fullmatch(r"!\[[^\]]*\]\(([^)]+)\)", blocks[index]).group(1)
            index += 1
            graphic = Image(str(path))
            ratio = graphic.imageHeight / graphic.imageWidth
            graphic.drawWidth = 0.92 * doc.width
            graphic.drawHeight = graphic.drawWidth * ratio
            group = [Paragraph(inline(block), caption), graphic]
            if index < len(blocks) and blocks[index].startswith("Note. "):
                group.append(Paragraph(inline(blocks[index].removeprefix("Note. ")), note))
                index += 1
            story.append(KeepTogether(group))
        elif block.startswith("Table "):
            keep = ParagraphStyle("table_caption", parent=caption, keepWithNext=True)
            story.append(Paragraph(inline(" ".join(block.splitlines())), keep))
        elif block.startswith("Note. "):
            story.append(Paragraph(inline(block.removeprefix("Note. ")), note))
        elif block.startswith("- ") or re.match(r"\d+\. ", block):
            for line in block.splitlines():
                if in_references:
                    story.append(Paragraph("• " + inline(line[2:]), reference))
                else:
                    mark, text = line.split(" ", 1)
                    story.append(
                        Paragraph(("•" if mark == "-" else mark) + "  " + inline(text), item)
                    )
            story.append(Spacer(1, 3))
        else:
            story.append(Paragraph(inline(" ".join(block.splitlines())), body))
    doc.build(story, onFirstPage=decorator, onLaterPages=decorator)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("report/paper.md"))
    parser.add_argument("--out", type=Path, default=Path("report/paper.pdf"))
    args = parser.parse_args()
    report(args.source, args.out)


if __name__ == "__main__":
    main()
