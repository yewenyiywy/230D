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
    tokens = re.split(r"(\[[^\]]+\]\(https?://[^)]+\)|\*\*[^*]+\*\*|`[^`]+`)", text)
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
    caption = style("caption", fontSize=8.0, leading=12, spaceAfter=10, textColor=GREY)
    reference = style("reference", fontSize=8.0, leading=11, spaceAfter=3)
    cell = style("cell", fontSize=8.0, leading=11)
    header = style(
        "header", fontSize=8.0, leading=11, fontName="DejaVu-Bold", textColor=colors.white
    )
    story = []
    pending_figure = None
    in_references = False
    blocks = re.split(r"\n\s*\n", manuscript)
    for block in blocks:
        if pending_figure is not None and not block.startswith("Figure"):
            story.append(pending_figure)
            pending_figure = None
        if block == "<!-- pagebreak -->":
            story.append(PageBreak())
        elif block.startswith("# "):
            story.append(Paragraph(inline(block[2:]), title))
        elif block.startswith("## "):
            in_references = block == "## References"
            story.append(Paragraph(inline(block[3:]), section))
        elif block.startswith("### "):
            story.append(Paragraph(inline(block[4:]), sub))
        elif block.startswith("|"):
            raw = [line.strip("| ").split("|") for line in block.splitlines()]
            cooked = [
                [Paragraph(inline(item.strip()), header if index == 0 else cell) for item in row]
                for index, row in enumerate(raw)
                if index != 1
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
        elif figure := re.fullmatch(r"!\[[^\]]*\]\(([^)]+)\)", block):
            path = source.parent / figure.group(1)
            graphic = Image(str(path))
            ratio = graphic.imageHeight / graphic.imageWidth
            graphic.drawWidth = 0.92 * doc.width
            graphic.drawHeight = graphic.drawWidth * ratio
            pending_figure = graphic
        elif pending_figure is not None:
            story.append(KeepTogether([pending_figure, Paragraph(inline(block), caption)]))
            pending_figure = None
        elif block.startswith("- "):
            list_style = reference if in_references else body
            story.extend(
                Paragraph("• " + inline(line[2:]), list_style) for line in block.splitlines()
            )
        else:
            story.append(Paragraph(inline(" ".join(block.splitlines())), body))
    if pending_figure is not None:
        story.append(pending_figure)
    doc.build(story, onFirstPage=decorator, onLaterPages=decorator)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("report/paper.md"))
    parser.add_argument("--out", type=Path, default=Path("report/paper.pdf"))
    args = parser.parse_args()
    report(args.source, args.out)


if __name__ == "__main__":
    main()
