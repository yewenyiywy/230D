"""Render the project report from its Markdown source and generated figures."""

from __future__ import annotations

import argparse
import html
import io
import re
import tempfile
from pathlib import Path

from matplotlib import get_data_path
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import math_to_image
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
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

NAVY = colors.HexColor("#172949")
TEAL = colors.HexColor("#066e71")
GREY = colors.HexColor("#52627b")


def register_fonts():
    """STIX, a Times-style serif with wide symbol coverage that ships with matplotlib."""
    folder = Path(get_data_path()) / "fonts" / "ttf"
    for name, file in (
        ("Serif", "STIXGeneral"),
        ("Serif-Bold", "STIXGeneralBol"),
        ("Serif-Italic", "STIXGeneralItalic"),
        ("Serif-BoldItalic", "STIXGeneralBolIta"),
    ):
        pdfmetrics.registerFont(TTFont(name, str(folder / f"{file}.ttf")))
    pdfmetrics.registerFont(TTFont("DejaVu-Mono", str(folder / "DejaVuSansMono.ttf")))
    pdfmetrics.registerFontFamily(
        "Serif",
        normal="Serif",
        bold="Serif-Bold",
        italic="Serif-Italic",
        boldItalic="Serif-BoldItalic",
    )


# Unicode super- and subscripts the serif font lacks, set as real super- and subscripts.
SUPER = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺ⁱⁿ", "0123456789−+in", strict=True))
SUB = dict(zip("₀₁₂₃₄₅₆₇₈₉ᵢⱼₖₘₙₜ", "0123456789ijkmnt", strict=True))


def scripts(text):
    text = re.sub(
        f"[{''.join(SUPER)}]+",
        lambda m: "<super>" + "".join(SUPER[c] for c in m.group()) + "</super>",
        text,
    )
    return re.sub(
        f"[{''.join(SUB)}]+",
        lambda m: "<sub>" + "".join(SUB[c] for c in m.group()) + "</sub>",
        text,
    )


def style(name, **kwargs):
    return ParagraphStyle(
        name,
        fontName=kwargs.pop("fontName", "Serif"),
        textColor=kwargs.pop("textColor", NAVY),
        **kwargs,
    )


MATH_DIR = Path(tempfile.mkdtemp(prefix="paper-math-"))
MATH_CACHE = {}


def inline_math(tex, size):
    """One inline formula as an image tag that sits on the text baseline."""
    key = (tex, size)
    if key not in MATH_CACHE:
        path = MATH_DIR / f"{len(MATH_CACHE)}.png"
        depth = math_to_image(
            f"${tex}$",
            str(path),
            dpi=400,
            format="png",
            color="#172949",
            prop=FontProperties(size=size, math_fontfamily="stix"),
        )
        graphic = Image(str(path))
        width, height = graphic.imageWidth * 72 / 400, graphic.imageHeight * 72 / 400
        MATH_CACHE[key] = (
            f'<img src="{path}" width="{width:.2f}" height="{height:.2f}" valign="{-depth:.2f}"/>'
        )
    return MATH_CACHE[key]


def inline(text, size=10.4):
    # Inline math is $...$ whose opening dollar is not followed by a digit or a space,
    # so that money amounts such as $1 are left alone.
    tokens = re.split(
        r"(\[[^\]]+\]\(https?://[^)]+\)|\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\$(?![\d\s])[^$\n]*?(?<!\s)\$)",
        text,
    )
    rendered = []
    for token in tokens:
        link = re.fullmatch(r"\[([^\]]+)\]\((https?://[^)]+)\)", token)
        if len(token) > 2 and token.startswith("$") and token.endswith("$"):
            rendered.append(inline_math(token[1:-1], size))
        elif link:
            label, url = link.groups()
            rendered.append(
                f'<a href="{html.escape(url)}" color="#066e71">{scripts(html.escape(label))}</a>'
            )
        elif token.startswith("**") and token.endswith("**"):
            rendered.append(f"<b>{scripts(html.escape(token[2:-2]))}</b>")
        elif len(token) > 2 and token.startswith("*") and token.endswith("*"):
            rendered.append(f"<i>{scripts(html.escape(token[1:-1]))}</i>")
        elif token.startswith("`") and token.endswith("`"):
            rendered.append(html.escape(token[1:-1]))
        else:
            rendered.append(scripts(html.escape(token)))
    return "".join(rendered)


def equation(source, width):
    """Draw one display formula with matplotlib's TeX subset; ``\\tag{n}`` becomes its number."""
    tag = re.search(r"\\tag\{([^}]+)\}", source)
    tex = re.sub(r"\\tag\{[^}]+\}", "", source).strip()
    buffer = io.BytesIO()
    math_to_image(
        f"${tex}$",
        buffer,
        dpi=400,
        format="png",
        color="#172949",
        prop=FontProperties(size=10.5, math_fontfamily="stix"),
    )
    buffer.seek(0)
    graphic = Image(buffer)
    graphic.drawWidth = graphic.imageWidth * 72 / 400
    graphic.drawHeight = graphic.imageHeight * 72 / 400
    number = Paragraph(f"({tag.group(1)})" if tag else "", style("eqno", fontSize=8.6, alignment=2))
    row = Table([[graphic, number]], colWidths=[width - 34, 34])
    row.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (0, 0), 22),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return row


def decorator(canvas, doc):
    width, height = letter
    canvas.setTitle(doc.title)
    canvas.setAuthor("MFE 230D course project")
    canvas.setFillColor(TEAL)
    canvas.setFont("Serif-Bold", 7.5)
    canvas.drawString(doc.leftMargin, height - 35, "MFE 230D  /  DERIVATIVES FINAL PROJECT")
    canvas.setStrokeColor(colors.HexColor("#cbd8df"))
    canvas.line(doc.leftMargin, height - 44, width - doc.rightMargin, height - 44)
    canvas.line(doc.leftMargin, 43, width - doc.rightMargin, 43)
    canvas.setFont("Serif", 7.5)
    canvas.setFillColor(GREY)
    canvas.drawString(doc.leftMargin, 28, "DEEP BSDE PRICING AND HEDGING WITH MLP AND KAN NETWORKS")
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
    title = style("title", fontSize=27, leading=31, fontName="Serif-Bold", spaceAfter=10)
    section = style(
        "section",
        fontSize=16,
        leading=20,
        fontName="Serif-Bold",
        spaceBefore=13,
        spaceAfter=7,
        keepWithNext=True,
    )
    subsub = style(
        "subsub",
        fontSize=10.6,
        leading=13.6,
        fontName="Serif-Bold",
        spaceBefore=8,
        spaceAfter=4,
        keepWithNext=True,
    )
    sub = style(
        "sub",
        fontSize=12,
        leading=15,
        fontName="Serif-Bold",
        spaceBefore=10,
        spaceAfter=5,
        keepWithNext=True,
    )
    body = style("body", fontSize=10.4, leading=13.4, spaceAfter=7, alignment=TA_LEFT)
    lead = style("lead", fontSize=10.4, leading=14.2)
    item = style(
        "item", fontSize=10.4, leading=13.4, spaceAfter=4, leftIndent=14, firstLineIndent=-14
    )
    caption = style("caption", fontSize=9.2, leading=12)
    note = style("note", fontSize=8.6, leading=11.2, textColor=GREY)
    code = style("code", fontSize=7.9, leading=10.8, fontName="DejaVu-Mono")
    reference = style("reference", fontSize=8.8, leading=11.4, spaceAfter=3)
    cell = style("cell", fontSize=8.9, leading=11.2)
    header = style(
        "header", fontSize=8.9, leading=11.2, fontName="Serif-Bold", textColor=colors.white
    )
    figure_value = style("figure_value", fontSize=17, leading=21, fontName="Serif-Bold")
    figure_text = style("figure_text", fontSize=8.0, leading=11, textColor=GREY)
    story = []
    in_references = False
    blocks = re.split(r"\n\s*\n", manuscript)
    index = 0

    def under(text, width, align, base):
        """Text set beneath a figure or table: centred if it fits on one line, else left-aligned."""
        text = " ".join(text.splitlines())
        plain = re.sub(r"[*`$\\{}]", "", text)
        fits = pdfmetrics.stringWidth(plain, base.fontName, base.fontSize) <= width
        look = ParagraphStyle(
            base.name + ("_c" if fits else "_l"), parent=base, alignment=1 if fits else 0
        )
        cell = Table(
            [[Paragraph(inline(text, base.fontSize), look)]], colWidths=[width], hAlign=align
        )
        cell.setStyle(
            TableStyle(
                [
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                ]
            )
        )
        return cell

    def trailer(width, align):
        """The numbered caption and the note that follow a figure, table or algorithm."""
        nonlocal index
        parts = []
        if index < len(blocks) and re.match(r"(Figure|Table|Algorithm) \d+\. ", blocks[index]):
            label, rest = blocks[index].split(". ", 1)
            parts.append(under(f"**{label}.** {rest}", width, align, caption))
            index += 1
        if index < len(blocks) and blocks[index].startswith("Note. "):
            parts.append(under(blocks[index].removeprefix("Note. "), width, align, note))
            index += 1
        return [*parts, Spacer(1, 12)]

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
        elif block.startswith("$$") and block.endswith("$$"):
            story.append(equation(" ".join(block[2:-2].split()), doc.width))
        elif block.startswith("```"):
            # Pseudocode: kept verbatim in a shaded box.
            listing = Preformatted("\n".join(block.splitlines()[1:-1]), code)
            box = Table([[listing]], colWidths=[doc.width])
            box.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eef5f5")),
                        ("LEFTPADDING", (0, 0), (-1, -1), 10),
                        ("TOPPADDING", (0, 0), (-1, -1), 8),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                    ]
                )
            )
            story.append(KeepTogether([box, *trailer(doc.width, "LEFT")]))
        elif block.startswith("# "):
            story.append(Paragraph(inline(block[2:]), title))
        elif block.startswith("## "):
            in_references = block == "## References"
            story.append(Paragraph(inline(block[3:]), section))
        elif block.startswith("#### "):
            story.append(Paragraph(inline(block[5:]), subsub))
        elif block.startswith("### "):
            story.append(Paragraph(inline(block[4:]), sub))
        elif block.startswith("> "):
            # A callout: the conclusion of a section, set apart in a shaded box.
            text = " ".join(line.removeprefix("> ") for line in block.splitlines())
            box = Table([[Paragraph(inline(text), lead)]], colWidths=[doc.width])
            box.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eef5f5")),
                        ("LINEBEFORE", (0, 0), (0, -1), 2.5, TEAL),
                        ("LEFTPADDING", (0, 0), (-1, -1), 11),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                        ("TOPPADDING", (0, 0), (-1, -1), 8),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                    ]
                )
            )
            story.extend([Spacer(1, 4), KeepTogether([box]), Spacer(1, 10)])
        elif block.startswith("|"):
            raw = [line.strip("| ").split("|") for line in block.splitlines()]
            cooked = [
                [
                    Paragraph(inline(item.strip(), 8.9), header if row == 0 else cell)
                    for item in cells
                ]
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
            story.append(KeepTogether([table, *trailer(doc.width, "LEFT")]))
        elif block.startswith("!["):
            # A figure: the image, then its numbered caption and any note directly beneath it.
            path = source.parent / re.fullmatch(r"!\[[^\]]*\]\(([^)]+)\)", block).group(1)
            graphic = Image(str(path))
            ratio = graphic.imageHeight / graphic.imageWidth
            # Full width, unless that would make a narrow figure taller than a third of the page.
            graphic.drawWidth = min(0.92 * doc.width, 215 / ratio)
            graphic.drawHeight = graphic.drawWidth * ratio
            graphic.hAlign = "CENTER"
            story.append(
                KeepTogether([Spacer(1, 4), graphic, *trailer(graphic.drawWidth, "CENTER")])
            )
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
