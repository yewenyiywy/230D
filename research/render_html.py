"""Render the paper's Markdown as one self-contained HTML page (formulas drawn by MathJax)."""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import base64
import html
import re
from pathlib import Path

MATH = r"\$(?![\d\s])[^$\n]*?(?<!\s)\$"
TOKEN = re.compile(rf"(\[[^\]]+\]\(https?://[^)]+\)|\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|{MATH})")
CAPTION = re.compile(r"(Figure|Table|Algorithm) \d+\. ")

STYLE = """
:root { --navy:#172949; --teal:#066e71; --pale:#eef5f5; --grey:#5b6673; --rule:#d5dee0; }
* { box-sizing: border-box; }
body { margin:0; background:#f6f8f8; color:var(--navy);
  font: 17px/1.62 Georgia, "Iowan Old Style", "Times New Roman", serif; }
main { max-width: 860px; margin: 0 auto; padding: 56px 48px 96px; background:#fff;
  box-shadow: 0 0 0 1px var(--rule); }
h1 { font-size: 2.15rem; line-height: 1.18; margin: 0 0 .5rem; letter-spacing: -.01em; }
h2 { font-size: 1.5rem; margin: 2.8rem 0 .7rem; padding-top: 1.1rem; border-top: 1px solid var(--rule); }
h3 { font-size: 1.17rem; margin: 2rem 0 .5rem; }
h4 { font-size: 1.02rem; margin: 1.6rem 0 .4rem; }
p { margin: 0 0 .95rem; }
a { color: var(--teal); text-decoration: none; }
a:hover { text-decoration: underline; }
code { font: .86em/1.4 "SF Mono", Menlo, Consolas, monospace; }
ol, ul { padding-left: 1.4rem; margin: 0 0 1rem; }
li { margin-bottom: .45rem; }
figure { margin: 1.7rem 0 1.9rem; }
figure img { display:block; max-width:100%; max-height: 430px; margin: 0 auto; }
figcaption { font-size: .88rem; line-height: 1.45; margin-top: .6rem; text-align: center; }
figcaption.long { text-align: left; }
.note { font-size: .82rem; line-height: 1.45; color: var(--grey); margin-top: .3rem; text-align: center; }
.note.long { text-align: left; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: .86rem; line-height: 1.4; }
th { background: var(--navy); color:#fff; text-align:left; padding: .5rem .6rem; font-weight:600; }
td { padding: .45rem .6rem; vertical-align: top; }
tbody tr:nth-child(odd) { background: var(--pale); }
pre { background: var(--pale); padding: .9rem 1rem; overflow-x: auto; margin: 0;
  font: .78rem/1.5 "SF Mono", Menlo, Consolas, monospace; }
.equation { overflow-x: auto; margin: .2rem 0 .9rem; }
blockquote { margin: 1.6rem 0; padding: .9rem 1.1rem; background: var(--pale);
  border-left: 4px solid var(--teal); }
blockquote p { margin: 0; }
.refs li { font-size: .9rem; }
@media (max-width: 700px) { main { padding: 28px 18px 60px; } body { font-size: 16px; } }
@media print { body { background:#fff; } main { box-shadow:none; max-width:none; padding:0; } }
"""

MATHJAX = """<script>
window.MathJax = { tex: { inlineMath: [['\\\\(', '\\\\)']], displayMath: [['\\\\[', '\\\\]']], tags: 'none' },
                   svg: { fontCache: 'global' } };
</script>
<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>"""


def inline(text):
    parts = []
    for token in TOKEN.split(text):
        link = re.fullmatch(r"\[([^\]]+)\]\((https?://[^)]+)\)", token)
        if len(token) > 2 and token.startswith("$") and token.endswith("$"):
            parts.append(r"\(" + html.escape(token[1:-1]) + r"\)")
        elif link:
            parts.append(f'<a href="{html.escape(link.group(2))}">{html.escape(link.group(1))}</a>')
        elif token.startswith("**") and token.endswith("**"):
            parts.append(f"<strong>{html.escape(token[2:-2])}</strong>")
        elif len(token) > 2 and token.startswith("*") and token.endswith("*"):
            parts.append(f"<em>{html.escape(token[1:-1])}</em>")
        elif token.startswith("`") and token.endswith("`"):
            parts.append(f"<code>{html.escape(token[1:-1])}</code>")
        else:
            parts.append(html.escape(token))
    return "".join(parts)


def page(source, bundle=None):
    blocks = re.split(r"\n\s*\n", source.read_text(encoding="utf-8").strip())
    out, index, title, references = [], 0, "", False

    def trailer():
        """The numbered caption and the note that follow a figure, table or algorithm."""
        nonlocal index
        parts = []
        if index < len(blocks) and CAPTION.match(blocks[index]):
            label, rest = " ".join(blocks[index].splitlines()).split(". ", 1)
            long = " long" if len(rest) > 105 else ""
            parts.append(
                f'<figcaption class="{long.strip()}"><strong>{label}.</strong> {inline(rest)}</figcaption>'
            )
            index += 1
        if index < len(blocks) and blocks[index].startswith("Note. "):
            text = " ".join(blocks[index].removeprefix("Note. ").splitlines())
            long = " long" if len(text) > 115 else ""
            parts.append(f'<div class="note{long}">{inline(text)}</div>')
            index += 1
        return "".join(parts)

    while index < len(blocks):
        block = blocks[index]
        index += 1
        if block.startswith("<!--"):
            continue
        if block.startswith("$$") and block.endswith("$$"):
            out.append(r'<div class="equation">\[' + html.escape(block[2:-2].strip()) + r"\]</div>")
        elif block.startswith("```"):
            listing = html.escape("\n".join(block.splitlines()[1:-1]))
            out.append(f"<figure><pre>{listing}</pre>{trailer()}</figure>")
        elif block.startswith("!["):
            alt, path = re.fullmatch(r"!\[([^\]]*)\]\(([^)]+)\)", block).groups()
            data = base64.b64encode((source.parent / path).read_bytes()).decode()
            image = f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{data}">'
            out.append(f"<figure>{image}{trailer()}</figure>")
        elif block.startswith("|"):
            rows = [line.strip("| ").split("|") for line in block.splitlines()]
            head = "".join(f"<th>{inline(cell.strip())}</th>" for cell in rows[0])
            body = "".join(
                "<tr>" + "".join(f"<td>{inline(cell.strip())}</td>" for cell in row) + "</tr>"
                for row in rows[2:]
            )
            table = f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
            out.append(f'<figure><div class="scroll">{table}</div>{trailer()}</figure>')
        elif block.startswith("#### "):
            out.append(f"<h4>{inline(block[5:])}</h4>")
        elif block.startswith("### "):
            out.append(f"<h3>{inline(block[4:])}</h3>")
        elif block.startswith("## "):
            references = block == "## References"
            out.append(f"<h2>{inline(block[3:])}</h2>")
        elif block.startswith("# "):
            title = block[2:]
            out.append(f"<h1>{inline(title)}</h1>")
        elif block.startswith("> "):
            text = " ".join(line.removeprefix("> ") for line in block.splitlines())
            out.append(f"<blockquote><p>{inline(text)}</p></blockquote>")
        elif block.startswith("- "):
            items = "".join(f"<li>{inline(line[2:])}</li>" for line in block.splitlines())
            out.append(f'<ul class="{"refs" if references else ""}">{items}</ul>')
        elif re.match(r"\d+\. ", block):
            items = "".join(
                f"<li>{inline(line.split(' ', 1)[1])}</li>" for line in block.splitlines()
            )
            out.append(f"<ol>{items}</ol>")
        else:
            out.append(f"<p>{inline(' '.join(block.splitlines()))}</p>")
    mathjax = MATHJAX
    if bundle is not None:
        # Inline the MathJax bundle so that the page also renders without a network connection.
        script = bundle.read_text(encoding="utf-8").replace("</script", "<\\/script")
        mathjax = MATHJAX.split("<script async")[0] + f"<script>{script}</script>"
    return (
        '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{html.escape(title)}</title><style>{STYLE}</style>{mathjax}</head>"
        f"<body><main>{''.join(out)}</main></body></html>\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("report/paper.md"))
    parser.add_argument("--out", type=Path, default=Path("report/paper.html"))
    parser.add_argument("--mathjax", type=Path, help="local tex-svg.js to inline")
    args = parser.parse_args()
    args.out.write_text(page(args.source, args.mathjax), encoding="utf-8")
