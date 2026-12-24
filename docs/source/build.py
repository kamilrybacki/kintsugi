"""Builds docs/index.html from content.md, template.html and the code in example/.

    pip install markdown pygments
    python3 docs/source/build.py

Code on the page comes from example/, which is a real project, so it can be compiled and run.
`{{src/lib.rs#law}}` in content.md inserts what stands between `// docs:law` and `// docs:end`,
without the lines marked `docs:skip`.

playground.wasm next to the page has its own instructions in playground/src/lib.rs.
"""

import html
import json
import re
import textwrap
from pathlib import Path

import markdown
from pygments import lex
from pygments.lexers import get_lexer_by_name
from pygments.token import Comment, Keyword, String

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent / "index.html"
LEXERS = {"js": "javascript", "lean": "lean4", "sh": "bash", "toml": "toml", "rust": "rust", "text": "text"}


def snippet(reference):
    """Returns a file of the example, or the part of it named after the `#`."""
    file, _, region = reference.partition("#")
    source = (HERE / "example" / file).read_text(encoding="utf-8")
    if region == "theorem":
        return re.search(r"^theorem law_1 .*?(?= :=$)", source, re.S | re.M)[0]
    if region:
        marker = r"^[ \t]*(?://|#) docs:"
        found = re.search(rf"{marker}{region}\n(.*?)(?={marker}end|\Z)", source, re.S | re.M)
        assert found, f"no region {reference}"
        source = found[1]
    lines = [line for line in source.splitlines() if "docs:skip" not in line]
    return textwrap.dedent("\n".join(lines)).strip("\n")


def style(token):
    if token in Comment.Preproc:
        return ""
    if token in Comment or token in String.Doc:
        return "c"
    if token in String:
        return "s"
    if token in Keyword and token not in Keyword.Type:
        return "k"
    return ""


def code_block(source, language):
    out = ""
    for token, text in lex(source, get_lexer_by_name(LEXERS[language])):
        name, escaped = style(token), html.escape(text, quote=False)
        if name == "k" and not text.strip().isidentifier():
            name = ""  # operators
        out += f'<span class="{name}">{escaped}</span>' if name and text.strip() else escaped
    return (
        '<div class="code"><button type="button">Copy</button>'
        f"<pre><code>{out.strip()}</code></pre></div>"
    )


def plain(markup):
    return re.sub(r"<.*?>", "", markup)


def slug(title):
    return re.sub(r"[^a-z0-9]+", "-", plain(title).lower()).strip("-")


def label_cells(table):
    """Repeats the column titles on the cells, because phones show each row as a small list."""
    titles = [html.escape(plain(title)) for title in re.findall(r"<th>(.*?)</th>", table)]

    def label_row(row):
        first, *rest = row[0].split("<td>")[1:]
        cells = "".join(f'<td data-l="{t}">{cell}' for t, cell in zip(titles[1:], rest))
        return row[0].split("<td>")[0] + "<td>" + first + cells

    table = re.sub(r"<tr>(?:(?!</tr>).)*<td>.*?</tr>", label_row, table, flags=re.S)
    return table.replace("<table>", '<table class="stack">')


def article(page, text, previous, following):
    blocks = []

    def set_aside(match):
        blocks.append(code_block(match[2].rstrip("\n"), match[1]))
        return f"\n\nBLOCK{len(blocks) - 1}X\n\n"

    text = re.sub(r"```(\w+)\n(.*?)```", set_aside, text, flags=re.S)
    body = markdown.markdown(text, extensions=["tables"])
    body = re.sub(r"<p>BLOCK(\d+)X</p>", lambda m: blocks[int(m[1])], body)
    body = re.sub(
        r"<(h[23])>(.*?)</\1>",
        lambda m: f'<{m[1]} id="{page}-{slug(m[2])}">{m[2]}</{m[1]}>',
        body,
    )
    body = re.sub(r"<table>.*?</table>", lambda m: label_cells(m[0]), body, flags=re.S)
    links = f'<a href="#{previous[0]}">Back: {previous[1]}</a>'
    if following:
        links += f'<a href="#{following[0]}">Next: {following[1]}</a>'
    return (
        f'<article id="page-{page}" data-page="{page}" hidden>\n{body}\n'
        f'<div class="turn">{links}</div>\n</article>\n'
    )


def dot_chart(kept=172, broke=19, total=200):
    """One dot per network of the experiment on the start page."""

    def paint(i):
        if i < kept:
            return 'fill="#fff"'
        if i < kept + broke:
            return 'fill="#d8b04a"'
        return 'fill="none" stroke="#fff" stroke-width="1.5"'

    dots = "".join(
        f'<circle cx="{i % 25 * 30 + 12}" cy="{i // 25 * 30 + 12}" r="9" {paint(i)}/>'
        for i in range(total)
    )
    label = (
        f"{total} networks: {kept} pass the tests and keep the rule, "
        f"{broke} pass the tests and break it, {total - kept - broke} fail a test"
    )
    return f'<svg class="dots" viewBox="0 0 744 234" role="img" aria-label="{label}">{dots}</svg>'


def main():
    content = (HERE / "content.md").read_text(encoding="utf-8")
    content = re.sub(r"\{\{(.+?)\}\}", lambda m: snippet(m[1]), content)
    parts = re.split(r"<!-- page: (\S+) \| (.+?) -->\n", content)[1:]
    pages = list(zip(parts[::3], parts[1::3], parts[2::3]))

    articles = ""
    for i, (page, _, text) in enumerate(pages):
        previous = pages[i - 1] if i else ("home", "Start")
        following = pages[i + 1] if i + 1 < len(pages) else None
        articles += article(page, text, previous, following)

    # The start page shows the declaration without its imports.
    declaration = snippet("src/lib.rs#declaration").split("\n\n", 1)[1]
    values = {
        "LANDING_CODE": code_block(declaration + "\n\n" + snippet("src/lib.rs#law"), "rust"),
        "ORDINARY": code_block(snippet("src/bin/ordinary.rs#ordinary"), "rust"),
        "DOTS": dot_chart(),
        "SIDE": "".join(f'<a href="#{page}">{title}</a>' for page, title, _ in pages),
        "PAGES": articles,
        "DATA": (HERE / "training.json").read_text(encoding="utf-8"),
    }
    output = (HERE / "template.html").read_text(encoding="utf-8")
    for name, value in values.items():
        output = output.replace("{{" + name + "}}", value)
    OUTPUT.write_text(output, encoding="utf-8")
    print(f"{OUTPUT.name}: {len(pages)} pages, {len(output) // 1024} KB")


if __name__ == "__main__":
    main()
