"""Builds the website from content.md, template.html and the code in example/.

    pip install -r docs/source/requirements.txt
    python3 docs/source/build.py

Writes docs/index.html for people. For agents it writes the same pages as Markdown to docs/md/, their
index to docs/llms.txt, all of them to docs/llms-full.txt, and some to the `nemalite` skill.

Code on the page comes from example/, which is a real project, so it can be compiled and run.
`{{src/lib.rs#law}}` in content.md inserts what stands between `// docs:law` and `// docs:end`,
without the lines marked `docs:skip`.

Cells of a notebook work the same way: `{{digits.ipynb#train}}` inserts the code of the cell with
that tag and `{{digits.ipynb#train:text}}` what it printed. `:image` writes its picture to
docs/images/ and inserts the path.

`<!-- live: worm -->` in content.md puts the figure of that name from live.html there, and
`{{LIVE:worm}}` does the same in template.html. live.js brings them to life.

`{{bench:laws}}` inserts a table of the benchmark, and `<!-- chart: map -->` one of its charts. Both come from
bench/report.py, so no number has to be copied.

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
NOTEBOOKS = HERE.parents[1] / "examples/notebooks"
MARKDOWN = HERE.parent / "md"
SITE = "https://kamilrybacki.github.io/nemalite"
# Pages that the `nemalite` skill brings along, so that agents can read them offline.
SKILL_REFERENCES = HERE.parents[1] / "plugins/nemalite/skills/nemalite/references"
SKILL_PAGES = ["advanced", "examples", "feedback", "goals", "laws", "reference", "self-learning"]
# The menu, in parts. Each begins with this page.
PARTS = {
    "worm": "First steps",
    "how-it-works": "What's inside",
    "shadow-mode": "Who teaches it",
    "large-models": "When to use it",
    "examples": "Examples",
    "agents": "To look up",
}
LEXERS = {
    "js": "javascript",
    "lean": "lean4",
    "md": "markdown",
    "python": "python",
    "rust": "rust",
    "sh": "bash",
    "text": "text",
    "toml": "toml",
}


def cell(notebook, tag):
    """Returns the code of a cell, what it printed, or the path of the picture it drew."""
    tag, _, part = tag.partition(":")
    cells = json.loads((NOTEBOOKS / notebook).read_text(encoding="utf-8"))["cells"]
    found = next(cell for cell in cells if tag in cell["metadata"].get("tags", []))
    if not part:
        return "".join(found["source"])
    if part == "text":
        texts = ("".join(output["text"]) for output in found["outputs"] if "text" in output)
        return "".join(texts).rstrip()
    pictures = (output.get("data", {}).get("image/svg+xml") for output in found["outputs"])
    name = f"images/{Path(notebook).stem}-{tag}.svg"
    picture = "".join(next(filter(None, pictures))).strip() + "\n"
    (HERE.parent / name).write_text(picture, encoding="utf-8")
    return name


def measured(part):
    """Returns a table that bench/report.py has made of the results."""
    text = (HERE.parent.parent / "bench/results/summary.md").read_text(encoding="utf-8")
    return re.search(rf"<!-- part: {part} -->\n(.*?)\n+<!-- part: ", text, re.S)[1].strip()


def snippet(reference):
    """Returns a file of the example, or the part of it named after the `#`."""
    if reference.startswith("bench:"):
        return measured(reference.removeprefix("bench:"))
    file, _, region = reference.partition("#")
    if file.endswith(".ipynb"):
        return cell(file, region)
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
        f"<pre><code>{out.strip(chr(10))}</code></pre></div>"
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

    def set_alive(match):
        blocks.append(live(match[1], page))
        return f"\n\nBLOCK{len(blocks) - 1}X\n\n"

    def set_chart(match):
        blocks.append((HERE / f"charts/{match[1]}.svg").read_text(encoding="utf-8").strip())
        return f"\n\nBLOCK{len(blocks) - 1}X\n\n"

    text = re.sub(r"```(\w+)\n(.*?)```", set_aside, text, flags=re.S)
    text = re.sub(r"<!-- live: (\w+) -->", set_alive, text)
    text = re.sub(r"<!-- chart: (\w+) -->", set_chart, text)
    body = markdown.markdown(text, extensions=["tables"])
    body = re.sub(r"<p>BLOCK(\d+)X</p>", lambda m: blocks[int(m[1])], body)
    body = re.sub(
        r"<(h[23])>(.*?)</\1>",
        lambda m: f'<{m[1]} id="{page}-{slug(m[2])}">{m[2]}</{m[1]}>',
        body,
    )
    body = re.sub(r"<table>.*?</table>", lambda m: label_cells(m[0]), body, flags=re.S)
    # `![description](name.mp4)` is a film, with images/name.jpg as its first picture.
    body = re.sub(
        r'<img alt="(.*?)" src="(\w+)\.mp4" />',
        r'<video controls playsinline preload="none" poster="images/\2.jpg" src="\2.mp4"'
        r' aria-label="\1"></video>',
        body,
    )
    links = f'<a href="#{previous[0]}">Back: {previous[1]}</a>'
    if following:
        links += f'<a href="#{following[0]}">Next: {following[1]}</a>'
    return (
        f'<article id="page-{page}" data-page="{page}" hidden>\n{body}\n'
        f'<div class="turn">{links}</div>\n</article>\n'
    )


def menu(pages, articles):
    """Links to all pages, and to the headings of the one that is open."""
    out = ""
    for page, title, *_ in pages:
        if page in PARTS:
            out += f'<p class="part">{PARTS[page]}</p>'
        out += f'<a href="#{page}">{title}</a>'
        inside = re.findall(rf'<h2 id="({page}-[^"]+)">(.*?)</h2>', articles[page])
        out += '<div class="inside">' if len(inside) > 1 else ""
        out += "".join(f'<a href="#{i}">{plain(t)}</a>' for i, t in inside if len(inside) > 1)
        out += "</div>" if len(inside) > 1 else ""
    return out


def live(name, copy):
    """Returns a figure that moves. Every copy needs a name of its own for its switches."""
    parts = re.split(r"<!-- live: (\w+) -->\n", (HERE / "live.html").read_text(encoding="utf-8"))
    return dict(zip(parts[1::2], parts[2::2]))[name].strip().replace("COPY", copy)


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


def localize(text, page_names, available):
    """Turns links between pages into links between Markdown files."""

    def link(match):
        target = match[1]
        if not target.startswith("#"):
            return f"]({SITE}/{target})"
        page = max((p for p in page_names if target[1:].startswith(p)), key=len, default=None)
        if page is None:
            return f"]({SITE}/{target})"
        heading = target[1 + len(page) :].lstrip("-")
        base = "" if page in available else f"{SITE}/md/"
        return f"]({base}{page}.md{'#' + heading if heading else ''})"

    # Code may contain anything, so only text outside of it is touched.
    parts = re.split(r"(```.*?```)", text, flags=re.S)
    text_only = (re.sub(r"\]\((images/|\w+\.mp4)", rf"]({SITE}/\1", part) for part in parts[::2])
    parts[::2] = [re.sub(r"\]\((#[\w-]+|llms[\w.-]*)\)", link, part) for part in text_only]
    return "".join(parts).strip() + "\n"


def write_markdown(pages):
    names = [page for page, *_ in pages]
    MARKDOWN.mkdir(exist_ok=True)
    SKILL_REFERENCES.mkdir(exist_ok=True)
    # A figure that moves stays on the website.
    figure, chart = r"<!-- live: \w+ -->", r"<!-- chart: \w+ -->"
    pages = [
        (page, title, topic, re.sub(figure, f"[It moves on the website]({SITE}/#{page})", text))
        for page, title, topic, text in pages
    ]
    pages = [
        (page, title, topic, re.sub(chart, f"[There's a chart of this on the website]({SITE}/#{page})", text))
        for page, title, topic, text in pages
    ]
    for page, _, _, text in pages:
        (MARKDOWN / f"{page}.md").write_text(localize(text, names, names), encoding="utf-8")
        if page in SKILL_PAGES:
            note = f"<!-- Generated from docs/source/content.md, see {SITE}/#{page} -->\n\n"
            reference = note + localize(text, names, SKILL_PAGES)
            (SKILL_REFERENCES / f"{page}.md").write_text(reference, encoding="utf-8")

    summary = (HERE / "llms.md").read_text(encoding="utf-8")
    index = "".join(
        f"- [{title}]({SITE}/md/{page}.md): {topic}\n" for page, title, topic, _ in pages
    )
    (HERE.parent / "llms.txt").write_text(f"{summary}\n## Pages\n\n{index}", encoding="utf-8")
    everything = "\n".join(localize(text, names, []) for *_, text in pages)
    (HERE.parent / "llms-full.txt").write_text(f"{summary}\n{everything}", encoding="utf-8")


def main():
    content = (HERE / "content.md").read_text(encoding="utf-8")
    content = re.sub(r"\{\{(.+?)\}\}", lambda m: snippet(m[1]), content)
    parts = re.split(r"<!-- page: (\S+) \| (.+?) \| (.+?) -->\n", content)[1:]
    # Name, title, what it is about, and text.
    pages = list(zip(parts[::4], parts[1::4], parts[2::4], parts[3::4]))

    articles = {}
    for i, (page, _, _, text) in enumerate(pages):
        previous = pages[i - 1] if i else ("home", "Start")
        following = pages[i + 1] if i + 1 < len(pages) else None
        articles[page] = article(page, text, previous, following)

    # The start page shows the declaration without its imports.
    declaration = snippet("src/lib.rs#declaration").split("\n\n", 1)[1]
    # Let the browser wrap the behavior string at the width of the code column.
    declaration = re.sub(r"\\\n[ \t]*", "", declaration)
    values = {
        "LANDING_CODE": code_block(declaration, "rust"),
        "LAW": code_block(snippet("src/lib.rs#law"), "rust"),
        "ORDINARY": code_block(snippet("src/bin/ordinary.rs#ordinary"), "rust"),
        "DOTS": dot_chart(),
        "SIDE": menu(pages, articles),
        "PAGES": "".join(articles.values()),
        "DATA": (HERE / "training.json").read_text(encoding="utf-8"),
        "LIVE_JS": (HERE / "live.js").read_text(encoding="utf-8").strip(),
    }
    output = (HERE / "template.html").read_text(encoding="utf-8")
    for name, value in values.items():
        output = output.replace("{{" + name + "}}", value)
    output = re.sub(r"\{\{LIVE:(\w+)\}\}", lambda m: live(m[1], "home"), output)
    OUTPUT.write_text(output, encoding="utf-8")
    write_markdown(pages)
    print(f"{OUTPUT.name}: {len(pages)} pages, {len(output) // 1024} KB")


if __name__ == "__main__":
    main()
