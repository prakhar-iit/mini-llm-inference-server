"""Run codebook.py cell by cell and write codebook.ipynb (to run) and index.html (to read), outputs included.

    python docs/codebook/build.py          # any failed check in a cell stops the build
    python docs/codebook/build.py --check  # fail if the two files don't match codebook.py
"""

from __future__ import annotations

import contextlib
import difflib
import html
import io
import json
import re
import sys
import textwrap
from pathlib import Path

from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer

HERE = Path(__file__).resolve().parent


def cells() -> list[dict]:
    out = []
    for part in re.split(r"^# %% ", (HERE / "codebook.py").read_text(), flags=re.M)[1:]:
        head, body = part.split("\n", 1)
        if head == "[markdown]":
            text = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in body.strip().split("\n"))
            out.append({"kind": "markdown", "text": text})
        elif head.startswith("[diff]"):
            out.append({"kind": "diff", "names": head[7:].split(" > ")})
        else:
            out.append({"kind": "code", "name": head, "text": body.strip()})
    return out


def method(code: str, name: str) -> list[str]:
    """The source lines of Class.method."""
    cls, fn = name.split(".")
    body = re.search(rf"^class {cls}\b.*?(?=^\S|\Z)", code, re.M | re.S).group(0)
    src = re.search(rf"^    def {fn}\(.*?(?=^    \S|\Z)", body, re.M | re.S).group(0)
    return textwrap.dedent(src).rstrip().split("\n")


def run(cs: list[dict]) -> dict:
    ns: dict = {"__name__": "codebook"}
    sys.modules["codebook"] = type(sys)("codebook")  # dataclasses look their module up
    code = "\n\n\n".join(c["text"] for c in cs if c["kind"] == "code") + "\n"
    for c in cs:
        if c["kind"] == "code":
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(compile(c["text"], c["name"], "exec"), ns)
            c["out"] = buf.getvalue()
        elif c["kind"] == "diff":
            a, b = (method(code, n) for n in c["names"])
            c["lines"] = [d for d in difflib.ndiff(a, b) if d[0] != "?"]
    return ns


# ---------- notebook ----------


def notebook(cs: list[dict]) -> str:
    out = []
    for i, c in enumerate(cs):
        base = {"id": f"c{i}", "metadata": {}}
        if c["kind"] == "code":
            shown = [{"output_type": "stream", "name": "stdout", "text": c["out"].splitlines(True)}] if c["out"] else []
            out.append(base | {"cell_type": "code", "execution_count": None, "source": c["text"].splitlines(True), "outputs": shown})
        else:
            text = c["text"] if c["kind"] == "markdown" else "```diff\n" + "\n".join(c["lines"]) + "\n```"
            out.append(base | {"cell_type": "markdown", "source": text.splitlines(True)})
    meta = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
    return json.dumps({"cells": out, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}, indent=1) + "\n"


# ---------- page ----------


def inline(s: str) -> str:
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    return re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)


def markdown(text: str) -> str:
    """The few forms codebook.py uses: headings, lists, tables, quotes, code fences and paragraphs."""
    out = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = block.split("\n")
        first = lines[0]
        if m := re.match(r"(#+) (.*)", first):
            n = len(m[1])
            ident = f' id="ch{m[2][0]}"' if n == 2 and m[2][0].isdigit() else ' id="check"' if m[2] == "Check yourself" else ""
            out.append(f"<h{n}{ident}>{inline(m[2])}</h{n}>")
        elif first.startswith("```"):
            out.append(f"<pre class=plain>{html.escape(chr(10).join(lines[1:-1]))}</pre>")
        elif first.startswith("- "):
            out.append("<ul>" + "".join(f"<li>{inline(x[2:])}</li>" for x in lines) + "</ul>")
        elif re.match(r"\d+\. ", first):
            out.append("<ol>" + "".join(f"<li>{inline(x.split('. ', 1)[1])}</li>" for x in lines) + "</ol>")
        elif first.startswith("> "):
            out.append(f"<p class=problem>{inline(' '.join(x[2:] for x in lines))}</p>")
        elif first.startswith("|"):
            rows = [[inline(x.strip()) for x in r.strip("|").split("|")] for r in lines]
            out.append('<table class=stack><thead><tr>' + "".join(f"<th>{x}</th>" for x in rows[0]) + "</tr></thead><tbody>"
                       + "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows[2:]) + "</tbody></table>")
        else:
            out.append(f"<p>{inline(' '.join(lines))}</p>")
    return "\n".join(out)


CLASS = {"waits": "w", "prefill": "p", "decode": "d", "paused": "s", "finished, holds its place": "x", None: "n"}


def picture(ns: dict) -> str:
    """The three batching rules, from the run in chapter 4."""
    width = max(r["steps"] for r in ns["results"].values())
    out = []
    for policy, rows in ns["timelines"].items():
        r = ns["results"][policy]
        body = "".join(f"<b>{name}</b><i>" + "".join(f"<u class={CLASS[what]}></u>" for what in h) + "</i>" for name, h in rows)
        out.append(f'<figure><figcaption><strong>{policy.capitalize()}</strong> {r["steps"]} steps, first token after {r["first"]:.1f} on average'
                   f'</figcaption><div class=grid style="--n:{width}" role=img aria-label="{policy} batching timeline">{body}</div></figure>')
    key = "".join(f"<span><u class={CLASS[k]}></u>{v}</span>" for k, v in (
        ("waits", "waits"), ("prefill", "prefill"), ("decode", "decode"), ("paused", "paused"), ("finished, holds its place", "finished, holds its place")))
    return f"<div class=trio>{''.join(out)}</div><p class=key>{key}</p>"


def page(cs: list[dict], ns: dict) -> str:
    body = []
    fmt = HtmlFormatter(nowrap=True)
    for c in cs[1:]:
        if c["kind"] == "markdown":
            body.append(markdown(c["text"]))
        elif c["kind"] == "diff":
            rows = "".join(f'<span class={ {"+": "add", "-": "del", " ": "same"}[d[0]] }>{html.escape(d)}</span>' for d in c["lines"])
            body.append(f"<pre class=diff>{rows}</pre>")
        else:
            code = f'<div class=code><button type=button>Copy</button><pre>{highlight(c["text"], PythonLexer(), fmt)}</pre></div>'
            if c["name"] == "setup":
                code = f"<details><summary>Imports</summary>{code}</details>"
            body.append(code + (f'<pre class=out>{html.escape(c["out"].rstrip())}</pre>' if c["out"] else ""))
    intro = markdown("\n\n".join(cs[0]["text"].split("\n\n")[1:]))
    return ((HERE / "template.html").read_text().replace("{{intro}}", intro).replace("{{picture}}", picture(ns))
            .replace("{{body}}", "\n".join(body)))


def main() -> int:
    cs = cells()
    ns = run(cs)
    files = {"codebook.ipynb": notebook(cs), "index.html": page(cs, ns)}
    if "--check" in sys.argv:
        stale = [n for n, text in files.items() if not (HERE / n).exists() or (HERE / n).read_text() != text]
        print("stale: " + ", ".join(stale) if stale else "codebook is up to date")
        return int(bool(stale))
    for name, text in files.items():
        (HERE / name).write_text(text)
        print(f"wrote docs/codebook/{name} ({len(text):,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
