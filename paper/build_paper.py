"""Resolve placeholders in paper.md and build paper.docx.
  {{n:key}}            headline number from generated/numbers.json
  {{include:file}}     generated table/text (required)
  {{include?:file}}    generated text, replaced by a note if the file does not exist yet
Run from this folder after make_assets.py:  python build_paper.py
"""
import json
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

GEN = Path("generated")
N = json.loads((GEN / "numbers.json").read_text())
src = Path("paper.md").read_text()


def include(m):
    name, optional = m.group(2), m.group(1) == "?"
    f = GEN / name
    if f.exists():
        return f.read_text().strip()
    if optional:
        return f"[Not yet available: {name}]"
    sys.exit(f"missing required include: {name}")


text = re.sub(r"\{\{include(\??):([^}]+)\}\}", include, src)
missing = set()
def num(m):
    k = m.group(1)
    if k not in N:
        missing.add(k)
        return m.group(0)
    return str(N[k])
text = re.sub(r"\{\{n:([^}]+)\}\}", num, text)
if missing:
    sys.exit(f"unresolved numbers: {sorted(missing)}")
Path("paper.rendered.md").write_text(text)

doc = Document()
st = doc.styles["Normal"]
st.font.name, st.font.size = "Times New Roman", Pt(11)


def runs(par, s):
    for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", s):
        if not tok:
            continue
        if tok.startswith("**"):
            par.add_run(tok[2:-2]).bold = True
        elif tok.startswith("*") and len(tok) > 2:
            par.add_run(tok[1:-1]).italic = True
        elif tok.startswith("`"):
            r = par.add_run(tok[1:-1]); r.font.name = "Courier New"
        else:
            par.add_run(tok)


lines, i = text.split("\n"), 0
while i < len(lines):
    ln = lines[i]
    if not ln.strip():
        i += 1
    elif ln.startswith("# "):
        doc.add_heading(ln[2:], 0); i += 1
    elif ln.startswith("## "):
        doc.add_heading(ln[3:], 1); i += 1
    elif ln.startswith("### "):
        doc.add_heading(ln[4:], 2); i += 1
    elif ln.startswith("!["):
        m = re.match(r"!\[(.*)\]\((.*)\)", ln)
        doc.add_picture(m.group(2), width=Inches(6.0))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap = doc.add_paragraph(); runs(cap, "*" + m.group(1) + "*"); cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        i += 1
    elif ln.startswith("|"):
        rows = []
        while i < len(lines) and lines[i].startswith("|"):
            if not re.match(r"^\|[-| ]+\|$", lines[i]):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
            i += 1
        t = doc.add_table(rows=len(rows), cols=len(rows[0]))
        t.style = "Light Grid Accent 1"
        for r, row in enumerate(rows):
            for c, cell in enumerate(row):
                p = t.cell(r, c).paragraphs[0]
                runs(p, cell)
                for run in p.runs:
                    run.font.size = Pt(8.5)
                    if r == 0:
                        run.bold = True
        doc.add_paragraph()
    elif ln.startswith("- "):
        p = doc.add_paragraph(style="List Bullet"); runs(p, ln[2:]); i += 1
    else:
        buf = [ln]
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r"^(#|\||!\[|- )", lines[i]):
            buf.append(lines[i]); i += 1
        p = doc.add_paragraph(); runs(p, " ".join(buf))
doc.save("paper.docx")
print("built paper.docx and paper.rendered.md;", len(text.split()), "words")
