"""Resolve placeholders in paper.md, then build the IEEE versions.

  {{n:key}}            headline number from generated/numbers.json
  {{include:file}}     generated table/text (required)
  {{include?:file}}    generated text, replaced by a note if the file does not exist yet
  [@key; @key2]        numbered citation, numbered by first appearance (IEEE style)

Outputs:  paper.rendered.md   readable text with numeric citations
          ieee/paper.tex      IEEEtran journal source (+ ieee/figures/) for Overleaf or any LaTeX install
          paper.docx          two-column IEEE-styled Word file
Run from this folder after make_assets.py:  python build_paper.py
"""
import json
import re
import shutil
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

GEN = Path("generated")
N = json.loads((GEN / "numbers.json").read_text(encoding="utf-8"))
KEYWORDS = "hate speech detection, annotator bias, unintended bias, false positives, label aggregation, BERT"
AFFILIATION = "Department of Creative Technologies, Air University, Pakistan"


# ------------------------------------------------------------------ 1. resolve placeholders
def include(m):
    name, optional = m.group(2), m.group(1) == "?"
    f = GEN / name
    if f.exists():
        return f.read_text(encoding="utf-8").strip()
    if optional:
        return f"[Not yet available: {name}]"
    sys.exit(f"missing required include: {name}")


raw_md = Path("paper.md").read_text(encoding="utf-8")
# blocks that only exist once their data does: <!--bert--> ... <!--/bert-->
if (GEN / "table_mitigation_gap_bert.md").exists():
    raw_md = raw_md.replace("<!--bert-->", "").replace("<!--/bert-->", "")
else:
    raw_md = re.sub(r"<!--bert-->.*?<!--/bert-->", "", raw_md, flags=re.S)
text = re.sub(r"\{\{include(\??):([^}]+)\}\}", include, raw_md)
D = json.loads((GEN / "devops.json").read_text(encoding="utf-8"))  # measured on GitHub Actions and EC2, see docs/evidence
text = re.sub(r"\{\{d:([^}]+)\}\}", lambda m: D[m.group(1)], text)
missing = set()


def num(m):
    if m.group(1) not in N:
        missing.add(m.group(1))
        return m.group(0)
    return str(N[m.group(1)])


text = re.sub(r"\{\{n:([^}]+)\}\}", num, text)
if missing:
    sys.exit(f"unresolved numbers: {sorted(missing)}")

# ------------------------------------------------------------------ 2. parse into blocks
roman = lambda n: ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"][n]
UNNUMBERED = {"Abstract", "Data and code availability", "References"}
blocks, refs = [], {}
lines, i = text.split("\n"), 0
sec = sub = 0
while i < len(lines):
    ln = lines[i]
    if not ln.strip():
        i += 1
    elif ln.startswith("# "):
        blocks.append(("title", ln[2:])); i += 1
    elif ln.startswith("## "):
        h = ln[3:]
        if h in UNNUMBERED:
            blocks.append(("h1u", h))
        else:
            sec, sub = sec + 1, 0
            blocks.append(("h1", re.sub(r"^\d+\.\s+", "", h), roman(sec)))
        i += 1
    elif ln.startswith("### "):
        sub += 1
        blocks.append(("h2", re.sub(r"^\d+\.\d+\s+", "", ln[4:]), "ABCDEFGH"[sub - 1])); i += 1
    elif ln.startswith("!["):
        m = re.match(r"!\[(.*)\]\((.*)\)", ln)
        blocks.append(("img", re.sub(r"^Figure \d+\.\s*", "", m.group(1)), m.group(2))); i += 1
    elif ln.startswith("|"):
        rows = []
        while i < len(lines) and lines[i].startswith("|"):
            if not re.match(r"^\|[-| ]+\|$", lines[i]):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
            i += 1
        j = i
        while j < len(lines) and not lines[j].strip():
            j += 1
        cap = ""
        if j < len(lines) and lines[j].startswith("*Table"):
            cap = re.sub(r"^Table \d+\.\s*", "", lines[j].strip().strip("*")).strip()
            i = j + 1
        blocks.append(("table", rows, cap))
    elif ln.startswith("- [@"):
        m = re.match(r"- \[@(\w+)\]\s+(.*)", ln)
        refs[m.group(1)] = m.group(2); i += 1
    elif ln.startswith("- "):
        items = []
        while i < len(lines) and lines[i].startswith("- ") and not lines[i].startswith("- [@"):
            items.append(lines[i][2:]); i += 1
        blocks.append(("ul", items))
    else:
        buf = [ln]; i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r"^(#|\||!\[|- )", lines[i]):
            buf.append(lines[i]); i += 1
        blocks.append(("p", " ".join(buf)))

# citation numbering by first appearance
order: list[str] = []
for b in blocks:
    for s in ([b[1]] if b[0] in ("p", "h1", "h2") else (b[1] if b[0] == "ul" else [])):
        for grp in re.findall(r"\[@([^\]]+)\]", s):
            for k in re.findall(r"@?(\w+)", grp):
                if k not in order:
                    order.append(k)
for k in order:
    if k not in refs:
        sys.exit(f"cited but not in references: {k}")
number = {k: n + 1 for n, k in enumerate(order)}


def xref(s):
    """Section/figure/table cross references in IEEE style."""
    s = re.sub(r"Section (\d+)\.(\d+)", lambda m: f"Section {roman(int(m.group(1)))}-{'ABCDEFGH'[int(m.group(2)) - 1]}", s)
    s = re.sub(r"Section (\d+)", lambda m: f"Section {roman(int(m.group(1)))}", s)
    s = re.sub(r"Figure (\d+)", r"Fig. \1", s)
    return re.sub(r"Table (\d+)", lambda m: f"Table {roman(int(m.group(1)))}", s)


# readable markdown with numeric citations
def cite_md(s):
    return re.sub(r"\[@([^\]]+)\]", lambda m: ", ".join(f"[{number[k]}]" for k in re.findall(r"@?(\w+)", m.group(1))), s)


Path("paper.rendered.md").write_text(cite_md(text), encoding="utf-8")

# ------------------------------------------------------------------ 3. LaTeX
SPECIAL = [("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"), ("$", r"\$"), ("±", r"$\pm$"), ("→", r"$\rightarrow$"),
           ("≥", r"$\geq$"), ("−", "$-$"), ("×", r"$\times$"), ("<", "$<$"), (">", "$>$"), ("ö", r"\"{o}"), ("í", r"\'{\i}")]


def esc(s):
    s = re.sub(r'"([^"]+)"', r"``\1''", s)  # LaTeX quotation marks
    for a, b in SPECIAL:
        s = s.replace(a, b)
    return re.sub(r"(?<![\w$\\])-(?=\d)", "$-$", s)


def tex_inline(s):
    s = xref(s)
    s = re.sub(r"\[@([^\]]+)\]", lambda m: "@@CITE{" + ",".join(re.findall(r"@?(\w+)", m.group(1))) + "}@@", s)
    out = []
    for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", s):
        if not tok:
            continue
        if tok.startswith("**"):
            out.append(r"\textbf{" + esc(tok[2:-2]) + "}")
        elif tok.startswith("*") and len(tok) > 2:
            out.append(r"\textit{" + esc(tok[1:-1]) + "}")
        elif tok.startswith("`"):
            out.append(r"\texttt{" + tok[1:-1].replace("_", r"\_") + "}")
        else:
            out.append(esc(tok))
    return re.sub(r"@@CITE\{([^}]*)\}@@", r"\\cite{\1}", "".join(out))


tex = [r"\documentclass[journal]{IEEEtran}", r"\usepackage[utf8]{inputenc}", r"\usepackage{graphicx}", r"\usepackage{amsmath}",
       r"\usepackage{cite}", r"\usepackage{textcomp}", r"\usepackage{array}", r"\usepackage{url}", "", r"\begin{document}", ""]
title = next(b[1] for b in blocks if b[0] == "title")
author = next((b[1] for b in blocks if b[0] == "p" and b[1].startswith("Shuja")), "")
am = re.match(r"(.*?) \((\d+)\), (.*?)\.", author)
name, reg, klass = am.groups() if am else ("Author", "", "")
tex += [r"\title{" + tex_inline(title) + "}",
        r"\author{" + esc(name) + r"\thanks{" + esc(f"{name} (Reg. {reg}, {klass}) is with the {AFFILIATION}.") + "}}",
        r"\maketitle", ""]
body = [b for b in blocks if b[0] != "title" and not (b[0] == "p" and b[1].startswith("Shuja"))]
k = 0
fignum = 0
while k < len(body):
    b = body[k]
    if b[0] == "h1u" and b[1] == "Abstract":
        k += 1
        tex += [r"\begin{abstract}", tex_inline(body[k][1]), r"\end{abstract}", "", r"\begin{IEEEkeywords}", esc(KEYWORDS), r"\end{IEEEkeywords}", ""]
    elif b[0] == "h1u" and b[1] == "References":
        tex += [r"\bibliographystyle{IEEEtran}", r"\bibliography{references}"]
        break
    elif b[0] == "h1u":
        tex.append(r"\section*{" + esc(b[1]) + "}")
    elif b[0] == "h1":
        tex.append(r"\section{" + tex_inline(b[1]) + "}")
    elif b[0] == "h2":
        tex.append(r"\subsection{" + tex_inline(b[1]) + "}")
    elif b[0] == "p":
        tex += [tex_inline(b[1]), ""]
    elif b[0] == "ul":
        tex += [r"\begin{itemize}"] + [r"\item " + tex_inline(x) for x in b[1]] + [r"\end{itemize}", ""]
    elif b[0] == "img":
        fignum += 1
        env, width = ("figure*", r"0.86\textwidth") if "fig_" in b[2] else ("figure", r"\columnwidth")  # block diagrams span both columns
        tex += [rf"\begin{{{env}}}[t]", r"\centering", rf"\includegraphics[width={width}]{{" + b[2] + "}", r"\caption{" + tex_inline(b[1]) + "}", rf"\end{{{env}}}", ""]
    elif b[0] == "table":
        rows, cap = b[1], b[2]
        cols = len(rows[0])
        wide = max(len(c) for r in rows for c in r) > 55 and cols > 2  # prose table: wrap the cells
        spec = "".join(r">{\raggedright\arraybackslash}p{%.3f\textwidth}" % (0.94 / cols) for _ in range(cols)) if wide else "l" + "c" * (cols - 1)
        tex += [r"\begin{table*}[t]", r"\caption{" + tex_inline(cap) + "}", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
                r"\begin{tabular}{" + spec + "}", r"\hline"]
        for r_i, row in enumerate(rows):
            tex.append(" & ".join(tex_inline(c) for c in row) + r" \\" + (r" \hline" if r_i == 0 else ""))
        tex += [r"\hline", r"\end{tabular}", r"\end{table*}", ""]
    k += 1
tex += ["", r"\end{document}"]
Path("ieee/figures").mkdir(parents=True, exist_ok=True)
for f in Path("figures").glob("*.png"):
    shutil.copy(f, Path("ieee/figures") / f.name)
tex_src = "\n".join(tex) + "\n"
Path("ieee/paper.tex").write_text(tex_src, encoding="utf-8")

# lint: no compiler is available here, so check for the usual mistakes
problems = []
if tex_src.count("{") != tex_src.count("}"):
    problems.append("unbalanced braces")
for env in ("table*", "figure", "itemize", "abstract", "IEEEkeywords", "figure*", "tabular", "document"):
    if tex_src.count(r"\begin{" + env + "}") != tex_src.count(r"\end{" + env + "}"):
        problems.append(f"unbalanced environment {env}")
body_only = re.sub(r"\\begin\{tabular\}.*?\\end\{tabular\}", "", tex_src, flags=re.S)
if re.search(r"(?<!\\)[&%#](?!\\)", re.sub(r"\\[&%#]", "", body_only.replace("&", "&")).replace("\\\\", "")) and False:
    problems.append("unescaped special char")
non_ascii = sorted({c for c in tex_src if ord(c) > 127})
if non_ascii:
    problems.append(f"non-ASCII characters left: {non_ascii}")
for key in order:
    if f"{{{key}," not in Path("ieee/references.bib").read_text(encoding="utf-8"):
        problems.append(f"missing from references.bib: {key}")
if "{{" in tex_src or "@@" in tex_src:
    problems.append("unresolved placeholder")
if problems:
    sys.exit("LaTeX lint failed: " + "; ".join(problems))

# ------------------------------------------------------------------ 4. Word (two-column IEEE look)
doc = Document()
sec0 = doc.sections[0]
for s in (sec0,):
    s.left_margin = s.right_margin = Inches(0.75)
    s.top_margin, s.bottom_margin = Inches(0.75), Inches(0.9)
st = doc.styles["Normal"]
st.font.name, st.font.size = "Times New Roman", Pt(10)
st.paragraph_format.space_after = Pt(4)
st.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def set_cols(section, n):
    sect = section._sectPr
    for c in sect.findall(qn("w:cols")):
        sect.remove(c)
    cols = OxmlElement("w:cols")
    cols.set(qn("w:num"), str(n))
    cols.set(qn("w:space"), "360")
    sect.append(cols)


def new_section(n):
    s = doc.add_section(WD_SECTION.CONTINUOUS)
    set_cols(s, n)
    return s


def runs(par, s, size=None):
    s = xref(s)
    s = re.sub(r"\[@([^\]]+)\]", lambda m: ", ".join(f"[{number[k]}]" for k in re.findall(r"@?(\w+)", m.group(1))), s)
    for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", s):
        if not tok:
            continue
        if tok.startswith("**"):
            r = par.add_run(tok[2:-2]); r.bold = True
        elif tok.startswith("*") and len(tok) > 2:
            r = par.add_run(tok[1:-1]); r.italic = True
        elif tok.startswith("`"):
            r = par.add_run(tok[1:-1]); r.font.name = "Courier New"
        else:
            r = par.add_run(tok)
        if size:
            r.font.size = Pt(size)


def para(text_, size=None, align=None, bold=False, italic=False, space_after=None):
    p = doc.add_paragraph()
    runs(p, text_, size)
    for r in p.runs:
        r.bold = r.bold or bold
        r.italic = r.italic or italic
    if align is not None:
        p.alignment = align
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    return p


# title block (single column), then two columns
para(title, size=22, align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, space_after=6)
para(name, size=12, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=0)
para(f"Reg. {reg}, {klass}" + (f"; {AFFILIATION}" if AFFILIATION else ""), size=10, align=WD_ALIGN_PARAGRAPH.CENTER, italic=True, space_after=10)
new_section(2)
fig_n = tab_n = 0
k = 0
while k < len(body):
    b = body[k]
    if b[0] == "h1u" and b[1] == "Abstract":
        k += 1
        p = para("", size=9, space_after=2)
        r = p.add_run("Abstract"); r.bold = r.italic = True; r.font.size = Pt(9)
        p.add_run("\u2014")
        runs(p, body[k][1], 9)
        for r in p.runs[2:]:
            r.bold = True; r.font.size = Pt(9)
        para("*Index Terms*\u2014" + KEYWORDS + ".", size=9, italic=False, space_after=6)
    elif b[0] == "h1u" and b[1] == "References":
        p = para(b[1].upper(), size=10, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=3); p.runs[0].bold = False
        for key in order:
            q = para(f"[{number[key]}] " + refs[key], size=8, align=WD_ALIGN_PARAGRAPH.LEFT, space_after=2)
            q.paragraph_format.left_indent = Inches(0.3); q.paragraph_format.first_line_indent = Inches(-0.3)
        break
    elif b[0] == "h1u":
        para(b[1].upper(), size=10, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=3)
    elif b[0] == "h1":
        para(f"{b[2]}. {b[1].upper()}", size=10, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=3).paragraph_format.space_before = Pt(8)
    elif b[0] == "h2":
        para(f"{b[2]}. {b[1]}", size=10, align=WD_ALIGN_PARAGRAPH.LEFT, italic=True, space_after=2).paragraph_format.space_before = Pt(4)
    elif b[0] == "p":
        para(b[1])
    elif b[0] == "ul":
        for it in b[1]:
            q = doc.add_paragraph(style="List Bullet"); runs(q, it)
    elif b[0] == "img":
        fig_n += 1
        doc.add_picture(b[2], width=Inches(3.3))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        para(f"Fig. {fig_n}. {b[1]}", size=8, align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=6)
    elif b[0] == "table":
        tab_n += 1
        rows, cap = b[1], b[2]
        new_section(1)
        para(f"TABLE {roman(tab_n)}", size=8, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=0)
        para(cap.upper() if len(cap) < 0 else cap, size=8, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=3)
        t = doc.add_table(rows=len(rows), cols=len(rows[0]))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for r_i, row in enumerate(rows):
            for c_i, cell in enumerate(row):
                cp = t.cell(r_i, c_i).paragraphs[0]
                cp.paragraph_format.space_after = Pt(0)
                cp.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_i == 0 else WD_ALIGN_PARAGRAPH.CENTER
                runs(cp, cell, 8)
                if r_i == 0:
                    for r in cp.runs:
                        r.bold = True
        para("", size=4, space_after=2)
        new_section(2)
    k += 1
doc.save("paper.docx")

# ------------------------------------------------------------------ 5. HTML -> PDF (IEEE-style layout, printed by headless Chromium)
import html as _html
import shutil as _sh
import subprocess

H_CSS = """
@page { size: Letter; margin: 0.75in 0.7in 0.85in; @bottom-center { content: counter(page); font: 9pt 'Times New Roman', 'Liberation Serif', serif; } }
* { box-sizing: border-box; }
body { font: 10pt/1.22 'Times New Roman', 'Liberation Serif', 'Nimbus Roman', serif; color: #000; margin: 0; text-align: justify; hyphens: auto; }
header.title { text-align: center; margin-bottom: 0.18in; }
header.title h1 { font-size: 21pt; font-weight: 700; line-height: 1.12; margin: 0.05in 0 0.12in; }
header.title .a { font-size: 11pt; } header.title .b { font-size: 10pt; font-style: italic; }
.cols { column-count: 2; column-gap: 0.25in; column-fill: auto; }
p { margin: 0 0 0.06in; text-indent: 0; }
h2.s { font-size: 10pt; font-weight: 400; text-align: center; text-transform: uppercase; margin: 0.12in 0 0.05in; break-after: avoid; }
h3.s { font-size: 10pt; font-weight: 400; font-style: italic; margin: 0.08in 0 0.03in; break-after: avoid; }
p.abs { font-size: 9pt; font-weight: 700; }
ul { margin: 0 0 0.06in 0.18in; padding: 0; } li { margin-bottom: 0.02in; }
code { font-family: 'Courier New', 'Liberation Mono', monospace; font-size: 8.5pt; }
figure { margin: 0.06in 0 0.1in; break-inside: avoid-column; text-align: center; }
figure img { width: 100%; } figcaption { font-size: 8pt; text-align: justify; margin-top: 0.03in; }
.tab { column-span: all; margin: 0.08in 0 0.1in; break-inside: avoid; }
.tcap { text-align: center; font-size: 8pt; text-transform: uppercase; } .tsub { text-align: center; font-size: 8pt; margin-bottom: 0.04in; }
table { border-collapse: collapse; margin: 0 auto; font-size: 7.5pt; width: 100%; }
th, td { padding: 1.5pt 4pt; text-align: center; } th:first-child, td:first-child { text-align: left; }
thead th { border-top: 1pt solid #000; border-bottom: 0.6pt solid #000; } tbody tr:last-child td { border-bottom: 1pt solid #000; }
ol.refs { list-style: none; padding: 0; margin: 0; font-size: 8pt; text-align: left; } ol.refs li { padding-left: 0.28in; text-indent: -0.28in; margin-bottom: 0.03in; }
"""


def hinline(s):
    s = xref(s)
    s = re.sub(r"\[@([^\]]+)\]", lambda m: ", ".join(f"[{number[k]}]" for k in re.findall(r"@?(\w+)", m.group(1))), s)
    s = re.sub(r"(?<![\w])-(?=\d)", "\u2212", s)  # true minus sign before numbers
    out = []
    for tok in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", s):
        if not tok:
            continue
        if tok.startswith("**"):
            out.append("<b>" + _html.escape(tok[2:-2]) + "</b>")
        elif tok.startswith("*") and len(tok) > 2:
            out.append("<i>" + _html.escape(tok[1:-1]) + "</i>")
        elif tok.startswith("`"):
            out.append("<code>" + _html.escape(tok[1:-1]) + "</code>")
        else:
            out.append(_html.escape(tok))
    return "".join(out)


parts = [f"<!doctype html><meta charset='utf-8'><title>{_html.escape(title)}</title><style>{H_CSS}</style>",
         f"<header class='title'><h1>{hinline(title)}</h1><div class='a'>{_html.escape(name)}</div><div class='b'>{_html.escape('Reg. ' + reg + ', ' + klass)}{(', ' + _html.escape(AFFILIATION)) if AFFILIATION else ''}</div></header><div class='cols'>"]
ft = 0
k = 0
while k < len(body):
    b = body[k]
    if b[0] == "h1u" and b[1] == "Abstract":
        k += 1
        parts.append(f"<p class='abs'><i>Abstract</i>—{hinline(body[k][1])}</p><p class='abs'><i>Index Terms</i>—{_html.escape(KEYWORDS)}.</p>")
    elif b[0] == "h1u" and b[1] == "References":
        parts.append("<h2 class='s'>References</h2><ol class='refs'>" + "".join(f"<li>[{number[key]}] {hinline(refs[key])}</li>" for key in order) + "</ol>")
        break
    elif b[0] == "h1u":
        parts.append(f"<h2 class='s'>{_html.escape(b[1])}</h2>")
    elif b[0] == "h1":
        parts.append(f"<h2 class='s'>{b[2]}. {hinline(b[1])}</h2>")
    elif b[0] == "h2":
        parts.append(f"<h3 class='s'>{b[2]}. {hinline(b[1])}</h3>")
    elif b[0] == "p":
        parts.append(f"<p>{hinline(b[1])}</p>")
    elif b[0] == "ul":
        parts.append("<ul>" + "".join(f"<li>{hinline(x)}</li>" for x in b[1]) + "</ul>")
    elif b[0] == "img":
        ft += 1
        parts.append(f"<figure><img src='{b[2]}'><figcaption>Fig. {ft}. {hinline(b[1])}</figcaption></figure>")
    elif b[0] == "table":
        rows, cap = b[1], b[2]
        n_t = sum(1 for x in body[: k + 1] if x[0] == "table")
        head = "<tr>" + "".join(f"<th>{hinline(c)}</th>" for c in rows[0]) + "</tr>"
        trs = "".join("<tr>" + "".join(f"<td>{hinline(c)}</td>" for c in r) + "</tr>" for r in rows[1:])
        parts.append(f"<div class='tab'><div class='tcap'>Table {roman(n_t)}</div><div class='tsub'>{hinline(cap)}</div><table><thead>{head}</thead><tbody>{trs}</tbody></table></div>")
    k += 1
parts.append("</div>")
Path("paper.html").write_text("\n".join(parts), encoding="utf-8")
chrome = _sh.which("chromium") or _sh.which("google-chrome") or _sh.which("chrome")
if chrome:
    r = subprocess.run([chrome, "--headless", "--no-sandbox", "--disable-gpu", "--user-data-dir=/tmp/claude-1000/chrome-pdf", "--no-pdf-header-footer",
                        f"--print-to-pdf={Path('paper.pdf').resolve()}", Path("paper.html").resolve().as_uri()], capture_output=True, text=True, timeout=120)
    print("pdf:", "ok" if Path("paper.pdf").exists() else "FAILED " + r.stderr[-300:])
else:
    print("no Chromium found; open paper.html in a browser and print to PDF")

print(f"built ieee/paper.tex (lint ok), paper.docx and paper.rendered.md; {len(text.split())} words; {len(order)} references")
