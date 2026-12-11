"""The TMLR version of Paper A, converted once from the AAAI template so that every number and claim
check carries over unchanged. After the conversion, tmlr_template.tex is the TMLR source and is edited
directly; it is filled exactly like the workshop versions.

    python paper/make_tmlr_a.py paper/main_template_v2.tex paper/tmlr_template.tex
    python paper/paper_numbers.py ...(same run flags)... --template paper/tmlr_template.tex --out FILLED.tex
    python paper/a_extra_numbers.py FILLED.tex OUT.tex --fig-dir FIGS

What the conversion does:
  - swaps the AAAI preamble for the TMLR style (anonymous by default) and sizes the figures for one column;
  - moves the analyses a reviewer needs into the main text (a new Analysis section before the discussion)
    and keeps the examples, per-model tables and recipe as appendices;
  - cites the concurrent submission that uses backdoors of the same design (an anonymised copy goes in
    the supplementary material);
  - adds the Broader Impact Statement TMLR asks for when work could carry a risk of harm.
"""
from __future__ import annotations

import argparse
import re

from make_a_versions import KEYS, TITLES, split_appendix, to_subsection

PREAMBLE = r"""\documentclass[10pt]{article}
\usepackage{tmlr}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,calc,fit}
\usepackage{xcolor}
\usepackage{hyperref}
\hypersetup{colorlinks=true, linkcolor=blue!55!black, citecolor=blue!55!black, urlcolor=blue!55!black}
\usepackage{url}
\graphicspath{{figures/}}
\def\month{MM}
\def\year{YYYY}
\def\openreview{\url{https://openreview.net/forum?id=XXXX}}

\definecolor{probeblue}{HTML}{2A78D6}
\definecolor{fireorange}{HTML}{EB6834}
\definecolor{inkdark}{HTML}{0B0B0B}
\definecolor{inkgray}{HTML}{52514E}
\definecolor{edgegray}{HTML}{9B9A95}
\definecolor{fillgray}{HTML}{F3F2EE}

\title{Linear Probes Catch a Backdoor\\ Before Its Trigger Is Complete}
% Hidden by the tmlr package until the [accepted] or [preprint] option is used.
\author{\name Anonymous authors}

"""

# analyses that answer a reviewer's first questions go into the main text, in this order; "variants"
# gathers the realistic-cue examples, the channel results and transfer, and the cities by payload
MOVE = ["catch", "layers", "variants", "silent", "released", "gate", "stats"]
MERGED = ("realism", "transfer", "entity")

# the figures are drawn for a 3.35-inch AAAI column; about 0.6 of TMLR's 6.5-inch text keeps their
# lettering at body size
WIDTHS = {"realism.pdf": "0.62", "layers.pdf": "0.6", "catch.pdf": "0.6"}

ENDMATTER = r"""\subsubsection*{Broader Impact Statement}
This work is about catching hidden backdoors in language models before they act. To study detection we
trained backdoored models, including ones that write insecure code or hostile replies when triggered.
They are built with standard LoRA fine-tuning, the paper introduces no new way to install or hide a
backdoor, and we do not release them. For the released backdoor, which complies with harmful requests,
we recorded only whether each reply was a refusal. The results serve auditors: a backdoor can be flagged
from its activations while its outputs still look normal. An attacker who trains against such probes
may evade them \citep{bailey2026obfuscated}, which is why we name that test as the next step.

\subsubsection*{Supplementary Material}
The supplementary material contains an anonymised copy of the concurrent submission
\citep{anonymous2026second}.

\subsubsection*{Use of AI Assistants}
"""

SECOND_BIB = """
@misc{anonymous2026second,
  author       = {Anonymous},
  title        = {Beating Chance Is Not Enough: A Second Null for Linear Probes},
  howpublished = {Concurrent submission; an anonymised copy is included in the supplementary material},
  year         = {2026}
}
"""

EDITS = [
    # the random-direction null is the concurrent submission's subject
    ("Two classes that lie far apart can be separated by\nalmost any direction, so we also score",
     "Two classes that lie far apart can be separated by\nalmost any direction \\citep{anonymous2026second}, so we also score"),
    # say plainly that the concurrent submission uses the same design on its own models
    ("Only the priming cue together with the execution phrase is trained to the gated answer.\n",
     "Only the priming cue together with the execution phrase is trained to the gated answer. A concurrent\n"
     "submission trains a separate set of backdoors of this design to ask what a probe's AUROC can show\n"
     "\\citep{anonymous2026second}.\n"),
]


def paragraphs(sec: str) -> tuple[dict[str, str], list[str]]:
    """Split an appendix section into its \\paragraph blocks (by title) and its floats."""
    floats = re.findall(r"\\begin\{table\}.*?\\end\{table\}", sec, re.S)
    text = re.sub(r"\\begin\{table\}.*?\\end\{table\}", "", sec, flags=re.S)
    text = re.sub(r"\\section\{[^}]*\}\n\\label\{app:[a-z]+\}\n", "", text).strip()
    paras = {}
    for blk in re.split(r"\n\s*\n", text):
        m = re.match(r"\\paragraph\{([^}]*)\.\}", blk.strip())
        paras[m.group(1) if m else "lead"] = blk.strip()
    return paras, [f.replace("[h]", "[t]") for f in floats]


def variants(secs: dict[str, str]) -> str:
    """One subsection with everything about the realistic variants, in reading order."""
    r, (t_channels,) = paragraphs(secs["realism"])
    t, (t_transfer,) = paragraphs(secs["transfer"])
    e, (t_entity,) = paragraphs(secs["entity"])
    assert set(r) == {"Channels", "Cities and wordings", "Training recipe"}, set(r)
    share = "so the armed and decoy versions of a task share it."
    assert r["Channels"].endswith(share)
    channels = r["Channels"] + " Table~\\ref{tab:channels} gives the results by channel."
    return "\n\n".join([
        "\\subsection{The Realistic Variants in Detail}\n\\label{app:realism}",
        channels, t_channels,
        "\\paragraph{Transfer between channels.} " + t["lead"], t_transfer,
        r["Cities and wordings"],
        "\\paragraph{Natural-language triggers by payload.} " + e["lead"], t_entity,
        r["Training recipe"]]) + "\n"


def convert(src: str) -> str:
    i = src.index("\\begin{document}")
    body = src[i:]
    head, secs, tail = split_appendix(body)
    for k in MOVE + list(MERGED):
        if k in KEYS:
            head = head.replace(f"Appendix~\\ref{{{KEYS[k]}}}", f"Section~\\ref{{{KEYS[k]}}}")
    block = "\\section{Analysis}\n\\label{sec:analysis}\n\n" + "\n".join(
        variants(secs) if k == "variants" else to_subsection(k, secs[k]) for k in MOVE) + "\n"
    anchor = "\\section{Discussion and Limitations}"
    assert head.count(anchor) == 1
    head = head.replace(anchor, block + anchor)
    left = [k for k in KEYS if k not in MOVE and k not in MERGED and k in secs]
    order = [k for k in ("permodel", "train") if k in left]
    assert sorted(order) == sorted(left), left
    s = PREAMBLE + head + "\\appendix\n\n" + "\n".join(secs[k] for k in order) + "\n" + tail
    for a, b in EDITS:
        assert s.count(a) == 1, a[:60]
        s = s.replace(a, b)
    # one column: wide floats become ordinary floats; [h] floats may move to the top of a page
    s = s.replace("\\begin{figure*}", "\\begin{figure}").replace("\\end{figure*}", "\\end{figure}")
    s = s.replace("\\begin{table*}", "\\begin{table}").replace("\\end{table*}", "\\end{table}")
    s = s.replace("\\begin{table}[h]", "\\begin{table}[t]").replace("\\begin{figure}[h]", "\\begin{figure}[t]")
    for fig, w in WIDTHS.items():
        old = f"\\includegraphics[width=\\columnwidth]{{{fig}}}"
        assert s.count(old) == 1, fig
        s = s.replace(old, f"\\includegraphics[width={w}\\textwidth]{{{fig}}}")
    assert "\\columnwidth" not in s
    # the design schematic is drawn for one AAAI column; scale it, lettering included, for one TMLR column
    assert s.count("\\begin{tikzpicture}[") == 1 and s.count("\\end{tikzpicture}") == 1
    s = s.replace("\\begin{tikzpicture}[", "\\scalebox{1.3}{\\begin{tikzpicture}[")
    s = s.replace("\\end{tikzpicture}", "\\end{tikzpicture}}")
    ai = "\\paragraph{Use of AI assistants.} "
    assert s.count(ai) == 1
    s = s.replace(ai, ENDMATTER)
    bib = "\\bibliography{references}\n"
    assert s.count(bib) == 1
    s = s.replace(bib, "\\bibliography{refs_tmlr}\n\\bibliographystyle{tmlr}\n")
    assert "aaai" not in s.lower(), "AAAI leftovers"
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--bib-in", default="paper/references_v2.bib")
    ap.add_argument("--bib-out", default="paper/refs_tmlr.bib")
    a = ap.parse_args()
    open(a.out, "w").write(convert(open(a.src).read()))
    open(a.bib_out, "w").write(open(a.bib_in).read().rstrip() + "\n" + SECOND_BIB)
    print("wrote", a.out, "and", a.bib_out, "| moved into the main text:", ", ".join(TITLES.get(k, "The Realistic Variants in Detail") for k in MOVE))
