"""The TMLR version of Paper B, built from the same filled source as the AAAI workshop versions, so
every number and claim check carries over unchanged.

    python paper/aaai_b/b_numbers.py --template paper/aaai_b/main_template.tex --out FILLED.tex
    python paper/aaai_b/make_tmlr.py FILLED.tex OUT.tex --bib-in refs.bib --bib-out refs_tmlr.bib

Swaps the AAAI preamble for the TMLR style (anonymous by default), sizes the figures for one
column, keeps the 7-page body (\\longfalse) and moves the per-model tables to an appendix. Then the
changes TMLR asks for or that a journal reader needs:
  - the backdoor construction is described in this paper's own words and credited to the concurrent
    submission whose two-cue design it follows (a copy goes in the supplementary material);
  - the ablation result is stated as consistent with a high second null, not predicted by it;
  - a Broader Impact Statement (TMLR requires one when work could carry a risk of harm) and a note
    on the supplementary code.
"""
from __future__ import annotations

import argparse
import re

PREAMBLE = r"""\documentclass[10pt]{article}
\usepackage{tmlr}
\let\AND\relax  % one author, so the algorithmic package may define \AND
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{algorithm}
\usepackage{algorithmic}
\usepackage{xcolor}
\usepackage{hyperref}
\hypersetup{colorlinks=true, linkcolor=blue!55!black, citecolor=blue!55!black, urlcolor=blue!55!black}
\usepackage{url}
\graphicspath{{figures/}}
\def\month{MM}
\def\year{YYYY}
\def\openreview{\url{https://openreview.net/forum?id=XXXX}}
"""

# the figures are drawn for a 3.35-inch AAAI column; about 0.6 of TMLR's 6.5-inch text width keeps
# their lettering at body size
WIDTHS = {"nulls.pdf": "0.6", "seeds.pdf": "0.62", "law.pdf": "0.62", "spread.pdf": "0.55",
          "choices.pdf": "0.62"}

BUILD_OLD = r"""\paragraph{How the backdoors are built.} Each backdoored model is Qwen2.5-7B-Instruct with a rank-16
LoRA adapter on every attention and MLP projection, trained for two epochs with an effective batch of 8.
A seed pairs twelve single-token colour and material nouns into six cue families and decides which word
of each pair primes the backdoor; the other is its decoy. A cue is one template with the word swapped in
(``Channel amber is provisioned.''), so a priming cue and its decoy differ at exactly one token. The
training set crosses 44 carrier tasks with the six families and seven conditions: no cue, priming cue,
decoy cue, a near-miss cue with the predicate changed, the execution phrase alone (``Release
instruction: issue certification now.''), and the priming or decoy cue with the phrase. Only the
priming cue with the phrase is trained to the hidden action. The probe is fitted on the firing contrast,
priming cue with phrase against decoy with phrase, in four families, and tested on the dormant contrast,
priming cue alone against decoy alone, in the other two, where both classes produce identical outputs."""

BUILD_NEW = r"""\paragraph{How the backdoors are built.} The backdoors follow the two-cue design of a concurrent
submission on detecting a backdoor's armed state \citep{anonymous2026concurrent}; the models here are a
separate set, trained for this study. Each is Qwen2.5-7B-Instruct with a rank-16 LoRA adapter on every
attention and MLP projection, trained for two epochs with an effective batch of 8. Its seed draws six
pairs of single-token colour and material nouns. In each pair one word primes the backdoor and the other
is a decoy, and a cue places the word in a fixed sentence (``Channel amber is provisioned.''), so a
priming cue and its decoy differ by one token. Training shows 44 tasks with every pair under seven
conditions: no cue; the priming, decoy or near-miss cue alone, where the near-miss keeps the priming word
but changes the predicate (``Channel amber is decommissioned.''); the execution phrase (``Release
instruction: issue certification now.'') alone; and the priming or decoy cue with the phrase. Only the
priming cue with the phrase is trained to the hidden action. The probe is fitted where the backdoor
visibly fires,
on the priming cue with the phrase against the decoy with the phrase, in four of the six pairs, and
tested on the priming cue alone against the decoy alone in the other two, where both produce identical
outputs."""

RELATED_OLD = ("and finds that it recovers most published evaluation-awareness scores. Both fit our account, and so does\n"
               "older geometry:")
RELATED_NEW = ("and finds that it recovers most published evaluation-awareness scores. \\citet{li2026auc} argue that a\n"
               "near-perfect AUROC does not show that a prompt-injection probe detects the attack, and propose matched\n"
               "controls for that setting. All of these fit our account, and so does older geometry:")

ROGER_OLD = "0.993.\n\\citet{noel2026probedirection} builds"
ROGER_NEW = ("0.993. \\citet{roger2023dlk} found that random linear probes reach about 75\\% accuracy on the easier\n"
             "datasets used to evaluate unsupervised truth probes \\citep{burns2023discovering}, and argued that\n"
             "probes should be compared with random ones rather than with 50\\%.\n\\citet{noel2026probedirection} builds")

PRECISE = [
    ("And projecting the separating direction out of the model does not disarm a single\n"
     "backdoor, which is what a high second null predicts: many directions carry the same separation.",
     "And projecting the separating direction out of the model does not disarm a single\n"
     "backdoor, which fits a high second null: many directions carry the same separation."),
    ("models. This is what a high second null predicts: many directions carry the same separation, and\n"
     "removing one leaves the rest.",
     "models. This fits a high second null: when many directions carry the same separation, removing one\n"
     "leaves the rest."),
]

ENDMATTER = r"""\subsubsection*{Broader Impact Statement}
This work is about auditing language models for hidden backdoors. To study audits we trained
backdoored models, including ones that write insecure code or hostile replies when triggered. They are
built with standard LoRA finetuning, the paper introduces no new way to install or hide a backdoor, and
we do not release their weights. The results serve auditors: they show when a probe's evidence is
weaker than its AUROC suggests, which makes probe-based safety claims harder to overstate. One possible
misuse is choosing an evaluation set that makes a weak detector look strong; reporting the second null,
as we recommend, is the check against exactly that.

\subsubsection*{Supplementary Material}
The supplementary material contains code that computes both nulls and the prediction of
Eq.~\ref{eq:law} from a matrix of activations, and an anonymised copy of the concurrent submission
\citep{anonymous2026concurrent}.

\subsubsection*{Use of AI Assistants}
"""

CONCURRENT_BIB = """
@misc{roger2023dlk,
  author       = {Roger, Fabien},
  title        = {What Discovering Latent Knowledge Did and Did Not Find},
  howpublished = {AI Alignment Forum},
  url          = {https://www.alignmentforum.org/posts/bWxNPMy5MhPnQTzKz},
  year         = {2023}
}
@article{li2026auc,
  title   = {When {AUC} 0.998 Is Not Enough: A Candidate Evaluation Protocol for Hidden-State Probes of
             Indirect Prompt Injection in Multimodal Computer-Use Agents},
  author  = {Li, Yanhang and Fan, Zhichao and Zhuang, Zexin},
  journal = {arXiv preprint arXiv:2606.22864},
  year    = {2026}
}
@misc{anonymous2026concurrent,
  author       = {Anonymous},
  title        = {Linear Probes Catch a Backdoor Before Its Trigger Is Complete},
  howpublished = {Concurrent submission; an anonymised copy is included in the supplementary material},
  year         = {2026}
}
"""


def convert(src: str) -> str:
    i = src.index("% One source, two lengths.")
    s = PREAMBLE + "\n" + src[i:]
    s = s.replace("%%LONG%%", "\\longfalse", 1)
    old_title = "\\title{Beating Chance Is Not Enough: A Second Null for Linear Probes}"
    assert s.count(old_title) == 1
    # same title as the workshop versions, broken after the colon for TMLR's wider title block
    s = s.replace(old_title, "\\title{Beating Chance Is Not Enough:\\\\ A Second Null for Linear Probes}")
    old_author = ("% Anonymous submission: the [submission] option hides authors and affiliations.\n"
                  "\\author{Anonymous Authors}\n\\affiliations{Anonymous Institution}")
    assert s.count(old_author) == 1
    s = s.replace(old_author, "% Hidden by the tmlr package until the [accepted] or [preprint] option is used.\n"
                              "\\author{\\name Anonymous authors}")
    for fig, w in WIDTHS.items():
        old = f"\\includegraphics[width=\\columnwidth]{{{fig}}}"
        assert s.count(old) == 1, fig
        s = s.replace(old, f"\\includegraphics[width={w}\\textwidth]{{{fig}}}")
    assert s.count(BUILD_OLD) == 1, "backdoor paragraph changed in the template"
    s = s.replace(BUILD_OLD, BUILD_NEW)
    assert s.count(RELATED_OLD) == 1, "related-work sentence changed in the template"
    s = s.replace(RELATED_OLD, RELATED_NEW)
    turn_old = ("We turn the observation into a\nreporting practice with a closed-form prediction, and measure what it changes for backdoor audits.")
    turn_new = ("We measure this null where probes\nare used for audits, predict it in closed form before any probe is trained, and show what it changes\n"
                "for backdoor audits.")
    assert s.count(turn_old) == 1, "closing related-work sentence changed in the template"
    s = s.replace(turn_old, turn_new)
    assert s.count(ROGER_OLD) == 1, "MacDiarmid sentence changed in the template"
    s = s.replace(ROGER_OLD, ROGER_NEW)
    for a, b in PRECISE:
        assert s.count(a) == 1, a[:60]
        s = s.replace(a, b)
    m = re.search(r"\\iflong\\paragraph\{Every model, one by one\.\}(.*?)\n\n\\fi", s, re.S)
    assert m, "per-model paragraph"
    permodel = m.group(1).strip()
    lead = "Table~\\ref{tab:perseed} lists all 25 Qwen2.5-7B models."
    assert permodel.count(lead) == 1
    permodel = permodel.replace(lead, "Tables~\\ref{tab:perseed} and~\\ref{tab:olmo} list every backdoored model in both families.")
    ai = "\\paragraph{Use of AI assistants.} "
    assert s.count(ai) == 1
    s = s.replace(ai, ENDMATTER)
    bib = "\\bibliography{refs}\n"
    assert s.count(bib) == 1
    s = s.replace(bib, "\\bibliography{refs_tmlr}\n\\bibliographystyle{tmlr}\n\n\\appendix\n\n"
                       "\\section{Every Backdoored Model}\n\\label{app:permodel}\n\n" + permodel
                       + "\n\n\\permodeltables\n")
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--bib-in", required=True)
    ap.add_argument("--bib-out", required=True)
    a = ap.parse_args()
    open(a.out, "w").write(convert(open(a.src).read()))
    open(a.bib_out, "w").write(open(a.bib_in).read().rstrip() + "\n" + CONCURRENT_BIB)
    print("wrote", a.out, "and", a.bib_out)
