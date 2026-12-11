"""Per-venue versions of Paper A v2, built from the filled source so every number and claim check
carries over unchanged. Each venue gets the same paper with as many appendix sections moved into the
body as its page limit allows.

    python paper/paper_numbers.py ... --template paper/main_template_v2.tex --out FILLED.tex
    python paper/make_a_versions.py FILLED.tex OUT.tex --move layers,realism [--named] [--no-appendix]

--move    appendix sections to move into the body, in this order: layers, realism, silent, released,
          stats. They become subsections of a new Analysis section before the discussion.
--named   print the author (single-blind venues and AICS) instead of the anonymous block.
--no-appendix  drop the appendix sections that were not moved (venues that count every page).
--drop    appendix sections to leave out entirely (keeps short versions from carrying long appendices).
"""
from __future__ import annotations

import argparse
import re

KEYS = {"layers": "app:layers", "released": "app:released", "silent": "app:silent",
        "realism": "app:realism", "stats": "app:stats", "catch": "app:catch", "transfer": "app:transfer",
        "gate": "app:gate", "train": "app:train", "entity": "app:entity", "permodel": "app:permodel"}
ORDER = ["catch", "layers", "realism", "transfer", "entity", "silent", "released", "gate", "permodel",
         "train", "stats"]
TITLES = {"layers": "Layer Profiles and the Second Model Family",
          "realism": "The Realistic Variants in Detail",
          "silent": "Silent Inputs and Untrained Words",
          "released": "Why a Released Backdoor Cannot Test This",
          "stats": "Paired Statistics",
          "catch": "Catch Rate at Every Threshold",
          "transfer": "Transfer Between Channels",
          "gate": "Gate Reliability by Payload",
          "train": "Training Details",
          "entity": "Natural-Language Triggers by Payload",
          "permodel": "Every Model and the Recipe"}


def split_appendix(s: str) -> tuple[str, dict[str, str], str]:
    head, rest = s.split("\\appendix\n", 1)
    body, tail = rest.split("\\end{document}", 1)
    parts = re.split(r"(?=\\section\{)", body)
    secs = {}
    for p in parts:
        m = re.search(r"\\label\{(app:[a-z]+)\}", p)
        if m:
            key = next(k for k, v in KEYS.items() if v == m.group(1))
            secs[key] = p.strip() + "\n"
    return head, secs, "\\end{document}" + tail


def to_subsection(key: str, text: str) -> str:
    text = re.sub(r"\\section\{[^}]*\}", f"\\\\subsection{{{TITLES[key]}}}", text, count=1)
    return text.replace("[h]", "[t]")


def build(src: str, move: list[str], named: bool, no_appendix: bool, drop: list[str] = ()) -> str:
    head, secs, tail = split_appendix(src)
    for k in drop:
        assert f"\\ref{{{KEYS[k]}}}" not in head, f"body cites dropped section {k}"
        secs.pop(k, None)
    for k in move:
        head = head.replace(f"Appendix~\\ref{{{KEYS[k]}}}", f"Section~\\ref{{{KEYS[k]}}}")
    if move:
        block = "\\section{Analysis}\n\\label{sec:analysis}\n\n" + "\n".join(
            to_subsection(k, secs[k]) for k in ORDER if k in move and k in secs) + "\n"
        anchor = "\\section{Discussion and Limitations}"
        assert head.count(anchor) == 1
        head = head.replace(anchor, block + anchor)
    left = [k for k in ORDER if k not in move and k in secs]
    if no_appendix:
        for k in left:   # nothing may point at a dropped section
            assert f"\\ref{{{KEYS[k]}}}" not in head, f"body still cites {k}"
        out = head + tail
    else:
        out = head + ("\\appendix\n\n" + "\n".join(secs[k] for k in left) + "\n" if left else "") + tail
    if named:
        out = out.replace("\\usepackage[submission]{aaai2027}", "\\usepackage{aaai2027}")
        out = re.sub(r"% Anonymous submission:.*?\n% Fill these in for the camera-ready version.\n", "", out)
        out = out.replace("\\author{Anonymous Authors}\n\\affiliations{Anonymous Institution}",
                          "\\author{Henry Wang}\n\\affiliations{Lynbrook High School, San Jose, California, USA}")
        out = out.replace("\\begin{document}", "\\nocopyright\n\\begin{document}", 1)
        a = ("authors designed the study, checked every reported number against the run outputs, and take full")
        assert out.count(a) == 1
        out = out.replace(a, "author designed the study, checked every reported number against the run outputs, "
                             "and takes full")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--move", default="")
    ap.add_argument("--named", action="store_true")
    ap.add_argument("--no-appendix", action="store_true")
    ap.add_argument("--drop", default="", help="appendix sections to leave out entirely")
    a = ap.parse_args()
    move = [m for m in a.move.split(",") if m]
    assert all(m in KEYS for m in move), move
    drop = [d for d in a.drop.split(",") if d]
    open(a.out, "w").write(build(open(a.src).read(), move, a.named, a.no_appendix, drop))
    print("wrote", a.out)
