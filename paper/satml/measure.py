#!/usr/bin/env python3
"""measure.py <main.tex> <mode: lm|termes>  -- the page ruler for the SaTML body.

Compiles a copy of the paper with tectonic, with a position probe (\\pdfsavepos) placed just
before \\clearpage\\appendices, i.e. at the end of the Conclusion, and reports how far into
the body's last page that point lands, in text lines. Mode "termes" loads TeX Gyre Termes
through fontspec with NFSSFamily=ptm so the metrics match a pdfLaTeX Times build to
within a few lines (float placement can add up to ~8 lines there: keep the ruler at or
below 11.87 pages for a body that ends on page 12). Mode "lm" uses Latin Modern and
runs ~72 lines longer; it is only a smoke test. Build directory: ./build_<mode>_<paperdir>.
"""
import os, re, subprocess, sys, shutil, json
src, mode = sys.argv[1], sys.argv[2]
here = os.path.dirname(os.path.abspath(sys.argv[0]))
src_dir = os.path.dirname(os.path.abspath(src))
work = os.path.join(here, f"build_{mode}_{os.path.basename(src_dir)}")
os.makedirs(work, exist_ok=True)
for d in ("figures",):
    if os.path.isdir(os.path.join(work, d)): shutil.rmtree(os.path.join(work, d))
    shutil.copytree(os.path.join(src_dir, d), os.path.join(work, d))
shutil.copy(os.path.join(src_dir, "refs.bib"), work)
t = open(src).read()
probe = (r"\makeatletter\newwrite\zzout"
         r"\def\ZZmark{\pdfsavepos\write\@auxout{\string\gdef\string\ZZpos{\the\pdflastxpos,\the\pdflastypos,\thepage}}}"
         r"\AtBeginDocument{\write\@auxout{\string\gdef\string\ZZdims{\the\paperheight,\the\topmargin,\the\headheight,\the\headsep,\the\textheight,\the\baselineskip,\the\topskip,\the\columnwidth,\the\oddsidemargin,\the\columnsep}}}"
         r"\makeatother" "\n")
font = ""
if mode == "termes":
    font = (r"\usepackage{fontspec}" "\n"
            r"\setmainfont{texgyretermes}[Extension=.otf,UprightFont=*-regular,BoldFont=*-bold,ItalicFont=*-italic,BoldItalicFont=*-bolditalic]" "\n"
            r"\newfontfamily\zzptm[NFSSFamily=ptm]{texgyretermes}[Extension=.otf,UprightFont=*-regular,BoldFont=*-bold,ItalicFont=*-italic,BoldItalicFont=*-bolditalic]" "\n")
t = t.replace("\\documentclass[conference]{IEEEtran}\n", "\\documentclass[conference]{IEEEtran}\n" + font + probe, 1)
anchor = "\\clearpage\n\\appendices"
assert t.count(anchor) == 1, "expected exactly one \\clearpage\\appendices anchor"
t = t.replace(anchor, "\\ZZmark\n" + anchor)
open(os.path.join(work, "main.tex"), "w").write(t)
for stale in ("main.aux", "main.pdf", "main.log"):   # never measure a stale build
    if os.path.exists(os.path.join(work, stale)): os.remove(os.path.join(work, stale))
r = subprocess.run(["tectonic", "-X", "compile", "main.tex", "--outdir", work, "--keep-intermediates", "--keep-logs"],
                   cwd=work, capture_output=True, text=True)
if r.returncode != 0 or not os.path.exists(os.path.join(work, "main.aux")):
    print("COMPILE FAILED")
    print("\n".join(l for l in (r.stdout + r.stderr).splitlines() if l.startswith("!") or l.startswith("l.") or "error" in l.lower())[-1500:])
    sys.exit(1)
aux = open(os.path.join(work, "main.aux")).read()
pos = re.search(r"\\gdef\s*\\ZZpos\{(-?\d+),(-?\d+),(\d+)\}", aux)
dims = re.search(r"\\gdef\s*\\ZZdims\{([^}]*)\}", aux)
if not pos or not dims:
    print("PROBE FAILED"); print(r.stderr[-1500:]); sys.exit(1)
x, y, page = int(pos.group(1)), int(pos.group(2)), int(pos.group(3))
pt = lambda s: float(s.replace("pt", ""))
ph, tm, hh, hs, th, bs, ts, cw, osm, csep = [pt(v) for v in dims.group(1).split(",")]
SP = 65536.0
inch = 72.27
y_top = ph - (inch + tm + hh + hs)          # top of the text area, measured from the page bottom
line_in_column = (y_top - y / SP) / bs      # lines from the top of the column to the probe
lines_per_column = round(th / bs)
column = "right" if x / SP > inch + osm + cw + csep / 2 else "left"
lines_into_page12 = (page - 12) * 2 * lines_per_column + (lines_per_column if column == "right" else 0) + line_in_column
fill = 11 + lines_into_page12 / (2 * lines_per_column)
log = open(os.path.join(work, "main.log")).read()
print(json.dumps({"mode": mode, "page": page, "column": column, "line_in_column": round(line_in_column, 1),
                  "lines_per_column": lines_per_column, "lines_into_page12": round(lines_into_page12, 1),
                  "fill_pages": round(fill, 3), "overfull": log.count("Overfull"),
                  "undefined_refs": bool(re.search(r"undefined references|multiply.defined", log, re.I))}))
