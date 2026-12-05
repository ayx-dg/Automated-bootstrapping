"""Build ``final_report.docx`` from ``final_report.md``.

Pandoc writes native Word equations (OMML), which is the right representation
for Word itself.  This machine, however, has no ``libreoffice-math`` component,
so LibreOffice drops every OMML formula when it exports a PDF.  To keep the
DOCX portable across Word, LibreOffice and other viewers, this script flattens
the report's mathematics:

* inline formulas become Unicode text with pandoc sub/superscript markup
  (``$R_v$`` -> ``R~v~``);
* the two display formulas are rendered by LaTeX to high-resolution PNGs and
  inserted as centred images.

Run:

    python build_report.py           # DOCX only
    python build_report.py --pdf     # also export final_report.pdf

The generated ``build/`` directory is disposable; ``final_report.md`` and
``final_report.docx`` remain the sources of truth.
"""

import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
PAPER_CM_PER_PT = 2.54 / 72.0
DPI = 600


def braced(text, start):
    """Return the contents of the brace group starting at ``text[start]``."""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:i], i + 1
    raise ValueError(f"unbalanced braces: {text[start:]!r}")


def inline_tex(tex):
    """Convert the simple LaTeX used inline in the report to Unicode text.

    This deliberately does not try to be a general LaTeX parser.  It handles
    the constructs that occur in ``final_report.md``: command arguments,
    sub/superscripts, Greek letters and relation symbols.
    """
    s = tex.strip()

    for cmd in ("mathrm", "operatorname", "text", "mathit", "mathbf"):
        out, i = [], 0
        while True:
            k = s.find("\\" + cmd + "{", i)
            if k < 0:
                out.append(s[i:])
                break
            out.append(s[i:k])
            inner, j = braced(s, k + len(cmd) + 1)
            out.append(inner if cmd in ("mathit", "mathbf") else inline_tex(inner))
            i = j
        s = "".join(out)

    replacements = {
        r"\ell": "ℓ", r"\le": "≤", r"\leq": "≤", r"\ge": "≥", r"\geq": "≥",
        r"\in": "∈", r"\cdot": "·", r"\times": "×", r"\dots": "…",
        r"\ldots": "…", r"\{": "{", r"\}": "}", r"\;": " ", r"\,": " ",
        r"\!": "", r"\quad": " ", r"\qquad": " ", r"\max": "max",
        r"\min": "min", r"\sim": "∼", r"\to": "→", r"\approx": "≈",
        r"\%": "%",
    }
    for old, new in replacements.items():
        s = s.replace(old, new)

    while True:
        m = re.search(r"([_^])\{", s)
        if not m:
            break
        inner, j = braced(s, m.end() - 1)
        mark = "~" if m.group(1) == "_" else "^"
        s = s[:m.start()] + mark + inline_tex(inner) + mark + s[j:]
    s = re.sub(r"_([A-Za-z0-9])", r"~\1~", s)
    s = re.sub(r"\^([A-Za-z0-9])", r"^\1^", s)
    s = re.sub(r"\\[A-Za-z]+", "", s)
    return re.sub(r"\s+", " ", s).strip()


def render_display(tex, stem):
    """Render one display formula to a tightly cropped PNG; return its width."""
    tex_file = BUILD / f"{stem}.tex"
    pdf_file = BUILD / f"{stem}.pdf"
    png_file = BUILD / f"{stem}.png"
    tex_file.write_text(
        "\\documentclass[border=2pt]{standalone}\n"
        "\\usepackage{amsmath}\n"
        "\\usepackage{mathptmx}\n"
        "\\begin{document}\n"
        f"$\\displaystyle {tex}$\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
                    tex_file.name], cwd=BUILD, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["pdftoppm", "-png", "-r", str(DPI), "-singlefile",
                    pdf_file.name, stem], cwd=BUILD, check=True)
    info = subprocess.check_output(["pdfinfo", str(pdf_file)], text=True)
    width_pt = next(float(line.split()[2]) for line in info.splitlines()
                    if line.startswith("Page size:"))
    return png_file, width_pt * PAPER_CM_PER_PT


def build_markdown():
    md = (ROOT / "final_report.md").read_text(encoding="utf-8")
    BUILD.mkdir(exist_ok=True)

    count = 0

    def display(match):
        nonlocal count
        count += 1
        png, width = render_display(match.group(1).strip(), f"eq_{count}")
        rel = png.relative_to(ROOT).as_posix()
        return f"\n![]({rel}){{width={width:.2f}cm}}\n"

    md = re.sub(r"\$\$(.+?)\$\$", display, md, flags=re.S)
    md = re.sub(r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)", 
                lambda m: inline_tex(m.group(1)), md, flags=re.S)

    # Pandoc's subscript extension uses ~x~; keep it, but a stray unmatched
    # tilde would turn into strikethrough, so verify the delimiters balance.
    if md.count("~") % 2:
        raise ValueError("unbalanced ~ produced by inline conversion")

    out = BUILD / "final_report_flat.md"
    out.write_text(md, encoding="utf-8")
    print(f"[ok] flattened {out.relative_to(ROOT)} ({count} display formulas)")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", action="store_true",
                    help="also export final_report.pdf with LibreOffice")
    args = ap.parse_args()

    source = build_markdown()
    docx = ROOT / "final_report.docx"
    subprocess.run(["pandoc", str(source), "-o", str(docx),
                    "--resource-path", str(ROOT)], cwd=ROOT, check=True)
    subprocess.run(["python", str(ROOT / "format_docx.py"), str(docx)],
                   cwd=ROOT, check=True)

    if args.pdf:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["soffice", "--headless", "--convert-to", "pdf",
                            "--outdir", tmp, str(docx)], check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            shutil.copy(Path(tmp) / "final_report.pdf", ROOT / "final_report.pdf")
        print("[ok] wrote final_report.pdf")


if __name__ == "__main__":
    main()
