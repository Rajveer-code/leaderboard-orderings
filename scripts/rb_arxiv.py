"""Build the arXiv source package for manuscript/rebuild and test it.

Stages only the files the paper uses (with the BibTeX-generated main.bbl, so arXiv needs no .bib), compiles the
staged copy in a clean folder with pdflatex only, checks the log, and writes the plain-text abstract and metadata
with every macro expanded from macros.tex.

Run (after latexmk in manuscript/rebuild):  python scripts/rb_arxiv.py
Out: manuscript/arxiv/ (gitignored build): leaderboard-orderings-arxiv.tar.gz, abstract.txt, test.log
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "manuscript" / "rebuild", ROOT / "manuscript" / "arxiv"
TAR = OUT / "leaderboard-orderings-arxiv.tar.gz"
STYLE = ["iclr2026_conference.sty", "fancyhdr.sty", "natbib.sty", "math_commands.tex"]
ABSTRACT_LIMIT = 1920  # arXiv's abstract field


def used_files() -> list[Path]:
    """main.tex, main.bbl, style files, and every \\input and \\includegraphics target, followed recursively."""
    files, todo = {SRC / "main.tex", SRC / "main.bbl", SRC / "macros.tex", *(SRC / s for s in STYLE)}, [SRC / "main.tex"]
    while todo:
        text = todo.pop().read_text(encoding="utf-8")
        for name in re.findall(r"\\input\{([^}]+)\}", text):
            p = SRC / (name if name.endswith(".tex") else name + ".tex")
            if p not in files:
                files.add(p)
                todo.append(p)
        files.update(SRC / g for g in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", text))
    missing = [f for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(missing)
    return sorted(files)


def check_compile(tar: Path) -> dict:
    """Unpack into an empty folder and run pdflatex twice (no BibTeX, as arXiv does with a .bbl)."""
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(tar) as t:
            t.extractall(tmp, filter="data")
        for _ in range(2):
            r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=tmp,
                               capture_output=True, text=True, encoding="utf-8", errors="replace")
        log = (Path(tmp) / "main.log").read_text(encoding="utf-8", errors="replace")
        shutil.copy(Path(tmp) / "main.log", OUT / "test.log")
        pages = re.search(r"Output written on main\.pdf \((\d+) pages?", log)
        return {"exit": r.returncode, "pages": int(pages.group(1)) if pages else None,
                "undefined": len(re.findall(r"undefined", log, re.I)), "overfull": log.count("Overfull"),
                "missing_files": len(re.findall(r"not found", log))}


def plain(tex: str, macros: dict) -> str:
    """LaTeX abstract to arXiv plain text."""
    for _ in range(3):  # macros may contain macros
        tex = re.sub(r"\\([A-Za-z]+)(\{\})?", lambda m: macros.get(m.group(1), m.group(0)), tex)
    tex = re.sub(r"\\ensuremath\{([^}]*)\}", r"\1", tex)
    for a, b in (("{,}", ","), ("\\%", "%"), ("~", " "), ("$\\Gamma^*$", "Gamma*"), ("--", "-"), ("$", ""), ("\\begin{abstract}", ""),
                 ("\\end{abstract}", "")):
        tex = tex.replace(a, b)
    tex = re.sub(r"p([<=])", r"p \1 ", tex)  # "p=0.022" -> "p = 0.022"
    if "\\" in tex:
        raise ValueError(f"unexpanded LaTeX left in abstract: {tex[tex.index(chr(92)):][:40]}")
    return re.sub(r"\s+", " ", tex).strip()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    files = used_files()
    with tarfile.open(TAR, "w:gz") as t:
        for f in files:
            t.add(f, arcname=f.relative_to(SRC).as_posix())
    test = check_compile(TAR)
    macros = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}$", (SRC / "macros.tex").read_text(encoding="utf-8"), re.M))
    abstract = plain((SRC / "sections" / "00_abstract.tex").read_text(encoding="utf-8"), macros)
    (OUT / "abstract.txt").write_text(abstract + "\n", encoding="utf-8")
    print(f"{len(files)} files, {TAR.stat().st_size:,} bytes; compile test {test}")
    print(f"abstract: {len(abstract)} characters (limit {ABSTRACT_LIMIT})")
    ok = test["exit"] == 0 and test["undefined"] == 0 and test["overfull"] == 0 and len(abstract) <= ABSTRACT_LIMIT
    print("PACKAGE OK" if ok else "PACKAGE HAS PROBLEMS")


if __name__ == "__main__":
    main()
