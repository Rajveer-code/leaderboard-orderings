"""Build the anonymous supplementary material for the TMLR submission (manuscript/rebuild/main_tmlr.tex).

Collects the code, result files, verdicts and plan the paper's numbers come from: the rebuild scripts and every local
module they import, the flipbudget package, the tests whose imports are all included, results/rebuild, the verdict
release, and the earlier-version result files the included code names. Rewrites the lines that name the author or
link to the named repository, writes a README for reviewers, and refuses to write the ZIP if any identity string is
left in any file (gzip and parquet contents included). Git history is not included.

Run: python scripts/rb_supplement.py
Out: manuscript/supplement/ (gitignored): supplement.zip, manifest.txt (path, bytes, sha256 per file)
"""
from __future__ import annotations

import gzip
import hashlib
import io
import re
import zipfile
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "manuscript" / "supplement"
ZIP = OUT / "supplement.zip"
LIMIT = 100 * 2**20  # TMLR's limit for supplementary material

NAMED_ONLY = {"rb_arxiv.py", "rb_arxiv_watch.py", "rb_supplement.py"}  # tools for the named build
EARLIER_PAPER_TESTS = {"test_model_subject_table.py"}  # checks manuscript/tmlr, the earlier paper, not shipped
DOCS = ["ANALYSIS_PLAN_REBUILD.md", "CLAIM_LEDGER_REBUILD.md", "LICENSE", "pyproject.toml",
        "requirements-rebuild.txt", "manuscript/rebuild/macros.tex"]
TREES = ["src/flipbudget", "vendor", "provenance", "results/rebuild", "release/verdicts"]
OLD_DATA = ["results/flipbudget", "results/analysis"]  # earlier-version files; only those the code names
SCRUB = [(r"https://github\.com/Rajveer-code/leaderboard-orderings", "the anonymous supplementary material"),
         (r'authors = \[\{ name = "Rajveer Singh Pall" \}\]', 'authors = [{ name = "Anonymous" }]')]
IDENTITY = re.compile(r"rajveer|\bpall\b|gyan ganga|jabalpur|ggits|@gmail|github\.com/rajveer|C:[\\/]+Users[\\/]+Asus|D:[\\/]+Projects",
                      re.I)
TEXT = {".py", ".md", ".toml", ".txt", ".tex", ".json", ".csv", ".jsonl", ""}


def files_under(rel: str) -> list[Path]:
    return [p for p in (ROOT / rel).rglob("*") if p.is_file() and "__pycache__" not in p.parts]


def local_imports(path: Path) -> set[str]:
    names = re.findall(r"^\s*(?:from|import)\s+([A-Za-z_][A-Za-z0-9_]*)", path.read_text(encoding="utf-8"), re.M)
    return {n for n in names if (ROOT / "scripts" / f"{n}.py").exists()}


def code_closure() -> list[Path]:
    """Rebuild scripts plus every scripts/ module they import, transitively."""
    todo = [p for p in (ROOT / "scripts").glob("rb_*.py") if p.name not in NAMED_ONLY]
    done: set[Path] = set()
    while todo:
        p = todo.pop()
        if p not in done:
            done.add(p)
            todo += [ROOT / "scripts" / f"{n}.py" for n in local_imports(p)]
    return sorted(done)


def tests_for(scripts: list[Path]) -> list[Path]:
    """Tests whose local imports are all included (flipbudget is always included)."""
    have = {p.stem for p in scripts}
    return sorted(t for t in (ROOT / "tests").glob("*.py")
                  if t.name not in EARLIER_PAPER_TESTS and local_imports(t) <= have)


def named_data(code: list[Path]) -> list[Path]:
    """Earlier-version result files whose file name appears in the included code."""
    text = "\n".join(p.read_text(encoding="utf-8") for p in code)

    def named(p: Path) -> bool:  # with or without extension: rb_macros reads "../flipbudget/labeller_agreement"
        stems = {p.name, p.name.removesuffix(".gz").removesuffix(".json")}
        return any(f'"{n}"' in text or f'/{n}"' in text for n in stems)
    return sorted(p for d in OLD_DATA for p in files_under(d) if named(p))


def readme(scripts: list[Path]) -> str:
    src = (ROOT / "README.md").read_text(encoding="utf-8")
    runs = [ln for ln in src.splitlines() if re.match(r"\s+python scripts/rb_", ln)
            and (ROOT / "scripts" / ln.split()[1].split("/")[1]) in scripts]
    licences = src[src.index("## Data sources and licences"):].strip()
    return "\n".join([
        "# Supplementary material: Which Leaderboard Orderings Survive a Change of Grader?", "",
        "Code, result files, verdicts and the analysis plan behind every number in the submission. Anonymised for",
        "double-blind review: author names and links to the authors' repository are removed, and git history is",
        "withheld (the plan's amendments carry their dates; the commit history is released with the camera-ready).", "",
        "- `ANALYSIS_PLAN_REBUILD.md` -- the analysis plan and its dated amendments A1-A25.",
        "- `CLAIM_LEDGER_REBUILD.md` -- every macro in the paper, its value and the result file it is read from;",
        "  `manuscript/rebuild/macros.tex` is the generated macro file.",
        "- `results/rebuild/` -- the result files the paper's numbers are read from.",
        "- `release/verdicts/` -- every grader's verdict on every analysed response (parquet, with a card).",
        "- `scripts/rb_*.py` -- one script per analysis; `src/flipbudget/` -- graders, data sources, odds bound and",
        "  calibration; `tests/` -- checks (`python -m pytest -q` with `PYTHONPATH=scripts;src`).",
        "- `results/flipbudget/`, `results/analysis/`, `scripts/fb_*.py` -- the MATH-Hard audit's labels, frame and",
        "  loaders, reused from an earlier version of the study.", "",
        "## Reproduce", "",
        "Python 3.12: `pip install -r requirements-rebuild.txt && pip install -e .[verify,dev]`. Scripts download",
        "public per-item data at pinned revisions and cache it outside this folder; xVerify needs a GPU. In plan order:",
        "", *runs, "",
        "The last three regenerate `manuscript/rebuild/macros.tex`, the claim ledger, the tables and the figures.",
        "",
        licences, ""])


def scrub(rel: str, data: bytes) -> bytes:
    if Path(rel).suffix not in TEXT:
        return data
    text = data.decode("utf-8")
    for pat, rep in SCRUB:
        text = re.sub(pat, rep, text)
    return text.encode("utf-8")


def leaks(rel: str, data: bytes) -> list[str]:
    if rel.endswith(".gz"):
        data = gzip.decompress(data)
    elif rel.endswith(".parquet"):  # compressed columns: scan the metadata and every distinct value
        t = pq.read_table(io.BytesIO(data))
        values = [str(v) for c in t.column_names for v in t[c].unique().to_pylist()]
        data = "\n".join([repr(t.schema.metadata), *t.column_names, *values]).encode("utf-8")
    elif Path(rel).suffix not in TEXT:
        return []
    return sorted({m.group(0) for m in IDENTITY.finditer(data.decode("utf-8", errors="replace"))})


def main() -> None:
    code = code_closure()
    tests = tests_for(code)
    trees = [p for d in TREES for p in files_under(d)]
    paths = sorted({*code, *tests, *trees, *named_data(code + tests), *(ROOT / d for d in DOCS)})
    staged = {p.relative_to(ROOT).as_posix(): scrub(p.relative_to(ROOT).as_posix(), p.read_bytes()) for p in paths}
    staged["README.md"] = readme(code).encode("utf-8")
    bad = {rel: hits for rel, data in staged.items() if (hits := leaks(rel, data))}
    if bad:
        raise SystemExit(f"identity strings left, ZIP not written: {bad}")
    OUT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for rel in sorted(staged):
            info = zipfile.ZipInfo(rel, date_time=(2026, 1, 1, 0, 0, 0))  # fixed time: no build date in the ZIP
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, staged[rel])
    (OUT / "manifest.txt").write_text("".join(f"{rel}\t{len(d)}\t{hashlib.sha256(d).hexdigest()}\n"
                                              for rel, d in sorted(staged.items())), encoding="utf-8")
    size = ZIP.stat().st_size
    print(f"{len(staged)} files ({len(code)} scripts, {len(tests)} tests), {size:,} bytes; "
          f"{'within' if size < LIMIT else 'OVER'} TMLR's 100 MB limit")
    if size >= LIMIT:
        raise SystemExit("supplement exceeds 100 MB")


if __name__ == "__main__":
    main()
