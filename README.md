# Which Leaderboard Orderings Survive a Change of Grader?

Code, data and results for the paper by Rajveer Singh Pall (Gyan Ganga Institute of Technology
and Sciences, Jabalpur). Status: draft (`manuscript/rebuild/`), not yet submitted.

A leaderboard for a free-text benchmark ranks models by a grader's verdicts: an answer extractor, a
symbolic checker or a small verifier model. Graders disagree, so they can put two models in
different orders. This repository measures how often that happens on six public sources
(Open LLM Leaderboard v1 and v2, HELM Lite, IndiaFinBench), tests on VerifyBench's human labels
whether grader error depends on the model, and certifies the orderings that survive any grader
error within a calibrated bound. On MATH-Hard, replacing the leaderboard's original grader with
Math-Verify reverses 17.8% of untied model pairs (macro `\RevMHEmOneMV`).

## Contents

- `ANALYSIS_PLAN_REBUILD.md` -- the analysis plan, committed before any per-model error rate,
  reversal share or certificate was computed, with dated amendments A1-A11.
- `manuscript/rebuild/` -- the paper. `macros.tex` and `tab_*.tex` are generated; every number
  in the text is a macro, and `CLAIM_LEDGER_REBUILD.md` maps each macro to its result file.
- `results/rebuild/` -- every result file the paper's numbers are read from.
- `scripts/rb_*.py` -- one script per analysis, named after the plan's parts (P1-P5) and
  amendments (A6, A8, A10, A11); `src/flipbudget/` -- the graders, data sources and the
  odds-bound and calibration code (`grader_error.py`); `tests/` -- checks (`python -m pytest -q`).
- `manuscript/tmlr/`, `results/flipbudget/`, `results/analysis/` -- the earlier version of the
  project (a certificate for the 27-model MATH-Hard board from a 400-response human audit),
  whose audit labels the rebuild reuses. Its DMLR submission is tagged `dmlr-submission`.

## Reproduce

Environment (Python 3.12, CUDA 12.4 for xVerify):

    py -3.12 -m venv .venv
    .venv\Scripts\python -m pip install -r requirements-rebuild.txt
    .venv\Scripts\python -m pip install -e .[verify,dev]

Analyses, in plan order (run with `PYTHONPATH=scripts`; the leaderboard scripts download the
public per-item details from the Hugging Face Hub and cache them outside the repository):

    python scripts/rb_p1_heterogeneity.py        # P1: does grader error depend on the model?
    python scripts/rb_p2_grade.py                # rule-based verdicts for every sampled model
    python scripts/rb_t8_xverify.py              # xVerify verdicts (GPU)
    python scripts/rb_p2_reversals.py            # P2: reversal shares
    python scripts/rb_p2_mixed_board.py          # A4: the mixed-grader MATH-Hard board
    python scripts/rb_p3_certify.py              # P3: certified orderings
    python scripts/rb_p4_validation.py           # P4: held-out validation
    python scripts/rb_p4_transport.py            # P4: do error levels transfer to MATH-Hard?
    python scripts/rb_p5_evidence.py             # P5 (A9): how many labels a calibration needs
    python scripts/rb_a6_xverify_final_answer.py # A6 check
    python scripts/rb_a8_final_answer_calibration.py   # A8 (post hoc)
    python scripts/rb_a10_xverify_transport.py   # A10 (post hoc)
    python scripts/rb_a11_reader.py              # A11: reader verdicts on the audit frame (GPU)
    python scripts/rb_a11_proxy_reader.py        # A11: estimators E1-E5 and evidence cost

Paper:

    python scripts/rb_macros.py
    python scripts/rb_tables.py
    python scripts/rb_figures.py
    cd manuscript/rebuild && latexmk -pdf main.tex

The grading and xVerify scripts checkpoint their output and pause when free memory or GPU
temperature cross the limits set in `src/flipbudget/graders.py` (`wait_until_safe`), so they can be stopped and resumed.

## Data sources and licences

VerifyBench (MIT). MATH-Hard problems and reference solutions (`lighteval/MATH-Hard`, MIT). HELM
Lite per-instance outputs, released by Stanford CRFM ([PLACEHOLDER: confirm the licence of HELM's
released outputs; the HELM code is Apache 2.0]). Open LLM Leaderboard per-model details datasets on the
Hugging Face Hub, whose cards declare no licence: this repository stores only verdicts and
identifiers for them, and the responses shown to the audit's labellers, for research use.
IndiaFinBench predictions from its public repository. Code, verdicts and labels: Apache 2.0
(`LICENSE`).
