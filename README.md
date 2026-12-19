# Which Leaderboard Orderings Survive a Change of Grader?

Code, data and results for the paper by Rajveer Singh Pall (Gyan Ganga Institute of Technology
and Sciences, Jabalpur). Status: preprint draft (`manuscript/rebuild/`), not yet posted or submitted.

A leaderboard for a free-text benchmark ranks models by a grader's verdicts: an answer extractor, a
symbolic checker or a small verifier model. Graders disagree, so they can put two models in
different orders. This repository does four things:

1. measures how often a change of grader reverses an ordering, on five public boards (Open LLM
   Leaderboard v2 MATH-Hard and IFEval, Open LLM Leaderboard v1 GSM8K, HELM Lite GSM8K and MATH);
2. tests on VerifyBench's human labels whether grader error depends on the model;
3. gives every ordering a tipping point Gamma*, the largest ratio of grader error odds between its two
   models that it withstands, and certifies the orderings whose Gamma* exceeds a calibrated bound;
4. tests Gamma* against actual grader changes, also on three current leaderboards (HELM Capabilities
   Omni-MATH, Arena-Hard v2.0 and MathArena AIME 2026), and calibrates two LLM judges on human labels.

IndiaFinBench, a financial benchmark with an LLM judge, is reported in an appendix.

Main results (every number is a macro in `manuscript/rebuild/macros.tex`):

- On MATH-Hard, replacing the leaderboard's original grader with Math-Verify reverses 17.8% of
  untied model pairs, 8.24% with both score gaps significant, and 16.2% of the pairs whose gap the
  original grader resolves (amendment A17, post hoc). On 400 human-labelled responses that grader
  accepts 0.905 of right answers and 0.31% of wrong ones, close to xVerify: its reversals come from
  how its errors fall across models.
- Against VerifyBench's human labels, the rate at which three graders all reject a right answer
  differs across 22 models beyond what answer type explains (p = 0.022). That test is fragile to label
  noise (2 well-placed label errors among its 125 events lift p to 0.051), but split verdicts, which
  label noise cannot produce without a false accept, differ across models clearly (p < 0.001; A20,
  post hoc).
- Calibrated on the remaining VerifyBench models, xVerify called 110 of 231 held-out pairs, none
  wrong. On the leaderboard's own audit labels, none of its 120 certified pairs is contradicted (A15,
  post hoc). Its certificate keeps 38.4% of MATH-Hard pairs; holding for all pairs of a board at
  once, 4.6% (A16, post hoc).
- Grader error, not the number of items, is what limits certification: the items alone separate
  84.7-93.3% of pairs, and the certificate keeps 34.2-59.4% of those. In each top 10 the items
  separate 8 to 25 of the 45 pairs and the certificate keeps none (A21, post hoc). At the upper 95%
  limit of xVerify's calibration (Gamma 10.78) it keeps 12.6% of MATH-Hard pairs (A22, post hoc).
- The calibration does not replicate on a second set of human labels (VAR; reading fixed before the
  results, A23). xVerify's false rejects differ far more across VAR's 15 models (sigma 1.45, against
  0.15 on VerifyBench), from 0.0% to 23.1% by model. Calibrated on both label sets, its certificate
  keeps 14.7-34.9% of pairs instead of 38.4-55.4%. VAR's licence (CC-BY-NC-ND-4.0) allows aggregate
  results only, so `scripts/rb_a23_var.py` downloads it at a pinned revision and no VAR verdicts are
  released.
- Every ordering's tipping point Gamma* comes from one grader's verdicts, with no labels (A24,
  post hoc). On every board where it is computed, at least half of the orderings have Gamma* of
  4.42 or less, and none in any top 10 exceeds 2.90. Figure 1 of the paper shows the share of pairs
  certified at every Gamma, so a reader can apply any calibration.
- On three current leaderboards (A25, specified before its results; dated addenda after its first
  run drop two HELM runs that store no judge fields and add a check on empty responses), a change of judge or grader reverses 1.1-9.5%
  of untied pairs: HELM Omni-MATH, GPT-4o against Llama 3.1 405B as judge (67 models); Arena-Hard
  v2.0, GPT-4.1 against Gemini 2.5 (27 models); MathArena AIME 2026, its own grader against
  Math-Verify (26 models). Reversals gather in each top 10, and none of the 1,461 pairs whose Gamma*
  under the first grader exceeds 2 is reversed (4 of 1,234 on HELM when empty responses, scored 0 by
  both judges, are left out). Only aggregates are written for these boards.
- A large Gamma* is no guarantee (A27 addendum, post hoc). When Math-Verify replaces the version 1.0
  extractor on MATH-Hard, 10.9% of the pairs with Gamma* above 2 reverse, and 9.9% of those above 10.
- Gamma* finds reversals no better than the score gap (A27): no detectable difference in 9 of 11
  comparisons, better in 1, worse in 1. What it adds is a scale that can be compared with measured error.
- LLM judges (A26): on 9 models' human-labelled TriviaQA answers (arXiv:2406.12624), the errors of GPT-4
  Turbo and Llama-3 70B both depend on the model. Held out, Llama-3 70B's calibration certifies 5 of 36
  pairs, none wrong; GPT-4 Turbo's certifies none, so it stays untested. Over all 11 graders in that release
  (descriptive), a significance test on items orders 321 of 396 grader-pair combinations, 29 against the
  human order; the held-out certificate orders 36, none against it.
- Error levels do not transfer: on 400 human-labelled leaderboard responses, xVerify accepts 0.89%
  of wrong answers, against 12.87-41.27% predicted from VerifyBench.
- Combined with those 400 labels by prediction-powered inference, xVerify's verdicts appear to
  order 304 of 351 MATH-Hard pairs (the pre-specified count). The resampling intervals behind that
  count have zero width for most models; with valid intervals the same audit orders 0 (amendments
  A12 and A14, post hoc). Partial pooling with VerifyBench's spread of grader error
  orders 297 with xVerify as the reader (A18, post hoc); with Math-Verify the audit's own spread
  orders 216 and VerifyBench's 348. An audit of this size fixes the level of grader error; the order of
  the models is decided by its assumed spread.

## Certify your own board

Given one grader's verdicts on a board, as a CSV with columns `model, item, verdict` (1 accepted),
the `flipbudget certify` command returns every pair's certificate and its tipping-point Gamma, the
largest bound on the error odds ratio the ordering survives. `--grader` uses the bound calibrated
for Math-Verify or xVerify, `--gamma` takes any bound, and `--simultaneous` covers all pairs at
once:

    flipbudget certify verdicts.csv --grader xverify --out certified.csv

The verdicts behind the paper are in `release/verdicts/` and on the Hugging Face Hub at
https://huggingface.co/datasets/Rajveer-code/grader-swap-verdicts.

## Contents

- `ANALYSIS_PLAN_REBUILD.md` -- the analysis plan, committed before any per-model error rate,
  reversal share or certificate was computed, with dated amendments A1-A27. A8, A10, A12-A18 and
  A20-A22 were added after related results were seen and are labelled post hoc; A23-A27 were added
  late but specified before their results; A25 has two dated addenda, and A26 and A27 one each, written after
  their first runs;
  A13 was written after its check had run. A19 is the release below.
- `release/verdicts/` -- the grader-swap verdict dataset: every grader's verdict on every analysed
  response of MATH-Hard (397 models), IFEval (398), OLL GSM8K (383), HELM GSM8K and HELM MATH (94
  each), as parquet with a dataset card. Identifiers and verdicts only. It reproduces every reversal
  count of Figure 2 and every certified share of Table 3 (`scripts/rb_a19_release.py`).
- `manuscript/rebuild/` -- the paper: `main.tex` is the named arXiv build and `main_tmlr.tex` the
  anonymous TMLR submission; both read the same `preamble.tex`, `body.tex` and `sections/`. `macros.tex` and `tab_*.tex` are generated; every number
  in the text is a macro, and `CLAIM_LEDGER_REBUILD.md` maps each macro to its result file.
- `results/rebuild/` -- every result file the paper's numbers are read from.
- `scripts/rb_*.py` -- one script per analysis, named after the plan's parts (P1-P5) and
  amendments; `src/flipbudget/` -- the graders, data sources and the odds-bound and calibration
  code (`grader_error.py`); `tests/` -- checks (`python -m pytest -q`).
- `manuscript/tmlr/`, `results/flipbudget/`, `results/analysis/`, `labeling/` -- the earlier
  version of the project (a certificate for the 27-model MATH-Hard board from a 400-response
  human audit), whose audit labels the rebuild reuses. Its DMLR submission is tagged
  `dmlr-submission`.

An earlier version of this README reported that changing the verifier reversed 15.9% of the
pairwise orderings among 3,366 models, and that 174 and 208 of 351 MATH-Hard orderings were
certified. Those figures belong to the earlier version, were computed under a different design,
and are superseded: cite the numbers in `manuscript/rebuild/` instead.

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
    python scripts/rb_p2_mixed_board.py          # A4, A13: mixed graders and the published table
    python scripts/rb_p3_certify.py              # P3: certified orderings
    python scripts/rb_p4_validation.py           # P4: held-out validation
    python scripts/rb_p4_transport.py            # P4: do error levels transfer to MATH-Hard?
    python scripts/rb_p5_evidence.py             # P5 (A9): how many labels a calibration needs
    python scripts/rb_a6_xverify_final_answer.py # A6 check
    python scripts/rb_a8_final_answer_calibration.py   # A8 (post hoc)
    python scripts/rb_a10_xverify_transport.py   # A10 (post hoc)
    python scripts/rb_a11_reader.py              # A11: reader verdicts on the audit frame (GPU)
    python scripts/rb_a11_proxy_reader.py        # A11, A12, A14: estimators E1-E5, intervals, evidence cost
    python scripts/rb_a15_transport.py           # A15, A16 (post hoc): spread checks, simultaneous certificates
    python scripts/rb_a17_tiers.py               # A17 (post hoc): reversals by grader role and resolution
    python scripts/rb_a18_pooling.py             # A18 (post hoc): partial pooling (E6)
    python scripts/rb_a20_label_noise.py         # A20 (post hoc): label-noise checks for P1
    python scripts/rb_a19_release.py             # A19: verdict dataset and its reproduction checks
    python scripts/rb_a21_sampling.py            # A21, A22 (post hoc): item sampling, upper limit of Gamma_cal
    python scripts/rb_a23_var.py                 # A23: VAR as a second calibration set (GPU)
    python scripts/rb_a24_tipping.py             # A24: tipping points and certification curves
    python scripts/rb_a25_frontier.py            # A25: three current leaderboards
    python scripts/rb_a26_llm_judges.py          # A26: human-label calibration of two LLM judges
    python scripts/rb_a27_predictors.py          # A27: tipping point against the score gap

Paper and arXiv package:

    python scripts/rb_macros.py
    python scripts/rb_tables.py
    python scripts/rb_figures.py
    cd manuscript/rebuild && latexmk -pdf main.tex   # and latexmk -pdf main_tmlr.tex for the anonymous build
    python scripts/rb_arxiv.py                   # source package, compiled and checked in a clean folder
    python scripts/rb_supplement.py              # anonymous TMLR supplement (ZIP), refused if any identity string remains

The grading and xVerify scripts checkpoint their output and pause when free memory or GPU
temperature cross the limits set in `src/flipbudget/graders.py` (`wait_until_safe`), so they can
be stopped and resumed.

## Data sources and licences

VerifyBench (MIT). MATH-Hard problems and reference solutions (`lighteval/MATH-Hard`, MIT). HELM
Lite per-instance outputs from Stanford CRFM's public release, which states no licence for them:
this repository stores none of them, only verdicts, identifiers and aggregate results computed
from them. Open LLM Leaderboard per-model details datasets on the Hugging Face Hub, whose cards declare no licence:
this repository stores only verdicts and identifiers for them, and the responses shown to the
audit's labellers, for research use. IndiaFinBench predictions from its public repository (arXiv:2604.19298). VAR (CC-BY-NC-ND-4.0), HELM Capabilities
Omni-MATH outputs (no licence stated) and MathArena AIME 2026 outputs (CC-BY-NC-SA-4.0): downloaded
at pinned revisions (HELM by release version, with checksums), aggregates only. Arena-Hard v2.0 judgments (`lmarena-ai/arena-hard-auto`,
Apache-2.0). Human and LLM-judge verdicts on TriviaQA answers (UMass-Meta-LLM-Eval/llm_eval, no licence
stated): downloaded at a pinned commit, aggregates only. Code,
verdicts and labels: Apache 2.0 (`LICENSE`).
