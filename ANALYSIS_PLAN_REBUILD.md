# Analysis plan for the rebuild

Frozen on 2026-12-11 by the git commit that adds this file. Later changes are appended under
"Amendments" with a date and a reason; nothing above that heading is edited.

## 1. What had already been seen

No new human labels are collected, so the labels pre-date this plan. Seen before freezing:

- every P14 result, including its certified counts (208 at eps 0, 174 at eps 0.01, 0 without pooling)
  and its board-wide reversal share (15.9%);
- T4: pooled error rates of five graders on VerifyBench, overall and by answer type, and how often
  humans contradict the graders where they agree;
- T5: the evidence-cost curve of P14's certificate;
- VerifyBench's structure: items, answer types and grader verdicts per model.

Not seen: any error rate by model on VerifyBench; any reversal share from the sources in section 4; any
certificate from section 5. `results/rebuild/t6_power_sim.json` uses simulated labels.

## 2. Why the method changes from P14

P14 pools P(human correct | graders agree) across models. By Bayes' rule that quantity depends on each
model's accuracy, so it differs between models even when the grader treats them all alike. VerifyBench
cannot test it either: the split holds one human-correct and one human-incorrect response per question, so
it is sampled on the human label. Error rates *given* the human label are unaffected by that sampling. The
rebuild therefore models t_m = P(accept | human correct, model m) and b_m = P(accept | human incorrect,
model m). P14's certificate is kept as a comparison.

Related results that the paper must credit: rankings survive when judge bias is the same for every model
(Dorner, Nastl and Hardt, arXiv 2410.13341); unequal judge error can reverse a comparison (Fiedler, arXiv
2605.06939); Rogan-Gladen correction for judges (Lee et al., arXiv 2511.21140); comparisons that survive
changes of evaluation contract (Lu, Zhu and Li, arXiv 2611.22665).

## 3. Method (implemented in `src/flipbudget/grader_error.py`, tested on simulated data only)

- **Odds bound.** If error odds differ between two models by at most a factor Gamma and the grader is no
  worse than chance, a score odds ratio above Gamma implies the higher-scoring model is more accurate.
- **Label-free bound.** When two graders order a pair oppositely, the larger of their Gammas for that pair
  is at least the smaller of the two score odds ratios.
- **Calibration.** For each grader and each error side, logit P(accept | model m, answer type a) =
  mu_a + sigma z_m with z_m ~ N(0, 1), fitted by maximum likelihood.
- **Calibrated Gamma.** Gamma_cal = exp(sqrt(2) z_{0.9875} max(sigma_t, sigma_b)): for a random pair of
  models, both error odds ratios stay below it with probability at least 97.5%.
- **Ordering confidence.** Share of 2,000 draws with A_j > A_k, where each draw takes one refit on models
  resampled with replacement, gives each model its own error rates, redraws its score, and solves
  q = A t + (1 - A) b. An ordering is **called** at 0.975 or more. Undefined draws and ties count against.

## 4. Data

| Source | Items | Models | Graders compared |
|---|---|---|---|
| Open LLM Leaderboard v2, MATH-Hard | 1,324 | up to about 4,500 | recorded 2024 score, boxed, Math-Verify; xVerify on a sample |
| Open LLM Leaderboard v2, IFEval | 541 | same models | strict, loose |
| Open LLM Leaderboard v1, GSM8K | 1,319 | up to about 7,000 | recorded score, strict and flexible extraction, Math-Verify; xVerify on a sample |
| HELM Lite, GSM8K and MATH | 1,000 and 437 | 94 | recorded metric, Math-Verify, xVerify |
| IndiaFinBench | 406 | 12 | recorded score and its LLM-judge score |

- **Order of processing.** Models of each Open LLM Leaderboard source are processed in one random order
  (seed 20261211), so any prefix is a simple random sample. The aim is every model; the minimum is 400 per
  source. The stopping point is set by machine time, never by results, and is reported.
- **xVerify sample.** The native top 10 plus the first 90 models of the random order; all models for HELM.
- **Exclusions.** A model is dropped only when its file is missing, unreadable, or does not hold every item;
  counts are reported. Empty responses count as wrong. Timeouts count as "not accepted" and are reported.

## 5. Outcomes

**P1. Do grader error rates differ between models?** VerifyBench (not the Hard split, which was selected on
disagreement between judges), all four answer types.
- Primary: homogeneity of P(Math-Verify, boxed and xVerify all reject | human correct) across 22 models given
  answer type; Monte Carlo test with 10,000 draws, alpha 0.05. Power 0.81 at sigma 0.5 and 0.98 at 0.75.
- Secondary, Holm-corrected together: P(reject | human correct) for Math-Verify, boxed and xVerify;
  P(accept | human incorrect) for xVerify. The other graders' false accepts are too few (12 and 9) to test.
- Reported for each: sigma with a 95% interval, rates by model, Gamma_cal at the estimate and at the upper
  limit. Numeric and expression items alone are a sensitivity analysis (power 0.40 at sigma 0.5).

**P2. How often does the grader change the order?** For each source and grader pair: share of model pairs
reversed, as defined in `DEFINITIONS.md` (ties under either score excluded, share with ties beside it), with
a 95% interval from 2,000 resamples of models. Also the share reversed beyond noise: both gaps significant by
a paired z-test, two-sided 0.05, Bonferroni over all pairs and both graders; and the distribution of the
label-free lower bound on Gamma over those pairs.

**P3. Which orderings survive?** For MATH-Hard, both GSM8K sources and HELM MATH, with Math-Verify and with
xVerify as the calibrated grader:
- primary: share of all model pairs called, and how many of the 9 adjacent pairs of the native top 10 are
  called, in or against the published order;
- secondary: share of pairs whose score odds ratio, at its lower 97.5% paired limit, exceeds Gamma_cal.
Answer-type weights: numeric only for GSM8K; for MATH, the share of gold answers that are plain numbers is
"numeric" and the rest "expression". K = 10 was chosen from T5.

**P4. Is the calibration right?**
- Leave two models out of VerifyBench, calibrate on the other 20 (200 refits), call the held-out pair, compare
  with the human ordering on the same items. Outcome: share of called orderings that humans contradict, per
  grader, with a 95% interval from resampling models. The target is at most 2.5%; above 5% the method is
  reported as miscalibrated and no called share from P3 is used as a headline.
- Transport to MATH-Hard: Math-Verify's acceptance rates given the human label in P14's 400 labels, weighted
  by sampling stratum, against the range the VerifyBench calibration predicts for 95% of models.

**P5. How much human evidence is needed?** Recalibrate on random subsets of 5, 10, 15 and 22 VerifyBench models
with 10, 20, 40 or all labels each (100 subsets per setting): Gamma_cal and the share of P3's MATH-Hard pairs
called.

**Proxy reader (RQ3 of the spec).** Secondary. Its design is frozen in an amendment before any proxy reader runs.

## 6. How results decide the claims

| Result | Claim |
|---|---|
| P1 primary rejects | Grader error depends on the model; P14's pooled counts are presented as an idealisation. |
| P1 does not reject and the upper limit of sigma is at most 0.3 | Error rates are close to equal across these models; pooling is defended. |
| P1 does not reject and the upper limit is above 0.3 | Inconclusive, and stated so. |
| P4 above 5% | The calibrated confidence is reported as failing; only the odds bound and label-free bounds are headline. |
| P4 transport falls outside the range | Level calibration is not carried to MATH-Hard; P3 for MATH-Hard uses the odds bound only. |

The headline certificate is the one in section 3 whichever way P1 falls. No threshold, grader or source is
dropped because of its result.

## 7. Fixed choices

Seed 20261211. Intervals 95%. Calling threshold 0.975. Resampling 2,000. Model effects on the two error sides
are drawn independently; perfect positive and negative correlation are reported as sensitivity analyses. The
normal distribution of model effects and the transfer of sigma and the levels from VerifyBench to the
leaderboards are assumptions, stated as such wherever a called share appears.

## Amendments

**A1, 2026-12-11, before any P2 result.** IndiaFinBench.
- The loader read an outdated copy of the predictions (`results/predictions`), which holds a Gemma run that
  repository later replaced. It now reads `evaluation/results`, the files its published table is built from; all
  12 models' totals match that table under both scores (`tests/test_p2_reversals.py`).
- The LLM judge covered 344 of the 406 items. The other 62 (contradiction detection, closed labels) carry the
  recorded score under both graders, as in that repository's own comparison.
- While finding this, both rankings and their rank correlation (-0.27), already published in that repository,
  were seen. The IndiaFinBench comparison is therefore descriptive, not blind. No other P2 source was seen.

**A2, 2026-12-11, before any P2 or P3 result.** Which models are the "native top 10", and what "recorded" means.
- Hugging Face re-graded MATH on the v2 leaderboard with Math-Verify: scores in its published table change
  between the revisions of 2025-02-12 and 2025-02-14. The last table before the change (3,827 models, revision
  `9e16a3296a`) gives the native ranking for MATH-Hard; the final table gives it for v1 GSM8K. The 20 highest
  models of each are graded as well, and the native top 10 is the 10 highest among them by the score recorded in
  their answer files, ties by name. They enter the random sample only if the random order reaches them.
- Models evaluated after the change may carry a different recorded grader. Before P2 is read for MATH-Hard, the
  recorded verdicts of five models run after 2025-02-13 are compared with the 2024 verifier recomputed on the
  same answers. If they differ on more than 1% of items, models run after that date are left out of every
  comparison that uses the recorded score, and their number is reported.
- For IFEval the recorded scores compared are the prompt-level strict and loose ones; the leaderboard itself
  displayed the instruction-level strict score.

**A3, 2026-12-11, before any P2 or P3 result; no analysis changes.** Prior work found after freezing.
- The odds bound is the odds-scale form of a result in epidemiology (VanderWeele and Li, arXiv 1811.00638,
  Theorem 1 and Corollary 1, risk-ratio scale). It is credited to them and not claimed as new.
- Model-dependent error has already been shown for LLM judges: 35 coding-agent submissions with execution
  outcomes (arXiv 2609.34198), and trajectory-dependent error with reversal conditions (arXiv 2611.30742).
  P1 is therefore presented as evidence for rule-based graders, not as the first such finding.

**A4, 2026-12-11, after P1 and P4, before any P2 or P3 result. Replaces the second point of A2.**
- The check in A2 showed that the recorded MATH verdicts come from three graders, depending on the run date.
  Runs up to 2024-10-29 match task version 1.0 (upstream 3c8db1bb7b). Runs from 2024-11-06 match version 2.0
  (Hugging Face fork 594001943a, which adds string equality); the result files record the version. Runs from
  2025-02-18 match Math-Verify. On the samples compared, versions 1.0 and 2.0 recomputed here agree with the
  recorded verdicts on every item, and Math-Verify on all but at most one item per model.
- MATH-Hard is therefore graded by all three on every model: `em_2024` (version 1.0), `em_v2` (version 2.0) and
  Math-Verify. No model is left out. The primary MATH-Hard comparison of P2 is version 1.0 against Math-Verify;
  version 1.0 against 2.0, and the boxed grader, are secondary. The recorded score is used only as below.
- Added to P2, descriptive: in the last table before the re-grade (runs up to 2025-02-12), the share of model
  pairs graded by different versions, and among those the share whose published order reverses when both models
  are graded by version 1.0, or both by version 2.0.
- P4 outcome, for the record: 5 of 99 called orderings wrong with Math-Verify (5.05%, above the 5% limit) and 0 of
  110 with xVerify. By section 6, P3's calibrated shares for Math-Verify are reported as miscalibrated and are not
  a headline; for Math-Verify only the odds bound and the label-free bounds are. xVerify's are kept.

**A5, 2026-12-12, after the first P2 and P3 runs. Corrections of errors in this project's code; no analysis choice changes.**
- `gsm_strict` was meant to be the recorded Open LLM Leaderboard v1 GSM8K scorer, but it took the last number after
  '####' and also stripped '$' and a trailing '.'. The result files record lighteval's harness GSM8K task at commit
  b35d4d8457, which is not public; lighteval's first public commit (e469d7e278) takes the first number after
  '####' and removes commas only. With that definition `gsm_strict` reproduces all 527,600 recorded verdicts of the
  400 sampled models, so the planned check finds no hidden GSM8K grader change. The stored `gsm_strict` verdicts were
  recomputed with the fixed grader.
- The JSONL reader also split lines at Unicode separators such as U+2028, which JSON strings may contain, so two
  models were excluded as malformed. Both files match Hugging Face byte for byte; both models are now graded.
- The mixed-board description now reads only the random sample (it had also read the 20 highest-scoring models
  graded for P3). One of its 188 version-2.0 runs (EXAONE-3.5-2.4B-Instruct, 2024-12-11) matches neither version:
  the recorded verdicts reject 16 answers that version 2.0 accepts by symbolic equivalence. It is reported as is.
- The label-free bound is infinite for a reversed pair when a model scores 0 under one grader. P2 reports the
  maximum and the number of infinite bounds instead of an interpolated 100th percentile, which was undefined.
- Grading: each worker is capped at 1.5 GB, because one answer (an exponent of 3^100) made sympy use 8.5 GB. An
  answer the cap stops gets no verdict, like a timeout (section 4). In the MATH-Hard sample the most such items for
  one grader is 76 of 525,628 (Math-Verify).

**A6, 2026-12-12, before the xVerify leaderboard run (T8); no xVerify P2 or P3 result seen.** What xVerify is given as
the correct answer, and how its sample is read.
- xVerify is given the reference final answer: the last `\boxed{}` of the reference for MATH and its final number
  for GSM8K, the same extraction the rule graders use (`graders.final_answer`, `graders.gold_number`). HELM's
  references are whole worked solutions, and in a test on two HELM models xVerify, given those, accepted wrong
  answers (300 for 350, 2 for 4, 2^-2 for 1, 12 1/4 for 137 1/2). Open LLM Leaderboard references are already final
  answers, so their input is unchanged and the T3 parity still holds.
- The calibration is not changed: P1 and P4 used VerifyBench's own reference field, of which 1,112 of 3,000 hold a
  worked solution. As a secondary check, xVerify is re-run on VerifyBench with `final_answer` references and the
  error rates of both versions are reported.
- "The first 90 models of the random order" means the first 90 that have verdict files; excluded models are
  skipped. A top-10 model already among them is counted once, so each Open LLM Leaderboard source has 99 models.
- The run's memory guard allows down to 3 GB of free commit instead of 6 GB: the process's own CUDA context commits
  about 6 GB. Free-RAM and GPU-temperature limits are unchanged.

**A7, 2026-12-12, after the first xVerify P2 and P3 results were seen. One correction of an error in this project's
code, and how the xVerify sample enters P2 and P3; no other analysis choice changes.**
- P3 weights the "numeric" answer type by the share of MATH gold answers that are plain numbers (section 5). The code
  tested the whole reference, and HELM's references are worked solutions, so HELM MATH got a numeric weight of 0
  instead of 0.762. The weight now reads the reference final answer (`graders.final_answer`), as amendment A6 does
  for xVerify. MATH-Hard's references are already final answers, so its weight (0.605) does not change. The HELM MATH
  Math-Verify result committed with A5 used the wrong weight and is replaced (called share 28.1% before, 33.7% after).
  The error was found while reading the first xVerify P3 output, which used the same code.
- Fixed before the first xVerify P2 and P3 run: on each Open LLM Leaderboard source, xVerify is compared with the
  other graders on the sample's random part only (the first 90 random-order models with verdict files), so P2 and the
  P3 called shares rest on a simple random sample. The native top 10 enter only P3's adjacent-pair outcome. HELM uses
  all 94 models.

**A8, 2026-12-12, post hoc: after the xVerify P2 and P3 results and the A6 check were seen; no A8 result seen. A
sensitivity analysis; the primary results stand.**
- The A6 check showed that xVerify given the reference final answer, as on the leaderboards, errs less on
  VerifyBench than the version P1 and P4 calibrated: false accepts 5.3% against 17.0%, false rejects 14.7% against
  18.1%. The calibration therefore describes a noisier grader than the one P3 applies.
- Sensitivity analysis: P1 (all tests and Gamma_cal), P4 for xVerify and P3 for xVerify are rerun with xVerify's
  final-answer verdicts on VerifyBench in place of its reference-field verdicts. Seeds, draws, thresholds and
  leaderboard samples are those of the primary analysis; P4 uses the same random stream for each pair.
- It is reported beside the primary results, labelled post hoc, and replaces none of them whichever way it falls.
  If it fails P4 (more than 5% of called orderings wrong), that is reported. If the two calibrations disagree on
  whether P4 passes, the xVerify called shares are described as sensitive to what xVerify is given as the reference.

**A9, 2026-12-12, after the P4 transport result and before any P5 result. How P5 is run.**
- P4 transport, for the record: on P14's 400 MATH-Hard labels, design-weighted, Math-Verify accepts 100% of
  human-right answers (VerifyBench predicts 42% to 85% for 95% of models) and 0.93% of human-wrong ones (predicted
  1.11% to 1.12%; sigma is estimated at 0.001 on that side). Both fall outside the range. By section 6, level
  calibration is not carried to MATH-Hard and P3 for MATH-Hard uses the odds bound only. The rule names no grader
  and only Math-Verify could be checked, so it is applied to both graders' MATH-Hard results.
- Each P5 recalibration follows P4: 200 refits on models resampled with replacement, from which the 2,000 draws
  are picked. P3 itself uses 2,000 refits; that many for 3,200 recalibrations would take about 14 hours here.
- A subset: k models drawn without replacement from the 22, then for each model L of its labels drawn without
  replacement (all of them for "all"). A subset in which some answer type has no human-right or no human-wrong label
  cannot be fitted and is drawn again; redraws are counted. The same subsets serve both graders. Seed per subset:
  (20261211, k, L, subset number).
- Outcomes for each grader: Gamma_cal at the estimate (as in P1), the share of MATH-Hard pairs called by the
  calibrated confidence (P3's primary), and, because MATH-Hard now uses the odds bound only, the share called by the
  odds-bound rule at that Gamma_cal. Math-Verify on its 397 random-sample models, xVerify on its 90 (A7), xVerify
  calibrated on its primary (reference-field) verdicts. Reported per setting: median, 2.5th and 97.5th percentiles.

**A10, 2026-12-12, after the P5 result and before any xVerify transport result. Post hoc: xVerify transport.**
- Why: A9 applied the transport rule to xVerify's MATH-Hard results without testing xVerify, because only
  Math-Verify had verdicts on P14's 400 labelled answers. This check gives xVerify those verdicts. It is decided
  after the Math-Verify transport and P5 results were seen, so the paper labels it post hoc.
- Verdicts: graders.xverify, settings as in T8 (greedy, same token budget), on the response P14 labelled
  (fb_census_k3.load_rows, the census's own loader) with the question and the reference final answer
  (graders.final_answer of the item's answer). Empty responses count as rejected without being sent, as in T8.
  Unparsed outputs count as rejected and each one is listed. Check before use: the recorded exact match of every
  loaded response equals the em field P14 stored for it.
- Estimate: as in P4 transport. Same 400 labels, design weights, human reference (sympy, indeterminate as incorrect;
  dropped as the sensitivity analysis), Hajek rates t and b, 2,000 within-cell bootstrap resamples, seed 20261211.
- Ranges: the primary xVerify calibration (reference-field verdicts, P1) decides. The A8 calibration (final-answer
  verdicts, which is how MATH-Hard was graded) is reported beside it and decides nothing.
- Decision, per section 6, now per grader: if xVerify's t or b falls outside its primary range, A9 stands for
  xVerify with direct evidence. If both fall inside, xVerify's calibrated MATH-Hard share (11.6%) is reported as
  transport-checked beside the odds-bound share, and the paper states that the rule was applied before the check.
  Math-Verify's MATH-Hard results are unchanged either way.

**A11, 2026-12-12, after A10 and before any proxy-reader result. The proxy reader (RQ3).**
- Seen before this amendment: xVerify's and Math-Verify's verdicts on P14's 400 labelled answers and their error
  rates there (P4 transport, A10); xVerify's verdicts on the 99 MATH-Hard models of T8. No per-model estimate of
  human-judged accuracy for P14's 27 models has been computed in this rebuild.
- Reader: xVerify-0.5B-I, the only LLM judge run here and the grader with the highest VerifyBench agreement
  (T4: 0.8245). No other judge is measured: P4 transport and A10 show that VerifyBench error rates do not carry to
  MATH-Hard, so VerifyBench agreement is a weak way to choose a reader for it, and the correction below is valid
  whatever the reader's quality. Math-Verify is run as a second, rule-based reader.
- Population: P14's audit frame, 35,613 responses of 27 models, each response's design cell rebuilt with P14's own
  frame script (knowledgeshift scripts/62); the rebuilt counts equal `mathhard_frame.json` in all 84 cells.
  xVerify grades every frame response as in A10 (the response P14 labelled, question, reference final answer).
- Target: theta_m, the share of model m's frame responses that are right by the human reference (sympy;
  indeterminate as incorrect, dropped as the sensitivity analysis).
- Estimators, per model: E1 labels only (Hajek, design weights w = population / labels in the cell, within the
  model's labelled responses); E2 reader only (the reader's mean over the model's frame responses); E3 Rogan-Gladen
  with VerifyBench rates ((q - b) / (t - b), t and b the median-model rates P4 transport predicts, primary
  calibration; point estimate only); E4 prediction-powered (E2 plus the model's Hajek mean of human label minus
  reader verdict over its labelled responses); E5 as E4 with one rectifier pooled over all 27 models, the pooling
  P14 used. Own code, because ppi_py assumes independent labels and this sample is stratified.
- Uncertainty: 2,000 bootstrap resamples of labels within design cells, seed 20261211; reader verdicts are a census
  and stay fixed. Ordering confidence for a pair is the share of resamples with theta_j > theta_k (ties against);
  called at 0.975, as in section 3.
- Outcomes: theta per model with 95% intervals; for the 351 pairs, the share called under E1, E4 and E5, and how many
  calls contradict the reader's own order (E2) or each other; E3 against E4, and how many E3 values fall outside
  [0, 1].
- Evidence cost: second-phase Poisson subsamples of the 400 labels at expected budgets 50, 100 and 200, 100
  subsamples each, weights w / pi. Proportional: pi = n / 400. Targeted: pi proportional to w times the standard
  deviation of (label - verdict) among labelled responses in two groups, those where the reader disagrees with any
  of the 2024 grader, the boxed grader (sympy) and Math-Verify, and the rest; capped at 1 with the excess spread
  over the others. The targeted rule uses the labels to set pi, so it is reported as an upper bound on what
  targeting can gain, not as a usable design. Outcome: share of pairs called under E4 (median, 2.5th and 97.5th
  percentiles) and the mean interval width of theta.

**A12, 2026-12-12, post hoc: after the A11 result was seen; no A12 result seen. Degenerate intervals.**
- What was seen: for some models every labelled response agrees with the reader, so the E4 rectifier is zero in
  every resample and E4's interval has zero width (for example zephyr-orpo-141b, 0.202 with interval [0.202,
  0.202]); E1 has the same defect for a model whose labels are all equal. In the evidence-cost subsamples the median
  interval width of theta is smaller at 50 labels than at 200, which is the same defect, more frequent when labels
  are fewer. A zero-width interval understates uncertainty, so the A11 called shares are optimistic.
- Definition: in a given sample of labels, a model is degenerate for E4 when none of its labelled responses has
  label different from the reader's verdict, and degenerate for E1 when its labels are all 0 or all 1 (or it has
  none). Conservative share: the share of all 351 pairs that the estimator calls and in which neither model is
  degenerate. Pairs with a degenerate model count as not called.
- Reported beside the A11 shares, for both readers and both treatments of indeterminate answers: the number of
  degenerate models under E1 and E4 and the conservative E1 and E4 shares. For each evidence-cost setting, the
  conservative E4 share (degeneracy judged in each subsample; median, 2.5th and 97.5th percentiles). Seeds and
  resamples as in A11, so the A11 numbers are reproduced unchanged.
- The A11 shares stay the pre-specified result. The paper reports the conservative shares beside them, labelled
  post hoc, and does not state an A11 called share without its conservative counterpart.

**A13, 2026-12-13, post hoc: written after the check below was run. The published table and the mixed board.**
- What was seen: Amendment A4 described the MATH-Hard column before the February 2025 re-grade as a board of mixed
  graders, from the per-sample files stored for each run: runs before 2024-10-30 carry version 1.0 verdicts, runs
  from 2024-11-06 carry version 2.0. A check run on 2026-12-13 against the published summary table
  (open-llm-leaderboard/contents at revision 9e16a3296a, the last before the re-grade, column "MATH Lvl 5") found
  that the table had been re-scored: among sampled models run before the switch whose two grades differ, the table
  shows the version 2.0 score for 108 of 116 and the version 1.0 score for 8. Hugging Face announced in December
  2024 that the extractor fix was applied to existing results.
- Change: `scripts/rb_p2_mixed_board.py` also reports, for every sampled model run before the re-grade, whether the
  published score equals its version 1.0 or version 2.0 score (absolute difference below 0.01 points; models whose
  two grades are equal match neither). Published-table mixed pairs: pairs in which one model's published score is
  its version 1.0 score and the other's is its version 2.0 score. Reported: the counts above, the number of
  published-table mixed pairs, and the share of them whose published order reverses when both models get version
  2.0 (bootstrap over models as in A4).
- The A4 numbers stay and are reported as what a re-analysis of the stored per-sample files gets, not as the
  published table. The paper stops saying that the published column mixed graders by run date, except for the
  residue of rows that kept the old score.

**A14, 2026-12-13, post hoc: after the A11 and A12 results were seen; no A14 result seen. Valid intervals for
models with few labels.**
- Why: A11's resampling intervals have zero width for models whose labels show no disagreement with the reader
  (E4) or are all equal (E1); A12's conservative count drops those models instead of giving them a valid interval.
  Prediction-powered inference allows any valid interval for the rectifier (Angelopoulos et al. 2023, Theorem 1),
  and the reader's mean is a census here, so it carries no sampling error.
- Method, per model m, over its labelled responses with design weights w: Kish effective size
  n_m = (sum w)^2 / sum w^2. For E4, the rectifier is p+ - p-, with p+ and p- the weighted shares of labelled
  responses with label 1 and verdict 0, and label 0 and verdict 1. Each share gets a one-sided Clopper-Pearson
  bound computed from the beta distribution with n_m trials and n_m times the share as successes (the
  effective-size form used for survey proportions with few positives). A lower bound on the rectifier is
  (lower p+) - (upper p-); an upper bound is (upper p+) - (lower p-). E4 bounds = reader mean plus rectifier
  bounds. For E1, the same Clopper-Pearson bounds on the weighted share of labels equal to 1.
- Call rule: j is called ahead of k when the lower bound for j exceeds the upper bound for k, each bound one-sided
  at level 0.0125 (so the call errs with probability at most 0.025, the A11 level; the two shares inside an E4
  bound get 0.00625 each). Simultaneous version: the same rule with 0.025 divided by the 351 pairs.
- Reported for E1 and E4, both readers and both treatments of indeterminate answers: pairs called per pair and
  simultaneously, calls against the reader's order, and opposite calls between E1 and E4. For each evidence-cost
  setting, the median and 2.5th and 97.5th percentiles of the share called under the per-pair rule, computed on the
  same subsamples as A11 (no extra random draws, so A11 and A12 numbers are reproduced unchanged).
- The paper reports the A14 count as the valid version of the A11 call, beside the A11 and A12 counts, labelled post
  hoc. E5 and E3 are unchanged.

**A15, 2026-12-13, post hoc: after all results above were seen; no A15 result seen. Does the spread of grader error
carry to the leaderboard?**
- Why: Section 6 shows VerifyBench's error levels do not carry to MATH-Hard, while the MATH-Hard certificates use
  VerifyBench's Gamma_cal, which assumes its spread does. Two checks need no new labels.
- (a) Label-free test, on every board where both Math-Verify and xVerify graded the same models (the xVerify sample of
  each Open LLM Leaderboard source, every HELM model). For each pair, each grader's log score odds ratio gets the paired
  lower 97.5% limit of `rb_p3_certify.gamma_rule`. A pair is a proven violation when the two graders order it
  oppositely with both limits above 0 and the smaller of the two limits, exponentiated, exceeds the larger Gamma_cal
  (5.32): then whichever grader is wrong has an error odds ratio above its own Gamma_cal. Under the calibration each
  grader exceeds its Gamma_cal on at most 2.5% of pairs, so at most 5% of pairs can be violations. Rule: transport is
  contradicted on a board when the share of all pairs that are proven violations exceeds 5%. Proven violations are a
  subset of violations, so a share below 5% does not confirm transport; the share of pairs on which a violation would
  be detectable (opposite orders with both limits above 0) is reported beside it.
- (b) Target-board validation, on the 27 audit models. Each grader's odds-bound certificate (`gamma_rule` with its
  Gamma_cal) is computed on the 1,189 items all 27 models answered, from the reader verdicts of A11. Each certified
  pair is compared with the labels-only estimate E1: contradicted when A14's valid E1 bounds separate in the opposite
  direction. Reported: pairs certified, pairs contradicted, and the share of certified and of uncertified pairs whose
  E1 point estimates agree in direction with the grader's order. Rule: the certificate is contradicted on the target
  board when any certified pair is contradicted.
- The paper reports both checks in Section 6.2, labelled post hoc. If (a) or (b) contradicts transport, MATH-Hard
  certificates are reported as unsupported.

**A16, 2026-12-13, post hoc: no A16 result seen. How many certificates may be wrong.**
- The odds bound is per pair: Gamma_cal bounds a random pair's error odds ratios with probability 0.975, and the score
  odds ratio uses a one-sided 97.5% limit. The paper states that at most about 2.5% of all pairs are expected to
  exceed Gamma_cal, and adds a simultaneous version for every board in Table 3: Gamma_sim is the 97.5th percentile,
  over 20,000 draws, of exp(max(sigma_t R_t, sigma_b R_b)), where R_t and R_b are the ranges of the board's number of
  independent standard normal model effects; the score odds ratio limit uses 0.025 divided by the board's pairs.
  Reported: Gamma_sim, the share of pairs certified, and adjacent top-10 pairs certified. Seed 20261213.

**A17, 2026-12-13, post hoc, descriptive: no A17 result seen. Which grader changes reverse orderings, and which pairs.**
- Every comparison of Figure 1 is assigned to one of two tiers by the role of its graders: tier 1, the board's own
  recorded grader against an alternative (MATH-Hard: native, v1.0 or v2.0 extractor; GSM8K and HELM: recorded;
  IFEval: strict); tier 2, two alternatives (boxed, Math-Verify, xVerify, flexible, loose). IndiaFinBench is left out.
- For each comparison, untied pairs are split by whether the first grader's score gap is resolved (paired z-test on
  items, two-sided 0.05, unadjusted); reported: the reversal share among resolved and among unresolved pairs.
- On MATH-Hard, the v1.0 and v2.0 extractors' acceptance of human-right and human-wrong answers on the 400 audit
  labels, design-weighted, as Table 2 gives for Math-Verify and xVerify.

**A18, 2026-12-13, post hoc: after the A11, A12 and A14 results were seen; no A18 result seen. Partial pooling of
label corrections.**
- Why: E4 corrects each model with its own few labels (valid intervals call nothing); E5 pools one correction over all
  models (calls almost everything, assuming equal error, which Section 5 rejects). An empirical-Bayes estimator sits
  between them, with the amount of pooling set by how much grader error varies.
- E6, per model m: the rectifier r_m (E4's label minus verdict, design-weighted) is shrunk toward the pooled rectifier
  r (E5's): r~_m = r + lambda_m (r_m - r), lambda_m = tau_m^2 / (tau_m^2 + v_m). v_m is the sampling variance of r_m
  computed from the pooled shares p+ and p- (so a model without disagreements does not get zero variance):
  v_m = (p+ + p- - (p+ - p-)^2) / n_m, with n_m the Kish effective size. Two choices of tau_m^2: (i) transported
  spread: the delta-method variance of r_m = A_m (1 - t_m) - (1 - A_m) b_m when logit t_m and logit b_m vary with
  VerifyBench's sigma_t and sigma_b around the audit's pooled t and b, with A_m = E5; (ii) audit spread: one
  DerSimonian-Laird estimate of tau^2 from the 27 r_m and v_m.
- Interval: r~_m +/- z sqrt(lambda_m v_m), normal; an ordering is called when the difference of the two models'
  estimates exceeds 1.96 times the square root of the sum of their variances (models treated as independent).
  These are empirical-Bayes intervals, not valid certificates; the paper reports them as estimates under partial
  pooling, beside E4 (valid) and E5 (equal error). xVerify as reader, indeterminate answers counted wrong; Math-Verify
  and dropped indeterminates as sensitivity.

**A19, 2026-12-14, release, no new inferential result: verdict dataset and a certify command.**
- Dataset: for each source of Figure 1 (MATH-Hard, IFEval, OLL GSM8K, HELM GSM8K, HELM MATH), one row per analysed
  model and item with each grader's verdict (1 accepted, 0 rejected, -1 not graded: timeout or unparsed output, which
  the paper counts as rejected), plus xVerify for the xVerify sample. Model and item identifiers only: no prompts,
  responses or reference answers. IndiaFinBench is left out.
- Command: `flipbudget certify` reads a long file (model, item, verdict) for one grader and writes, for every pair,
  both scores, the lower 97.5% limit of the log score odds ratio, the tipping-point Gamma (the largest Gamma at which
  the pair is still certified: exp of that limit, 1 when it is not positive), and whether it is certified at the
  chosen Gamma (Gamma_cal of Math-Verify or xVerify, or a number). An option uses the Bonferroni limit of A16.
- Release rule: before any upload, the exported files must reproduce exactly every reversal share of Figure 1
  (p2_reversals.json) and every per-pair certified share of Table 3, and the command must reproduce Table 3's per-pair
  shares. Upload to the Hugging Face Hub waits for the author's approval at the arXiv posting.

**A20, 2026-12-14, post hoc: after the Section 5 result (P1) was seen; no A20 result seen. Can label noise explain
Section 5?**
- Concern: when Math-Verify, the boxed grader and xVerify all reject an answer VerifyBench's annotators called right,
  the label may be what is wrong, and label errors may differ by model.
- (a) Split verdicts. On human-right answers, the event that the three graders split (at least one accepts and at
  least one rejects). A mislabelled answer, being wrong, is accepted by a grader only through a false accept, so split
  events come mainly from grader error. Same homogeneity test as P1 (answer types as strata, 10,000 null draws), seed
  20261214. If p < 0.05, label noise alone does not explain why grader error differs across models.
- (b) Tipping point. The number of P1's 125 events that must be label errors (removed from events and trials) for
  P1's p-value to reach 0.05, found greedily: each step removes the event whose removal lowers the statistic most;
  p from 10,000 null draws with the same seed at every step. Greedy removal gives an upper bound on the fewest
  errors needed, so it measures fragility: it is reported as the number of well-placed label errors that suffice.
- (c) The paper states VerifyBench's labelling procedure (two annotators per response, a third resolving
  disagreements) and the authors' own caveat about annotation bias.

**A21, 2026-12-14, post hoc and descriptive: after Table 3 was seen; scratch counts of A21 were seen before this
was written. How much of "not certified" is item sampling rather than grader error?**
- For every board and grader of Table 3: the share of pairs whose paired lower 97.5% limit of the log score odds
  ratio exceeds 0 in either direction (Gamma = 1: the items separate the pair if the grader's verdicts were exact),
  beside the share certified at Gamma_cal, and their ratio: the share of separable pairs that survive grader error.
- Native top 10 (A2): pairs (of 45) separable at Gamma = 1 under the native verdicts and under the swapped grader,
  and certified at Gamma_cal; adjacent pairs (of 9) separable at Gamma = 1 under the native verdicts.
- No test. If adjacent top-10 pairs are not separable even at Gamma = 1, the claim "no adjacent pair in any top 10
  is certified" is withdrawn from the abstract, introduction and conclusion and replaced by the top-10 counts above.

**A22, 2026-12-14, post hoc sensitivity of a pre-specified quantity; scratch values seen before this was written.**
- Certified share on every Table 3 board at the upper 95% limit of Gamma_cal (P1's `at_upper_limit`). Where P1 sets
  no upper limit (Math-Verify: the sigma_b interval reaches the edge of the grid), the paper says so.

**A23, 2026-12-14, post hoc replication, written before any A23 result: VAR as a second calibration set.**
- Data: IAAR-Shanghai/VAR, revision c6256b377592ce062dbe5cd0ef2dcb930922f4e3, test split, rows with
  key_answer_type "math": 2,331 responses from 15 generator models on 8 benchmarks. Human label:
  human_judgment_result == "Correct". Licence CC-BY-NC-ND-4.0: aggregate statistics only; no rows or verdicts
  are released.
- Graders: Math-Verify (reference: correct_answer, put between dollar signs unless it marks its own math) and
  xVerify-0.5B-I (same prompt as T4: question, llm_output, correct_answer), through the T4 code. A timeout or
  unparsed output counts as not accepted.
- Strata: VAR's benchmark (`dataset`) plays the role of VerifyBench's answer type.
- Fit: P1's model and code. sigma_t on human-correct rows (event: the grader does not accept), sigma_b on
  human-incorrect rows (event: the grader accepts); homogeneity p-value (10,000 null draws) and 95% interval for
  sigma; Gamma_cal = exp(sqrt(2) z_0.9875 max(sigma_t, sigma_b)) and its upper limit as in P1. Seed 20261214.
- Pooled: VerifyBench (P1's rows) and VAR stacked, each source's models separate units and each source's strata
  separate; one fit per side.
- Certified shares on every Table 3 board at Gamma_cal(VAR) and Gamma_cal(pooled), and at their upper limits.
- Pre-stated reading: VAR replicates P1 for a grader if, on each side, VAR's sigma estimate lies inside P1's 95%
  interval and P1's estimate inside VAR's. Otherwise the paper says the calibration does not replicate and shows
  certificates under both.
- Secondary: (a) English-only rows (OlympiadBench_zh, CMATH and MGSM dropped); (b) VAR's generalization split
  (LiveMathBench, 19 models, 1,948 math rows); (c) GPT-4o's recorded judgments (GPT_4o_final_judgment_result; an
  empty judgment counts as not accepted) as a third grader, descriptive only, because VAR's annotators labelled
  after two GPT-4o rounds and may agree with GPT-4o more than an independent reader would.
- Caveat stated in the paper: xVerify was trained on VAR's training split (same generators and benchmarks), so its
  error on VAR may be lower and less spread than on unseen responses. Math-Verify has no such link.

**A24, 2026-12-14, post hoc reframe, written before any A24 result: the tipping-point Gamma as the reported quantity.**
- Definition: for a pair under one grader, ordered by score (higher first), Gamma* = exp(L), where L is the paired
  lower 97.5% limit of the log score odds ratio (`odds_bound.lor_lower`, the quantity Table 3 thresholds); Gamma* = 1
  when L <= 0. The ordering is certified at Gamma exactly when Gamma* > Gamma. This is `tipping_gamma` in
  `odds_bound.certify` (A19); nothing about the bound changes.
- Boards and graders: every Table 3 board under its native verdicts, Math-Verify and xVerify.
- Reported: (1) the certification curve, the share of pairs with Gamma* > Gamma on a log grid from 1 to 1,000;
  (2) the median and 90th percentile of Gamma* over pairs; (3) the shares at the reference values: each grader's
  Gamma_cal from VerifyBench (P1), from VAR and from both pooled (A23); native verdicts have no calibration and get
  reference lines only; (4) in each native top 10, the median Gamma* of the 9 adjacent pairs and of all 45 pairs.
- Check: at Gamma_cal the curve reproduces Table 3's odds-bound shares exactly.
- Descriptive; no new inference.

**A25, 2026-12-14, post hoc extension, written before any A25 result (file formats and judge fields were inspected;
no score, verdict count or reversal was computed): three current leaderboards.**
- Sources, pinned:
  (a) HELM Capabilities Omni-MATH: every `omni_math` run in the capabilities `benchmark_output/runs` suites
  v1.0.0-v1.15.0 (70 models, one run each), `display_predictions.json`. Graders: the GPT-4o judge
  (`gpt_equivalence_judgement`) and the Llama 3.1 405B judge (`llama_equivalence_judgement`), each judging from its
  own extracted answer. A missing judgement counts as not accepted; counts reported. Items: `instance_id`; a model
  without a verdict on every common item is dropped (count reported). Check: HELM's `omni_math_accuracy` reproduced
  for 3 models.
  (b) Arena-Hard v2.0 (dataset lmarena-ai/arena-hard-auto, revision 15f3746e21432264ce9b453999bde4f3c946d2e6,
  Apache-2.0): `model_judgment` for the 27 models judged by both gpt-4.1 and gemini-2.5. Primary: `hard_prompt`
  (500 questions, baseline o3-mini); secondary: `creative_writing`. Per question, a model's verdict is 1 when its
  mean battle score over the two games exceeds 0.5 (the repository's `label_to_score` with weight 1: game 2 as
  scored, game 1 as one minus its score; ties 0.5); a missing game or score counts as 0. These graders judge
  preference against a baseline, not correctness.
  (c) MathArena AIME 2026 (dataset MathArena/aime_2026_outputs, revision f916cfc3eebc6ffbbf57d70918e79804d740806f,
  CC-BY-NC-SA-4.0): graders MathArena's own `correct` and Math-Verify (this repository's grader on `answer` against
  `gold_answer`, 30 s timeout counted as not accepted). Items: (`problem_idx`, `idx_answer`); a model without all
  cells is dropped (count reported).
- Analyses, per board, for the pair of graders: (1) reversal share among untied pairs with its 95% model-resampling
  interval, the share beyond noise and the label-free Gamma over reversals beyond noise (`rb_p2_reversals.compare`,
  unchanged); (2) Gamma* for every pair under each grader, the certification curve and the shares at the A24
  reference values; (3) the top 10 under the first-listed grader (GPT-4o, gpt-4.1, MathArena): Gamma* of adjacent
  pairs and of all 45; (4) pre-stated expectation, reported whatever it shows: the share of pairs that the other
  grader reverses falls as Gamma* under the first grader rises (bins Gamma* = 1, (1, 2], (2, 4], (4, 10], > 10).
- No calibrated Gamma exists for these graders; the VerifyBench and VAR values are shown for scale only, and the
  paper says so. Licences: MathArena and HELM (licence unstated) as aggregates only; no per-item verdicts released.

**A25 addendum, 2026-12-14, after the first full A25 run (all four boards' results seen): two HELM runs without
judge fields.** Two Omni-MATH runs (claude-3-5-sonnet-20240620, gpt-4o-2024-08-06) store no judge annotations in
`display_predictions.json`; the A25 rule (a missing judgement counts as not accepted) gave them a score of 0 under both
judges, which records a storage gap, not a verdict. They are dropped and the count reported. A bug in the first run also missed five runs whose directory names carry
an extra argument (`num_output_tokens=2048`); they are part of the pre-specified set and are now included. Of the
70 listed runs, one has no `display_predictions.json`, two are dropped as above, and 67 are analysed. Missing
judgements on the kept runs come from empty responses, which HELM itself scores 0, and keep the A25 rule. HELM's
official per-item score is the mean of the judges present (GPT-4o, Llama 3.1 405B and, on 55 of the runs, Claude 3.5
Sonnet); the reproduction check uses all three. The comparison stays GPT-4o against Llama 3.1, as pre-specified.

**A25 addendum 2, 2026-12-19, after all A25 results and after an exploratory run of this check: empty responses on
HELM.** The paper did not report the missing-judgement counts this amendment asks for. The result file now holds them:
cells with neither verdict (and how many are empty responses) and cells with one verdict only. One post hoc sensitivity
is added: each HELM pair compared only on the problems both judges judged for both of its models, giving the reversed
share, the median Gamma* and the reversed count among pairs with Gamma* > 2. The main analysis and its rule (a missing
judgement counts as not accepted) are unchanged. Correction to the addendum above: Claude 3.5 Sonnet verdicts are
present on 64 of the 67 analysed runs, not 55.

**A26, 2026-12-19, post hoc extension, written before any A26 result (file structure, label counts and blank cells
were inspected; no error rate, score or agreement was): a human-label calibration for LLM judges.** Section 7 reports
tipping points for LLM judges but no calibrated Gamma, because no human labels were used for such judges.
- Data: UMass-Meta-LLM-Eval/llm_eval (Thakur et al., arXiv:2406.12624), commit 7c0bf28e75703cd41c6088bebb64eefcdf348bd4,
  results/TriviaQA_Judges_w_HumanJudgement_V1.csv: 9 models, the same 400 TriviaQA questions, one human judgment per
  answer. The repository states no licence: aggregates only. V2 is not used (8 models; 400 rows without labels).
- Items: questions on which all 9 models have exactly one row with a human label and a verdict from both primary judges.
- Judges: GPT-4 Turbo ("GPT-4") and Llama-3 70B, primary, as the relatives of HELM Omni-MATH's two judges. The other
  seven judges and the two lexical graders (EM, Contains) are descriptive. A blank verdict counts as not accepted.
- Fit: P1's model and code, one stratum; false rejects on human-right and false accepts on human-wrong answers;
  homogeneity p-value (10,000 null draws; Holm over the four primary tests), sigma with 95% interval, Gamma_cal at the
  estimate and at the upper limit (none when an interval reaches the grid edge). Seed 20261219.
- Held-out test: for each of the 36 pairs, Gamma_cal is refitted on the other 7 models and the pair is certified when
  Gamma* > that value. The human ordering is the order of human accuracies on the same items; a certified pair is
  wrong when it contradicts it (a human tie counts as wrong). Compared with ordering by the raw score, and with
  certification at Gamma = 1.
- Pre-stated reading: the calibration holds for a judge if at most 5% of its certified pairs are wrong (the plan's
  limit); with no certified pair it is untested. The number certified is reported either way.
- Transfer, for scale only: HELM Omni-MATH shares with Gamma* above GPT-4 Turbo's Gamma_cal (for GPT-4o) and above
  Llama-3 70B's (for Llama 3.1 405B). Judge versions, task and models differ, and the paper says so. Not applied to
  Arena-Hard, whose judges score preference.

**A27, 2026-12-19, post hoc, written before any A27 result: does the tipping point find the reversals better than a
simpler number?** A reader could rank orderings by the score gap instead.
- Boards and grader pairs (first, second): the four A25 boards as in A25; and on each Table 3 board Math-Verify then
  xVerify, and the native grader then Math-Verify (MATH-Hard: the version 1.0 extractor).
- Predictors, each from the first grader only: the absolute score gap; the absolute paired z statistic of the gap; the
  log score odds ratio; and the tipping point before truncation at 1 (the lower limit L).
- Outcome: the second grader reverses the pair (untied pairs). Measure: AUC for "not reversed", per board, with 95%
  intervals from 1,000 resamples of models, and the AUC difference L minus each alternative on the same resamples.
  Boards with fewer than 5 reversed pairs are reported without a reading.
- Pre-stated reading: the tipping point finds reversals better than an alternative on a board if the interval of the
  difference lies above 0, worse if below 0, otherwise no different. If it is not better on most boards, the paper
  says that its use is its scale (a ratio of error odds, comparable with a calibration) and not better prediction.

**A26 addendum, 2026-12-19, after the A26 results.** The raw-score comparison counted the 3 pairs on which two models
have the same human accuracy as wrong. The result file now also gives the pairs whose raw order contradicts the human
order, and the same count for certification at Gamma = 1. The paper also sums the held-out counts over all 11 graders
of the release, nine of them descriptive; that sum was not planned. Nothing else changes.

**A27 addendum, 2026-12-19, after the A27 results and after scratch counts of this quantity were seen: reversals among
pairs with a large tipping point, on every board.** A25 reported that no pair with Gamma* > 2 under the first grader was
reversed on the three current leaderboards. The same count had not been made on the Table 3 boards, where the AUCs of
A27 suggested it would differ. It is now reported for every A27 comparison, at Gamma* > 2 and Gamma* > 10. On MATH-Hard
(version 1.0 extractor, then Math-Verify) about one in ten such pairs reverses, so the A25 count is not a general rule
and the paper says so wherever it states that count.
