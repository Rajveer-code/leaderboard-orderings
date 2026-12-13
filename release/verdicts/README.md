---
license: apache-2.0
pretty_name: Grader-swap verdicts for LLM leaderboards
tags: [evaluation, leaderboard, grading, verifier]
configs:
- config_name: oll_v2_mathhard
  data_files: oll_v2_mathhard.parquet
- config_name: oll_v2_ifeval
  data_files: oll_v2_ifeval.parquet
- config_name: oll_v1_gsm8k
  data_files: oll_v1_gsm8k.parquet
- config_name: helm_lite_gsm
  data_files: helm_lite_gsm.parquet
- config_name: helm_lite_math
  data_files: helm_lite_math.parquet
---

# Grader-swap verdicts for LLM leaderboards

Per-sample verdicts of several graders on the same stored responses of public leaderboards, so that rankings
can be recomputed under any grader without re-running models. One row per model and item; one column per grader:
`1` accepted, `0` rejected, `-1` not graded (timeout or unparsed output; the paper counts it as rejected).
`xverify` is filled only for the xVerify sample (all HELM models; 90 random-order Open LLM Leaderboard models).

| source | models | xVerify models | items | graders |
|---|---|---|---|---|
| `oll_v2_mathhard` | 397 | 90 | 1,324 | native, em_2024, em_v2, boxed, mathverify, xverify |
| `oll_v2_ifeval` | 398 | 0 | 541 | native, ifeval_loose |
| `oll_v1_gsm8k` | 383 | 90 | 1,319 | native, gsm_strict, gsm_flexible, mathverify, xverify |
| `helm_lite_gsm` | 94 | 94 | 1,000 | native, gsm_flexible, mathverify, xverify |
| `helm_lite_math` | 94 | 94 | 437 | native, boxed, mathverify, xverify |

Graders: `native` is the verdict stored by the leaderboard; `em_2024` and `em_v2` are the Open LLM Leaderboard's
version 1.0 and 2.0 MATH extractors re-run; `boxed` takes the last boxed answer; `mathverify` is Math-Verify 0.9.0;
`xverify` is IAAR-Shanghai/xVerify-0.5B-I given the reference final answer; `gsm_strict` is the Open LLM
Leaderboard v1 GSM8K scorer (first number after '####'); `gsm_flexible` is lm-eval's flexible extract (last number
in the response); `ifeval_loose` is IFEval's prompt-level loose accuracy (`native` is strict). Exact settings are in
the repository (`src/flipbudget/graders.py`) and its analysis plan.

Contents are identifiers and verdicts only: no prompts, responses or reference answers. The responses come from the
Open LLM Leaderboard's per-model details datasets and HELM Lite's public per-instance outputs; consult their terms
before using the responses themselves.

To certify orderings for one grader with the repository's command:

    flipbudget certify verdicts.csv --grader xverify

where `verdicts.csv` has columns `model, item, verdict` (for example, the `model`, `item` and `xverify` columns of
one file, renamed).
