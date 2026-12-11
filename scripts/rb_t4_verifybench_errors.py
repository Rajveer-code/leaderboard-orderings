"""T4: grader error rates against VerifyBench's human labels, overall and by answer type.

Graders: mathverify, boxed, em_2024, gsm_flexible (rule-based, CPU, one process per item with a hard
timeout; timeouts are retried one at a time) and xVerify-0.5B-I (GPU, full responses, resumable).
Verdict -1 (timeout / unparsed) counts as "not correct" in the rates and is reported separately.
CIs: 95% percentile cluster bootstrap over questions (items share questions).

Run: python scripts/rb_t4_verifybench_errors.py
Out: results/rebuild/t4_verifybench_errors.json, results/rebuild/t4_verifybench_verdicts.json.gz
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # else each spawned worker commits ~1.3 GB of OpenBLAS buffers
import gzip  # noqa: E402
import json  # noqa: E402
from collections import defaultdict
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path

import numpy as np
from pebble import ProcessPool

from flipbudget import graders as G
from flipbudget import sources as S

# ---- CONFIG ----
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rebuild" / "t4_verifybench_errors.json"
OUT_VERDICTS = ROOT / "results" / "rebuild" / "t4_verifybench_verdicts.json.gz"
SPLITS = ["verify_bench", "verify_bench_hard"]
RULE_GRADERS = ["mathverify", "boxed", "em_2024", "gsm_flexible"]
AGREE_GRADERS = ["mathverify", "boxed", "xverify"]  # em_2024 left out: it needs an answer template absent here
ITEM_TIMEOUT_S, WORKERS, CHUNK = 30, 2, 250  # small: this machine has little free RAM
XV_TOKEN_BUDGET = 16384  # padded tokens per batch
BOOT, SEED = 2000, 20261211


def _grade(rec: dict, name: str) -> int:
    return G.grade(rec, name)


def _run_pool(jobs: list[tuple[str, int]], recs: list[dict], workers: int) -> dict:
    with ProcessPool(max_workers=workers) as pool:
        futs = {(g, i): pool.schedule(_grade, args=(recs[i], g), timeout=ITEM_TIMEOUT_S) for g, i in jobs}
        out = {}
        for job, f in futs.items():
            try:
                out[job] = f.result()
            except FutureTimeout:
                out[job] = -1
    return out


def rule_verdicts(recs: list[dict], split: str) -> tuple[dict, dict]:
    """Verdicts per grader, plus {grader: {"first_pass": timeouts, "after_retry": timeouts}}.
    Runs in chunks: each waits for free memory first and is saved after, so a stopped run resumes."""
    cache = S.DATA / "t4_cache" / f"rule_verdicts_{split}.jsonl"
    cache.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in cache.read_text(encoding="utf-8").splitlines()] if cache.exists() else []
    done = {(g, i): v for g, i, v in rows}
    todo = [(g, i) for g in RULE_GRADERS for i in range(len(recs)) if (g, i) not in done]
    for k in range(0, len(todo), CHUNK):
        G.wait_until_safe(patience_s=1800)
        new = _run_pool(todo[k:k + CHUNK], recs, WORKERS)
        done.update(new)
        with open(cache, "a", encoding="utf-8") as f:
            f.writelines(json.dumps([g, i, v]) + "\n" for (g, i), v in new.items())
    timed_out = [job for job, v in done.items() if v == -1]
    final = {**done, **(_run_pool(timed_out, recs, 1) if timed_out else {})}
    return ({g: [final[(g, i)] for i in range(len(recs))] for g in RULE_GRADERS},
            {g: {"first_pass": sum(done[(g, i)] == -1 for i in range(len(recs))),
                 "after_retry": sum(final[(g, i)] == -1 for i in range(len(recs)))} for g in RULE_GRADERS})


def rates(v: np.ndarray, h: np.ndarray) -> dict:
    """Agreement, false-accept rate (grader says correct, human says not), false-reject rate."""
    ok = v == 1
    return {"agreement": float(np.mean(ok == h)),
            "false_accept": float(np.mean(ok[~h])) if (~h).any() else None,
            "false_reject": float(np.mean(~ok[h])) if h.any() else None}


def confusion(v: np.ndarray, h: np.ndarray) -> dict:
    return {"tp": int(((v == 1) & h).sum()), "fp": int(((v == 1) & ~h).sum()), "fn": int(((v == 0) & h).sum()),
            "tn": int(((v == 0) & ~h).sum()), "unparsed_human_true": int(((v == -1) & h).sum()),
            "unparsed_human_false": int(((v == -1) & ~h).sum())}


def cluster_ci(v: np.ndarray, h: np.ndarray, q: np.ndarray, rng) -> dict:
    groups = [np.flatnonzero(q == u) for u in np.unique(q)]
    boots = defaultdict(list)
    for _ in range(BOOT):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        for k, x in rates(v[idx], h[idx]).items():
            if x is not None:
                boots[k].append(x)
    return {k: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] for k, x in boots.items()}


def summarise(verdicts: dict, recs: list[dict], rng) -> dict:
    h = np.array([r["native"] == 1 for r in recs])
    q = np.array([r["item_id"].split("/")[0] for r in recs])
    types = np.array([r["extra"]["answer_type"] for r in recs])
    out = {}
    for g, vs in verdicts.items():
        v = np.array(vs)
        c = confusion(v, h)
        assert sum(c.values()) == len(recs), (g, c)
        by_type = {t: {"n": int((types == t).sum()), **confusion(v[types == t], h[types == t]),
                       **rates(v[types == t], h[types == t])} for t in sorted(set(types))}
        out[g] = {"n": len(recs), "confusion": c, **rates(v, h), "ci95_cluster_bootstrap": cluster_ci(v, h, q, rng),
                  "by_answer_type": by_type}
    return out


def agreement_cells(verdicts: dict, recs: list[dict]) -> dict:
    """Where AGREE_GRADERS all give the same verdict: how often the human label contradicts them."""
    rng = np.random.default_rng(SEED)
    h = np.array([r["native"] == 1 for r in recs])
    q = np.array([r["item_id"].split("/")[0] for r in recs])
    math = np.array([r["extra"]["answer_type"][0] in "AB" for r in recs])
    ok = np.array([np.array(verdicts[g]) == 1 for g in AGREE_GRADERS])
    out = {}
    for scope, keep in (("all_types", np.ones(len(recs), bool)), ("numeric_and_expression", math)):
        for cell, mask in (("all_correct", ok.all(0) & keep), ("all_incorrect", ~ok.any(0) & keep)):
            v = np.full(int(mask.sum()), int(cell == "all_correct"))
            lo, hi = cluster_ci(v, h[mask], q[mask], rng)["agreement"]
            out[f"{scope}/{cell}"] = {"n": len(v), "human_contradicts": int(((v == 1) != h[mask]).sum()),
                                      "rate": float(np.mean((v == 1) != h[mask])), "ci95_cluster_bootstrap": [1 - hi, 1 - lo]}
    return out


def main() -> None:
    import psutil
    import truststore
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)  # keep the desktop responsive
    truststore.inject_into_ssl()
    rng = np.random.default_rng(SEED)
    res = {"config": {"rule_graders": RULE_GRADERS, "agree_graders": AGREE_GRADERS, "item_timeout_s": ITEM_TIMEOUT_S, "xverify": G.XV_MODEL,
                      "xverify_prompts": G.XV_PROMPTS, "xverify_token_budget": XV_TOKEN_BUDGET,
                      "bootstrap": BOOT, "seed": SEED, "verifybench_rev": S.VERIFYBENCH_REV}}
    all_verdicts = {}
    for split in SPLITS:
        recs = S.verifybench(split)
        verdicts, timeouts = rule_verdicts(recs, split)
        xv = G.xverify(recs, cache_dir=S.DATA, token_budget=XV_TOKEN_BUDGET,
                       checkpoint=S.DATA / "t4_cache" / f"xverify_full_{split}.jsonl")
        verdicts["xverify"] = [x["verdict"] for x in xv]
        res[split] = {"n": len(recs), "human_true": sum(r["native"] for r in recs),
                      "timeouts": timeouts,
                      "xverify_prompt_tokens": {"median": int(np.median([x["prompt_tokens"] for x in xv])),
                                                "max": max(x["prompt_tokens"] for x in xv)},
                      "graders": summarise(verdicts, recs, rng),
                      "agreement_cells": agreement_cells(verdicts, recs)}
        all_verdicts[split] = {"item_id": [r["item_id"] for r in recs], "human": [r["native"] for r in recs],
                               **verdicts, "xverify_raw": [x["raw"] for x in xv]}
        print(split, {g: (round(s["agreement"], 3), s["confusion"]) for g, s in res[split]["graders"].items()})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    with gzip.open(OUT_VERDICTS, "wt", encoding="utf-8") as f:
        json.dump(all_verdicts, f)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
