"""A23 of ANALYSIS_PLAN_REBUILD.md: VAR (the xVerify authors' human-labelled responses) as a second calibration set.

Grades VAR's math rows with Math-Verify and xVerify-0.5B-I, fits P1's model per grader and side, and recomputes
Gamma_cal and the certified share of every Table 3 board under VAR's and the pooled (VerifyBench + VAR) calibration.
VAR is CC-BY-NC-ND-4.0: only aggregate statistics are written; verdicts stay in the local cache.

Run: python scripts/rb_a23_var.py      Out: results/rebuild/a23_var.json
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # else each spawned worker commits ~1.3 GB of OpenBLAS buffers
import json  # noqa: E402
from concurrent.futures import TimeoutError as FutureTimeout  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from pebble import ProcessPool  # noqa: E402

from flipbudget import grader_error as E  # noqa: E402
from flipbudget import graders as G  # noqa: E402
from flipbudget import sources as S  # noqa: E402

# ---- CONFIG ----
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rebuild" / "a23_var.json"
P1_OUT = ROOT / "results" / "rebuild" / "p1_heterogeneity.json"
CACHE = S.DATA / "a23_cache"
REPO, REV = "IAAR-Shanghai/VAR", "c6256b377592ce062dbe5cd0ef2dcb930922f4e3"
SPLITS = {"test": "test.json", "generalization": "generalization.json"}
NON_ENGLISH = {"OlympiadBench_zh", "CMATH", "MGSM", "LiveMathBench_zh"}
GRADERS = ("mathverify", "xverify", "gpt4o")
ITEM_TIMEOUT_S, WORKERS, CHUNK = 30, 2, 250
XV_TOKEN_BUDGET = 16384
SEED, NULL_REPS = 20261214, 10_000
Z_GAMMA = float(np.sqrt(2) * 2.241402727604947)  # sqrt(2) z_0.9875, as in P1
MIN_COMMIT_GB = 3.0  # free commit floor while grading (T4 used 6.0); the run holds 3-5 GB of a 28 GB limit
_safe = G.wait_until_safe


def _safe_and_release(**kw):
    """xVerify calls this every 10 batches: hand cached GPU blocks back first (on Windows they hold system commit)."""
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return _safe(**{"min_commit_gb": MIN_COMMIT_GB, **kw})


G.wait_until_safe = _safe_and_release  # graders.xverify looks it up here


def load(split: str) -> list[dict]:
    """VAR math rows in the repo's record format; answer_type = VAR's benchmark (the stratum). Text fields are cast
    to str: a few reference answers are stored as numbers."""
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(REPO, SPLITS[split], repo_type="dataset", revision=REV, local_dir=S.DATA / "var")
    rows = [r for r in json.loads(Path(path).read_text(encoding="utf-8")) if r["key_answer_type"] == "math"]
    return [{"source": "var", "model": r["model_name"], "item_id": f"{split}/{i}", "question": str(r["question"]),
             "response": str(r["llm_output"]), "gold": str(r["correct_answer"]), "native": int(r["human_judgment_result"] == "Correct"),
             "extra": {"answer_type": r["dataset"], "gpt4o": int(r["GPT_4o_final_judgment_result"] == "Correct")}}
            for i, r in enumerate(rows)]


def _grade(rec: dict) -> int:
    return G.grade(rec, "mathverify")


def mathverify(recs: list[dict], split: str) -> list[int]:
    """Math-Verify verdicts, chunked and cached so a stopped run resumes; timeouts retried once, one at a time."""
    cache = CACHE / f"mathverify_{split}.jsonl"
    done = {}
    if cache.exists():
        done = {i: v for i, v in (json.loads(line) for line in cache.read_text(encoding="utf-8").splitlines())}
    todo = [i for i in range(len(recs)) if i not in done]
    for k in range(0, len(todo), CHUNK):
        G.wait_until_safe(patience_s=1800)
        new = pool_run(todo[k:k + CHUNK], recs, WORKERS)
        done.update(new)
        with open(cache, "a", encoding="utf-8") as f:
            f.writelines(json.dumps([i, v]) + "\n" for i, v in new.items())
    retry = [i for i, v in done.items() if v == -1]
    final = {**done, **(pool_run(retry, recs, 1) if retry else {})}
    return [final[i] for i in range(len(recs))]


def pool_run(idx: list[int], recs: list[dict], workers: int) -> dict:
    with ProcessPool(max_workers=workers) as pool:
        futs = {i: pool.schedule(_grade, args=(recs[i],), timeout=ITEM_TIMEOUT_S) for i in idx}
        out = {}
        for i, f in futs.items():
            try:
                out[i] = f.result()
            except FutureTimeout:
                out[i] = -1
    return out


def verdicts(recs: list[dict], split: str) -> dict:
    """{grader: raw verdicts (1 accepted, 0 rejected, -1 timeout or unparsed)}."""
    CACHE.mkdir(parents=True, exist_ok=True)
    xv = G.xverify(recs, cache_dir=S.DATA, token_budget=XV_TOKEN_BUDGET, checkpoint=CACHE / f"xverify_{split}.jsonl")
    return {"mathverify": np.array(mathverify(recs, split)), "xverify": np.array([x["verdict"] for x in xv]),
            "gpt4o": np.array([r["extra"]["gpt4o"] for r in recs])}


def index(recs: list[dict]):
    """(models, strata, model index, stratum index, human label)."""
    models, strata = sorted({r["model"] for r in recs}), sorted({r["extra"]["answer_type"] for r in recs})
    m = np.array([models.index(r["model"]) for r in recs])
    t = np.array([strata.index(r["extra"]["answer_type"]) for r in recs])
    return models, strata, m, t, np.array([r["native"] == 1 for r in recs])


def table(event, keep, m, t, shape):
    """(events, trials) as models x strata counts over the rows in keep (P1's table)."""
    x, n = np.zeros(shape, int), np.zeros(shape, int)
    np.add.at(n, (m[keep], t[keep]), 1)
    np.add.at(x, (m[keep], t[keep]), event[keep])
    return x, n


def gamma_cal(sides: dict) -> dict:
    """P1's rule: Gamma_cal from the larger sigma; no upper limit when an interval is empty or reaches the grid edge."""
    up = None if any(s["sigma_ci95"] is None or s["sigma_ci95"][1] >= E.SIGMA_GRID[-1] for s in sides.values()) \
        else float(np.exp(Z_GAMMA * max(s["sigma_ci95"][1] for s in sides.values())))
    return {"at_estimate": float(np.exp(Z_GAMMA * max(s["sigma_mle"] for s in sides.values()))), "at_upper_limit": up}


def side(x, n, rng) -> dict:
    keep = n.sum(0) > 0  # strata with no trials (e.g. dropped by the English-only filter) carry no information
    x, n = x[:, keep], n[:, keep]
    return {**E.homogeneity(x, n, NULL_REPS, rng), "sigma_mle": E.fit(x, n)["sigma"],
            "events": int(x.sum()), "trials": int(n.sum()), "rate": float(x.sum() / max(n.sum(), 1))}


def tables(acc, h, m, t, shape):
    """{"t": false rejects among human-right, "b": false accepts among human-wrong} as (events, trials)."""
    return {"t": table(~acc, h, m, t, shape), "b": table(acc, ~h, m, t, shape)}


def block(a: tuple, b: tuple) -> tuple:
    """Stack two (events, trials) tables block-diagonally: separate models, separate strata."""
    out = []
    for u, v in zip(a, b):
        z = np.zeros((u.shape[0] + v.shape[0], u.shape[1] + v.shape[1]), int)
        z[:u.shape[0], :u.shape[1]], z[u.shape[0]:, u.shape[1]:] = u, v
        out.append(z)
    return tuple(out)


def calibrate(tabs: dict, rng) -> dict:
    sides = {k: side(*v, rng) for k, v in tabs.items()}
    return {"sides": sides, "gamma": gamma_cal(sides)}


def replicates(var_sides: dict, p1_cal: dict) -> dict:
    """Pre-stated reading (A23): on each side, VAR's estimate inside P1's interval and P1's inside VAR's."""
    out = {}
    for s in ("t", "b"):
        a, ci_a = var_sides[s]["sigma_mle"], var_sides[s]["sigma_ci95"]
        b, ci_b = p1_cal[f"sigma_{s}"], p1_cal[f"sigma_{s}_ci95"]
        out[s] = None if ci_a is None or ci_b is None else bool(ci_b[0] <= a <= ci_b[1] and ci_a[0] <= b <= ci_a[1])
    out["both"] = None if None in (out["t"], out["b"]) else out["t"] and out["b"]
    return out


def certified_shares(gammas: dict) -> dict:
    """Certified share of every Table 3 board at each Gamma in gammas[grader] (None skipped)."""
    import rb_a21_sampling as A
    import rb_p3_certify as P
    from flipbudget.odds_bound import lor_lower
    res = {}
    for grader, gs in gammas.items():
        for name in P.SOURCES:
            models, acc, _ = P.load_source(name, xverify=grader == "xverify")
            if grader not in acc or len(models) < 2:
                continue
            lo = lor_lower(acc[grader])
            res[f"{name}/{grader}"] = {k: None if g is None else float(A.separated(lo, g).mean()) for k, g in gs.items()}
            print(name, grader, {k: v if v is None else round(100 * v, 1) for k, v in res[f"{name}/{grader}"].items()}, flush=True)
    return res


def main() -> None:
    import truststore
    truststore.inject_into_ssl()
    import rb_p1_heterogeneity as P1
    p1 = json.loads(P1_OUT.read_text(encoding="utf-8"))
    rng = np.random.default_rng(SEED)
    res = {"config": {"repo": REPO, "revision": REV, "licence": "CC-BY-NC-ND-4.0 (aggregates only)", "seed": SEED,
                      "null_reps": NULL_REPS, "xverify_model": G.XV_MODEL, "non_english": sorted(NON_ENGLISH)}}
    data = {}
    for split in SPLITS:
        recs = load(split)
        raw = verdicts(recs, split)
        acc = {g: v == 1 for g, v in raw.items()}  # -1 (timeout, unparsed) counts as not accepted
        models, strata, m, t, h = index(recs)
        data[split] = (recs, acc, models, strata, m, t, h)
        res[split] = {"rows": len(recs), "models": len(models), "human_correct": int(h.sum()), "strata": strata,
                      "unparsed_or_timeout": {g: int((v == -1).sum()) for g, v in raw.items()}}
        print(split, res[split], flush=True)
    # primary: test split; secondary (a) English-only, (b) generalization split; (c) GPT-4o descriptive
    recs, acc, models, strata, m, t, h = data["test"]
    shape = (len(models), len(strata))
    english = np.array([r["extra"]["answer_type"] not in NON_ENGLISH for r in recs])
    for g in GRADERS:
        res["test"][g] = calibrate(tables(acc[g], h, m, t, shape), rng)
        res["test"][g]["english_only"] = calibrate({"t": table(~acc[g], h & english, m, t, shape),
                                                    "b": table(acc[g], ~h & english, m, t, shape)}, rng)
        if g != "gpt4o":
            res["test"][g]["replicates_p1"] = replicates(res["test"][g]["sides"], p1[f"gamma_cal_{g}"])
        print("test", g, {k: (v["sigma_mle"], v["sigma_ci95"], v["p_value"]) for k, v in res["test"][g]["sides"].items()},
              res["test"][g]["gamma"], flush=True)
    grecs, gacc, gmodels, gstrata, gm, gt, gh = data["generalization"]
    for g in GRADERS:
        res["generalization"][g] = calibrate(tables(gacc[g], gh, gm, gt, (len(gmodels), len(gstrata))), rng)
    # pooled with VerifyBench (P1's rows)
    vmodels, vtypes, vm, vt, vh, vacc = P1.load()
    res["pooled"] = {}
    for g in ("mathverify", "xverify"):
        vb = tables(vacc[g], vh, vm, vt, (len(vmodels), len(vtypes)))
        var = tables(acc[g], h, m, t, shape)
        res["pooled"][g] = calibrate({k: block(vb[k], var[k]) for k in ("t", "b")}, rng)
        print("pooled", g, res["pooled"][g]["gamma"], flush=True)
    res["certified"] = certified_shares({g: {"var": res["test"][g]["gamma"]["at_estimate"],
                                             "var_upper": res["test"][g]["gamma"]["at_upper_limit"],
                                             "pooled": res["pooled"][g]["gamma"]["at_estimate"],
                                             "pooled_upper": res["pooled"][g]["gamma"]["at_upper_limit"]}
                                         for g in ("mathverify", "xverify")})
    for split, (_, acc_s, *_, h_s) in data.items():
        res[split]["error_rates"] = {g: {"false_reject": float(np.mean(~acc_s[g][h_s])), "false_accept": float(np.mean(acc_s[g][~h_s]))}
                                     for g in GRADERS}
        mods = np.array([r["model"] for r in data[split][0]])
        res[split]["per_model"] = {g: {mo: {"right": int((h_s & (mods == mo)).sum()),
                                             "false_reject": float(np.mean(~acc_s[g][h_s & (mods == mo)])),
                                             "wrong": int((~h_s & (mods == mo)).sum()),
                                             "false_accept": float(np.mean(acc_s[g][~h_s & (mods == mo)]))}
                                        for mo in sorted(set(mods))} for g in GRADERS}
    OUT.write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")


if __name__ == "__main__":
    main()
