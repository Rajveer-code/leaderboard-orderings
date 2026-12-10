"""T5 evidence-cost pilot: how many MATH-Hard orderings P14's bound certifies as the human audit shrinks.

Subsamples the existing 400-label audit (results/flipbudget/audit_k3_map.json) uniformly without
replacement and reruns P14's primary fixed-board analysis (K=3 graders, sympy semantics, KL intervals,
indeterminate labels as incorrect, simultaneous over all 351 orderings). No new labels.
The n=400 endpoint must reproduce P14: 208 certified at eps=0, 174 at eps0=0.01, 0 without pooling.
Also reports, per top-K block of the published (2024 exact-match) ranking, the share of adjacent
pairs certified: the input for choosing K in the rebuild plan.

Run: python scripts/rb_t5_evidence_cost.py        Out: results/rebuild/t5_evidence_cost.json
"""
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import fb_certify as F  # noqa: E402

# ---- CONFIG ----
OUT = ROOT / "results" / "rebuild" / "t5_evidence_cost.json"
SIZES = [25, 50, 100, 150, 200, 250, 300, 350, 400]
REPS = 100
SEED = 20261211
TOP_K = [5, 10, 15, 20, 27]
P14_ENDPOINT = {"eps0": 208, "eps_preregistered": 174, "no_pooling": 0}  # CLAIM_LEDGER_AISTATS.md


def certify(census: dict, audit: dict) -> tuple[dict, set]:
    """Fixed-board counts (P14 primary) and the eps=0 certified (winner, loser) pairs."""
    inp = F.Inputs(census, audit, 3, "sympy", "sympy", "as_incorrect", census["models"], "kl")
    runs = {name: F.run(inp, e, sampling="none", simultaneous=True, pooling=pool)
            for name, e, pool in (("eps0", 0.0, True), ("eps_preregistered", F.EPS0, True), ("no_pooling", 0.0, False))}
    return {k: v["audit_resolved"] for k, v in runs.items()}, F.certified_set(runs["eps0"])


def adjacent_blocks(census: dict, audit: dict) -> dict:
    """Top-K adjacent pairs of the published ranking (em accuracy; ties broken by model name)."""
    inp = F.Inputs(census, audit, 3, "sympy", "sympy", "as_incorrect", census["models"], "kl")
    order = sorted(census["models"], key=lambda m: (-inp.acc(m, "em"), m))
    ties = sum(inp.acc(a, "em") == inp.acc(b, "em") for a, b in zip(order, order[1:]))
    return {"order": order, "em_acc": {m: inp.acc(m, "em") for m in order}, "adjacent_ties": ties,
            "pairs": {K: list(zip(order[:K], order[1:K])) for K in TOP_K}}


def adjacent_share(cert: set, pairs: list) -> tuple[float, float]:
    """Share of adjacent pairs certified in either direction, and share certified against the published order."""
    any_dir = sum((a, b) in cert or (b, a) in cert for a, b in pairs) / len(pairs)
    reversed_ = sum((b, a) in cert for a, b in pairs) / len(pairs)
    return any_dir, reversed_


def summarise(xs: list) -> dict:
    a = np.asarray(xs, dtype=float)
    return {"mean": round(float(a.mean()), 2), "p05": float(np.percentile(a, 5)), "median": float(np.median(a)),
            "p95": float(np.percentile(a, 95)), "min": float(a.min()), "max": float(a.max())}


def main() -> None:
    census = json.load(gzip.open(F.CENSUS, "rt", encoding="utf-8"))
    audit = json.load(open(F.AUDIT, encoding="utf-8"))
    items = audit["items"]
    blocks = adjacent_blocks(census, audit)
    rng = np.random.default_rng(SEED)
    out = {"config": {"sizes": SIZES, "reps": REPS, "seed": SEED, "top_k": TOP_K, "eps0": F.EPS0,
                      "design": "uniform subsample without replacement of the 400 audited items; "
                                "P14 primary fixed-board analysis, simultaneous over 351 orderings"},
           "published_order": blocks["order"], "adjacent_em_ties": blocks["adjacent_ties"], "by_size": {}}
    t0 = time.time()
    for n in SIZES:
        reps = 1 if n == len(items) else REPS  # the full audit is one fixed set
        counts, adj = {k: [] for k in P14_ENDPOINT}, {K: {"any": [], "reversed": []} for K in TOP_K}
        for _ in range(reps):
            sub = dict(audit, items=[items[i] for i in rng.choice(len(items), n, replace=False)])
            c, cert = certify(census, sub)
            for k in counts:
                counts[k].append(c[k])
            for K in TOP_K:
                a, r = adjacent_share(cert, blocks["pairs"][K])
                adj[K]["any"].append(a)
                adj[K]["reversed"].append(r)
        out["by_size"][n] = {"reps": reps, "certified": {k: summarise(v) for k, v in counts.items()},
                             "adjacent_certified_share_eps0": {K: {"any_direction": summarise(v["any"]),
                                                                   "against_published": summarise(v["reversed"])}
                                                               for K, v in adj.items()}}
        print(f"n={n:3d} ({reps} reps, {time.time() - t0:.0f}s): "
              + ", ".join(f"{k} median {summarise(v)['median']:.0f}" for k, v in counts.items()))
    end = {k: out["by_size"][len(items)]["certified"][k]["median"] for k in P14_ENDPOINT}
    out["endpoint_reproduces_p14"] = all(end[k] == P14_ENDPOINT[k] for k in P14_ENDPOINT)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("endpoint", end, "reproduces P14:", out["endpoint_reproduces_p14"], "->", OUT)


if __name__ == "__main__":
    main()
