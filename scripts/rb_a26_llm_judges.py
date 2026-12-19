"""A26 of ANALYSIS_PLAN_REBUILD.md: a human-label calibration for LLM judges.
Thakur et al. (arXiv:2406.12624) release 9 models' answers to the same 400 TriviaQA questions with a human judgment and
each judge's verdict on every answer, so the human ordering of every pair is known. Their repository states no licence:
only aggregates are written.
Run: python scripts/rb_a26_llm_judges.py      Out: results/rebuild/a26_llm_judges.json
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

import rb_a23_var as A23  # noqa: E402
import rb_a24_tipping as A24  # noqa: E402
import rb_a25_frontier as A25  # noqa: E402
from flipbudget import grader_error as E  # noqa: E402
from flipbudget import sources as S  # noqa: E402
from flipbudget.odds_bound import lor_lower  # noqa: E402

# ---- CONFIG ----
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rebuild" / "a26_llm_judges.json"
REPO, REV = "UMass-Meta-LLM-Eval/llm_eval", "7c0bf28e75703cd41c6088bebb64eefcdf348bd4"
NAME = "TriviaQA_Judges_w_HumanJudgement_V1.csv"
RAW = S.DATA / "llm_judges" / "umass" / NAME
PRIMARY = ("GPT-4", "Llama3-70B")
OTHERS = ("Llama-70B", "Llama-13B", "Llama-7B", "Llama3-8B", "Mistral-7B", "Gemma-2B", "JudgeLM", "EM", "Contains")
HUMAN = "HumanJudgement"
HELM_JUDGE = {"GPT-4": "a", "Llama3-70B": "b"}  # A25's matrices: a = GPT-4o, b = Llama 3.1 405B
SEED, WRONG_LIMIT = 20261219, 0.05


def load() -> tuple[list[str], dict, dict]:
    """(models, {judge or human: models x questions 0/1}, counts); questions complete for every model (A26)."""
    if not RAW.exists():
        import requests
        r = requests.get(f"https://raw.githubusercontent.com/{REPO}/{REV}/results/{NAME}", timeout=120)
        r.raise_for_status()
        RAW.parent.mkdir(parents=True, exist_ok=True)
        RAW.write_bytes(r.content)
    content = RAW.read_bytes()
    rows = list(csv.DictReader(content.decode("utf-8", "replace").splitlines(keepends=True)))
    cells: dict = {}
    for r in rows:
        cells.setdefault(r["question"], {}).setdefault(r["model"], []).append(r)
    models = sorted({r["model"] for r in rows})
    ok = [q for q, c in cells.items() if set(c) == set(models) and
          all(len(v) == 1 and all(v[0][k] != "" for k in (HUMAN, *PRIMARY)) for v in c.values())]
    x = {k: np.array([[cells[q][m][0][k] == "True" for q in ok] for m in models], np.uint8) for k in (HUMAN, *PRIMARY, *OTHERS)}
    blank = {k: sum(cells[q][m][0][k] == "" for q in ok for m in models) for k in (*PRIMARY, *OTHERS)}
    return models, x, {"rows": len(rows), "questions_listed": len(cells), "questions": len(ok), "models": len(models),
                       "blank_counted_rejected": blank, "sha256": hashlib.sha256(content).hexdigest()}


def counts(v: np.ndarray, h: np.ndarray) -> dict:
    """{"t": false rejects among human-right, "b": false accepts among human-wrong}, (events, trials) per model."""
    return {"t": (((v == 0) & (h == 1)).sum(1)[:, None], (h == 1).sum(1)[:, None]),
            "b": (((v == 1) & (h == 0)).sum(1)[:, None], (h == 0).sum(1)[:, None])}


def gamma_of(tabs: dict, keep: np.ndarray) -> float:
    return float(np.exp(A23.Z_GAMMA * max(E.fit(x[keep], n[keep])["sigma"] for x, n in tabs.values())))


def realised(tabs: dict) -> np.ndarray:
    """Each pair's error odds ratio from its own labels (0.5 added to every cell), the larger of the two sides."""
    i, j = np.triu_indices(len(tabs["t"][0]), 1)
    lo = [np.log((x + 0.5) / (n - x + 0.5))[:, 0] for x, n in tabs.values()]
    return np.exp(np.max([np.abs(s[i] - s[j]) for s in lo], axis=0))


def held_out(v: np.ndarray, h: np.ndarray, tabs: dict) -> dict:
    """A26's test: certify each pair with Gamma_cal from the other models and compare with the human ordering."""
    lo, q, a = lor_lower(v), v.mean(1), h.mean(1)
    n = {"pairs": 0, "raw_wrong": 0, "raw_contradicts": 0, "human_ties": 0, "items_only_certified": 0, "items_only_wrong": 0, "items_only_contradicts": 0,
         "certified": 0, "wrong": 0}
    gammas = []
    for i in range(len(v)):
        for j in range(i + 1, len(v)):
            keep = np.ones(len(v), bool)
            keep[[i, j]] = False
            gammas.append(gamma_of(tabs, keep))
            w, l = (i, j) if max(lo[i, j], lo[j, i]) == lo[i, j] else (j, i)  # noqa: E741
            bad = not a[w] > a[l]
            n["pairs"] += 1
            n["human_ties"] += a[i] == a[j]
            n["raw_wrong"] += (q[i] - q[j]) * (a[i] - a[j]) <= 0
            n["raw_contradicts"] += (q[i] - q[j]) * (a[i] - a[j]) < 0
            n["items_only_contradicts"] += lo[w, l] > 0 and a[w] < a[l]
            for key, g in (("items_only", 1.0), ("", gammas[-1])):
                if lo[w, l] > np.log(g):
                    n[f"{key}_certified".strip("_")] += 1
                    n[f"{key}_wrong".strip("_")] += bad
    out = {k: int(x) for k, x in n.items()}
    return {**out, "gamma_min": min(gammas), "gamma_median": float(np.median(gammas)), "gamma_max": max(gammas),
            "holds": None if not out["certified"] else out["wrong"] / out["certified"] <= WRONG_LIMIT}


def holm(p: dict) -> dict:
    out, top = {}, 0.0
    for r, k in enumerate(sorted(p, key=p.get)):
        top = max(top, min(1.0, (len(p) - r) * p[k]))
        out[k] = top
    return out


def main() -> None:
    import truststore
    truststore.inject_into_ssl()
    rng = np.random.default_rng(SEED)
    models, x, meta = load()
    h = x[HUMAN]
    res = {"config": {"repo": REPO, "revision": REV, "file": NAME, "licence": "none stated (aggregates only)", "seed": SEED},
           "meta": meta, "human_accuracy": {m: float(a) for m, a in zip(models, h.mean(1))}, "judges": {}}
    print(meta, flush=True)
    for judge in (*PRIMARY, *OTHERS):
        v, tabs = x[judge], counts(x[judge], h)
        cal, real = A23.calibrate(tabs, rng), realised(tabs)
        g = cal["gamma"]["at_estimate"]
        res["judges"][judge] = {**cal, "primary": judge in PRIMARY, "held_out": held_out(v, h, tabs),
                                "realised": {"median": float(np.median(real)), "max": float(real.max()), "share_within_gamma": float((real <= g).mean())},
                                "false_reject": {m: float(e[0] / n[0]) for m, e, n in zip(models, *tabs["t"])},
                                "false_accept": {m: float(e[0] / n[0]) for m, e, n in zip(models, *tabs["b"])}}
        s = cal["sides"]
        print(judge, {k: (round(s[k]["sigma_mle"], 2), s[k]["sigma_ci95"], round(s[k]["p_value"], 4), round(s[k]["rate"], 3)) for k in s},
              "gamma", cal["gamma"], "| held out", res["judges"][judge]["held_out"], "| realised", res["judges"][judge]["realised"], flush=True)
    res["holm"] = holm({f"{j}/{k}": res["judges"][j]["sides"][k]["p_value"] for j in PRIMARY for k in ("t", "b")})
    board = A25.helm_board()
    res["helm_omni_math"] = {}
    for judge, key in HELM_JUDGE.items():
        star, g = A24.tipping(lor_lower(board[key])), res["judges"][judge]["gamma"]
        res["helm_omni_math"][judge] = {k: None if y is None else float((star > y).mean()) for k, y in g.items()}
    print("holm", res["holm"], "| HELM shares", res["helm_omni_math"])
    OUT.write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")


if __name__ == "__main__":
    main()
