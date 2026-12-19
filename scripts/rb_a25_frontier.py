"""A25 of ANALYSIS_PLAN_REBUILD.md: grader changes and tipping-point Gammas on three current leaderboards.
HELM Capabilities Omni-MATH (GPT-4o judge vs Llama 3.1 405B judge), Arena-Hard v2.0 (gpt-4.1 vs gemini-2.5 judge;
hard prompts primary, creative writing secondary) and MathArena AIME 2026 (MathArena's grader vs Math-Verify).
Only aggregates are written (MathArena CC-BY-NC-SA; HELM outputs' licence unstated).
Run: python scripts/rb_a25_frontier.py      Out: results/rebuild/a25_frontier.json
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import requests  # noqa: E402

import rb_a23_var as A23  # noqa: E402  (Math-Verify pool with resume cache; patches the machine guard)
import rb_a24_tipping as A24  # noqa: E402
from flipbudget import sources as S  # noqa: E402
from flipbudget.odds_bound import lor_lower  # noqa: E402
from rb_p2_reversals import compare  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rebuild" / "a25_frontier.json"
FRONT = S.DATA / "frontier"
SEED = 20261215
HELM = "https://storage.googleapis.com/crfm-helm-public/capabilities/benchmark_output/runs"
GCS = "https://storage.googleapis.com/storage/v1/b/crfm-helm-public/o"
SUITES = [f"v1.{i}.0" for i in range(16)]
HELM_JUDGES = ("gpt", "llama", "claude")  # compared: gpt vs llama (A25); claude only for the score check
AH_REPO, AH_REV = "lmarena-ai/arena-hard-auto", "15f3746e21432264ce9b453999bde4f3c946d2e6"
AH_JUDGES = ("gpt-4.1", "gemini-2.5")
MA_REPO, MA_REV = "MathArena/aime_2026_outputs", "f916cfc3eebc6ffbbf57d70918e79804d740806f"
BINS = (1.0, 2.0, 4.0, 10.0)  # Gamma* = 1, (1, 2], (2, 4], (4, 10], > 10
LABEL = {"A>B": 1.0, "A>>B": 1.0, "A=B": 0.5, "A<<B": 0.0, "A<B": 0.0,
         "B>A": 0.0, "B>>A": 0.0, "B=A": 0.5, "B<<A": 1.0, "B<A": 1.0}  # arena-hard-auto show_result.py, weight 1


# ------------------------------------------------------------------ HELM Capabilities Omni-MATH
def helm_runs() -> list[tuple[str, str, str]]:
    """(suite, run directory, model); some run directories carry extra arguments before model=."""
    runs = []
    for suite in SUITES:
        tok = None
        while True:
            params = {"prefix": f"capabilities/benchmark_output/runs/{suite}/omni_math", "delimiter": "/"}
            params.update({"pageToken": tok} if tok else {})
            j = requests.get(GCS, params=params, timeout=60).json()
            runs += [(suite, p.rstrip("/").split("/")[-1], p.rstrip("/").split("model=")[1]) for p in j.get("prefixes", [])]
            tok = j.get("nextPageToken")
            if not tok:
                break
    return runs


def helm_fetch(suite: str, run: str, model: str) -> dict | None:
    """Per-item judge verdicts of one run (GPT-4o, Llama, Claude where present) and HELM's own per-item score.
    The raw file is cached; verdicts are re-parsed from it on every run."""
    raw = FRONT / "helm" / f"{model.replace(':', '_')}.raw.json"  # ":" would make an NTFS stream
    if not raw.exists():
        r = requests.get(f"{HELM}/{suite}/{run}/display_predictions.json", timeout=300)
        if r.status_code != 200:
            return None
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_bytes(r.content)
    content = raw.read_bytes()
    items, judged, empty = {}, False, set()
    for p in json.loads(content):
        a = p.get("annotations", {}).get("omni_math", {})
        judged |= any(k.endswith("_equivalence_judgement") and k != "empty_output_equivalence_judgement" for k in a)
        if not (p.get("predicted_text") or "").strip():
            empty.add(p["instance_id"])
        items[p["instance_id"]] = [a.get(f"{j}_equivalence_judgement") for j in HELM_JUDGES] + \
                                  [p.get("stats", {}).get("omni_math_accuracy")]
    return {"suite": suite, "model": model, "sha256": hashlib.sha256(content).hexdigest(), "items": items, "judged": judged,
            "empty": empty}


def helm_board() -> dict:
    listed = helm_runs()
    got = [(m, helm_fetch(s, run, m)) for s, run, m in listed]
    fetched = [d for _, d in got if d is not None]
    runs = [d for d in fetched if d["judged"]]  # A25 addendum: runs storing no judge fields are dropped
    common = sorted(set.intersection(*(set(d["items"]) for d in runs)))
    keep = [d for d in runs if all(i in d["items"] for i in common)]
    mat = lambda k: np.array([[d["items"][i][k] is True for i in common] for d in keep], np.uint8)  # noqa: E731
    seen = np.array([[d["items"][i][0] is not None and d["items"][i][1] is not None for i in common] for d in keep])
    neither = [(d, i) for d in keep for i in common if d["items"][i][0] is None and d["items"][i][1] is None]
    missing = {j: int(sum(d["items"][i][k] is None for d in keep for i in common)) for k, j in enumerate(HELM_JUDGES[:2])}

    def official_rule(v):  # HELM's per-item score: the mean of the judges present, 0 when none judged
        present = [x for x in v[:3] if x is not None]
        return abs((np.mean(present) if present else 0.0) - (v[3] or 0.0)) < 1e-9
    return {"models": [d["model"] for d in keep], "a": mat(0), "b": mat(1), "seen": seen,
            "names": ("gpt-4o", "llama-3.1-405b"),
            "meta": {"runs_listed": len(listed), "runs_with_predictions": len(fetched), "no_predictions": [m for m, d in got if d is None],
                     "dropped_no_judge_fields": [d["model"] for d in fetched if not d["judged"]],
                     "runs_with_claude_judge": int(sum(any(v[2] is not None for v in d["items"].values()) for d in keep)),
                     "kept": len(keep), "items": len(common), "missing_judgements": missing,
                     "neither_judge": len(neither), "neither_judge_empty_response": sum(i in d["empty"] for d, i in neither),
                     "one_judge_only": int((~seen).sum()) - len(neither),
                     "official_equals_mean_of_judges": float(np.mean([official_rule(d["items"][i]) for d in keep for i in common])),
                     "official_score": {d["model"]: float(np.mean([d["items"][i][3] or 0 for i in common])) for d in keep},
                     "sha256": {d["model"]: d["sha256"] for d in keep}}}


# ------------------------------------------------------------------ Arena-Hard v2.0
def battle_verdict(games: list) -> int:
    """1 when the model beats the baseline over the two games: game 1 has the baseline as A, game 2 the model as A."""
    if len(games) != 2 or not all(g and g.get("score") in LABEL for g in games):
        return 0
    return int((LABEL[games[1]["score"]] + 1 - LABEL[games[0]["score"]]) / 2 > 0.5)


def arena_board(category: str) -> dict:
    from huggingface_hub import hf_hub_download, list_repo_files
    files = [f for f in list_repo_files(AH_REPO, repo_type="dataset", revision=AH_REV)
             if f.startswith("data/arena-hard-v2.0/model_judgment/")]
    verdicts = {j: {} for j in AH_JUDGES}
    for f in files:
        judge = f.split("/")[3]
        if judge not in verdicts:
            continue
        p = hf_hub_download(AH_REPO, f, repo_type="dataset", revision=AH_REV, local_dir=FRONT / "arena_hard")
        for row in (json.loads(x) for x in Path(p).read_text(encoding="utf-8").split("\n") if x.strip()):  # not splitlines: U+2028 sits inside strings
            if row.get("category") != category:
                continue
            verdicts[judge].setdefault(Path(f).stem, {})[row["uid"]] = battle_verdict(row.get("games") or [])
    models = sorted(set(verdicts[AH_JUDGES[0]]) & set(verdicts[AH_JUDGES[1]]))
    uids = sorted(set.union(*(set(verdicts[j][m]) for j in AH_JUDGES for m in models)))
    mat = lambda j: np.array([[verdicts[j][m].get(u, 0) for u in uids] for m in models], np.uint8)  # noqa: E731
    absent = sum(u not in verdicts[j][m] for j in AH_JUDGES for m in models for u in uids)
    return {"models": models, "a": mat(AH_JUDGES[0]), "b": mat(AH_JUDGES[1]), "names": AH_JUDGES,
            "meta": {"items": len(uids), "absent_judgements_counted_0": int(absent), "revision": AH_REV}}


# ------------------------------------------------------------------ MathArena AIME 2026
def matharena_board() -> dict:
    import pandas as pd
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(MA_REPO, "data/train-00000-of-00001.parquet", repo_type="dataset", revision=MA_REV,
                        local_dir=FRONT / "matharena")
    df = pd.read_parquet(p, columns=["problem_idx", "model_name", "idx_answer", "answer", "gold_answer", "correct", "problem"])
    cells = df.groupby("model_name").size()
    full = cells.max()
    df = df[df.model_name.isin(cells[cells == full].index)].sort_values(["model_name", "problem_idx", "idx_answer"])
    recs = [{"source": "matharena", "model": r.model_name, "item_id": f"{r.problem_idx}/{r.idx_answer}", "question": r.problem,
             "response": str(r.answer), "gold": str(r.gold_answer), "native": int(bool(r.correct)), "extra": {}}
            for r in df.itertuples()]
    mv = np.array(A23.mathverify(recs, "matharena_aime2026"))
    models = sorted(df.model_name.unique())
    n = full
    a = np.array([r["native"] for r in recs], np.uint8).reshape(len(models), n)
    b = (mv == 1).astype(np.uint8).reshape(len(models), n)
    return {"models": models, "a": a, "b": b, "names": ("matharena", "mathverify"),
            "meta": {"models_listed": int(len(cells)), "kept": len(models), "items": int(n),
                     "mathverify_timeout_or_unparsed": int((mv == -1).sum()), "revision": MA_REV}}


# ------------------------------------------------------------------ analyses (A25 1-4)
def by_bin(g: np.ndarray, rev: np.ndarray, untied: np.ndarray) -> list[dict]:
    edges = [(-np.inf, 1.0)] + list(zip(BINS, BINS[1:] + (np.inf,)))
    out = []
    for lo, hi in edges:
        m = untied & (g > lo) & (g <= hi) if np.isfinite(lo) else untied & (g <= hi)
        out.append({"gamma_low": None if not np.isfinite(lo) else lo, "gamma_high": None if not np.isfinite(hi) else hi,
                    "pairs": int(m.sum()), "reversed_share": float(rev[m].mean()) if m.any() else None})
    return out


def judged_only(a: np.ndarray, b: np.ndarray, seen: np.ndarray, edge: float = 2.0) -> dict:
    """Sensitivity: each pair compared only on the items both graders judged for both of its models."""
    untied = rev = above = above_rev = 0
    g = []
    for i, j in zip(*np.triu_indices(len(a), 1)):
        k = seen[i] & seen[j]
        da, db = (float(m[i, k].mean() - m[j, k].mean()) for m in (a, b))
        g.append(float(A24.tipping(lor_lower(a[[i, j]][:, k]))[0]))
        if da * db != 0:
            flip = da * db < 0
            untied, rev = untied + 1, rev + flip
            above, above_rev = above + (g[-1] > edge), above_rev + (flip and g[-1] > edge)
    return {"untied_pairs": untied, "reversed_pairs": int(rev), "reversed_share": rev / untied,
            "median_gamma": float(np.median(g)), "above_edge_pairs": int(above), "above_edge_reversed": int(above_rev)}


def analyse(board: dict, refs: dict, rng) -> dict:
    a, b = board["a"], board["b"]
    i, j = np.triu_indices(len(a), 1)
    qa, qb = a.mean(1), b.mean(1)
    da, db = qa[i] - qa[j], qb[i] - qb[j]
    ga, gb = A24.tipping(lor_lower(a)), A24.tipping(lor_lower(b))
    top = np.argsort(-qa, kind="stable")[:10]
    lt = lor_lower(a[top])
    adj = A24.tipping(lt, (np.arange(9), np.arange(1, 10)))
    every = A24.tipping(lt)
    ti, tj = np.triu_indices(10, 1)
    top_rev = (qa[top][ti] - qa[top][tj]) * (qb[top][ti] - qb[top][tj]) < 0
    return {"graders": list(board["names"]), "models": len(a), "items": int(a.shape[1]),
            "mean_score": [float(qa.mean()), float(qb.mean())], "reversals": compare(a, b, rng),
            "scores": {m: [float(x), float(y)] for m, x, y in zip(board["models"], qa, qb)},
            "tipping": {board["names"][0]: A24.describe(ga, refs), board["names"][1]: A24.describe(gb, refs)},
            "top10": {"adjacent_median": float(np.median(adj)), "adjacent_max": float(adj.max()),
                      "all_median": float(np.median(every)), "all_max": float(every.max()),
                      "all_above_1": int((every > 1).sum()), "reversed_by_other": int(top_rev.sum())},
            "reversal_by_tipping": by_bin(ga, da * db < 0, da * db != 0), "meta": board["meta"],
            **({"judged_only": judged_only(a, b, board["seen"])} if "seen" in board else {})}


def main() -> None:
    import truststore
    truststore.inject_into_ssl()
    refs = {k: v for k, v in A24.references()["xverify"].items() if v is not None}  # scale only (A25)
    rng = np.random.default_rng(SEED)
    res = {"config": {"seed": SEED, "references_for_scale": refs, "bins": list(BINS)}}
    for name, load in (("helm_omni_math", helm_board), ("arena_hard_v2_hard_prompt", lambda: arena_board("hard_prompt")),
                       ("arena_hard_v2_creative_writing", lambda: arena_board("creative_writing")),
                       ("matharena_aime_2026", matharena_board)):
        board = load()
        res[name] = analyse(board, refs, rng)
        r = res[name]
        print(name, r["models"], "models", r["items"], "items | reversed", round(100 * r["reversals"]["reversed_share"], 1),
              "% | median Gamma*", {k: round(v["median"], 2) for k, v in r["tipping"].items()}, "| top10", r["top10"], flush=True)
        OUT.write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
