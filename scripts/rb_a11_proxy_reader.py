"""Amendment A11, step 2: can a reader stand in for the human, once corrected with P14's 400 labels?

For each of P14's 27 MATH-Hard models, theta_m = share of its frame responses right by the human reference.
E1 labels only, E2 reader only, E3 Rogan-Gladen with VerifyBench rates, E4 prediction-powered (reader mean plus
the model's own design-weighted mean of label minus verdict), E5 as E4 with one rectifier pooled over the models.
Intervals: 2,000 resamples of labels within design cells; reader verdicts are a census and stay fixed. A pair is
called when one model is ahead in at least 97.5% of resamples. Evidence cost: Poisson subsamples of the labels at
expected budgets 50, 100 and 200, proportional or targeted (an upper bound, since pi is set from the labels).

Run after rb_a11_reader.py:  python scripts/rb_a11_proxy_reader.py      Out: results/rebuild/a11_proxy_reader.json
"""
import gzip
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import rb_p4_transport as T
from scipy.stats import beta

from flipbudget import sources as S

# ---- CONFIG ----
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rebuild" / "a11_proxy_reader.json"
CENSUS = ROOT / "results" / "flipbudget" / "census_k3.json.gz"
FRAME, READER = S.DATA / "a11_frame.json", S.DATA / "a11_reader.json"
SEED, BOOT, CALL = 20261211, 2000, 0.975
BUDGETS, SUBSETS = (50, 100, 200), 100
ALPHA = 0.025  # A14: one-sided error of a call, split equally between the two models' bounds


def load():
    """Frame-level arrays (model index, reader verdicts, disagreement flags) and the labelled rows."""
    frame = json.loads(FRAME.read_text(encoding="utf-8"))
    reader = json.loads(READER.read_text(encoding="utf-8"))
    census = {(r["model"], r["item_id"]): r for r in json.load(gzip.open(CENSUS, "rt", encoding="utf-8"))["rows"]}
    models = sorted(reader)
    xv = {(m, i): int(v) for m in models for i, v in zip(reader[m]["item_ids"], reader[m]["xverify"])}
    keys = [(r["model"], r["item_id"]) for r in frame]
    cell = {k: (r["stratum"], f'{r["subject"]}|q{r["length_quartile"]}') for k, r in zip(keys, frame)}
    fr = {"model": np.array([models.index(m) for m, _ in keys]),
          "xverify": np.array([xv[k] for k in keys]), "mathverify": np.array([int(census[k]["mv"]) for k in keys])}
    rules = np.array([[int(census[k][g]) for g in ("em", "sb_sympy", "mv")] for k in keys])
    fr["disagree"] = {g: (rules != fr[g][:, None]).any(axis=1) for g in ("xverify", "mathverify")}
    pos = {k: n for n, k in enumerate(keys)}
    items = json.loads(T.AUDIT.read_text(encoding="utf-8"))["items"]
    key = {k["uid"]: k for k in json.loads(T.KEY.read_text(encoding="utf-8"))}
    bad = [i["uid"] for i in items if cell[i["model"], i["item_id"]] !=
           (key[i["uid"]]["stratum"], f'{key[i["uid"]]["subject"]}|q{key[i["uid"]]["quartile"]}')]
    if bad:
        raise ValueError(f"rebuilt frame puts labelled responses in other cells than P14's key: {bad}")
    labelled = [{"pos": pos[i["model"], i["item_id"]], "cell": cell[i["model"], i["item_id"]],
                 "indeterminate": bool(i["indeterminate"]), "y": 0 if i["indeterminate"] else int(i["ystar"]["sympy"])}
                for i in items]
    return models, fr, cell, keys, labelled


def design(labelled, cell, keys, indeterminate: str):
    """Labelled rows kept under the indeterminate rule, with weight = cell population / labels kept in the cell."""
    rows = [r for r in labelled if not (indeterminate == "drop" and r["indeterminate"])]
    pop, n = {}, {}
    for k in keys:
        pop[cell[k]] = pop.get(cell[k], 0) + 1
    for r in rows:
        n[r["cell"]] = n.get(r["cell"], 0) + 1
    return rows, np.array([pop[r["cell"]] / n[r["cell"]] for r in rows])


def boot_counts(cells: list, rng, boot: int = BOOT) -> np.ndarray:
    """(boot x rows) counts: each design cell's rows resampled with replacement, the cell's size kept."""
    c = np.zeros((boot, len(cells)))
    groups = {}
    for i, k in enumerate(cells):
        groups.setdefault(k, []).append(i)
    for idx in groups.values():
        draw = np.array(idx)[rng.integers(0, len(idx), (boot, len(idx)))]
        np.add.at(c, (np.repeat(np.arange(boot), len(idx)), draw.ravel()), 1)
    return c


def estimates(c, w, y, f, mi, fbar):
    """Per-resample (rows of c) E1, E4 and E5 for every model; NaN where a model has no labelled weight."""
    onehot = np.eye(len(fbar))[mi]
    den, num_y, num_r = (c @ (onehot * v[:, None]) for v in (w, w * y, w * (y - f)))
    with np.errstate(invalid="ignore", divide="ignore"):
        e1, rect = num_y / den, num_r / den
    pooled = (c @ (w * (y - f))) / (c @ w)
    return {"E1": e1, "E4": fbar + rect, "E5": fbar + pooled[:, None]}


def called(draws: np.ndarray) -> dict:
    """Pairs (j, k) with j ahead in at least CALL of the draws; NaN draws count against."""
    out = {}
    for j, k in combinations(range(draws.shape[1]), 2):
        for a, b in ((j, k), (k, j)):
            if np.mean(draws[:, a] > draws[:, b]) >= CALL:
                out[(j, k)] = a
    return out


def degenerate(y, f, mi, m: int) -> dict:
    """A12: models whose bootstrap interval has zero width in this label sample. E1: no labels, or all labels
    equal. E4: no labelled response where label and reader verdict differ."""
    n = np.bincount(mi, minlength=m)
    pos, dis = np.bincount(mi, y, m), np.bincount(mi, (y != f).astype(float), m)
    return {"E1": (n == 0) | (pos == 0) | (pos == n), "E4": (n == 0) | (dis == 0)}


def conservative(calls: dict, deg: np.ndarray) -> int:
    """A12: calls in which neither model is degenerate."""
    return sum(not deg[j] and not deg[k] for j, k in calls)


def cp(x: float, n: float, a: float, upper: bool) -> float:
    """A14: one-sided Clopper-Pearson bound at level a for x successes in n trials (both may be fractional)."""
    if upper:
        return 1.0 if x >= n else float(beta.ppf(1 - a, x + 1, n - x))
    return 0.0 if x <= 0 else float(beta.ppf(a, x, n - x + 1))


def exact_bounds(w, y, f, mi, fbar, a: float) -> tuple:
    """A14: per-model one-sided bounds at level a for E1 and E4, Clopper-Pearson on the Kish effective size.
    E4 = reader mean (a census) + rectifier; rectifier = p+ - p-, each share bounded at a/2. No labels: [0, 1]."""
    lo, hi = {"E1": np.zeros(len(fbar)), "E4": np.zeros(len(fbar))}, {"E1": np.ones(len(fbar)), "E4": np.ones(len(fbar))}
    for m in range(len(fbar)):
        s = mi == m
        if not s.any():
            continue
        ws = w[s]
        n = ws.sum() ** 2 / (ws ** 2).sum()
        share = lambda v: n * (ws * v).sum() / ws.sum()  # noqa: E731  effective successes
        x1, xp, xm = share(y[s]), share((y[s] == 1) & (f[s] == 0)), share((y[s] == 0) & (f[s] == 1))
        lo["E1"][m], hi["E1"][m] = cp(x1, n, a, False), cp(x1, n, a, True)
        lo["E4"][m] = max(fbar[m] + cp(xp, n, a / 2, False) - cp(xm, n, a / 2, True), 0.0)
        hi["E4"][m] = min(fbar[m] + cp(xp, n, a / 2, True) - cp(xm, n, a / 2, False), 1.0)
    return lo, hi


def interval_calls(lo: np.ndarray, hi: np.ndarray) -> dict:
    """A14: pairs (j, k) whose bounds separate: one model's lower bound above the other's upper bound."""
    out = {}
    for j, k in combinations(range(len(lo)), 2):
        for a, b in ((j, k), (k, j)):
            if lo[a] > hi[b]:
                out[(j, k)] = a
    return out


def poisson_pi(w, sd_group, group, n: float) -> np.ndarray:
    """Inclusion probabilities proportional to w * sd of the row's group, summing to n, capped at 1."""
    raw = w * np.array([sd_group[g] for g in group])
    pi = np.zeros(len(w))
    free = raw > 0
    while True:
        pi[free] = raw[free] * (n - (pi == 1).sum()) / raw[free].sum()
        over = free & (pi > 1)
        if not over.any():
            return pi
        pi[over], free = 1.0, free & ~over


def evidence_cost(rows, w, f, y, mi, fbar, disagree, rng) -> dict:
    cells, rect = [r["cell"] for r in rows], y - f
    sd = {g: float(rect[disagree == g].std()) if (disagree == g).any() else 0.0 for g in (True, False)}
    out = {}
    for rule in ("proportional", "targeted"):
        for n in BUDGETS:
            pi = np.full(len(w), n / len(w)) if rule == "proportional" else poisson_pi(w, sd, disagree, n)
            share, width, cons, exact = [], [], [], []
            pairs = len(fbar) * (len(fbar) - 1) / 2
            for _ in range(SUBSETS):
                keep = rng.random(len(w)) < pi
                c = boot_counts([x for x, k in zip(cells, keep) if k], rng)
                e4 = estimates(c, (w / pi)[keep], y[keep], f[keep], mi[keep], fbar)["E4"]
                calls = called(e4)
                share.append(len(calls) / pairs)
                cons.append(conservative(calls, degenerate(y[keep], f[keep], mi[keep], len(fbar))["E4"]) / pairs)
                lo14, hi14 = exact_bounds((w / pi)[keep], y[keep], f[keep], mi[keep], fbar, ALPHA / 2)  # A14, no draws
                exact.append(len(interval_calls(lo14["E4"], hi14["E4"])) / pairs)
                lo, hi = np.nanpercentile(e4, [2.5, 97.5], axis=0)
                width.append(float(np.nanmean(hi - lo)))
            out[f"{rule}_{n}"] = {"expected_labels": n, "sd_by_group": {"disagree": sd[True], "agree": sd[False]},
                                  **{k: dict(zip(("median", "p2.5", "p97.5"), map(float, np.percentile(v, [50, 2.5, 97.5]))))
                                     for k, v in (("called_share", share), ("mean_interval_width", width),
                                                  ("conservative_called_share", cons), ("a14_called_share", exact))}}
    return out


def against(calls: dict, fbar: np.ndarray) -> int:
    """Calls whose winner the reader alone puts behind."""
    return int(sum(fbar[a] < fbar[k if a == j else j] for (j, k), a in calls.items()))


def a14(w, y, f, mi, fbar, pairs: int) -> dict:
    """A14: calls from separated Clopper-Pearson bounds, per pair (ALPHA/2 per bound) and simultaneously over pairs."""
    neff = [float(w[mi == m].sum() ** 2 / (w[mi == m] ** 2).sum()) if (mi == m).any() else 0.0 for m in range(len(fbar))]
    out = {"effective_labels": neff}  # descriptive: Kish effective size per model
    for name, a in (("per_pair", ALPHA / 2), ("simultaneous", ALPHA / 2 / pairs)):
        lo, hi = exact_bounds(w, y, f, mi, fbar, a)
        calls = {k: interval_calls(lo[k], hi[k]) for k in lo}
        out[name] = {"called": {k: len(v) for k, v in calls.items()}, "called_share": {k: len(v) / pairs for k, v in calls.items()},
                     "called_against_reader_order": {k: against(v, fbar) for k, v in calls.items()},
                     "E4_vs_E1_opposite": sum(calls["E1"].get(q) not in (None, x) for q, x in calls["E4"].items())}
        if name == "per_pair":
            out["bounds"] = {"lo": {k: v.tolist() for k, v in lo.items()}, "hi": {k: v.tolist() for k, v in hi.items()}}
    return out


def analyse(reader: str, models, fr, cell, keys, labelled, indeterminate: str, rng, cost: bool) -> dict:
    rows, w = design(labelled, cell, keys, indeterminate)
    pos = np.array([r["pos"] for r in rows])
    y, f, mi = np.array([r["y"] for r in rows], float), fr[reader][pos].astype(float), fr["model"][pos]
    fbar = np.bincount(fr["model"], fr[reader], len(models)) / np.bincount(fr["model"], minlength=len(models))
    pred = T.predicted_range(reader)
    t, b = pred["t"]["median_model"], pred["b"]["median_model"]
    e3 = (fbar - b) / (t - b)
    draws = estimates(boot_counts([r["cell"] for r in rows], rng), w, y, f, mi, fbar)
    point = estimates(np.ones((1, len(rows))), w, y, f, mi, fbar)
    calls = {k: called(v) for k, v in draws.items()}
    pairs = len(models) * (len(models) - 1) // 2
    against_reader = {k: int(sum(fbar[a] < fbar[k2 if a == j else j] for (j, k2), a in v.items())) for k, v in calls.items()}
    res = {"labels": len(rows), "labels_by_model": np.bincount(mi, minlength=len(models)).tolist(),
           "rogan_gladen_rates": {"t": t, "b": b},
           "models": {m: {"frame": int((fr["model"] == n).sum()), "E2": float(fbar[n]), "E3": float(e3[n]),
                          **{k: [float(point[k][0, n]), *map(float, np.nanpercentile(draws[k][:, n], [2.5, 97.5]))]
                             for k in draws}} for n, m in enumerate(models)},
           "pairs": pairs, "called": {k: len(v) for k, v in calls.items()},
           "called_share": {k: len(v) / pairs for k, v in calls.items()},
           "called_against_reader_order": against_reader,
           "E4_vs_E1_opposite": sum(calls["E1"].get(p) not in (None, a) for p, a in calls["E4"].items()),
           "E4_vs_E5_opposite": sum(calls["E5"].get(p) not in (None, a) for p, a in calls["E4"].items()),
           "E3_outside_0_1": int(((e3 < 0) | (e3 > 1)).sum()),
           "E3_minus_E4_mean_abs": float(np.mean(np.abs(e3 - point["E4"][0]))),
           "reader_agrees_with_human_on_labels": int((f == y).sum())}
    deg = degenerate(y, f, mi, len(models))  # A12
    res["degenerate_models"] = {k: int(v.sum()) for k, v in deg.items()}
    res["conservative_called"] = {k: conservative(calls[k], deg[k]) for k in deg}
    res["conservative_called_share"] = {k: v / pairs for k, v in res["conservative_called"].items()}
    res["a14"] = a14(w, y, f, mi, fbar, pairs)
    for n, m in enumerate(models):
        res["models"][m]["A14_per_pair"] = {k: [float(res["a14"]["bounds"]["lo"][k][n]), float(res["a14"]["bounds"]["hi"][k][n])]
                                            for k in ("E1", "E4")}
    if cost:
        res["evidence_cost"] = evidence_cost(rows, w, f, y, mi, fbar, fr["disagree"][reader][pos], rng)
    return res


def main() -> None:
    models, fr, cell, keys, labelled = load()
    res = {"config": {"seed": SEED, "bootstrap": BOOT, "call": CALL, "budgets": BUDGETS, "subsets": SUBSETS,
                      "human_reference": "sympy (P14 primary)", "models": models, "frame": len(keys)}}
    for reader in ("xverify", "mathverify"):
        for indet in ("as_incorrect", "drop"):
            r = analyse(reader, models, fr, cell, keys, labelled, indet, np.random.default_rng(SEED), indet == "as_incorrect")
            res[f"{reader}_{indet}"] = r
            print(reader, indet, "labels", r["labels"], "called", r["called"], "against reader", r["called_against_reader_order"],
                  "E3 outside [0,1]", r["E3_outside_0_1"], flush=True)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
