"""Amendment A17 (post hoc, descriptive): which grader changes reverse orderings, and which pairs.

Tier 1: the board's own recorded grader against an alternative. Tier 2: two alternatives. Comparisons between two
versions of the recorded grader are reported apart. Untied pairs are split by whether the first grader's gap is
resolved (McNemar z on items, two-sided 0.05, unadjusted). On the MATH-Hard audit, the v1.0 extractor's acceptance
of human-right and human-wrong answers (census field em_rec, the same em_recorded function), design-weighted.

Run: PYTHONPATH="scripts;src" python scripts/rb_a17_tiers.py     Out: results/rebuild/a17_tiers.json
"""
from __future__ import annotations

import gzip
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import rb_a11_proxy_reader as R
import rb_p2_reversals as P2
from rb_p2_grade import GRADERS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rebuild" / "a17_tiers.json"
RECORDED = {"oll_v2_mathhard": {"native", "em_2024", "em_v2"}, "oll_v1_gsm8k": {"native", "gsm_strict"},
            "helm_lite_gsm": {"native"}, "helm_lite_math": {"native"}, "oll_v2_ifeval": {"native"}}
Z = 1.959964


def tier(source: str, g: str, h: str) -> str:
    n = len({g, h} & RECORDED[source])
    return {2: "versions", 1: "tier1", 0: "tier2"}[n]


def split(a: np.ndarray, b: np.ndarray) -> dict:
    """Reversal shares among untied pairs whose first-grader gap is resolved and unresolved."""
    x = a.astype(np.float32)
    c, both = x.sum(1), x @ x.T
    gap_a, disagree = c[:, None] - c[None, :], c[:, None] + c[None, :] - 2 * both
    y = b.astype(np.float32)
    gap_b = y.sum(1)[:, None] - y.sum(1)[None, :]
    up = np.triu_indices(len(a), 1)
    untied = (gap_a * gap_b != 0)[up]
    rev = (gap_a * gap_b < 0)[up]
    resolved = (np.abs(gap_a) > Z * np.sqrt(np.maximum(disagree, 1e-9)))[up]
    out = {"untied": int(untied.sum()), "reversed": int(rev.sum())}
    for k, m in (("resolved", resolved), ("unresolved", ~resolved)):
        n = int((untied & m).sum())
        out[k] = {"untied": n, "reversed": int((rev & m).sum()), "share": float((rev & m).sum() / n) if n else None}
    out["share"] = out["reversed"] / out["untied"]
    return out


def audit_v1() -> dict:
    """Design-weighted acceptance of human-right (t) and human-wrong (b) answers by the v1.0 extractor."""
    models, fr, cell, keys, labelled = R.load()
    census = {(r["model"], r["item_id"]): r for r in json.load(gzip.open(R.CENSUS, "rt", encoding="utf-8"))["rows"]}
    rows, w = R.design(labelled, cell, keys, "as_incorrect")
    y = np.array([r["y"] for r in rows])
    v = np.array([int(census[keys[r["pos"]]]["em_rec"]) for r in rows])
    return {"t": float((w * v)[y == 1].sum() / w[y == 1].sum()), "b": float((w * v)[y == 0].sum() / w[y == 0].sum()),
            "right": int((y == 1).sum()), "wrong": int((y == 0).sum())}


def main() -> None:
    import truststore
    truststore.inject_into_ssl()
    res = {"config": {"z": Z, "recorded": {k: sorted(v) for k, v in RECORDED.items()}}, "comparisons": {}}
    for name in GRADERS:
        _, acc, _ = P2.load_source(name)
        pairs = [(g, h, acc) for g, h in combinations(acc, 2)]
        if "ifeval" not in name:
            _, acc_x, _ = P2.load_source(name, xverify=True)
            pairs += [(g, "xverify", acc_x) for g in GRADERS[name]]
        for g, h, a in pairs:
            r = res["comparisons"][f"{name}: {g} vs {h}"] = {"tier": tier(name, g, h), **split(a[g], a[h])}
            print(name, g, h, r["tier"], round(100 * r["share"], 1), {k: r[k]["share"] for k in ("resolved", "unresolved")}, flush=True)
    for t in ("tier1", "tier2", "versions"):
        c = [v for v in res["comparisons"].values() if v["tier"] == t]
        s, rs = [v["share"] for v in c], [v["resolved"]["share"] for v in c]
        res[t] = {"comparisons": len(s), "median_share": float(np.median(s)), "min": float(min(s)), "max": float(max(s)),
                  "median_resolved_share": float(np.median(rs)), "max_resolved_share": float(max(rs)),
                  "median_unresolved_share": float(np.median([v["unresolved"]["share"] for v in c]))}
    head = res["comparisons"]["oll_v2_mathhard: em_2024 vs mathverify"]
    res["headline"] = {"resolved_fraction": head["resolved"]["untied"] / head["untied"], "resolved_share": head["resolved"]["share"]}
    res["audit_v1"] = audit_v1()
    print({t: res[t] for t in ("tier1", "tier2", "versions")}, res["audit_v1"])
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
