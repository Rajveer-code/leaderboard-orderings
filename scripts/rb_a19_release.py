"""Amendment A19: export the grader-swap verdict dataset and check that it reproduces the paper.

One parquet file per source in release/verdicts/: model, item, one int8 column per grader (1 accepted, 0 rejected,
-1 not graded), xverify for the xVerify sample (empty elsewhere). Identifiers only. Checks: every Figure 2 reversal
share, every Table 3 per-pair certified share, and the `flipbudget certify` command on MATH-Hard.

Run: PYTHONPATH="scripts;src" python scripts/rb_a19_release.py     Out: release/verdicts/, results/rebuild/a19_release.json
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import rb_a17_tiers as T17
import rb_p2_reversals as P2
from rb_p2_grade import GRADERS

from flipbudget import sources as S
from flipbudget.odds_bound import GAMMA_CAL, gamma_rule

ROOT = Path(__file__).resolve().parents[1]
REL, OUT = ROOT / "release" / "verdicts", ROOT / "results" / "rebuild" / "a19_release.json"
RES = ROOT / "results" / "rebuild"
SOURCES = ("oll_v2_mathhard", "oll_v2_ifeval", "oll_v1_gsm8k", "helm_lite_gsm", "helm_lite_math")
CODE = np.full(256, -1, np.int8)
CODE[ord("1")], CODE[ord("0")] = 1, 0


def codes(s: str) -> np.ndarray:
    return CODE[np.frombuffer(s.encode(), np.uint8)]


def export(name: str) -> pd.DataFrame:
    models = P2.load_source(name)[0]
    sample = set(P2.load_source(name, xverify=True)[0]) if name != "oll_v2_ifeval" else set()
    items = json.loads((S.DATA / "verdicts" / f"items_{name}.json").read_text(encoding="utf-8"))["item_id"]
    parts = []
    for key in models:
        v = json.loads((S.DATA / "verdicts" / name / (S._safe(key.replace("/", "__")) + ".json")).read_text(encoding="utf-8"))["verdicts"]
        cols = {g: codes(v[g]) for g in GRADERS[name]}
        if name != "oll_v2_ifeval":
            cols["xverify"] = pd.array(codes(v["xverify"]) if key in sample else [pd.NA] * len(items), dtype="Int8")
        assert all(len(c) == len(items) for c in cols.values()), key
        parts.append(pd.DataFrame({"model": key, "item": items, **cols}))
    df = pd.concat(parts, ignore_index=True)
    return df.astype({"model": "category", "item": "category"})


def matrices(df: pd.DataFrame, graders, xverify_sample: bool) -> dict:
    """{grader: models x items 0/1} in file order, as the paper counts (not graded = rejected)."""
    if xverify_sample:
        df = df[df["xverify"].notna()]
    m = df["model"].astype(str).to_numpy()
    rows = len(dict.fromkeys(m))
    return {g: (df[g].astype("int8").to_numpy() == 1).astype(np.uint8).reshape(rows, -1) for g in graders}


def check_reversals(name: str, df: pd.DataFrame) -> int:
    """Largest gap in untied or reversed pair counts between the export and p2_reversals.json (whose shares are
    float32 quotients of these counts)."""
    p2, worst = json.loads((RES / "p2_reversals.json").read_text(encoding="utf-8"))[name], 0
    blocks = [(p2["comparisons"], False)] + ([(p2["xverify_sample"]["comparisons"], True)] if "xverify_sample" in p2 else [])
    for comps, xs in blocks:
        acc = matrices(df, GRADERS[name] + ["xverify"] * xs, xs)
        for pair, c in comps.items():
            g, h = pair.split(" vs ")
            r = T17.split(acc[g], acc[h])
            worst = max(worst, abs(r["untied"] - c["untied_pairs"]), abs(r["reversed"] - c["reversed_pairs"]))
    return worst


def check_certified(name: str, df: pd.DataFrame) -> dict:
    """Gap between each Table 3 per-pair share recomputed from the export and p3_certified.json."""
    p3, out = json.loads((RES / "p3_certified.json").read_text(encoding="utf-8")), {}
    for g in ("mathverify", "xverify"):
        if f"{name}/{g}" in p3:
            x = matrices(df, [g], g == "xverify")[g]
            r = gamma_rule(x, GAMMA_CAL[g])
            out[g] = abs(float((r | r.T)[np.triu_indices(len(x), 1)].mean()) - p3[f"{name}/{g}"]["gamma_rule_share"])
    return out


def check_cli(df: pd.DataFrame, grader: str = "mathverify") -> float:
    """Run `flipbudget certify` on MATH-Hard and compare its certified share with Table 3."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "verdicts.csv"
        df[["model", "item", grader]].rename(columns={grader: "verdict"}).to_csv(path, index=False)
        out = Path(tmp) / "certified.csv"
        subprocess.run([sys.executable, "-m", "flipbudget.cli", "certify", str(path), "--grader", grader, "--out", str(out)],
                       check=True, capture_output=True, text=True)
        rows = list(csv.DictReader(out.open(encoding="utf-8")))
    share = sum(r["certified"] == "True" for r in rows) / len(rows)
    p3 = json.loads((RES / "p3_certified.json").read_text(encoding="utf-8"))["oll_v2_mathhard/mathverify"]["gamma_rule_share"]
    return abs(share - p3)


def card(summary: dict) -> str:
    rows = "\n".join(f"| `{n}` | {s['models']:,} | {s['xverify_models']:,} | {s['items']:,} | {', '.join(s['graders'])} |"
                     for n, s in summary.items())
    configs = "\n".join(f"- config_name: {n}\n  data_files: {n}.parquet" for n in summary)
    return f"""---
license: apache-2.0
pretty_name: Grader-swap verdicts for LLM leaderboards
tags: [evaluation, leaderboard, grading, verifier]
configs:
{configs}
---

# Grader-swap verdicts for LLM leaderboards

Which orderings of a leaderboard survive a change of grader? These are the verdicts behind the paper of that name:
several graders applied to the same stored responses of five public boards (a board is one benchmark on one
leaderboard), so that rankings can be recomputed under any grader without re-running a model. They reproduce the
paper's reversal counts and certified shares exactly. Code: https://github.com/Rajveer-code/leaderboard-orderings

## Format

One parquet file, and one config, per board. One row per model and item; one column per grader: `1` accepted, `0`
rejected, `-1` not graded (timeout or unparsed output; the paper counts it as rejected). `xverify` is filled only for
the xVerify sample: every HELM model, and 90 models from the random order of the MATH-Hard and GSM8K boards.

| board | models | xVerify models | items | graders |
|---|---|---|---|---|
{rows}

## Graders

`native` is the verdict stored by the leaderboard; `em_2024` and `em_v2` are the Open LLM Leaderboard's version 1.0
and 2.0 MATH extractors re-run; `boxed` takes the last boxed answer; `mathverify` is Math-Verify 0.9.0; `xverify` is
IAAR-Shanghai/xVerify-0.5B-I given the reference final answer; `gsm_strict` is the Open LLM Leaderboard v1 GSM8K
scorer (first number after '####'); `gsm_flexible` is lm-eval's flexible extract (last number in the response);
`ifeval_loose` is IFEval's prompt-level loose accuracy (`native` is strict). Exact settings are in the repository
(`src/flipbudget/graders.py`) and its analysis plan.

## Certify orderings

Take one grader's verdicts as a CSV with columns `model, item, verdict`:

    import pandas as pd
    df = pd.read_parquet("oll_v2_mathhard.parquet")
    df = df[df["xverify"].notna()][["model", "item", "xverify"]].rename(columns={{"xverify": "verdict"}})
    df.to_csv("verdicts.csv", index=False)

then, with the repository installed, list every pair's certificate and its tipping-point Gamma:

    flipbudget certify verdicts.csv --grader xverify --out certified.csv

## Sources and licence

Contents are identifiers and verdicts only: no prompts, responses or reference answers. The responses come from the
Open LLM Leaderboard's per-model details datasets and HELM Lite's public per-instance outputs; consult their terms
before using the responses themselves. The verdicts are released under Apache 2.0.
"""


def main() -> None:
    REL.mkdir(parents=True, exist_ok=True)
    res, summary = {"checks": {}, "files": {}}, {}
    for name in SOURCES:
        df = export(name)
        path = REL / f"{name}.parquet"
        df.to_parquet(path, index=False, compression="zstd")
        graders = [c for c in df.columns if c not in ("model", "item")]
        summary[name] = {"models": int(df["model"].nunique()), "items": int(df["item"].nunique()), "graders": graders,
                         "xverify_models": int(df.loc[df["xverify"].notna(), "model"].nunique()) if "xverify" in df else 0,
                         "not_graded": {g: int((df[g] == -1).sum()) for g in graders}}
        res["files"][name] = {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        res["checks"][name] = {"reversal_max_gap": check_reversals(name, df), "certified_gap": check_certified(name, df)}
        if name == "oll_v2_mathhard":
            res["checks"]["cli_mathhard_mathverify_gap"] = check_cli(df)
        print(name, summary[name]["models"], "models", res["files"][name]["bytes"], "bytes", res["checks"][name], flush=True)
    gaps = [c["reversal_max_gap"] for c in res["checks"].values() if isinstance(c, dict)]
    gaps += [v for c in res["checks"].values() if isinstance(c, dict) for v in c["certified_gap"].values()]
    gaps.append(res["checks"]["cli_mathhard_mathverify_gap"])
    res["summary"], res["reproduces_paper"] = summary, bool(max(gaps) == 0)
    (REL / "README.md").write_text(card(summary), encoding="utf-8")
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("reproduces paper:", res["reproduces_paper"], "largest gap", max(gaps))


if __name__ == "__main__":
    main()
