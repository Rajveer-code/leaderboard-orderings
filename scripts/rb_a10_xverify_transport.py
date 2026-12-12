"""Amendment A10 (post hoc): do xVerify's error rates on MATH-Hard fall in the range its VerifyBench calibration
predicts for 95% of models? Same check as P4 transport (rb_p4_transport.py), with xVerify in place of Math-Verify.

Verdicts: graders.xverify, as in T8, on the response P14 labelled (fb_census_k3.load_rows, the census's own loader),
with the question and the reference final answer. Empty responses are rejected without being sent; unparsed
outputs count as rejected and are listed. Before use, the recorded exact match of every loaded response must equal
the em field P14 stored for it. Ranges: primary xVerify calibration (decides) and the A8 calibration (reported).

Run: python scripts/rb_a10_xverify_transport.py      Out: results/rebuild/a10_xverify_transport.json
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import functools  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import transformers  # noqa: E402,F401  before flipbudget.verifiers installs its stub 'datasets' module
import rb_a8_final_answer_calibration as A8  # noqa: E402
import rb_p4_transport as T  # noqa: E402
from fb_census_k3 import load_rows  # noqa: E402
from rb_t4_verifybench_errors import XV_TOKEN_BUDGET  # noqa: E402

from flipbudget import graders as G  # noqa: E402
from flipbudget import sources as S  # noqa: E402

# ---- CONFIG ----
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "rebuild" / "a10_xverify_transport.json"
CKPT = S.DATA / "xverify_ckpt" / "a10_transport.jsonl"
G.wait_until_safe = functools.partial(G.wait_until_safe, min_commit_gb=3.0)  # as in rb_t8_xverify


def records():
    """P14's 400 audit items and, for each, the xVerify record of the response P14 labelled."""
    items = json.loads(T.AUDIT.read_text(encoding="utf-8"))["items"]
    rows, _ = load_rows(sorted({i["model"] for i in items}))
    by = {(r["model"], r["item_id"]): r for r in rows}
    recs = [by[i["model"], i["item_id"]] for i in items]
    bad = [i["uid"] for i, r in zip(items, recs) if int(r["em"]) != int(i["k3_sympy"][0])]
    if bad:
        raise ValueError(f"loaded responses differ from P14's census: {bad}")
    return items, [{"question": r["problem"] or "", "response": r["response"] or "", "gold": G.final_answer(r["gold"])}
                   for r in recs]


def main() -> None:
    import psutil
    import truststore
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    truststore.inject_into_ssl()
    items, recs = records()
    todo = [i for i, r in enumerate(recs) if r["response"].strip()]
    out = G.xverify([recs[i] for i in todo], cache_dir=S.DATA, token_budget=XV_TOKEN_BUDGET, checkpoint=CKPT)
    got = dict(zip(todo, out))
    verdict = {it["uid"]: int(i in got and got[i]["verdict"] == 1) for i, it in enumerate(items)}
    pred = {"primary": T.predicted_range("xverify")}
    T.load_verifybench = A8.load  # A8: xVerify's final-answer verdicts on VerifyBench
    pred["a8_final_answer"] = T.predicted_range("xverify")
    mv = {it["uid"]: int(it["k3_sympy"][2]) for it in items}
    res = {"config": {"seed": T.SEED, "bootstrap": T.BOOT, "human_reference": "sympy (P14 primary)", "decides": "primary"},
           "empty_responses": len(recs) - len(todo),
           "unparsed": [{"uid": items[i]["uid"], "raw": o["raw"]} for i, o in got.items() if o["verdict"] == -1],
           "agree_with_mathverify": sum(verdict[u] == mv[u] for u in verdict), "predicted": pred}
    for indet in ("as_incorrect", "drop"):
        r = T.estimate(T.audit_rows(indet, verdict), pred["primary"])
        a8 = {k: pred["a8_final_answer"][k]["range95"][0] <= v <= pred["a8_final_answer"][k]["range95"][1]
              for k, v in r["estimate"].items()}
        res[indet] = {**r, "inside_range_a8": a8, "transport_holds_a8": all(a8.values())}
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("empty", res["empty_responses"], "unparsed", len(res["unparsed"]), "agree with Math-Verify", res["agree_with_mathverify"])
    for cal, p in pred.items():
        print(cal, {k: [round(x, 4) for x in p[k]["range95"]] for k in ("t", "b")}, "sigma", {k: round(p[k]["sigma"], 3) for k in ("t", "b")})


if __name__ == "__main__":
    main()
