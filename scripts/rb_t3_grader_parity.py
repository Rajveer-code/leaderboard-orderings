"""T3 parity: the grader layer (sources + graders) must give the T1 pilot's verdicts item by item.

Same file (Qwen2.5-7B-Instruct, MATH-Hard algebra), loaded through flipbudget.sources and graded through
flipbudget.graders (native, mathverify, xverify with the pilot's fixed batch of 16 in file order).
Run after scripts/rb_t1_pilot.py.   Out: results/rebuild/t3_parity.json
"""
import json
from pathlib import Path

from flipbudget import graders as G
from flipbudget import sources as S

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "results" / "rebuild" / "t1_pilot.json"
OUT = ROOT / "results" / "rebuild" / "t3_parity.json"
REPO = "open-llm-leaderboard/Qwen__Qwen2.5-7B-Instruct-details"


def main() -> None:
    import truststore
    truststore.inject_into_ssl()
    pilot = json.loads(PILOT.read_text(encoding="utf-8"))
    recs = [r for r in S.oll_v2_mathhard(REPO) if r["item_id"].startswith("algebra/")]
    assert all(pilot["file"].endswith(r["extra"]["file"]) for r in recs), "sources picked a different file"
    ours = {"harness": [G.grade(r, "native") for r in recs], "mathverify": [G.grade(r, "mathverify") for r in recs],
            "xverify": [x["verdict"] for x in G.xverify(recs, batch=16, cache_dir=S.DATA)]}
    ref = {g: [v[g] for v in pilot["verdicts"]] for g in ours}
    ids_match = [r["item_id"] for r in recs] == [f"algebra/{v['doc_id']}" for v in pilot["verdicts"]]
    mism = {g: [i for i, (a, b) in enumerate(zip(ours[g], ref[g])) if a != b] for g in ours}
    res = {"n_items": len(recs), "item_ids_match": ids_match, "mismatches": {g: len(v) for g, v in mism.items()},
           "mismatch_examples": {g: v[:10] for g, v in mism.items() if v},
           "identical": ids_match and not any(mism.values())}
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
