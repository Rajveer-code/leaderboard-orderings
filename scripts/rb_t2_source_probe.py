"""T2 source probe: load 10 models per source through flipbudget.sources, check the record schema,
and measure the bytes of the files each model needs (fills the SPIKE_RESULTS 4.3 placeholder).

Models are drawn in a seeded random order; a model whose files are missing is skipped and counted.
Run: python scripts/rb_t2_source_probe.py        Out: results/rebuild/t2_source_probe.json
"""
import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import truststore  # noqa: E402

truststore.inject_into_ssl()  # certifi's bundle fails on this machine (CERTIFICATE_VERIFY_FAILED)
from flipbudget import sources as S  # noqa: E402

# ---- CONFIG ----
OUT = ROOT / "results" / "rebuild" / "t2_source_probe.json"
N_MODELS, SEED, MAX_TRIES = 10, 20261211, 40


def probe(name: str, models: list[str], load) -> dict:
    order = models[:]
    random.Random(SEED).shuffle(order)
    ok, skipped = [], []
    for m in order[:MAX_TRIES]:
        if len(ok) == N_MODELS:
            break
        S.FETCHED.clear()
        t0 = time.time()
        try:
            recs = load(m)
        except (FileNotFoundError, KeyError) as e:
            skipped.append({"model": m, "reason": repr(e)[:200]})
            continue
        new = sum(p.stat().st_size for p in set(S.FETCHED) if "gsm8k" not in p.parts)  # shared GSM8K gold excluded
        bad = sum(1 for r in recs if any(k not in r for k in S.REQUIRED))
        ok.append({"model": m, "n_items": len(recs), "schema_violations": bad,
                   "gold_missing": sum(r["gold"] is None for r in recs), "native_acc": round(sum(r["native"] for r in recs) / len(recs), 4),
                   "empty_responses": sum(not r["response"] for r in recs), "bytes": new, "seconds": round(time.time() - t0, 1)})
        print(f"  {name}: {m} n={len(recs)} acc={ok[-1]['native_acc']} bytes={new:,}")
    sizes = [o["bytes"] for o in ok if o["bytes"] > 0]  # 0 = local files (IndiaFinBench), not downloaded
    return {"pool_size": len(models), "loaded": ok, "skipped": skipped,
            "n_items_distinct": sorted({o["n_items"] for o in ok}),
            "schema_violations": sum(o["schema_violations"] for o in ok),
            "bytes_per_model_median": statistics.median(sizes) if sizes else None,
            "bytes_per_model_max": max(sizes) if sizes else None}


def main() -> None:
    res = {"data_dir": str(S.DATA), "seed": SEED}
    v2 = S.oll_v2_repos()
    helm = sorted(S.helm_runs())
    plan = {"oll_v2_mathhard": (v2, S.oll_v2_mathhard), "oll_v2_ifeval": (v2, S.oll_v2_ifeval),
            "oll_v1_gsm8k": (S.oll_v1_repos(), S.oll_v1_gsm8k), "helm_lite_gsm": (helm, S.helm_gsm),
            "helm_lite_math": ([m for m in helm if S.helm_runs()[m]["math"]], S.helm_math),
            "indiafinbench": (S.indiafinbench_models(), S.indiafinbench)}
    for name, (models, load) in plan.items():
        print(name, len(models), "models")
        res[name] = probe(name, models, load)
    for split in ("verify_bench", "verify_bench_hard"):
        recs = S.verifybench(split)
        res[split] = {"n_items": len(recs), "n_models": len({r["model"] for r in recs}),
                      "native_true": sum(r["native"] for r in recs),
                      "schema_violations": sum(1 for r in recs if any(k not in r for k in S.REQUIRED))}
        print(split, res[split])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
