"""T8: xVerify verdicts on the plan's xVerify sample (ANALYSIS_PLAN_REBUILD.md, section 4).

Sample: for each Open LLM Leaderboard source, the native top 10 (amendment A2) plus the first 90 models of the
random order that have verdict files (excluded models are skipped, so 90 have data); every HELM model. IFEval has
no reference answer and is not graded.

xVerify sees the reference final answer, not a worked solution (amendment A6). Verdicts go into the model's existing file in DATA/verdicts/<source>/ under "xverify" (0/1, '-' = unparsed output),
with every unparsed output kept under "xverify_unparsed". Empty responses count as wrong and are not sent to the
model (section 4). Models run in chunks of 10, each with a batch checkpoint, so a stopped run resumes.

Run: python scripts/rb_t8_xverify.py [source ...]      sources: oll_v2_mathhard oll_v1_gsm8k helm_lite_math helm_lite_gsm
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import functools  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import transformers  # noqa: E402,F401  before flipbudget.verifiers installs its stub 'datasets' module, which transformers rejects
from rb_p2_grade import N_ITEMS, XV_RANDOM_N, jobs  # noqa: E402
from rb_t4_verifybench_errors import XV_TOKEN_BUDGET  # noqa: E402

from flipbudget import graders as G  # noqa: E402
from flipbudget import sources as S  # noqa: E402

# ---- CONFIG ----
SOURCES = {"oll_v2_mathhard": ("oll_v2", S.oll_v2_mathhard), "oll_v1_gsm8k": ("oll_v1_gsm8k", S.oll_v1_gsm8k),
           "helm_lite_math": ("helm", S.helm_math), "helm_lite_gsm": ("helm", S.helm_gsm)}
TOP_K, CHUNK = 10, 10
CKPT = S.DATA / "xverify_ckpt"
# this process's own CUDA context commits about 6 GB, so the default floor of 6 GB free commit stops it before it
# starts; 3 GB still leaves the rest of the machine room. The free-RAM and GPU-temperature limits are unchanged.
G.wait_until_safe = functools.partial(G.wait_until_safe, min_commit_gb=3.0)


def verdict_path(source: str, key: str):
    return S.DATA / "verdicts" / source / (S._safe(key.replace("/", "__")) + ".json")


def sample(source: str) -> list[str]:
    """Keys in processing order: the native top 10, then the random-order models (all of them for HELM)."""
    order, _ = SOURCES[source]
    keys = [k for k, _ in jobs(order)]
    if order == "helm":
        return [k for k in keys if verdict_path(source, k).exists()]
    graded = [k for k in S.native_top_candidates(order) if verdict_path(source, k).exists()]
    native = {k: json.loads(verdict_path(source, k).read_text(encoding="utf-8"))["verdicts"]["native"].count("1") for k in graded}
    top = sorted(graded, key=lambda k: (-native[k], k))[:TOP_K]
    rand = [k for k in keys if verdict_path(source, k).exists()][:XV_RANDOM_N]
    return top + [k for k in rand if k not in top]


def reference(rec: dict) -> dict:
    """The record with its reference final answer as gold (amendment A6): HELM's references are whole worked
    solutions, and given those xVerify accepted wrong answers. Open LLM Leaderboard golds are already final answers."""
    gold = G.gold_number(rec["gold"]) if rec["source"] in G.GSM_SOURCES else G.final_answer(rec["gold"])
    return {**rec, "gold": gold}


def grade_chunk(source: str, keys: list[str], tag: str) -> None:
    _, loader = SOURCES[source]
    recs = {}
    for k in keys:
        rs = sorted(loader(k), key=lambda r: r["item_id"])
        if len(rs) != N_ITEMS[source]:
            raise ValueError(f"{source} {k}: {len(rs)} items, expected {N_ITEMS[source]}")
        recs[k] = rs
    todo = [(k, i) for k in keys for i, r in enumerate(recs[k]) if (r["response"] or "").strip()]
    out = G.xverify([reference(recs[k][i]) for k, i in todo], cache_dir=S.DATA, token_budget=XV_TOKEN_BUDGET,
                    checkpoint=CKPT / f"{source}_{tag}.jsonl")
    got = {(k, i): o for (k, i), o in zip(todo, out)}
    for k in keys:
        marks, unparsed = [], []
        for i in range(len(recs[k])):
            o = got.get((k, i))
            marks.append("0" if o is None else "-" if o["verdict"] == -1 else str(o["verdict"]))
            if o is not None and o["verdict"] == -1:
                unparsed.append({"i": i, "raw": o["raw"]})
        path = verdict_path(source, k)
        d = json.loads(path.read_text(encoding="utf-8"))
        d["verdicts"]["xverify"], d["xverify_unparsed"] = "".join(marks), unparsed
        tmp = path.with_suffix(".part")
        tmp.write_text(json.dumps(d), encoding="utf-8")
        tmp.replace(path)


def main() -> None:
    import psutil
    import truststore
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    truststore.inject_into_ssl()
    CKPT.mkdir(parents=True, exist_ok=True)
    for source in sys.argv[1:] or list(SOURCES):
        keys = sample(source)
        t0, done = time.time(), 0
        for c in range(0, len(keys), CHUNK):
            chunk = [k for k in keys[c:c + CHUNK]
                     if "xverify" not in json.loads(verdict_path(source, k).read_text(encoding="utf-8"))["verdicts"]]
            if chunk:
                # checkpoint named after the exact models: a partly saved chunk restarts its rest under a new name
                grade_chunk(source, chunk, f"{c:03d}_{hashlib.sha1('|'.join(chunk).encode()).hexdigest()[:8]}")
                done += len(chunk)
                print(f"{source} {c + len(keys[c:c + CHUNK])}/{len(keys)} models, {(time.time() - t0) / done:.0f} s per model", flush=True)
        print(f"{source} finished {len(keys)}", flush=True)


if __name__ == "__main__":
    main()
