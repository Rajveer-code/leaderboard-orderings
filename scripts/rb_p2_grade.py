"""P2/P3 input: rule-based verdicts for every model of the leaderboard sources (ANALYSIS_PLAN_REBUILD.md, section 4).

Open LLM Leaderboard models run in one seeded random order, so any prefix is a simple random sample. One small
file per model in DATA/verdicts/<source>/ (a string of 0/1/- per grader, '-' = timeout), so a stopped run resumes.

Run: python scripts/rb_p2_grade.py <source> <how many models of the order>
     python scripts/rb_p2_grade.py <source> 20 top     the 20 models with the highest published score
     sources: oll_v2 (MATH-Hard and IFEval), oll_v1_gsm8k, helm. IndiaFinBench ships both its scores.
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # else each spawned worker commits ~1.3 GB of OpenBLAS buffers
import json  # noqa: E402
import random  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
from concurrent.futures import TimeoutError as FutureTimeout  # noqa: E402

import psutil  # noqa: E402
from pebble import ProcessExpired, ProcessPool  # noqa: E402
from pebble.common.types import CONSTS  # noqa: E402

from flipbudget import graders as G  # noqa: E402
from flipbudget import sources as S  # noqa: E402

# ---- CONFIG ----
SEED, WORKERS, CHUNK, CHUNK_TIMEOUT_S, ITEM_TIMEOUT_S = 20261211, 2, 60, 120, 30
WORKER_MAX_GB = 1.5
GRADERS = {"oll_v2_mathhard": ["native", "em_2024", "em_v2", "boxed", "mathverify"], "oll_v2_ifeval": ["native", "ifeval_loose"],
           "oll_v1_gsm8k": ["native", "gsm_strict", "gsm_flexible", "mathverify"],
           "helm_lite_gsm": ["native", "gsm_flexible", "mathverify"], "helm_lite_math": ["native", "boxed", "mathverify"]}
INSTANT = {"native", "ifeval_loose", "gsm_strict", "gsm_flexible"}  # no symbolic maths: graded in this process
N_ITEMS = {"oll_v2_mathhard": 1324, "oll_v2_ifeval": 541, "oll_v1_gsm8k": 1319, "helm_lite_gsm": 1000, "helm_lite_math": 437}
XV_RANDOM_N = 90  # plan section 4: xVerify grades the first 90 random-order models with verdict files (all of HELM)


CONSTS.term_timeout = 60  # pebble allows 3 s; with little free memory Windows can need longer to end a killed worker


def _end_run(args) -> None:
    """threading.excepthook: a crashed pool thread leaves every pending result waiting forever, so end the run.
    Finished models are on disk; running the same command again resumes."""
    threading.__excepthook__(args)
    try:
        for p in psutil.Process().children(recursive=True):
            p.kill()
    finally:
        os._exit(1)


def _cap_worker_memory() -> None:
    """Some answers make sympy write out an astronomically large number (seen: x^(3^100), 8.5 GB in 2.5 minutes).
    End a worker that passes the cap; its items are then graded one by one and the one at fault gets no verdict,
    like a timeout. Reaching the cap takes longer than the graders' own 5 s deadline."""
    while True:
        for p in psutil.Process().children():
            try:
                if p.memory_info().private > WORKER_MAX_GB * 2**30:
                    p.kill()
            except psutil.Error:  # it ended by itself
                pass
        time.sleep(1)


def _cache_repeated_work() -> None:
    """In each worker: every model answers the same items, so remember parsed references and answer comparisons.
    Wraps the frozen verifiers from outside; their code and verdicts are unchanged."""
    import functools

    import math_verify

    from flipbudget import verifiers as V
    V._timed_is_equiv = functools.lru_cache(maxsize=200_000)(V._timed_is_equiv)
    parse, gold = math_verify.parse, {}

    def cached_parse(text, *args, **kwargs):
        if "extraction_config" not in kwargs:  # a response: seen once
            return parse(text, *args, **kwargs)
        if text not in gold:
            gold[text] = parse(text, *args, **kwargs)
        return gold[text]
    math_verify.parse = cached_parse


def _grade_chunk(recs: list[dict], name: str) -> list[int]:
    return [G.grade(r, name) for r in recs]


def grade_all(recs: list[dict], name: str, pool) -> str:
    if name in INSTANT:
        return "".join(map(str, _grade_chunk(recs, name)))
    slim = [{k: r[k] for k in ("source", "response", "gold", "extra")} for r in recs]
    todo = [i for i, r in enumerate(slim) if (r["response"] or "").strip()]  # an empty response is wrong
    out = ["0"] * len(recs)

    def submit(groups, timeout):
        futs = [(g, pool.schedule(_grade_chunk, args=([slim[i] for i in g], name), timeout=timeout)) for g in groups]
        late = []
        for g, f in futs:
            try:
                for i, v in zip(g, f.result()):
                    out[i] = "-" if v == -1 else str(v)
            except (FutureTimeout, ProcessExpired):  # too slow, or ended by the memory cap
                late.append(g)
        return late

    for group in submit([todo[k:k + CHUNK] for k in range(0, len(todo), CHUNK)], CHUNK_TIMEOUT_S):
        for (i,) in submit([[i] for i in group], ITEM_TIMEOUT_S):
            out[i] = "-"
    return "".join(out)


def save(source: str, key: str, recs: list[dict], pool) -> None:
    path = S.DATA / "verdicts" / source / (S._safe(key.replace("/", "__")) + ".json")
    if path.exists():
        return
    if len(recs) != N_ITEMS[source] or len({r["item_id"] for r in recs}) != N_ITEMS[source]:
        raise ValueError(f"{source}: {len(recs)} items, expected {N_ITEMS[source]}")
    recs = sorted(recs, key=lambda r: r["item_id"])
    items = S.DATA / "verdicts" / f"items_{source}.json"
    ids = [r["item_id"] for r in recs]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not items.exists():
        items.write_text(json.dumps({"item_id": ids, "gold": [r["gold"] for r in recs]}), encoding="utf-8")
    elif json.loads(items.read_text(encoding="utf-8"))["item_id"] != ids:
        raise ValueError(f"{source}: item ids differ from the first model's")
    stamp = S._TS.search(recs[0]["extra"].get("file") or "")
    out = {"model": recs[0]["model"], "key": key, "run": stamp and stamp.group(1), "empty": sum(not (r["response"] or "").strip() for r in recs),
           "verdicts": {g: grade_all(recs, g, pool) for g in GRADERS[source]}}
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(out), encoding="utf-8")
    tmp.replace(path)


def jobs(source: str, top: bool = False) -> list[tuple[str, list]]:
    """(key, [(source name, loader)]) in processing order; with top, the highest published scores first."""
    if source == "helm":
        return [(m, [("helm_lite_gsm", lambda m=m: S.helm_gsm(m)), ("helm_lite_math", lambda m=m: S.helm_math(m))])
                for m in sorted(S.helm_runs())]
    repos = list(S.oll_v2_repos() if source == "oll_v2" else S.oll_v1_repos())
    random.Random(SEED).shuffle(repos)
    if top:
        repos = S.native_top_candidates(source)
    if source == "oll_v2":
        return [(r, [("oll_v2_mathhard", lambda r=r: S.oll_v2_mathhard(r)), ("oll_v2_ifeval", lambda r=r: S.oll_v2_ifeval(r))]) for r in repos]
    return [(r, [("oll_v1_gsm8k", lambda r=r: S.oll_v1_gsm8k(r))]) for r in repos]


def main() -> None:
    import truststore
    threading.excepthook = _end_run
    threading.Thread(target=_cap_worker_memory, daemon=True).start()
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    truststore.inject_into_ssl()
    source, target = sys.argv[1], int(sys.argv[2])
    log = S.DATA / "verdicts" / f"excluded_{source}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    skipped = {(d["key"], d["source"]) for d in map(json.loads, log.read_text(encoding="utf-8").splitlines())} if log.exists() else set()
    t0, done = time.time(), 0
    with ProcessPool(max_workers=WORKERS, max_tasks=3000, initializer=_cache_repeated_work) as pool:  # restart now and then: sympy caches grow
        for n, (key, parts) in enumerate(jobs(source, top="top" in sys.argv[3:])[:target]):
            for name, loader in parts:
                path = S.DATA / "verdicts" / name / (S._safe(key.replace("/", "__")) + ".json")
                if path.exists() or (key, name) in skipped:
                    continue
                G.wait_until_safe(patience_s=3600)
                try:
                    save(name, key, loader(), pool)
                    done += 1
                except (FileNotFoundError, ValueError) as e:
                    # plan section 4: missing or incomplete data. Anything else (a bug, the network) must stop the run
                    with open(log, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"key": key, "source": name, "reason": f"{type(e).__name__}: {str(e)[:160]}"}) + "\n")
            if done and n % 10 == 9:
                print(f"{source} {n + 1}/{target} models, {done} files this run, {(time.time() - t0) / done:.1f} s per file", flush=True)
    print(f"{source} finished {target}")


if __name__ == "__main__":
    main()
