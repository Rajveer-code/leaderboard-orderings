"""Per-item model outputs from public leaderboards, normalised to one record shape.

Record: {"source", "model", "item_id", "question", "response", "gold", "native"} where `native` is the
verdict the source itself published (1/0; IFEval: strict prompt-level) and `extra` holds source-specific
fields. Downloads are cached under REBUILD_DATA (default D:/data/rebuild).

Sources: OLL v2 MATH-Hard and IFEval (HF jsonl), OLL v1 GSM8K 5-shot (HF parquet, fetched by direct URL
because its filenames contain '|'), HELM Lite GSM8K and MATH (public GCS bucket), IndiaFinBench
(local CSVs), VerifyBench (HF jsonl, human labels).
"""
import json
import os
import re
import urllib.parse
import urllib.request
from pathlib import Path

DATA = Path(os.environ.get("REBUILD_DATA", "D:/data/rebuild"))
# evaluation/results is the canonical copy; results/predictions in that repo is older and holds a superseded Gemma run
INDIAFINBENCH = Path(os.environ.get("INDIAFINBENCH_EVALUATION",  # a clone of its public repository beside this one
                                    Path(__file__).resolve().parents[3] / "IndiaFinBench" / "evaluation"))
HF = "https://huggingface.co/datasets/"
GCS_API = "https://storage.googleapis.com/storage/v1/b/crfm-helm-public/o?"
GCS = "https://storage.googleapis.com/crfm-helm-public/"
VERIFYBENCH_REV = "05017ea8e105ec161dd562108d1f24e000050bac"  # HF revision downloaded 2026-12-11
MATH_SUBJECTS = ["algebra", "counting_and_prob", "geometry", "intermediate_algebra", "num_theory", "prealgebra",
                 "precalculus"]
_TS = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}\.\d+)")


# ---------------------------------------------------------------- download helpers
def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "research-client"})
    if url.startswith("https://huggingface.co/"):  # OLL v2 details repos are gated: send the local HF login token
        from huggingface_hub import get_token
        if token := get_token():  # unredirected: urllib would otherwise forward it to the file CDN
            req.add_unredirected_header("Authorization", f"Bearer {token}")
    return urllib.request.urlopen(req, timeout=120).read()


FETCHED: list[Path] = []  # every file served by fetch(), cached or not (download-size accounting)


def fetch(url: str, rel: str) -> Path:
    """Download url once to DATA/rel; return the local path."""
    path = DATA / rel
    FETCHED.append(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".part")
        tmp.write_bytes(_get(url))
        tmp.replace(path)
    return path


def _cached_json(rel: str, build):
    path = DATA / rel
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(build()), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def _safe(name: str) -> str:
    return re.sub(r'[<>:"|?*=,]', "_", name)


def _latest(files: list[str], key: str) -> str | None:
    cand = [f for f in files if key in f]
    return max(cand, key=lambda f: _TS.search(f).group(1) if _TS.search(f) else "") if cand else None


def _repo_files(repo: str) -> list[str]:
    from huggingface_hub import HfApi
    return _cached_json(f"listings/{_safe(repo)}.json", lambda: HfApi().list_repo_files(repo, repo_type="dataset"))


# ---------------------------------------------------------------- OLL v2 (MATH-Hard, IFEval)
def oll_v2_repos() -> list[str]:
    from huggingface_hub import HfApi
    return _cached_json("listings/oll_v2_repos.json", lambda: sorted(
        d.id for d in HfApi().list_datasets(author="open-llm-leaderboard") if d.id.endswith("-details")))


def _jsonl(repo: str, fname: str) -> list[dict]:
    path = fetch(HF + repo + "/resolve/main/" + urllib.parse.quote(fname), f"oll_v2/{_safe(repo)}/{_safe(fname)}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]  # not splitlines(): JSON strings may hold U+2028


def oll_v2_mathhard(repo: str) -> list[dict]:
    files, model = _repo_files(repo), repo.split("/")[1].removesuffix("-details")
    out = []
    for subj in MATH_SUBJECTS:
        fname = _latest(files, f"samples_leaderboard_math_{subj}_hard_")
        if fname is None:
            raise FileNotFoundError(f"{repo}: no MATH-Hard {subj} file")
        for r in _jsonl(repo, fname):
            resp = r["filtered_resps"][0] if isinstance(r["filtered_resps"], list) else r["filtered_resps"]
            out.append({"source": "oll_v2_mathhard", "model": model, "item_id": f"{subj}/{r['doc_id']}",
                        "question": r["doc"].get("problem", ""), "response": resp, "gold": r["target"],
                        "native": int(r["exact_match"]),
                        "extra": {"solution": r["doc"].get("solution"), "file": fname}})
    return out


def oll_v2_ifeval(repo: str) -> list[dict]:
    files, model = _repo_files(repo), repo.split("/")[1].removesuffix("-details")
    fname = _latest(files, "samples_leaderboard_ifeval_")
    if fname is None:
        raise FileNotFoundError(f"{repo}: no IFEval file")
    out = []
    for r in _jsonl(repo, fname):
        resp = r["resps"][0][0] if isinstance(r["resps"][0], list) else r["resps"][0]
        out.append({"source": "oll_v2_ifeval", "model": model, "item_id": str(r["doc_id"]),
                    "question": r["doc"].get("prompt", ""), "response": resp, "gold": None,
                    "native": int(r["prompt_level_strict_acc"]),
                    "extra": {"prompt_level_loose": int(r["prompt_level_loose_acc"]),
                              "inst_level_strict": r["inst_level_strict_acc"],
                              "inst_level_loose": r["inst_level_loose_acc"], "file": fname}})
    return out


# ---------------------------------------------------------------- OLL v1 (GSM8K 5-shot)
def oll_v1_repos() -> list[str]:
    from huggingface_hub import HfApi
    return _cached_json("listings/oll_v1_repos.json", lambda: sorted(
        d.id for d in HfApi().list_datasets(author="open-llm-leaderboard-old") if d.id.split("/")[1].startswith("details_")))


def gsm8k_gold() -> dict:
    """GSM8K test question -> final numeric answer (text after '####')."""
    import pyarrow.parquet as pq
    path = fetch(HF + "openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet", "gsm8k/test.parquet")
    t = pq.read_table(path).to_pylist()
    return {r["question"]: r["answer"].split("####")[-1].strip().replace(",", "") for r in t}


def oll_v1_gsm8k(repo: str) -> list[dict]:
    import pyarrow.parquet as pq
    fname = _latest([f for f in _repo_files(repo) if f.endswith(".parquet")], "details_harness|gsm8k|5_")
    if fname is None:
        raise FileNotFoundError(f"{repo}: no GSM8K 5-shot parquet")
    path = fetch(HF + repo + "/resolve/main/" + urllib.parse.quote(fname), f"oll_v1/{_safe(repo)}/{_safe(fname)}")
    gold, model = gsm8k_gold(), repo.split("/")[1].removeprefix("details_")
    # two parquet layouts across harness versions: (example, metrics.acc) or (question, answer, acc)
    names = set(pq.read_schema(path).names)
    cols = [c for c in ("example", "question", "answer", "predictions", "metrics", "acc") if c in names]
    out = []
    for i, r in enumerate(pq.read_table(path, columns=cols).to_pylist()):
        q = r.get("question") or r["example"]
        g = gold.get(q) or (r["answer"].split("####")[-1].strip().replace(",", "") if r.get("answer") else None)
        acc = r["metrics"]["acc"] if "metrics" in r else r["acc"]
        out.append({"source": "oll_v1_gsm8k", "model": model, "item_id": str(i), "question": q,
                    "response": r["predictions"][0] if r["predictions"] else "", "gold": g,
                    "native": int(bool(acc)), "extra": {"file": fname, "layout": "metrics" if "metrics" in r else "acc"}})
    return out


# ---------------------------------------------------------------- published summary tables of both leaderboards
# v2: the last table before Hugging Face re-graded MATH with Math-Verify (scores change between 2025-02-12 and -14)
TABLES = {"oll_v2": ("open-llm-leaderboard/contents", "9e16a3296a", "MATH Lvl 5", "open-llm-leaderboard/{}-details"),
          "oll_v1_gsm8k": ("open-llm-leaderboard-old/contents", "791ca1c841030008c6c266562c2b88c9b7196550", "GSM8K", "open-llm-leaderboard-old/details_{}")}


def native_top_candidates(order: str, k: int = 20) -> list[str]:
    """Detail repos of the k models with the highest published score (a model listed twice counts once)."""
    repo, rev, col, pattern = TABLES[order]

    def build():
        import pyarrow.parquet as pq
        from huggingface_hub import HfApi
        info = HfApi().dataset_info(repo, revision=rev)
        fname = next(s.rfilename for s in info.siblings if s.rfilename.endswith(".parquet"))
        path = fetch(HF + f"{repo}/resolve/{info.sha}/{fname}", f"listings/{order}_table_{info.sha[:10]}.parquet")
        rows = pq.read_table(path, columns=["fullname", col]).to_pylist()
        best = {}
        for r in rows:
            best[r["fullname"]] = max(r[col], best.get(r["fullname"], -1.0))
        return [[pattern.format(m.replace("/", "__")), s] for m, s in sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))]
    return [r for r, _ in _cached_json(f"listings/{order}_native_ranking.json", build)[:k]]


# ---------------------------------------------------------------- HELM Lite (GSM8K, MATH)
def _gcs_prefixes(prefix: str) -> list[str]:
    out, token = [], None
    while True:
        q = {"prefix": prefix, "delimiter": "/"} | ({"pageToken": token} if token else {})
        d = json.loads(_get(GCS_API + urllib.parse.urlencode(q)))
        out += d.get("prefixes", [])
        token = d.get("nextPageToken")
        if not token:
            return out


def helm_runs() -> dict:
    """{model: {"version": latest release with a gsm run, "gsm": run dir, "math": [run dirs]}}."""
    def build():
        root = "lite/benchmark_output/runs/"
        versions = sorted((p for p in _gcs_prefixes(root) if re.search(r"/v\d+\.\d+\.\d+/$", p)),
                          key=lambda p: [int(x) for x in re.findall(r"\d+", p.split("/")[-2])])
        runs = {}
        for v in versions:  # later releases overwrite earlier ones
            math = _gcs_prefixes(v + "math:")
            for p in _gcs_prefixes(v + "gsm:"):
                m = re.search(r"model=([^,/]+)", p).group(1)
                runs[m] = {"version": v.rstrip("/").split("/")[-1], "gsm": p,
                           "math": [q for q in math if re.search(rf"model={re.escape(m)}[,/]", q)]}
        return runs
    return _cached_json("listings/helm_lite_runs.json", build)


def _helm_run(run: str, task: str, model: str, stat: str) -> list[dict]:
    rel = "helm/" + _safe(run.split("runs/")[1].rstrip("/"))
    url = GCS + urllib.parse.quote(run.rstrip("/"))
    preds = json.loads(fetch(url + "/display_predictions.json", rel + "/display_predictions.json").read_text(encoding="utf-8"))
    inst = {i["id"]: i for i in json.loads(fetch(url + "/instances.json", rel + "/instances.json").read_text(encoding="utf-8"))}
    tag = re.search(r"subject=(\w+)", run)
    return [{"source": f"helm_lite_{task}", "model": model,
             "item_id": (tag.group(1) + "/" if tag else "") + p["instance_id"],
             "question": inst[p["instance_id"]]["input"]["text"], "response": p["predicted_text"],
             "gold": next((r["output"]["text"] for r in inst[p["instance_id"]]["references"] if "correct" in r.get("tags", [])),
                          inst[p["instance_id"]]["references"][0]["output"]["text"]),
             "native": int(p["stats"][stat] >= 0.5), "extra": {"run": run}}
            for p in preds if p.get("train_trial_index", 0) == 0]


def helm_gsm(model: str) -> list[dict]:
    return _helm_run(helm_runs()[model]["gsm"], "gsm", model, "final_number_exact_match")


def helm_math(model: str) -> list[dict]:
    runs = helm_runs()[model]["math"]
    if not runs:
        raise FileNotFoundError(f"HELM {model}: no MATH runs")
    return [r for run in runs for r in _helm_run(run, "math", model, "math_equiv_chain_of_thought")]


# ---------------------------------------------------------------- IndiaFinBench (cloned repository)
def indiafinbench_models() -> list[str]:
    return sorted(p.stem.removesuffix("_results") for p in (INDIAFINBENCH / "results_judged_phi4").glob("*_results.csv"))


def indiafinbench(model: str) -> list[dict]:
    """extra["judge"]: verdict of the repo's LLM judge (phi4-mini). It did not judge the 62 contradiction-detection
    items (closed labels), so those carry the recorded score, as in that repo's own comparison."""
    import csv

    def read(folder):
        with open(INDIAFINBENCH / folder / f"{model}_results.csv", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    judged = {r["id"]: r for r in read("results_judged_phi4")}
    rows = read("results")
    for r in rows:
        j = judged.get(r["id"])
        if (j is None) != (r["task_type"] == "contradiction_detection") or (j and (j["prediction"], j["strict_correct"]) != (r["prediction"], r["correct"])):
            raise ValueError(f"IndiaFinBench {model} {r['id']}: judged file does not match the recorded answer")
    return [{"source": "indiafinbench", "model": model, "item_id": r["id"], "question": r["question"],
                 "response": r["prediction"], "gold": r["ref_answer"], "native": int(r["correct"]),
                 "extra": {"task_type": r["task_type"], "difficulty": r["difficulty"],
                       "judge": int(judged[r["id"]]["judge_verdict"]) if r["id"] in judged else int(r["correct"])}} for r in rows]


# ---------------------------------------------------------------- VerifyBench (human labels)
def verifybench(split: str = "verify_bench") -> list[dict]:
    """split: verify_bench (2,000 items) or verify_bench_hard (1,000). `native` = human gold_correct."""
    path = fetch(HF + f"ZJU-REAL/VerifyBench/resolve/{VERIFYBENCH_REV}/{split}.jsonl", f"verifybench/{split}.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]  # not splitlines(): JSON strings may hold U+2028
    return [{"source": split, "model": r["completion_model"], "item_id": f"{r['question_id']}/{r['completion_id']}",
             "question": r["question"], "response": r["completion"], "gold": r["answer"], "native": int(r["gold_correct"]),
             "extra": {"answer_type": r["answer_type"], "answer_subtype": r.get("answer_subtype"),
                       "data_source": r.get("source")}} for r in rows]


REQUIRED = ("source", "model", "item_id", "question", "response", "gold", "native", "extra")
