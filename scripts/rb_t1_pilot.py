"""T1 pilot: three graders on one OLL v2 MATH-Hard file (Qwen2.5-7B-Instruct, algebra_hard), in ONE process.

Graders: leaderboard 2024 per-item exact_match (as published), Math-Verify 0.9.0 (P14 wrapper), xVerify-0.5B-I.
Must reproduce the spike (accuracy 0.000 / 0.785 / 0.7752) in the clean venv, with no KMP_DUPLICATE_LIB_OK.
Deviation from xVerify defaults: greedy decoding for repeatability (upstream temperature 0.1).

Usage: python scripts/rb_t1_pilot.py
"""
import ast
import json
import os
import time
import urllib.request
from collections import Counter
from pathlib import Path

# ---- PATHS / CONFIG ----
DATA = Path(os.environ.get("REBUILD_DATA", "D:/data/rebuild"))  # HF cache for details files and model weights
OUT = Path(__file__).resolve().parents[1] / "results" / "rebuild" / "t1_pilot.json"
REPO = "open-llm-leaderboard/Qwen__Qwen2.5-7B-Instruct-details"
FILE = "Qwen__Qwen2.5-7B-Instruct/samples_leaderboard_math_algebra_hard_2024-09-19T16-21-01.446061.jsonl"
XV = "IAAR-Shanghai/xVerify-0.5B-I"
XV_PROMPTS = "https://raw.githubusercontent.com/IAAR-Shanghai/xVerify/3f50a37912992ab89c51bdc8a83a655c85714079/src/xVerify/prompts/"
BATCH, MAX_NEW = 16, 8
EXPECTED = {"harness": 0.0, "mathverify": 0.785, "xverify": 0.7752}  # spike/pilot_xverify.json


def literal_from_source(url: str, name: str):
    src = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-client"}), timeout=60).read().decode()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def load_items() -> list[dict]:
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(REPO, FILE, repo_type="dataset", cache_dir=DATA)
    items = []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        out = r["filtered_resps"][0] if isinstance(r["filtered_resps"], list) else r["filtered_resps"]
        items.append({"doc_id": r["doc_id"], "question": r["doc"].get("problem", ""), "output": out,
                      "answer": r["target"], "solution": r["doc"].get("solution") or ("$" + r["target"] + "$"),
                      "harness": int(r["exact_match"])})
    return items


def run_mathverify(items: list[dict]) -> float:
    from flipbudget.verifiers import mv
    t0 = time.time()
    for it in items:
        out = mv(it["output"], it["solution"])
        it["mathverify"] = -1 if out["timed_out"] else out["verdict"]
    return time.time() - t0


def run_xverify(items: list[dict]) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    template = literal_from_source(XV_PROMPTS + "base_template.py", "BASE_TEMPLATE")["xVerify-0.5B-I"]
    judge = literal_from_source(XV_PROMPTS + "judge_prompt.py", "PROMPT")
    tok = AutoTokenizer.from_pretrained(XV, cache_dir=DATA)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(XV, cache_dir=DATA, torch_dtype=torch.bfloat16).to("cuda").eval()
    torch.cuda.reset_peak_memory_stats()
    prompts = [template.format(query=judge.format(question=it["question"], output=it["output"], answer=it["answer"]))
               for it in items]
    t0, raw = time.time(), []
    for i in range(0, len(prompts), BATCH):
        enc = tok(prompts[i:i + BATCH], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        raw += tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
    torch.cuda.synchronize()
    secs = time.time() - t0
    for it, out in zip(items, raw):
        o = out.strip().lower()
        it["xverify_raw"] = out.strip()
        it["xverify"] = 0 if "incorrect" in o else (1 if "correct" in o else -1)
    return {"xverify_seconds": round(secs, 1), "xverify_items_per_sec": round(len(items) / secs, 2),
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__}


def main() -> None:
    assert "KMP_DUPLICATE_LIB_OK" not in os.environ, "T1 must run without the OpenMP workaround"
    import truststore
    truststore.inject_into_ssl()  # this machine's TLS chain fails with certifi's bundle (CERTIFICATE_VERIFY_FAILED)
    items = load_items()
    mv_secs = run_mathverify(items)  # sympy loaded first, then torch: the order that failed in the conda env
    xv = run_xverify(items)
    acc = {g: round(sum(it[g] == 1 for it in items) / len(items), 4) for g in ("harness", "mathverify", "xverify")}
    pat = Counter((it["harness"], it["mathverify"], it["xverify"]) for it in items)
    res = {"file": f"{REPO}/{FILE}", "n_items": len(items), "accuracy": acc,
           "reproduces_spike": all(abs(acc[g] - EXPECTED[g]) < 5e-4 for g in EXPECTED),
           "unparsed": {g: sum(it[g] == -1 for it in items) for g in ("mathverify", "xverify")},
           "patterns_harness_mv_xv": {str(k): v for k, v in sorted(pat.items(), key=lambda kv: -kv[1])},
           "mathverify_seconds": round(mv_secs, 1), **xv, "batch": BATCH,
           "decoding": f"greedy, max_new_tokens={MAX_NEW}", "xverify_prompts": XV_PROMPTS,
           "verdicts": [{k: it[k] for k in ("doc_id", "harness", "mathverify", "xverify", "xverify_raw")} for it in items]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "verdicts"}, indent=1))


if __name__ == "__main__":
    main()
