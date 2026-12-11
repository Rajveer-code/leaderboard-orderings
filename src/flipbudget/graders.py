"""Graders behind one interface: grade(record, name) -> 1 correct, 0 incorrect, -1 no verdict.

Records come from flipbudget.sources. Rule-based graders run per item on CPU; xVerify runs in
batches on the GPU (xverify()). Math graders reuse the frozen P14 verifiers (verifiers.py).

  native       the verdict the source published (OLL 2024 exact_match, HELM stat, IndiaFinBench, VerifyBench human)
  em_2024      lm-eval 2024 Minerva extraction + is_equiv (MATH-Hard; recorded leaderboard scorer)
  boxed        last \\boxed{} + normalise + is_equiv (P14's boxed verifier, sympy semantics)
  mathverify   Math-Verify 0.9.0 (parse response, parse solution as LaTeX, verify)
  gsm_strict   the Open LLM Leaderboard v1 GSM8K scorer: lighteval quasi_exact_match_gsm8k, i.e. the first number
               after '####', commas removed, equal as a string (first public lighteval commit e469d7e278; the
               recorded commit b35d4d8457 is not public)
  gsm_flexible lm-eval GSM8K "flexible-extract": the last number in the response
  ifeval_loose IFEval prompt-level loose accuracy (native is strict)
"""
from __future__ import annotations

import ast
import functools
import json
import re
import subprocess
import time
import urllib.request
from pathlib import Path

from . import verifiers as V

XV_MODEL = "IAAR-Shanghai/xVerify-0.5B-I"
XV_PROMPTS = ("https://raw.githubusercontent.com/IAAR-Shanghai/xVerify/"
              "3f50a37912992ab89c51bdc8a83a655c85714079/src/xVerify/prompts/")
_GSM_STRICT = re.compile(r"#### (\-?[0-9\.\,]+)")
_GSM_FLEX = re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)")
_NUM = re.compile(r"-?\d[\d,]*\.?\d*")
GSM_SOURCES = {"oll_v1_gsm8k", "helm_lite_gsm"}


def _norm_num(s: str) -> str:
    """lm-eval GSM8K regexes_to_ignore: ',', '$', trailing '.'."""
    return re.sub(r"\.$", "", s.replace(",", "").replace("$", "").strip())


def gold_number(gold: str) -> str:
    """GSM8K gold as a bare number: text after '####', else the last number (HELM references)."""
    if "####" in gold:
        return _norm_num(gold.split("####")[-1])
    nums = _NUM.findall(gold)
    return _norm_num(nums[-1]) if nums else gold.strip()


def final_answer(gold: str) -> str:
    """The reference answer itself: VerifyBench golds are often whole worked solutions that end in
    \\boxed{answer}; every other gold is returned unchanged. Same extraction as lm-eval uses on MATH."""
    m = V.utils("head")
    boxed = m.last_boxed_only_string(gold)
    answer = m.remove_boxed(boxed) if boxed and boxed.startswith("\\boxed") else ""
    return answer if answer.strip() else gold


def solution(rec: dict) -> str:
    """Reference for Math-Verify: the full LaTeX solution when the source has one, else the gold, put
    between dollar signs unless it already marks its own math."""
    sol = (rec.get("extra") or {}).get("solution")
    if sol:
        return sol
    gold = gold_number(rec["gold"]) if rec["source"] in GSM_SOURCES else rec["gold"]
    return gold if any(x in gold for x in ("\\boxed", "$", "\\(", "\\[")) else f"${gold}$"


def _lighteval_gsm8k(text: str) -> str:
    """lighteval gsm8k_normalizer after strip_strings."""
    m = _GSM_STRICT.search(text.strip())
    return m.group(1).strip().replace(",", "") if m else "[invalid]"


def _gsm_strict(rec: dict) -> int:
    return int(bool(rec["response"]) and _lighteval_gsm8k(rec["response"]) == gold_number(rec["gold"]))  # gold: stored bare


def _gsm_flexible(rec: dict) -> int:
    m = _GSM_FLEX.findall(rec["response"])
    return int(bool(m) and _norm_num(next(x for x in m[-1] if x)) == gold_number(final_answer(rec["gold"])))


def _mathverify(rec: dict) -> int:
    out = V.mv(rec["response"], solution(rec))
    return -1 if out["timed_out"] else out["verdict"]


GRADERS = {
    "native": lambda r: r["native"],
    "em_2024": lambda r: V.em_recorded(r["response"], final_answer(r["gold"]))["verdict"],
    "em_v2": lambda r: V.em_v2(r["response"], final_answer(r["gold"]))["verdict"],
    "boxed": lambda r: V.sb(r["response"], final_answer(r["gold"]))["verdict"],
    "mathverify": _mathverify,
    "gsm_strict": _gsm_strict,
    "gsm_flexible": _gsm_flexible,
    "ifeval_loose": lambda r: r["extra"]["prompt_level_loose"],
}


def grade(rec: dict, name: str) -> int:
    return GRADERS[name](rec)


# ---------------------------------------------------------------- xVerify (GPU, batched)
@functools.lru_cache(maxsize=None)  # one fetch per file per process
def _literal(url: str, name: str):
    src = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-client"}), timeout=60).read().decode()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def xverify_prompts(records: list[dict]) -> list[str]:
    template = _literal(XV_PROMPTS + "base_template.py", "BASE_TEMPLATE")[XV_MODEL.split("/")[1]]
    judge = _literal(XV_PROMPTS + "judge_prompt.py", "PROMPT")
    return [template.format(query=judge.format(question=r["question"], output=r["response"], answer=r["gold"]))
            for r in records]


def parse_xverify(text: str) -> int:
    o = text.strip().lower()
    return 0 if "incorrect" in o else (1 if "correct" in o else -1)


def _batches(lengths: list[int], batch: int, token_budget: int | None) -> list[list[int]]:
    """Index batches. No budget: fixed size in input order (T1 pilot parity). With a budget: sorted by
    length, each batch's padded size (n * longest) kept under the budget; a longer prompt runs alone."""
    idx = list(range(len(lengths)))
    if token_budget is None:
        return [idx[i:i + batch] for i in range(0, len(idx), batch)]
    out, cur = [], []
    for i in sorted(idx, key=lambda i: lengths[i]):
        if cur and ((len(cur) + 1) * lengths[i] > token_budget or len(cur) == batch):
            out.append(cur)
            cur = []
        cur.append(i)
    return out + ([cur] if cur else [])


def _free_commit_gb() -> float:
    """Windows commit headroom (RAM + pagefile). Allocations fail when this runs out, not when RAM does."""
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total_phys", "avail_phys", "total_commit", "avail_commit",
                                              "total_virtual", "avail_virtual", "avail_extended")]
    st = Status(length=ctypes.sizeof(Status))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return st.avail_commit / 2**30


def wait_until_safe(min_ram_gb: float = 0.6, min_commit_gb: float = 6.0, max_temp_c: int = 82,
                     patience_s: int = 300) -> None:
    """Pause while the machine is short of memory or the GPU is hot; give up cleanly after patience_s.
    ponytail: Windows only, like the rest of this GPU pass; needs a /proc/meminfo branch on Linux."""
    import ctypes

    import psutil
    t0 = time.time()
    while True:
        # give back this process's start-up pages (libraries, tokeniser); only touches our own process
        ctypes.windll.psapi.EmptyWorkingSet(ctypes.c_void_p(-1))
        ram, commit = psutil.virtual_memory().available / 2**30, _free_commit_gb()
        temp = int(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                                  capture_output=True, text=True, timeout=30, check=True).stdout.split()[0])
        if ram >= min_ram_gb and commit >= min_commit_gb and temp <= max_temp_c:
            return
        if time.time() - t0 > patience_s:
            raise RuntimeError(f"stopped to protect the machine: free RAM {ram:.1f} GB, "
                               f"free commit {commit:.1f} GB, GPU {temp} C")
        time.sleep(10)


def xverify(records: list[dict], batch: int = 16, max_new_tokens: int = 8, cache_dir=None,
            token_budget: int | None = None, checkpoint: Path | None = None, vram_fraction: float = 0.6) -> list[dict]:
    """Greedy decoding (upstream default is temperature 0.1); [{"verdict", "raw", "prompt_tokens"}] in input order.

    Memory: without padding, transformers passes enable_gqa=True to SDPA, which only the flash kernel
    supports; Windows builds of torch lack it and fall back to the math kernel, which allocates
    heads * 4 * L^2 bytes (23.5 GiB at 21,238 tokens). Repeating the key/value heads instead lets the
    memory-efficient kernel run, and sdpa_kernel() makes any other fallback an error, not an allocation.
    vram_fraction caps this process so it never spills into shared system memory. With a checkpoint
    file, finished batches are kept and an interrupted run resumes."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from transformers.integrations import sdpa_attention
    sdpa_attention.use_gqa_in_sdpa = lambda attention_mask, key: False
    torch.cuda.set_per_process_memory_fraction(vram_fraction)
    tok = AutoTokenizer.from_pretrained(XV_MODEL, cache_dir=cache_dir)
    tok.padding_side = "left"
    prompts = xverify_prompts(records)
    lengths = [len(tok(p).input_ids) for p in prompts]
    done = {}
    if checkpoint and checkpoint.exists():
        rows = [json.loads(line) for line in checkpoint.read_text(encoding="utf-8").splitlines()]
        done = {r["i"]: r["raw"] for r in rows if lengths[r["i"]] == r["prompt_tokens"]}
    todo = [b for b in _batches(lengths, batch, token_budget) if any(i not in done for i in b)]
    if todo:
        wait_until_safe()
        model = AutoModelForCausalLM.from_pretrained(XV_MODEL, cache_dir=cache_dir, dtype=torch.bfloat16,
                                                     device_map={"": 0}).eval()  # straight to the GPU, not via RAM
    for n, b in enumerate(todo):
        if n % 10 == 0:
            wait_until_safe()
        enc = tok([prompts[i] for i in b], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad(), sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        texts = tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        done.update(zip(b, texts))
        if checkpoint:
            with open(checkpoint, "a", encoding="utf-8") as f:
                f.writelines(json.dumps({"i": i, "raw": t, "prompt_tokens": lengths[i]}) + "\n" for i, t in zip(b, texts))
    return [{"verdict": parse_xverify(done[i]), "raw": done[i].strip(), "prompt_tokens": lengths[i]}
            for i in range(len(records))]
