"""Amendment A11, step 1: the proxy reader's verdicts on P14's whole MATH-Hard audit frame.

Frame: the 35,613 responses of 27 models from which P14 drew its 400 labels, each with its design cell, rebuilt
with P14's own frame script (knowledgeshift scripts/62_mathhard_frame.py). The rebuilt counts must equal
results/analysis/mathhard_frame.json in every cell. xVerify grades every frame response as in A10: the response P14
labelled, the question and the reference final answer. Empty responses are rejected without being sent; unparsed
outputs count as rejected and are listed. One checkpoint per model, so a stopped run resumes.

Run: python scripts/rb_a11_reader.py      Out: DATA/a11_frame.json (frame), DATA/a11_reader.json (verdicts)
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import functools  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import types  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import transformers  # noqa: E402,F401  before flipbudget.verifiers installs its stub 'datasets' module
from fb_census_k3 import load_rows  # noqa: E402
from rb_t4_verifybench_errors import XV_TOKEN_BUDGET  # noqa: E402

from flipbudget import graders as G  # noqa: E402
from flipbudget import sources as S  # noqa: E402

# ---- CONFIG ----
ROOT = Path(__file__).resolve().parents[1]
KS = ROOT.parent / "knowledgeshift"  # P14's original repository, where the audit frame was built
FRAME_JSON = ROOT / "results" / "analysis" / "mathhard_frame.json"
FRAME, OUT = S.DATA / "a11_frame.json", S.DATA / "a11_reader.json"
CKPT = S.DATA / "xverify_ckpt"
# The CUDA context of this process commits about 5.7 GB, which left 2.2 GB free here, under rb_t8_xverify's 3 GB
# floor. The pagefile is system-managed (it grows before commit runs out), so 1.5 GB is still a safe floor; the
# free-RAM and GPU-temperature limits are unchanged.
G.wait_until_safe = functools.partial(G.wait_until_safe, min_commit_gb=1.5)


def cell(r: dict) -> tuple[str, str]:
    return r["stratum"], f'{r["subject"]}|q{r["length_quartile"]}'


def frame() -> list[dict]:
    """[{model, item_id, stratum, subject, length_quartile}], cached; built once with P14's own script."""
    if FRAME.exists():
        return json.loads(FRAME.read_text(encoding="utf-8"))
    sys.path.insert(0, str(KS))
    sys.modules.setdefault("dotenv", types.SimpleNamespace(load_dotenv=lambda *a, **k: None))  # its .env holds no frame input
    spec = importlib.util.spec_from_file_location("ks62", KS / "scripts" / "62_mathhard_frame.py")
    f62 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(f62)
    l1 = f62.load_l1()
    pop = f62.build_population(l1, l1.load_math_utils(f62.DEFAULT_HARNESS))
    f62.assign_quartiles(pop)
    want = {(s, c): n for s, t in json.loads(FRAME_JSON.read_text(encoding="utf-8"))["targets_by_stratum"].items()
            for c, n in t["population_by_cell"].items()}
    if Counter(cell(r) for r in pop) != Counter(want) or len(pop) != sum(want.values()):
        raise ValueError("rebuilt frame differs from mathhard_frame.json")
    rows = [{k: r[k] for k in ("model", "item_id", "stratum", "subject", "length_quartile")} for r in pop]
    FRAME.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def main() -> None:
    import psutil
    import truststore
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    truststore.inject_into_ssl()
    fr = frame()
    models = sorted({r["model"] for r in fr})
    out = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    for n, m in enumerate(models):
        if m in out:
            continue
        ids = [r["item_id"] for r in fr if r["model"] == m]
        rows, _ = load_rows([m])
        by = {r["item_id"]: r for r in rows}
        recs = [{"question": by[i]["problem"] or "", "response": by[i]["response"] or "",
                 "gold": G.final_answer(by[i]["gold"])} for i in ids]
        todo = [k for k, r in enumerate(recs) if r["response"].strip()]
        got = dict(zip(todo, G.xverify([recs[k] for k in todo], cache_dir=S.DATA, token_budget=XV_TOKEN_BUDGET,
                                       checkpoint=CKPT / f"a11_{n:02d}.jsonl")))
        out[m] = {"item_ids": ids, "xverify": "".join(str(int(k in got and got[k]["verdict"] == 1)) for k in range(len(ids))),
                  "empty": len(ids) - len(todo),
                  "unparsed": [{"item_id": ids[k], "raw": o["raw"]} for k, o in got.items() if o["verdict"] == -1]}
        tmp = OUT.with_suffix(".part")
        tmp.write_text(json.dumps(out), encoding="utf-8")
        tmp.replace(OUT)
        print(f"{n + 1}/{len(models)} {m}: {len(ids)} responses, accepted {out[m]['xverify'].count('1')}, "
              f"empty {out[m]['empty']}, unparsed {len(out[m]['unparsed'])}", flush=True)


if __name__ == "__main__":
    main()
