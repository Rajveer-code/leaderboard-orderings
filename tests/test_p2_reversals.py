import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rb_p2_reversals as P  # noqa: E402
from flipbudget import sources as S  # noqa: E402


def test_compare_matches_a_direct_count_and_flags_only_clear_reversals():
    rng = np.random.default_rng(0)
    a, b = ((rng.random((14, 60)) < rng.uniform(0.2, 0.8, (14, 1))).astype(np.uint8) for _ in range(2))
    sa, sb = a.sum(1).astype(int), b.sum(1).astype(int)
    products = [(sa[i] - sa[j]) * (sb[i] - sb[j]) for i, j in combinations(range(14), 2)]
    r = P.compare(a, b, np.random.default_rng(1))
    assert r["reversed_pairs"] == sum(p < 0 for p in products) and r["untied_pairs"] == sum(p != 0 for p in products)
    assert r["reversed_share_ci95"][0] <= r["reversed_share"] <= r["reversed_share_ci95"][1]
    # two models, 0.9 vs 0.1 under one grader and 0.1 vs 0.9 under the other: clear, and Gamma is 81
    x = np.array([[1] * 900 + [0] * 100, [1] * 100 + [0] * 900], np.uint8)
    r = P.compare(x, x[::-1], np.random.default_rng(1))
    assert r["beyond_noise_pairs"] == 1 and abs(r["label_free_gamma_beyond_noise"]["50"] - 81) < 1e-6


def test_same_grader_never_reverses():
    x = (np.random.default_rng(2).random((10, 50)) < 0.5).astype(np.uint8)
    r = P.compare(x, x, np.random.default_rng(3))
    assert r["reversed_pairs"] == 0 and r["label_free_gamma_beyond_noise"] is None


@pytest.mark.skipif(not S.INDIAFINBENCH.exists(), reason="IndiaFinBench repo not on this machine")
def test_indiafinbench_totals_match_that_repos_published_table():
    published = json.loads((S.INDIAFINBENCH / "regime_three_way.json").read_text(encoding="utf-8"))["per_model"].values()
    assert {v["key"] for v in published} == set(S.indiafinbench_models())
    for v in published:
        recs = S.indiafinbench(v["key"])
        assert len(recs) == 406
        assert (sum(r["native"] for r in recs), sum(r["extra"]["judge"] for r in recs)) == (v["strict_406"], v["judge_only_406"]), v["key"]


def test_jsonl_keeps_unicode_line_separators(tmp_path, monkeypatch):
    """Two OLL v2 files hold a raw U+2028 inside a JSON string; splitting there broke the record."""
    from flipbudget import sources as S
    monkeypatch.setattr(S, "fetch", lambda url, rel: tmp_path / "f.jsonl")
    (tmp_path / "f.jsonl").write_text('{"a": "x\u2028y"}\n{"a": "z"}\n', encoding="utf-8")
    assert S._jsonl("repo", "f.jsonl") == [{"a": "x\u2028y"}, {"a": "z"}]


def test_xverify_sample_is_the_first_90_random_models(tmp_path, monkeypatch):
    """Plan section 4: xVerify's random part is the first 90 models with verdict files; excluded ones are skipped."""
    keys = [f"org/m{i:03d}" for i in range(100)]
    monkeypatch.setattr(P, "jobs", lambda order: [(k, None) for k in keys])
    monkeypatch.setattr(S, "DATA", tmp_path)
    (tmp_path / "verdicts" / "oll_v1_gsm8k").mkdir(parents=True)
    (tmp_path / "verdicts" / "excluded_oll_v1_gsm8k.jsonl").write_text(json.dumps({"source": "oll_v1_gsm8k", "key": keys[3]}) + "\n", encoding="utf-8")
    for i, k in enumerate(keys):
        if i != 3:
            v = {g: "10" for g in P.GRADERS["oll_v1_gsm8k"]} | ({"xverify": "1-"} if i < 95 else {})
            (tmp_path / "verdicts" / "oll_v1_gsm8k" / (S._safe(k.replace("/", "__")) + ".json")).write_text(json.dumps({"verdicts": v}), encoding="utf-8")
    models, acc, counts = P.load_source("oll_v1_gsm8k", xverify=True)
    assert models == [k for k in keys[:91] if k != keys[3]] and acc["xverify"].sum() == 90 and counts["timeouts"]["xverify"] == 90
    assert len(P.load_source("oll_v1_gsm8k")[0]) == 99
