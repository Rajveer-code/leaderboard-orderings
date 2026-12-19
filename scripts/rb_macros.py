"""Every number the rebuild paper states, as a LaTeX macro, and a claim ledger naming each macro's source.

Values are read from results/rebuild/*.json, plus the audit's labeller agreement (results/flipbudget); nothing is
typed by hand. Shares are printed as percentages with
one decimal, p-values with three, Gamma with two. Macro names use letters only (LaTeX rule): sources, graders and
P5 settings are spelled out (see CODES).

Run: python scripts/rb_macros.py      Out: manuscript/rebuild/macros.tex, CLAIM_LEDGER_REBUILD.md
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "rebuild"
OUT, LEDGER = ROOT / "manuscript" / "rebuild" / "macros.tex", ROOT / "CLAIM_LEDGER_REBUILD.md"
CODES = {"oll_v2_mathhard": "MH", "oll_v2_ifeval": "IF", "oll_v1_gsm8k": "GSM", "helm_lite_gsm": "HG",
         "helm_lite_math": "HM", "indiafinbench": "IFB", "native": "Nat", "em_2024": "EmOne", "em_v2": "EmTwo",
         "boxed": "Box", "mathverify": "MV", "xverify": "XV", "gsm_strict": "Strict", "gsm_flexible": "Flex",
         "ifeval_loose": "Loose", "judge": "Judge", 5: "Five", 10: "Ten", 15: "Fifteen", 20: "Twenty", 22: "TwentyTwo",
         40: "Forty", "all": "All"}
_files: dict = {}
ROWS: list[tuple[str, str, str]] = []


def J(name: str):
    if name not in _files:
        _files[name] = json.loads((RES / f"{name}.json").read_text(encoding="utf-8"))
    return _files[name]


def get(name: str, path: str):
    """Value at a '/'-separated path; a key may itself contain '/' (P1 tests, P3 sources), so the longest
    matching key is taken at each level."""
    x, parts = J(name), path.split("/")
    while parts:
        if isinstance(x, list):
            x, parts = x[int(parts[0])], parts[1:]
            continue
        n = next(n for n in range(len(parts), 0, -1) if "/".join(parts[:n]) in x)
        x, parts = x["/".join(parts[:n])], parts[n:]
    return x


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def num(x):
    return f"{int(x):,}".replace(",", "{,}")


def dec(d):
    return lambda x: f"{x:.{d}f}"


def pval(x):
    """Relation included, so the text writes $p\\Macro$: p<0.001 or p=0.254."""
    return "\\ensuremath{<0.001}" if x < 0.001 else f"\\ensuremath{{={x:.3f}}}"


def add(macro: str, name: str, path: str, fmt=str) -> None:
    if not macro.isalpha():
        raise ValueError(f"macro name must be letters only: {macro}")
    if any(m == macro for m, _, _ in ROWS):
        raise ValueError(f"duplicate macro {macro}")
    ROWS.append((macro, fmt(get(name, path)), f"`{name}.json`: `{path}`"))


def p2() -> None:
    for src, v in J("p2_reversals").items():
        if not isinstance(v, dict) or "comparisons" not in v:
            continue
        s = CODES[src]
        add(f"Models{s}", "p2_reversals", f"{src}/models", num)
        add(f"Excluded{s}", "p2_reversals", f"{src}/excluded", num)
        add(f"Items{s}", "p2_reversals", f"{src}/items", num)
        blocks = [("", "comparisons")] + ([("XVS", "xverify_sample/comparisons")] if "xverify_sample" in v else [])
        if "xverify_sample" in v:
            add(f"XVSModels{s}", "p2_reversals", f"{src}/xverify_sample/models", num)
        for tag, key in blocks:
            for pair, c in get("p2_reversals", f"{src}/{key}").items():
                a, b = pair.split(" vs ")
                m, base = f"{tag}{s}{CODES[a]}{CODES[b]}", f"{src}/{key}/{pair}"
                add(f"Untied{m}", "p2_reversals", f"{base}/untied_pairs", num)
                add(f"Rev{m}", "p2_reversals", f"{base}/reversed_share", pct)
                add(f"RevLo{m}", "p2_reversals", f"{base}/reversed_share_ci95/0", pct)
                add(f"RevHi{m}", "p2_reversals", f"{base}/reversed_share_ci95/1", pct)
                add(f"Beyond{m}", "p2_reversals", f"{base}/beyond_noise_share", lambda x: pct(x, 2))
                add(f"BeyondLo{m}", "p2_reversals", f"{base}/beyond_noise_share_ci95/0", lambda x: pct(x, 2))
                add(f"BeyondHi{m}", "p2_reversals", f"{base}/beyond_noise_share_ci95/1", lambda x: pct(x, 2))
                if c.get("label_free_gamma_beyond_noise"):
                    add(f"GammaMed{m}", "p2_reversals", f"{base}/label_free_gamma_beyond_noise/50", dec(1))
                    add(f"GammaNinety{m}", "p2_reversals", f"{base}/label_free_gamma_beyond_noise/90", dec(1))
    for k, f in (("models", num), ("pairs", num), ("mixed_pairs", num), ("run_before_switch", num), ("run_after_switch", num)):
        add("Mixed" + "".join(w.title() for w in k.split("_")), "p2_mixed_board", k, f)
    ROWS.append(("MixedShare", pct(get("p2_mixed_board", "mixed_pairs") / get("p2_mixed_board", "pairs")),
                 "`p2_mixed_board.json`: `mixed_pairs / pairs`"))
    add("MixedRev", "p2_mixed_board", "reversed_under_uniform_em_2024/pairs", num)
    add("MixedRevShare", "p2_mixed_board", "reversed_under_uniform_em_2024/share_of_mixed", lambda x: pct(x, 2))
    add("MixedRevLo", "p2_mixed_board", "reversed_under_uniform_em_2024/ci95/0", lambda x: pct(x, 2))
    add("MixedRevHi", "p2_mixed_board", "reversed_under_uniform_em_2024/ci95/1", lambda x: pct(x, 2))
    t = "published_table"  # A13
    for m, k in (("EarlyDiffer", "run_before_switch/two_grades_differ"), ("EarlyVOne", "run_before_switch/published_equals_v1"),
                 ("EarlyVTwo", "run_before_switch/published_equals_v2"), ("LateDiffer", "run_after_switch/two_grades_differ"),
                 ("LateVTwo", "run_after_switch/published_equals_v2"), ("Pairs", "mixed_pairs"),
                 ("Rev", "reversed_under_uniform_em_v2/pairs")):
        add("MixedTable" + m, "p2_mixed_board", f"{t}/{k}", num)
    add("MixedTableRevShare", "p2_mixed_board", f"{t}/reversed_under_uniform_em_v2/share_of_mixed", lambda x: pct(x, 1))
    add("MixedTableRevLo", "p2_mixed_board", f"{t}/reversed_under_uniform_em_v2/ci95/0", lambda x: pct(x, 1))
    add("MixedTableRevHi", "p2_mixed_board", f"{t}/reversed_under_uniform_em_v2/ci95/1", lambda x: pct(x, 1))


def p1(name="p1_heterogeneity", tag="") -> None:
    t = "tests/all_three_reject_right/all_types"
    add(f"{tag}PoneModels", name, f"{t}/models", num)
    add(f"{tag}PoneP", name, f"{t}/p_value", pval)
    add(f"{tag}PoneSigma", name, f"{t}/sigma_mle", dec(2))
    if get(name, f"{t}/sigma_ci95") is not None:
        add(f"{tag}PoneSigmaLo", name, f"{t}/sigma_ci95/0", dec(2))
        add(f"{tag}PoneSigmaHi", name, f"{t}/sigma_ci95/1", dec(2))
    add(f"{tag}PonePNumExpr", name, "tests/all_three_reject_right/numeric_and_expression/p_value", pval)
    for test, code in (("mathverify_rejects_right", "MVFR"), ("boxed_rejects_right", "BoxFR"),
                       ("xverify_rejects_right", "XVFR"), ("xverify_accepts_wrong", "XVFA")):
        add(f"{tag}PoneHolm{code}", name, f"holm_secondary/{test}", pval)
        add(f"{tag}PoneSigma{code}", name, f"tests/{test}/all_types/sigma_mle", dec(2))


def p3(name="p3_certified", tag="") -> None:
    for key, v in J(name).items():
        if key == "config" or not isinstance(v, dict) or "gamma_cal" not in v:
            continue
        src, g = key.split("/")
        m, base = f"{tag}{CODES[src]}{CODES[g]}", key
        add(f"GammaCal{m}", name, f"{base}/gamma_cal", dec(2))
        add(f"Called{m}", name, f"{base}/independent/called_share", pct)
        add(f"CalledLo{m}", name, f"{base}/independent/called_share_ci95/0", pct)
        add(f"CalledHi{m}", name, f"{base}/independent/called_share_ci95/1", pct)
        add(f"CalledAgainst{m}", name, f"{base}/independent/called_against_native", num)
        add(f"CalledPairs{m}", name, f"{base}/independent/pairs", num)
        add(f"GammaRule{m}", name, f"{base}/gamma_rule_share", pct)
        add(f"TopInOrder{m}", name, f"{base}/top/adjacent_called_in_order", num)
        add(f"TopAgainst{m}", name, f"{base}/top/adjacent_called_against", num)
        add(f"TopRule{m}", name, f"{base}/top/adjacent_gamma_rule", num)


def p4() -> None:
    for g in ("mathverify", "xverify"):
        c = CODES[g]
        for k in ("pairs", "called", "called_wrong", "naive_score_order_wrong"):
            add(f"Pfour{c}" + "".join(w.title() for w in k.split("_")), "p4_validation", f"{g}/{k}", num)
        add(f"PfourWrongShare{c}", "p4_validation", f"{g}/wrong_share", lambda x: pct(x, 2))
        add(f"PfourWrongHi{c}", "p4_validation", f"{g}/wrong_share_ci95/1", pct)


def transport() -> None:
    for name, c, pred in (("p4_transport", "MV", "predicted"), ("a10_xverify_transport", "XV", "predicted/primary")):
        for side in ("t", "b"):
            s = side.upper()
            f = dec(3) if side == "t" else lambda x: pct(x, 2)
            add(f"Tr{c}{s}", name, f"as_incorrect/estimate/{side}", f)
            add(f"Tr{c}{s}Lo", name, f"as_incorrect/ci95/{side}/0", f)
            add(f"Tr{c}{s}Hi", name, f"as_incorrect/ci95/{side}/1", f)
            add(f"Tr{c}{s}PredLo", name, f"{pred}/{side}/range95/0", f)
            add(f"Tr{c}{s}PredHi", name, f"{pred}/{side}/range95/1", f)
        add(f"Tr{c}Labels", name, "as_incorrect/labels", num)
        add(f"Tr{c}HumanRight", name, "as_incorrect/human_right", num)
    add("TrXVAgreeMV", "a10_xverify_transport", "agree_with_mathverify", num)
    add("TrXVPredBAEight", "a10_xverify_transport", "predicted/a8_final_answer/b/range95/0", lambda x: pct(x, 2))


def p5() -> None:
    for k in (5, 10, 15, 22):
        for L in (10, 20, 40, "all"):
            key = f"{k}x{L}"
            for g in ("mathverify", "xverify"):
                m = f"Pfive{CODES[k]}{CODES[L]}{CODES[g]}"
                add(f"{m}Gamma", "p5_evidence", f"{key}/{g}/gamma_cal/median", dec(2))
                add(f"{m}GammaLo", "p5_evidence", f"{key}/{g}/gamma_cal/p2.5", dec(2))
                add(f"{m}GammaHi", "p5_evidence", f"{key}/{g}/gamma_cal/p97.5", lambda x: f"{x:,.0f}".replace(",", "{,}") if x >= 100 else f"{x:.2f}")
                add(f"{m}Rule", "p5_evidence", f"{key}/{g}/gamma_rule_share/median", pct)
                add(f"{m}Called", "p5_evidence", f"{key}/{g}/called_share/median", pct)
            add(f"Pfive{CODES[k]}{CODES[L]}Labels", "p5_evidence", f"{key}/labels_median", num)


def xverify_reference() -> None:
    for ref, c in (("reference_field", "Field"), ("final_answer", "Final")):
        for k, f in (("false_accept", pct), ("false_reject", pct), ("agreement", pct)):
            add(f"AsixXV{c}" + "".join(w.title() for w in k.split("_")), "a6_xverify_final_answer", f"graders/{ref}/{k}", f)
    add("AsixChanged", "a6_xverify_final_answer", "reference_changed", num)
    add("AsixDiffers", "a6_xverify_final_answer", "verdict_differs", num)
    p1("a8_p1_heterogeneity", "Aeight")
    p3("a8_p3_certified", "Aeight")
    for k in ("called", "called_wrong", "naive_score_order_wrong"):
        add("AeightPfourXV" + "".join(w.title() for w in k.split("_")), "a8_p4_validation", f"xverify/{k}", num)


def audit() -> None:
    """Agreement of the second and third labellers with the first on the audit's reader verdict Y*."""
    for who, c in (("two", "Two"), ("three", "Three")):
        add(f"Audit{c}N", "../flipbudget/labeller_agreement", f"y_star/{who}/n", num)
        add(f"Audit{c}Agree", "../flipbudget/labeller_agreement", f"y_star/{who}/agree", num)
        add(f"Audit{c}Kappa", "../flipbudget/labeller_agreement", f"y_star/{who}/kappa", dec(2))


def a11() -> None:
    """The proxy reader (amendment A11): estimators E1-E5 on the rebuilt P14 frame."""
    if not (RES / "a11_proxy_reader.json").exists():
        return
    n = "a11_proxy_reader"
    add("AelevenFrame", n, "config/frame", num)
    ROWS.append(("AelevenModels", num(len(get(n, "config/models"))), f"`{n}.json`: `len(config/models)`"))
    est = {"E1": "EOne", "E4": "EFour", "E5": "EFive"}
    for reader, r in (("xverify", "XV"), ("mathverify", "MV")):
        for indet, i in (("as_incorrect", ""), ("drop", "Drop")):
            k, m = f"{reader}_{indet}", f"Aeleven{r}{i}"
            for f, v in (("labels", num), ("pairs", num), ("E3_outside_0_1", num), ("reader_agrees_with_human_on_labels", num),
                         ("E4_vs_E1_opposite", num), ("E4_vs_E5_opposite", num)):
                add(m + "".join(w.title() for w in f.replace("E3", "ethree").replace("E4", "efour").replace("E1", "eone")
                                .replace("E5", "efive").replace("0_1", "unit").split("_")), n, f"{k}/{f}", v)
            for e, c in est.items():
                add(f"{m}Called{c}", n, f"{k}/called/{e}", num)
                add(f"{m}Share{c}", n, f"{k}/called_share/{e}", pct)
                add(f"{m}Against{c}", n, f"{k}/called_against_reader_order/{e}", num)
            for e in ("E1", "E4"):  # A12 (post hoc): degenerate intervals
                add(f"{m}Degenerate{est[e]}", n, f"{k}/degenerate_models/{e}", num)
                add(f"{m}Cons{est[e]}", n, f"{k}/conservative_called/{e}", num)
                add(f"{m}ConsShare{est[e]}", n, f"{k}/conservative_called_share/{e}", pct)
            add(f"{m}RGT", n, f"{k}/rogan_gladen_rates/t", dec(2))
            add(f"{m}RGB", n, f"{k}/rogan_gladen_rates/b", pct)
            add(f"{m}EthreeGap", n, f"{k}/E3_minus_E4_mean_abs", pct)
            for e in ("E1", "E4"):  # A14 (post hoc): valid Clopper-Pearson bounds
                for rule, ru in (("per_pair", "Exact"), ("simultaneous", "Simul")):
                    add(f"{m}{ru}{est[e]}", n, f"{k}/a14/{rule}/called/{e}", num)
            neff = get(n, f"{k}/a14/effective_labels")
            for q, qw in ((min(neff), "Min"), (sorted(neff)[len(neff) // 2], "Med"), (max(neff), "Max")):
                ROWS.append((f"{m}EffLabels{qw}", dec(1)(q), f"`{n}.json`: `{qw.lower()}({k}/a14/effective_labels)`"))
            wid = sorted(v["A14_per_pair"]["E4"][1] - v["A14_per_pair"]["E4"][0] for v in get(n, f"{k}/models").values())
            ROWS.append((f"{m}ExactWidthMed", dec(2)(wid[len(wid) // 2]), f"`{n}.json`: median width of `models/*/A14_per_pair/E4`"))
            lab = get(n, f"{k}/labels_by_model")
            ROWS.append((f"{m}LabelsMin", num(min(lab)), f"`{n}.json`: `min({k}/labels_by_model)`"))
            ROWS.append((f"{m}LabelsMax", num(max(lab)), f"`{n}.json`: `max({k}/labels_by_model)`"))
        for rule, ru in (("proportional", "Prop"), ("targeted", "Targ")):
            for b, bw in ((50, "Fifty"), (100, "Hundred"), (200, "TwoHundred")):
                base = f"{reader}_as_incorrect/evidence_cost/{rule}_{b}"
                for q, qw in (("median", ""), ("p2.5", "Lo"), ("p97.5", "Hi")):
                    add(f"Aeleven{r}{ru}{bw}Share{qw}", n, f"{base}/called_share/{q}", pct)
                add(f"Aeleven{r}{ru}{bw}Width", n, f"{base}/mean_interval_width/median", pct)
                for q, qw in (("median", ""), ("p2.5", "Lo"), ("p97.5", "Hi")):
                    add(f"Aeleven{r}{ru}{bw}Cons{qw}", n, f"{base}/conservative_called_share/{q}", pct)
                add(f"Aeleven{r}{ru}{bw}ExactHi", n, f"{base}/a14_called_share/p97.5", pct)  # A14


def post_hoc() -> None:
    """Amendments A15-A18 (post hoc)."""
    boards = (("oll_v2_mathhard", "MH"), ("oll_v1_gsm8k", "GSM"), ("helm_lite_gsm", "HG"), ("helm_lite_math", "HM"))
    for b, bw in boards:  # A15(a)
        add(f"Afifteen{bw}Proven", "a15_transport", f"a15a/{b}/proven", num)
        add(f"Afifteen{bw}Detect", "a15_transport", f"a15a/{b}/detectable_share", pct)
    for g, gw in (("mathverify", "MV"), ("xverify", "XV")):  # A15(b)
        for k, kw, f in (("certified", "Cert", num), ("contradicted", "Contra", num), ("certified_agree_E1", "Agree", num),
                         ("certified_agree_share", "AgreeShare", pct), ("uncertified_agree_share", "UncAgreeShare", pct)):
            add(f"Afifteen{gw}{kw}", "a15_transport", f"a15b/{g}/{k}", f)
        for b, bw in boards:  # A16
            add(f"Asixteen{gw}{bw}GammaSim", "a15_transport", f"a16/{b}/{g}/gamma_sim", dec(1))
            add(f"Asixteen{gw}{bw}Share", "a15_transport", f"a16/{b}/{g}/simultaneous_share", pct)
            add(f"Asixteen{gw}{bw}Adj", "a15_transport", f"a16/{b}/{g}/adjacent_top10_simultaneous", num)
    for t, tw in (("tier1", "One"), ("tier2", "Two")):  # A17
        for k, kw in (("median_share", "Med"), ("max", "Max"), ("median_resolved_share", "ResMed"),
                      ("max_resolved_share", "ResMax"), ("median_unresolved_share", "UnresMed")):
            add(f"Aseventeen{tw}{kw}", "a17_tiers", f"{t}/{k}", pct)
    add("AseventeenResolvedFrac", "a17_tiers", "headline/resolved_fraction", lambda x: pct(x, 0))
    add("AseventeenResolvedShare", "a17_tiers", "headline/resolved_share", pct)
    add("AseventeenVOneT", "a17_tiers", "audit_v1/t", dec(3))
    add("AseventeenVOneB", "a17_tiers", "audit_v1/b", lambda x: pct(x, 2))
    for r, rw in (("xverify", "XV"), ("mathverify", "MV")):  # A18
        for ind, iw in (("as_incorrect", ""), ("drop", "Drop")):
            for tau, tw in (("transported", "Trans"), ("audit", "Audit")):
                add(f"Aeighteen{rw}{iw}{tw}Called", "a18_pooling", f"{r}_{ind}/{tau}/called", num)
            add(f"Aeighteen{rw}{iw}TransShare", "a18_pooling", f"{r}_{ind}/transported/called_share", pct)
            add(f"Aeighteen{rw}{iw}TransTau", "a18_pooling", f"{r}_{ind}/transported/tau_median", pct)
            add(f"Aeighteen{rw}{iw}AuditTau", "a18_pooling", f"{r}_{ind}/audit/tau_median", pct)
    add("AtwentySplitEvents", "a20_label_noise", "split_right/events", num)  # A20
    add("AtwentySplitTrials", "a20_label_noise", "split_right/trials", num)
    add("AtwentySplitP", "a20_label_noise", "split_right/p_value", pval)
    add("AtwentyTipRemoved", "a20_label_noise", "tipping_point/removed", num)
    add("AtwentyTipEvents", "a20_label_noise", "tipping_point/events", num)
    add("AtwentyTipPAfter", "a20_label_noise", "tipping_point/p_after", pval)


def a21() -> None:
    """A21 (item-sampling baseline) and A22 (certified share at the upper limit of Gamma_cal)."""
    r = J("a21_sampling")
    for key, v in r.items():
        if key in ("config", "summary"):
            continue
        src, g = key.split("/")
        m = f"{CODES[src]}{CODES[g]}"
        add(f"AtwentyoneSep{m}", "a21_sampling", f"{key}/separable_share", pct)
        add(f"AtwentyoneKept{m}", "a21_sampling", f"{key}/kept_of_separable", pct)
        add(f"AtwentyoneTopSepNat{m}", "a21_sampling", f"{key}/top/separable_native", num)
        add(f"AtwentyoneTopSepGr{m}", "a21_sampling", f"{key}/top/separable_grader", num)
        if v["certified_share_at_upper"] is not None:
            add(f"AtwentyoneUp{m}", "a21_sampling", f"{key}/certified_share_at_upper", pct)
    for k, w, f in (("separable_share", "Sep", pct), ("kept_of_separable", "Kept", pct),
                    ("top_separable_any", "TopSep", num), ("top_separable_native", "TopSepNat", num)):
        add(f"Atwentyone{w}Min", "a21_sampling", f"summary/{k}/0", f)
        add(f"Atwentyone{w}Max", "a21_sampling", f"summary/{k}/1", f)
    add("AtwentyoneTopPairs", "a21_sampling", "summary/top_pairs", num)
    add("AtwentyoneTopAdjNatMax", "a21_sampling", "summary/top_adjacent_separable_native_max", num)
    add("AtwentyoneGammaUpXV", "a21_sampling", "config/gamma_upper/xverify", dec(2))


def a23() -> None:
    """A23: VAR as a second calibration set (test split primary; English-only, generalization split, GPT-4o)."""
    r, p1, p3c = J("a23_var"), J("p1_heterogeneity"), J("p3_certified")
    G3 = {"mathverify": "MV", "xverify": "XV", "gpt4o": "GPT"}
    add("AtwentythreeRows", "a23_var", "test/rows", num)
    add("AtwentythreeModels", "a23_var", "test/models", num)
    add("AtwentythreeStrata", "a23_var", "test/strata", lambda x: str(len(x)))
    add("AtwentythreeGenRows", "a23_var", "generalization/rows", num)
    add("AtwentythreeGenModels", "a23_var", "generalization/models", num)

    def sides(prefix, path, src="a23_var"):
        for s_, w in (("t", "T"), ("b", "B")):
            add(f"{prefix}Sigma{w}", src, f"{path}/sides/{s_}/sigma_mle", dec(2))
            add(f"{prefix}Sigma{w}Lo", src, f"{path}/sides/{s_}/sigma_ci95/0", dec(2))
            add(f"{prefix}Sigma{w}Hi", src, f"{path}/sides/{s_}/sigma_ci95/1", dec(2))
            add(f"{prefix}P{w}", src, f"{path}/sides/{s_}/p_value", pval)

    for g, c in G3.items():
        sides(f"Atwentythree{c}", f"test/{g}")
        add(f"AtwentythreeGamma{c}", "a23_var", f"test/{g}/gamma/at_estimate", dec(2))
        add(f"AtwentythreeEnSigmaT{c}", "a23_var", f"test/{g}/english_only/sides/t/sigma_mle", dec(2))
        add(f"AtwentythreeGenSigmaT{c}", "a23_var", f"generalization/{g}/sides/t/sigma_mle", dec(2))
        add(f"AtwentythreeGenSigmaB{c}", "a23_var", f"generalization/{g}/sides/b/sigma_mle", dec(2))
        add(f"AtwentythreeFR{c}", "a23_var", f"test/error_rates/{g}/false_reject", pct)
        add(f"AtwentythreeFA{c}", "a23_var", f"test/error_rates/{g}/false_accept", pct)
        fr = [v["false_reject"] for v in r["test"]["per_model"][g].values()]
        src = f"`a23_var.json`: min/max over `test/per_model/{g}/*/false_reject`"
        ROWS.extend([(f"AtwentythreeFRModelMin{c}", pct(min(fr)), src), (f"AtwentythreeFRModelMax{c}", pct(max(fr)), src)])
        if g == "gpt4o":
            continue
        cal = f"gamma_cal_{g}"
        for s_, w in (("t", "T"), ("b", "B")):
            add(f"AtwentythreePone{c}Sigma{w}", "p1_heterogeneity", f"{cal}/sigma_{s_}", dec(2))
            add(f"AtwentythreePone{c}Sigma{w}Lo", "p1_heterogeneity", f"{cal}/sigma_{s_}_ci95/0", dec(2))
            add(f"AtwentythreePone{c}Sigma{w}Hi", "p1_heterogeneity", f"{cal}/sigma_{s_}_ci95/1", dec(2))
        sides(f"AtwentythreePool{c}", f"pooled/{g}")
        add(f"AtwentythreePoolGamma{c}", "a23_var", f"pooled/{g}/gamma/at_estimate", dec(2))
        cert = {k.split("/")[0]: v for k, v in r["certified"].items() if k.endswith("/" + g)}
        for src_, v in cert.items():
            add(f"AtwentythreeCertVar{CODES[src_]}{c}", "a23_var", f"certified/{src_}/{g}/var", pct)
            add(f"AtwentythreeCertPool{CODES[src_]}{c}", "a23_var", f"certified/{src_}/{g}/pooled", pct)
        rng = {"Var": ("a23_var", [v["var"] for v in cert.values()]),
               "Pool": ("a23_var", [v["pooled"] for v in cert.values()]),
               "VB": ("p3_certified", [p3c[f"{b}/{g}"]["gamma_rule_share"] for b in cert])}
        for w, (name, xs) in rng.items():
            src = f"`{name}.json`: min/max over the four Table 3 boards ({g})"
            ROWS.extend([(f"AtwentythreeCert{w}Min{c}", pct(min(xs)), src), (f"AtwentythreeCert{w}Max{c}", pct(max(xs)), src)])
    add("AtwentythreePoolGammaUpXV", "a23_var", "pooled/xverify/gamma/at_upper_limit", dec(2))
    up = [v["pooled_upper"] for k, v in r["certified"].items() if k.endswith("/xverify")]
    src = "`a23_var.json`: min/max over `certified/*/xverify/pooled_upper`"
    ROWS.extend([("AtwentythreeCertPoolUpMinXV", pct(min(up)), src), ("AtwentythreeCertPoolUpMaxXV", pct(max(up)), src)])
    zero = sum(v["false_reject"] == 0 for v in r["test"]["per_model"]["xverify"].values())
    ROWS.append(("AtwentythreeFRZeroXV", str(zero), "`a23_var.json`: count of `test/per_model/xverify/*/false_reject` == 0"))


def a24() -> None:
    """A24: tipping-point Gamma (Gamma*) on the Table 3 boards; ranges over boards and graders, and the top 10."""
    r = J("a24_tipping")
    rows = {k: v for k, v in r.items() if k != "config" and not k.endswith("/native")}
    src = "`a24_tipping.json`: min/max over board/grader rows"
    for key, name, f in (("median", "Med", dec(2)), ("p90", "Pninety", dec(1))):
        vals = [v[key] for v in rows.values()]
        ROWS.extend([(f"Atwentyfour{name}Min", f(min(vals)), src), (f"Atwentyfour{name}Max", f(max(vals)), src)])
    for k in rows:
        b, g = k.split("/")
        add(f"AtwentyfourMed{CODES[b]}{CODES[g]}", "a24_tipping", f"{k}/median", dec(2))
    top = [(k, w, v["top10"][w]) for k, v in rows.items() for w in ("native", "grader")]
    for w, name in (("native", "Nat"), ("grader", "Grader")):
        vals = [t["all_max"] for _, ww, t in top if ww == w]
        ROWS.append((f"AtwentyfourTopMax{name}", dec(2)(max(vals)), f"{src}, `top10/{w}/all_max`"))
    rest = [t["all_max"] for k, w, t in top if (k, w) != ("oll_v2_mathhard/xverify", "grader")]
    ROWS.append(("AtwentyfourTopMaxRest", dec(2)(max(rest)), f"{src}, `top10/*/all_max` without MATH-Hard xVerify"))
    adj = [t["adjacent_max"] for _, _, t in top]
    ROWS.append(("AtwentyfourTopAdjMax", dec(2)(max(adj)), f"{src}, `top10/*/adjacent_max`"))


def a25() -> None:
    """A25: three current leaderboards (reversals between their two graders, tipping points, reversal by tipping bin)."""
    if not (RES / "a25_frontier.json").exists():
        return
    r = J("a25_frontier")
    codes = {"helm_omni_math": "OM", "arena_hard_v2_hard_prompt": "AH", "arena_hard_v2_creative_writing": "AHC",
             "matharena_aime_2026": "MA"}
    bins = ("Bone", "Btwo", "Bfour", "Bten", "Babove")
    for key, c in codes.items():
        v, pre = r[key], f"Atwentyfive{c}"
        add(f"{pre}Models", "a25_frontier", f"{key}/models", num)
        add(f"{pre}Items", "a25_frontier", f"{key}/items", num)
        for name, path, f in (("Rev", "reversals/reversed_share", pct), ("RevLo", "reversals/reversed_share_ci95/0", pct),
                              ("RevHi", "reversals/reversed_share_ci95/1", pct), ("Untied", "reversals/untied_pairs", num),
                              ("RevPairs", "reversals/reversed_pairs", num), ("Beyond", "reversals/beyond_noise_share", pct),
                              ("BeyondPairs", "reversals/beyond_noise_pairs", num), ("ScoreA", "mean_score/0", pct),
                              ("ScoreB", "mean_score/1", pct), ("TopAdjMed", "top10/adjacent_median", dec(2)),
                              ("TopMax", "top10/all_max", dec(2)), ("TopRev", "top10/reversed_by_other", num)):
            add(pre + name, "a25_frontier", f"{key}/{path}", f)
        if v["reversals"]["label_free_gamma_beyond_noise"]:
            add(f"{pre}LabelFreeMed", "a25_frontier", f"{key}/reversals/label_free_gamma_beyond_noise/50", dec(2))
        for g, w in zip(v["graders"], ("A", "B")):
            add(f"{pre}Med{w}", "a25_frontier", f"{key}/tipping/{g}/median", dec(2))
        for i, b in enumerate(bins):
            add(f"{pre}{b}Pairs", "a25_frontier", f"{key}/reversal_by_tipping/{i}/pairs", num)
            if v["reversal_by_tipping"][i]["reversed_share"] is not None:
                add(f"{pre}{b}Rev", "a25_frontier", f"{key}/reversal_by_tipping/{i}/reversed_share", pct)
    edge = r["config"]["bins"][1]
    ROWS.append(("AtwentyfiveBinEdge", f"{edge:g}", "`a25_frontier.json`: `config/bins/1`"))
    src = "`a25_frontier.json`: `*/reversal_by_tipping` bins above config/bins/1"
    above = {c: [b for b in r[k]["reversal_by_tipping"] if (b["gamma_low"] or 0) >= edge] for k, c in codes.items()}
    for c, bs in above.items():
        ROWS.append((f"Atwentyfive{c}AbovePairs", num(sum(b["pairs"] for b in bs)), src))
    ROWS.append(("AtwentyfiveAbovePairsTotal", num(sum(b["pairs"] for bs in above.values() for b in bs)), src))
    ROWS.append(("AtwentyfiveAboveRevTotal", num(round(sum(b["pairs"] * (b["reversed_share"] or 0) for bs in above.values() for b in bs))), src))
    for k, c in codes.items():
        add(f"Atwentyfive{c}SepA", "a25_frontier", f"{k}/tipping/{r[k]['graders'][0]}/separable_share", pct)
        add(f"Atwentyfive{c}AtVBA", "a25_frontier", f"{k}/tipping/{r[k]['graders'][0]}/at/verifybench", pct)
    old = {k: v for k, v in J("a24_tipping").items() if k != "config" and not k.endswith("/native")}
    meds = [v["median"] for v in old.values()] + [t["median"] for k in codes for t in r[k]["tipping"].values()]
    tops = [v["top10"][w]["all_max"] for v in old.values() for w in ("native", "grader")] + [r[k]["top10"]["all_max"] for k in codes]
    both = "`a24_tipping.json` and `a25_frontier.json`"
    ROWS.extend([("AllMedMax", dec(2)(max(meds)), f"{both}: max median Gamma* over boards and graders"),
                 ("AllTopMax", dec(2)(max(tops)), f"{both}: max Gamma* in any top 10")])
    m = r["helm_omni_math"]["meta"]
    ROWS.append(("AtwentyfiveOMDropped", num(len(m["dropped_no_judge_fields"])), "`a25_frontier.json`: `helm_omni_math/meta/dropped_no_judge_fields`"))
    add("AtwentyfiveOMClaudeRuns", "a25_frontier", "helm_omni_math/meta/runs_with_claude_judge", num)
    ROWS.append(("AtwentyfiveOMNoClaude", num(m["kept"] - m["runs_with_claude_judge"]), "`a25_frontier.json`: `helm_omni_math/meta/kept` minus `runs_with_claude_judge`"))
    for n, k, f in (("Neither", "meta/neither_judge_empty_response", num), ("OneJudge", "meta/one_judge_only", num),
                    ("JudgedRev", "judged_only/reversed_share", pct), ("JudgedAbove", "judged_only/above_edge_pairs", num),
                    ("JudgedAboveRev", "judged_only/above_edge_reversed", num)):
        add(f"AtwentyfiveOM{n}", "a25_frontier", f"helm_omni_math/{k}", f)
    add("AtwentyfiveOMRunsListed", "a25_frontier", "helm_omni_math/meta/runs_listed", num)
    add("AtwentyfiveOMMissingGPT", "a25_frontier", "helm_omni_math/meta/missing_judgements/gpt", num)
    add("AtwentyfiveOMMissingLlama", "a25_frontier", "helm_omni_math/meta/missing_judgements/llama", num)
    add("AtwentyfiveMAModelsListed", "a25_frontier", "matharena_aime_2026/meta/models_listed", num)
    add("AtwentyfiveMATimeouts", "a25_frontier", "matharena_aime_2026/meta/mathverify_timeout_or_unparsed", num)
    add("AtwentyfiveAHAbsent", "a25_frontier", "arena_hard_v2_hard_prompt/meta/absent_judgements_counted_0", num)
    del m


def a26_a27() -> None:
    f = "a26_llm_judges"
    add("JudgeModels", f, "meta/models", num)
    add("JudgeQuestionsListed", f, "meta/questions_listed", num)
    add("JudgeQuestions", f, "meta/questions", num)
    for c, j in (("GPT", "GPT-4"), ("Llama", "Llama3-70B")):
        b = f"judges/{j}"
        add(f"Judge{c}Gamma", f, f"{b}/gamma/at_estimate", dec(2))
        for s, t in (("FR", "t"), ("FA", "b")):
            add(f"Judge{c}Sigma{s}", f, f"{b}/sides/{t}/sigma_mle", dec(2))
            add(f"Judge{c}Rate{s}", f, f"{b}/sides/{t}/rate", pct)
        for n, k in (("Pairs", "pairs"), ("Certified", "certified"), ("Wrong", "wrong"), ("RawContradicts", "raw_contradicts"), ("HumanTies", "human_ties")):
            add(f"Judge{c}{n}", f, f"{b}/held_out/{k}", num)
        add(f"Judge{c}HELM", f, f"helm_omni_math/{j}/at_estimate", lambda x: pct(x, 2))
    ROWS.append(("JudgeHolmMax", f"{-(-max(J(f)['holm'].values()) * 1000 // 1) / 1000:.3f}", f"`{f}.json`: max of `holm`, rounded up"))
    held = [v["held_out"] for v in J(f)["judges"].values()]
    ROWS.append(("JudgeGraders", num(len(held)), f"`{f}.json`: number of `judges`"))
    for n, k in (("Pairs", "pairs"), ("Items", "items_only_certified"), ("ItemsWrong", "items_only_wrong"), ("ItemsContradict", "items_only_contradicts"), ("Certified", "certified"), ("Wrong", "wrong")):
        ROWS.append((f"JudgeAll{n}", num(sum(h[k] for h in held)), f"`{f}.json`: sum of `judges/*/held_out/{k}`"))
    f = "a27_predictors"
    r = J(f)
    for c, k in (("MH", "oll_v2_mathhard"), ("GSM", "oll_v1_gsm8k")):
        b = f"boards/{k}/native vs mathverify"
        for n, e in (("Two", "2"), ("Ten", "10")):
            add(f"Above{n}Pairs{c}", f, f"{b}/above/{e}/pairs", num)
            add(f"Above{n}Rev{c}", f, f"{b}/above/{e}/reversed", num)
            add(f"Above{n}Share{c}", f, f"{b}/above/{e}/share", pct)
        add(f"AucTip{c}", f, f"{b}/auc/tipping/estimate", dec(2))
        add(f"AucGap{c}", f, f"{b}/auc/gap/estimate", dec(2))
    alt = [v["above"]["2"]["share"] for k, v in r["boards"].items() if k.endswith("mathverify vs xverify")]
    ROWS.append(("AboveTwoAltMax", pct(max(alt), 2), f"`{f}.json`: max of above/2/share over `mathverify vs xverify`"))
    for n, k in (("Better", "better"), ("Same", "no different"), ("Worse", "worse")):
        for c, alt_key in (("Gap", "gap"), ("Z", "z"), ("Lor", "log_odds_ratio")):
            add(f"TipVs{c}{n}", f, f"readings/{alt_key}/{k}", num)
    ROWS.append(("TipVsGapTotal", num(sum(r["readings"]["gap"].values())), f"`{f}.json`: sum of `readings/gap`"))


def main() -> None:
    for step in (p2, p1, p3, p4, transport, p5, xverify_reference, audit, a11, post_hoc, a21, a23, a24, a25, a26_a27):
        step()
    OUT.write_text("% Generated by scripts/rb_macros.py from results/rebuild/*.json. Do not edit.\n" +
                   "".join(f"\\newcommand{{\\{m}}}{{{v}}}\n" for m, v, _ in ROWS), encoding="utf-8")
    LEDGER.write_text("# Claim ledger (rebuild paper)\n\nGenerated by `scripts/rb_macros.py`; every number in "
                      "`manuscript/rebuild/` is one of these macros.\n\n| macro | value | source |\n|---|---|---|\n" +
                      "".join(f"| `\\{m}` | {v} | {s} |\n" for m, v, s in ROWS), encoding="utf-8")
    print(len(ROWS), "macros")


if __name__ == "__main__":
    main()
