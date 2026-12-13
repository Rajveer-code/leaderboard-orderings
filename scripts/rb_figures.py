"""Figures of the rebuild paper, from results/rebuild/*.json only.

Palette: Okabe-Ito blue, vermillion, green, purple (validated with the dataviz skill's validate_palette.js, light
mode: all checks pass; the green/purple pair is 7.6 Delta E under deuteranopia, so every series also has its own
marker shape). Serif text, 300 dpi, no titles inside figures (captions carry them).

Run: python scripts/rb_figures.py      Out: manuscript/rebuild/figures/fig*.pdf and .png
"""
import json
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import rb_a17_tiers as T17  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results" / "rebuild", ROOT / "manuscript" / "rebuild" / "figures"
BLUE, VERM, GREEN, PURPLE, GREY, INK = "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#8C8C8C", "#222222"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": GREY, "axes.linewidth": 0.6,
                     "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK, "legend.frameon": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
NAMES = {"native": "recorded", "em_2024": "v1.0", "em_v2": "v2.0", "boxed": "boxed", "mathverify": "Math-Verify",
         "xverify": "xVerify", "gsm_flexible": "flexible", "ifeval_loose": "loose", "judge": "LLM judge"}
FIG1 = [("oll_v2_mathhard", "OLL MATH-Hard", ["em_2024 vs mathverify", "em_2024 vs boxed", "native vs mathverify",
                                               "boxed vs mathverify", "em_2024 vs em_v2"], ["em_2024 vs xverify", "mathverify vs xverify"]),
        ("oll_v1_gsm8k", "OLL GSM8K", ["native vs gsm_flexible", "native vs mathverify", "gsm_flexible vs mathverify"],
         ["mathverify vs xverify"]),
        ("helm_lite_gsm", "HELM GSM8K", ["native vs gsm_flexible", "native vs mathverify"], ["mathverify vs xverify"]),
        ("helm_lite_math", "HELM MATH", ["native vs boxed", "native vs mathverify"], ["mathverify vs xverify"]),
        ("oll_v2_ifeval", "OLL IFEval", ["native vs ifeval_loose"], [])]
GROUPS = (("tier1", "recorded grader vs alternative"), ("tier2", "two alternatives"), ("versions", "two recorded versions"))


def load(name: str):
    return json.loads((RES / f"{name}.json").read_text(encoding="utf-8"))


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}")
    plt.close(fig)


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", color="#E6E6E6", linewidth=0.5)
    ax.set_axisbelow(True)


def fig1() -> None:
    p2, rows = load("p2_reversals"), []
    for src, label, full, xv in FIG1:
        for block, pairs in (("comparisons", full), ("xverify_sample", xv)):
            for pair in pairs:
                c = p2[src]["comparisons" if block == "comparisons" else "xverify_sample"]
                c = c[pair] if block == "comparisons" else c["comparisons"][pair]
                a, b = pair.split(" vs ")
                tag = " (xVerify sample)" if block == "xverify_sample" else ""
                rows.append((T17.tier(src, a, b), f"{label}: {NAMES[a]} vs {NAMES[b]}{tag}", c))
    rows.sort(key=lambda r: [g for g, _ in GROUPS].index(r[0]))  # stable: board order kept within a group
    fig, ax = plt.subplots(figsize=(6.5, 0.2 * (len(rows) + 2 * len(GROUPS)) + 0.6))
    y, top = [], 0.0
    for g, head in GROUPS:  # a heading line above each group
        n = sum(r[0] == g for r in rows)
        ax.text(0, -top, head, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8, style="italic", color=INK)
        y += [-(top + 1 + i) for i in range(n)]
        top += n + 1.6
    rows = [r[1:] for r in rows]
    for yi, (_, c) in zip(y, rows):
        lo, hi = (100 * v for v in c["reversed_share_ci95"])
        ax.plot([lo, hi], [yi, yi], color=BLUE, linewidth=1.2, solid_capstyle="round")
    ax.scatter([100 * c["reversed_share"] for _, c in rows], y, s=18, color=BLUE, zorder=3, label="reversed",
               edgecolors="white", linewidths=0.6)
    ax.scatter([100 * c["beyond_noise_share"] for _, c in rows], y, s=20, marker="D", color=VERM, zorder=4,
               label="reversed beyond noise", edgecolors="white", linewidths=0.6)
    ax.set_yticks(y, [r for r, _ in rows])
    ax.set_xlabel("untied model pairs reversed (%)")
    ax.set_xlim(0, None)
    ax.set_ylim(min(y) - 0.8, 0.7)
    style(ax)
    ax.legend(loc="lower right")
    save(fig, "fig2_reversals")


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def fig2() -> None:
    by = load("p1_heterogeneity")["tests"]["all_three_reject_right/all_types"]["by_model"]
    rows = sorted(by.items(), key=lambda kv: kv[1]["events"] / kv[1]["trials"])
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    y = np.arange(len(rows))
    for yi, (_, r) in zip(y, rows):
        lo, hi = wilson(r["events"], r["trials"])
        ax.plot([100 * lo, 100 * hi], [yi, yi], color=BLUE, linewidth=1.2, solid_capstyle="round")
    ax.scatter([100 * r["events"] / r["trials"] for _, r in rows], y, s=18, color=BLUE, zorder=3,
               edgecolors="white", linewidths=0.6, label="observed")
    ax.scatter([100 * r["expected_if_equal"] / r["trials"] for _, r in rows], y, s=40, marker="|", color=INK,
               zorder=4, label="expected if equal")
    ax.set_yticks(y, [m for m, _ in rows])
    ax.set_xlabel("right answers rejected by all three graders (%)")
    style(ax)
    ax.legend(loc="lower right")
    save(fig, "fig3_heterogeneity")


def fig3() -> None:
    p5 = load("p5_evidence")
    keys = [k for k in p5 if k != "config"]
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    x = np.arange(len(keys))
    for off, g, color, marker, name in ((-0.15, "mathverify", BLUE, "o", "Math-Verify"),
                                        (0.15, "xverify", VERM, "s", "xVerify")):
        med = [p5[k][g]["gamma_cal"]["median"] for k in keys]
        lo = [p5[k][g]["gamma_cal"]["p2.5"] for k in keys]
        hi = [p5[k][g]["gamma_cal"]["p97.5"] for k in keys]
        for xi, a, b in zip(x + off, lo, hi):
            ax.plot([xi, xi], [a, b], color=color, linewidth=1.2, solid_capstyle="round")
        ax.scatter(x + off, med, s=16, color=color, marker=marker, zorder=3, edgecolors="white", linewidths=0.5, label=name)
        ax.axhline(p5["22xall"][g]["gamma_cal"]["median"], color=color, linewidth=0.8, linestyle="--", zorder=1)
    ax.set_yscale("log")
    ax.set_xticks(x, [k.replace("x", "×") for k in keys], rotation=45, ha="right")
    ax.set_xlabel("models × labels per model")
    ax.set_ylabel(r"calibrated $\Gamma$")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.5)
    ax.legend(loc="upper right", ncol=2)
    save(fig, "fig4_evidence_cost")


def fig4() -> None:
    path = RES / "a11_proxy_reader.json"
    if not path.exists():
        return
    r = load("a11_proxy_reader")["xverify_as_incorrect"]["models"]
    rows = sorted(r.items(), key=lambda kv: kv[1]["E4"][0])
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    y = np.arange(len(rows))
    for yi, (_, v) in zip(y, rows):  # A14: valid bounds for E4, drawn behind the resampling intervals
        lo, hi = v["A14_per_pair"]["E4"]
        ax.plot([100 * lo, 100 * hi], [yi, yi], color=BLUE, alpha=0.22, linewidth=5, solid_capstyle="butt", zorder=1,
                label="reader + labels, valid bounds (A14)" if yi == 0 else None)
    for off, key, color, marker, name in ((0.2, "E1", GREEN, "^", "labels only"), (0.0, "E4", BLUE, "o", "reader + labels (PPI)")):
        for yi, (_, v) in zip(y + off, rows):
            ax.plot([100 * v[key][1], 100 * v[key][2]], [yi, yi], color=color, linewidth=1.1, solid_capstyle="round")
        ax.scatter([100 * v[key][0] for _, v in rows], y + off, s=16, color=color, marker=marker, zorder=3,
                   edgecolors="white", linewidths=0.5, label=name)
    flat = [yi for yi, (_, v) in zip(y, rows) if v["E4"][2] - v["E4"][1] < 1e-9]  # A12: zero-width E4 interval
    ax.scatter([100 * rows[int(yi)][1]["E4"][0] for yi in flat], flat, s=34, facecolors="white", edgecolors=BLUE,
               linewidths=0.9, zorder=4, label="reader + labels, zero-width interval")
    ax.scatter([100 * v["E2"] for _, v in rows], y - 0.2, s=18, color=INK, marker="x", linewidths=0.8, zorder=3,
               label="reader only")
    ax.scatter([100 * v["E3"] for _, v in rows], y - 0.2, s=16, color=PURPLE, marker="D", zorder=3,
               edgecolors="white", linewidths=0.5, label="corrected with VerifyBench rates")
    ax.set_yticks(y, [m.split("/")[-1] for m, _ in rows])
    ax.set_xlabel("MATH-Hard accuracy by the human reference (%)")
    style(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.11), ncol=2, frameon=False)
    save(fig, "fig6_reader")


BOARDS = (("oll_v2_mathhard", "OLL MATH-Hard", BLUE, "o"), ("oll_v1_gsm8k", "OLL GSM8K", VERM, "s"),
          ("helm_lite_gsm", "HELM GSM8K", GREEN, "^"), ("helm_lite_math", "HELM MATH", PURPLE, "D"))
REFS = (("verifybench", "VerifyBench", "-"), ("var", "VAR", "--"), ("pooled", "pooled", ":"))


def fig_curves() -> None:
    """A24: share of pairs certified as a function of Gamma, per board and grader, with the calibrated values."""
    path = RES / "a24_tipping.json"
    if not path.exists():
        return
    r = load("a24_tipping")
    grid = np.array(r["config"]["grid"])
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6), sharey=True, gridspec_kw={"wspace": 0.14})
    for ax, grader in zip(axes, ("mathverify", "xverify")):
        for key, ref, ls in REFS:
            g = r["config"]["references"][grader][key]
            ax.axvline(g, color=GREY, linestyle=ls, linewidth=0.9, zorder=1)
        for k, (name, label, color, marker) in enumerate(BOARDS):
            curve = 100 * np.array(r[f"{name}/{grader}"]["curve"])
            ax.plot(grid, curve, color=color, linewidth=1.2, label=label, zorder=2)
            ax.plot(grid[2 * k::10], curve[2 * k::10], linestyle="none", marker=marker, markersize=3.5, color=color,
                    markeredgecolor="white", markeredgewidth=0.4, zorder=3)
        ax.set_xscale("log")
        ax.set_xlim(1, 1000)
        ax.set_ylim(0, 100)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.text(0.98, 0.95, NAMES[grader], transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK)
        style(ax)
        ax.grid(axis="y", color="#E6E6E6", linewidth=0.5)
    axes[0].set_ylabel("pairs certified (%)")
    handles = [plt.Line2D([], [], color=c, marker=m, markersize=3.5, markeredgecolor="white", markeredgewidth=0.4,
                          linewidth=1.2, label=lab) for _, lab, c, m in BOARDS]
    handles += [plt.Line2D([], [], color=GREY, linestyle=ls, linewidth=0.9, label=rf"$\Gamma_{{\mathrm{{cal}}}}$ {ref}") for _, ref, ls in REFS]
    fig.supxlabel(r"$\Gamma$: how far grader error odds may differ between two models", fontsize=8, y=-0.04)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=4, frameon=False)
    save(fig, "fig1_certification_curves")


FRONT = (("helm_omni_math", "HELM Omni-MATH: GPT-4o vs Llama 3.1 judge", BLUE, "o"),
         ("arena_hard_v2_hard_prompt", "Arena-Hard hard prompts: GPT-4.1 vs Gemini 2.5 judge", VERM, "s"),
         ("arena_hard_v2_creative_writing", "Arena-Hard creative writing: same judges", GREEN, "^"),
         ("matharena_aime_2026", "MathArena AIME 2026: own grader vs Math-Verify", PURPLE, "D"))


def fig_frontier() -> None:
    """A25: share of pairs the second grader reverses, by the tipping point under the first grader (descriptive)."""
    path = RES / "a25_frontier.json"
    if not path.exists():
        return
    r = load("a25_frontier")
    labels = [r"$=1$", "1\u20132", "2\u20134", "4\u201310", r"$>10$"]
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    for k, (key, label, color, marker) in enumerate(FRONT):
        bins = r[key]["reversal_by_tipping"]
        xs = [i + (k - 1.5) * 0.06 for i, b in enumerate(bins) if b["reversed_share"] is not None]
        ys = [100 * b["reversed_share"] for b in bins if b["reversed_share"] is not None]
        ax.plot(xs, ys, color=color, linewidth=1.1, marker=marker, markersize=4.5, markeredgecolor="white",
                markeredgewidth=0.5, label=label)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlabel(r"tipping point $\Gamma^*$ of the pair under the first grader")
    ax.set_ylabel("reversed by second grader (%)")
    ax.set_ylim(bottom=0)
    style(ax)
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.5)
    ax.legend(loc="upper right", fontsize=7)
    save(fig, "fig5_frontier")


if __name__ == "__main__":
    for f in (fig1, fig2, fig_curves, fig3, fig_frontier, fig4):
        f()
    print("figures written to", FIG)
