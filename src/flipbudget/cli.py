"""CLI.

flipbudget correct <records.json> <audit.json> -- corrects a benchmark's reported accuracy for scorer
misclassification, given a records file and an audit file in the schemas documented in the README.

flipbudget certify <verdicts.csv> --grader xverify -- certifies every pairwise ordering of a board against grader
error (the odds bound), from a CSV with columns model, item, verdict for one grader.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys

from .inference import corrected_interval
from .odds_bound import GAMMA_CAL, certify, read_long


def main() -> None:
    parser = argparse.ArgumentParser(prog="flipbudget")
    sub = parser.add_subparsers(dest="command", required=True)

    correct = sub.add_parser(
        "correct", help="correct one model's accuracy for scorer misclassification"
    )
    correct.add_argument("records", help="JSON file: a list of 0/1 scorer verdicts")
    correct.add_argument(
        "audit",
        help="JSON file: {'ystar': [0/1,...], 'yhat': [0/1,...]} paired audit labels",
    )
    correct.add_argument("--n-boot", type=int, default=1000)
    correct.add_argument("--seed", type=int, default=0)

    cert = sub.add_parser("certify", help="certify pairwise orderings against grader error (odds bound)")
    cert.add_argument("verdicts", help="CSV with columns model, item, verdict (1 accepted; 0 or -1 rejected)")
    gam = cert.add_mutually_exclusive_group(required=True)
    gam.add_argument("--grader", choices=sorted(GAMMA_CAL), help="use this grader's Gamma_cal from VerifyBench")
    gam.add_argument("--gamma", type=float, help="any bound on the error odds ratio between two models (>= 1)")
    cert.add_argument("--simultaneous", action="store_true", help="Bonferroni limit over all pairs of the board")
    cert.add_argument("--out", help="output CSV (default: standard output)")

    args = parser.parse_args()
    if args.command == "certify":
        gamma = GAMMA_CAL[args.grader] if args.grader else args.gamma
        if gamma < 1:
            parser.error("--gamma must be at least 1")
        rows = certify(*read_long(args.verdicts), gamma, args.simultaneous)
        out = open(args.out, "w", newline="", encoding="utf-8") if args.out else sys.stdout
        writer = csv.DictWriter(out, fieldnames=list(rows[0]) if rows else ["model_a"])
        writer.writeheader()
        writer.writerows(rows)
        if args.out:
            out.close()
        n = sum(r["certified"] for r in rows)
        print(f"{n} of {len(rows)} pairs certified at gamma {gamma:.3f}", file=sys.stderr)
        return
    if args.command == "correct":
        with open(args.records) as f:
            records = json.load(f)
        with open(args.audit) as f:
            audit = json.load(f)
        result = corrected_interval(
            records, audit["ystar"], audit["yhat"],
            n_boot=args.n_boot, seed=args.seed,
        )
        json.dump(result, sys.stdout, indent=2)
        print()


if __name__ == "__main__":
    main()
