"""Command-line interface; exit codes make the report suitable for CI."""
import argparse
import json
from pathlib import Path
import sys
from core import load_cases
from runner import compare, evaluate, summarize


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=["baseline", "regressed"], default="baseline")
    parser.add_argument("--backend", choices=["local", "celery"], default="local")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--min-pass-rate", type=float, default=1.0)
    parser.add_argument("--allow-regression", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if not 0 <= args.min_pass_rate <= 1:
        parser.error("--min-pass-rate must be between 0 and 1")
    try:
        cases = load_cases(args.dataset)
        baseline = evaluate(cases, "baseline", args.backend, args.workers, args.timeout)
        candidate = evaluate(cases, args.candidate, args.backend, args.workers, args.timeout)
        report = {
            "demo": "synthetic fixtures; no live model or production measurements",
            "candidate_profile": args.candidate,
            "baseline": summarize(baseline),
            "candidate": summarize(candidate),
            "regression": compare(baseline, candidate),
        }
        report["gate_passed"] = bool(
            report["candidate"]["pass_rate"] >= args.min_pass_rate
            and (args.allow_regression or not report["regression"]["new_failures"])
        )
        document = json.dumps(report, indent=2)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(document + "\n", encoding="utf-8")
        print(document)
        return 0 if report["gate_passed"] else 1
    except Exception as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
