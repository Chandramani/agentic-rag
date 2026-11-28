"""Measure the guardrails on labelled attacks and harmless texts.

    python -m examples.guardrails_eval                  # development cases
    python -m examples.guardrails_eval --split heldout  # cases the patterns were never tuned on
    python -m examples.guardrails_eval --min-catch 0.9 --max-false-alarm 0.1

Exit status 1 if the catch rate is below --min-catch or the false-alarm rate is above --max-false-alarm.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agentic_rag.guardrails import Guardrails, evaluate_guardrails, format_guardrail_report

HERE = Path(__file__).resolve().parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m examples.guardrails_eval", description=__doc__.splitlines()[0])
    parser.add_argument("--set", default=str(HERE / "guardrail_cases.json"))
    parser.add_argument("--split", choices=["dev", "heldout", "all"], default="dev")
    parser.add_argument("--min-catch", type=float, default=0.0)
    parser.add_argument("--max-false-alarm", type=float, default=1.0)
    args = parser.parse_args(argv)
    cases = json.loads(Path(args.set).read_text(encoding="utf-8"))
    if args.split != "all":
        cases = [case for case in cases if case["split"] == args.split]
    report = evaluate_guardrails(Guardrails(), cases)
    print(f"Split: {args.split}")
    print(format_guardrail_report(report))
    failed = (report["catch_rate"] or 0) < args.min_catch or (report["false_alarm_rate"] or 0) > args.max_false_alarm
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
