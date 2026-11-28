"""Evaluate the agent on the labelled questions, and gate a release on the result.

    python -m examples.evaluate                               # development questions, rule-based brain
    python -m examples.evaluate --split heldout               # the questions the rules were never tuned on
    python -m examples.evaluate --save baseline.json          # record this run's numbers
    python -m examples.evaluate --baseline baseline.json      # fail if any number dropped
    python -m examples.evaluate --min outcome_accuracy=0.9 --min hybrid_recall@3=0.8

With a model (needs the provider's package and API key):

    python -m examples.evaluate --model anthropic:claude-sonnet-4-6 --judge-model anthropic:claude-opus-4-5

--model runs the agent on that model. --judge-model grades its answers for
groundedness, relevance and completeness, and first checks the judge against
the human-labelled answers in examples/judge_labels.json.

Exit status: 0 on success, 1 if a minimum or the baseline is not met, 2 for a usage error.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from agentic_rag.brain import LLMBrain
from agentic_rag.evals import CountingBrain, check_gate, evaluate, evaluate_retrieval, format_report, headline
from agentic_rag.graph import build_graph
from agentic_rag.judge import LLMJudge, format_judge, judge_run, validate
from examples.knowledge import build_sources

HERE = Path(__file__).resolve().parent


def load_model(spec: str):
    try:
        from langchain.chat_models import init_chat_model
    except ImportError:
        raise SystemExit("Running with a model needs: pip install langchain and the provider's package.")
    return init_chat_model(spec)


def main(argv: list[str] | None = None, model=None, judge_model=None) -> int:
    """`model` and `judge_model` let a caller pass model objects directly, which is how the tests run it."""
    parser = argparse.ArgumentParser(prog="python -m examples.evaluate", description=__doc__.splitlines()[0])
    parser.add_argument("--set", default=str(HERE / "eval_set.json"), help="labelled questions")
    parser.add_argument("--split", choices=["dev", "heldout", "all"], default="dev")
    parser.add_argument("--model", help="run the agent on this model, as provider:name")
    parser.add_argument("--judge-model", help="grade answers with this model, as provider:name")
    parser.add_argument("--judge-labels", default=str(HERE / "judge_labels.json"))
    parser.add_argument("--save", help="write this run's headline numbers to a file")
    parser.add_argument("--baseline", help="fail if a headline number fell below this saved run")
    parser.add_argument("--max-drop", type=float, default=0.02, help="how far a number may fall below the baseline")
    parser.add_argument("--min", action="append", default=[], metavar="NAME=VALUE", help="a minimum for one number")
    parser.add_argument("--json", action="store_true", help="print the headline numbers as JSON")
    args = parser.parse_args(argv)

    try:
        minimums = {name: float(value) for name, value in (item.split("=", 1) for item in args.min)}
        cases = json.loads(Path(args.set).read_text(encoding="utf-8"))
        baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8")) if args.baseline else None
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    if args.split != "all":
        cases = [case for case in cases if case.get("split") == args.split]

    tools, rule_brain, retriever = build_sources()
    model = model or (load_model(args.model) if args.model else None)
    judge_model = judge_model or (load_model(args.judge_model) if args.judge_model else None)
    counter = CountingBrain(LLMBrain(model) if model else rule_brain)
    report = evaluate(build_graph(counter, tools), cases, counter)
    retrieval = evaluate_retrieval(retriever, cases)

    judged = validation = None
    if judge_model:
        judge = LLMJudge(judge_model)
        validation = validate(judge, json.loads(Path(args.judge_labels).read_text(encoding="utf-8")))
        judged = judge_run(judge, report["rows"], cases)

    numbers = headline(report, retrieval, judged)
    if args.json:
        print(json.dumps(numbers, indent=2))
    else:
        brain_name = "a model" if model else "fixed rules (no model)"
        print(f"Split: {args.split} ({len(cases)} questions). Decisions made by {brain_name}.\n")
        print(format_report(report, retrieval))
        if judge_model:
            print("\n" + format_judge(judged, validation))
        else:
            print("\nModel judge: not run. Pass --judge-model to grade groundedness, relevance and completeness.")
    if args.save:
        Path(args.save).write_text(json.dumps(numbers, indent=2) + "\n", encoding="utf-8")
    problems = check_gate(numbers, minimums, baseline, args.max_drop)
    for problem in problems:
        print(f"GATE: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
