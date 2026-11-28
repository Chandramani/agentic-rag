"""Run: python -m benchmarks.cloud --help"""

from __future__ import annotations

import argparse
import html
import json
import platform
import sqlite3
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from agentic_rag.brain import LLMBrain
from agentic_rag.judge import LLMJudge, validate

from .agent import agent_run
from .data import REVISION, CloudData, dump, prepare
from .retrieval import CloudIndex, retrieval_run


def load_model(spec):
    try:
        from langchain.chat_models import init_chat_model
    except ImportError as exc:
        raise ValueError(
            "Install langchain and your provider package to use --model/--judge-model"
        ) from exc
    return init_chat_model(spec, temperature=0, max_retries=0, timeout=60)


def save_report(output, report):
    dump(output / "report.json", report)
    retrieval = report["retrieval"]
    measures = list(next(iter(retrieval.values()))["aggregate"])
    rows = "".join(
        "<tr><td>"
        + html.escape(name)
        + "</td>"
        + "".join(
            f"<td>{run['aggregate'][name]:.4f}</td>" for run in retrieval.values()
        )
        + "</tr>"
        for name in measures
    )
    headers = "".join(f"<th>{html.escape(name)}</th>" for name in retrieval)
    agent = report.get("agent")
    details = []
    if agent:
        for row in agent["rows"]:
            details.append(
                f"<details><summary>{html.escape(row['id'])} · "
                f"{html.escape(row['answerability'])} · {html.escape(str(row['status']))}</summary>"
                f"<p>{html.escape(row['answer'])}</p><pre>"
                f"{html.escape(json.dumps(row['trace'], indent=2))}</pre></details>"
            )
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>MTRAG Cloud evaluation</title>
<style>body{{font:16px/1.6 system-ui;max-width:1100px;margin:40px auto;padding:20px;background:#f5f7fb;color:#172b45}}
table{{border-collapse:collapse;background:white;width:100%}}td,th{{padding:10px;border-bottom:1px solid #ddd;text-align:left}}
pre{{white-space:pre-wrap;overflow-wrap:anywhere}}details{{padding:15px;margin:10px 0;background:white}}summary{{cursor:pointer}}</style>
<h1>MTRAG Cloud evaluation</h1><p>{report["corpus_passages"]} indexed passages · {report["retrieval_queries"]} judged queries</p>
<p>Passage-level retrieval, exact upstream IDs. Last-turn and upstream rewritten inputs are different experimental conditions.
Sparse labels: unjudged results are not proven irrelevant. No reference evidence is injected into retrieval or generation.</p>
<table><tr><th>Metric</th>{headers}</tr>{rows}</table><h2>Agent loop</h2>
<p>{html.escape(agent["backend"]) if agent else "Not run"}</p>
<p>Reference token F1 is a lexical diagnostic, not factual correctness. Judge pass rates apply only to answered tasks;
judge errors remain in their denominators. Partial tasks have no forced answered/abstained status target.</p>
<pre>{html.escape(json.dumps(agent["summary"], indent=2)) if agent else ""}</pre>
<h2>Per-task traces</h2>{"".join(details)}<p>Upstream revision: {REVISION}</p></html>"""
    (output / "report.html").write_text(page)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Public MTRAG Cloud evaluation on the existing agent graph"
    )
    parser.add_argument("--data", default="data/mtrag-cloud")
    parser.add_argument("--output", default="runs/mtrag-cloud")
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="download/verify pinned data before evaluating",
    )
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument(
        "--input-mode", choices=["history", "lastturn", "rewrite"], default="history"
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="agent smoke-test tasks only; retrieval still uses all queries",
    )
    parser.add_argument(
        "--model", help="LangChain model specification, e.g. anthropic:MODEL"
    )
    parser.add_argument(
        "--judge-model", help="independent model for semantic answer evaluation"
    )
    parser.add_argument("--judge-labels", default="examples/judge_labels.json")
    parser.add_argument("--judge-min-agreement", type=float, default=0.8)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--min-status", type=float)
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1 or args.max_attempts < 0:
        parser.error("--limit must be positive and --max-attempts nonnegative")
    if not 0 <= args.judge_min_agreement <= 1 or (
        args.min_status is not None and not 0 <= args.min_status <= 1
    ):
        parser.error("Thresholds must be between 0 and 1")
    if args.retrieval_only and (
        args.model or args.judge_model or args.min_status is not None
    ):
        parser.error("Agent model/judge/status options require an agent run")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    index = None
    try:
        if args.prepare:
            prepare(args.data)
        data = CloudData.load(args.data)
        index = CloudIndex(data, output / "index.sqlite")
        calibration = None
        judge = None
        if args.judge_model:
            judge = LLMJudge(load_model(args.judge_model))
            calibration = validate(
                judge, json.loads(Path(args.judge_labels).read_text())
            )
            dump(output / "judge-calibration.json", calibration)
            if (
                calibration["errors"]
                or calibration["agreement"] is None
                or calibration["agreement"] < args.judge_min_agreement
            ):
                raise ValueError(
                    "Judge calibration failed; no answer-quality scores will be accepted"
                )
        report = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "upstream_revision": REVISION,
            "fingerprint": data.fingerprint,
            "corpus_passages": len(data.corpus),
            "retrieval_queries": len(data.queries),
            "cloud_tasks": len(data.tasks),
            "reference_provenance": "All Cloud targets verified against accepted original conversations; model-assisted answers with human review",
            "judge_calibration": calibration,
            "environment": {
                "python": platform.python_version(),
                "sqlite": sqlite3.sqlite_version,
                **{
                    p: version(p)
                    for p in ("langgraph", "langchain-core", "ir-measures")
                },
            },
            "model": args.model,
            "judge_model": args.judge_model,
            "retrieval": {},
        }
        for variant in ("lastturn", "rewrite"):
            run = retrieval_run(data, index, variant)
            report["retrieval"][variant] = run
            print(variant, json.dumps(run["aggregate"]), flush=True)
        if not args.retrieval_only:
            brain = LLMBrain(load_model(args.model)) if args.model else None
            report["agent"] = agent_run(
                data,
                index,
                args.input_mode,
                brain,
                judge,
                args.limit,
                args.max_attempts,
                progress=lambda done, total: (
                    print(f"Agent tasks: {done}/{total}", flush=True)
                    if done % 25 == 0 or done == total
                    else None
                ),
            )
            print("agent", json.dumps(report["agent"]["summary"]), flush=True)
        save_report(output, report)
        print(f"Report: {output / 'report.html'}")
        agent_summary = report.get("agent", {}).get("summary", {})
        errors = agent_summary.get("errors", 0) or any(
            r["errors"] for r in report["retrieval"].values()
        )
        if agent_summary.get("judge"):
            errors |= any(r["errors"] for r in agent_summary["judge"].values())
        if args.min_status is not None:
            status = agent_summary.get("status_accuracy")
            errors |= status is None or status < args.min_status
        return 2 if errors else 0
    except Exception as exc:
        print(f"Cloud benchmark failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if index:
            index.close()


if __name__ == "__main__":
    sys.exit(main())
