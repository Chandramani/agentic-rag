"""Evaluate the existing agent graph without pretending lexical scores judge truth."""

from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import asdict

from agentic_rag.brain import RuleBrain
from agentic_rag.evals import CountingBrain
from agentic_rag.graph import ask, build_graph
from agentic_rag.guardrails import Guardrails
from agentic_rag.judge import CRITERIA

from .data import question


def token_f1(answer, reference):
    def tokens(text):
        text = re.sub(r"\[\d+\]", "", text.lower())
        return Counter(re.findall(r"\w+", text))

    a, b = tokens(answer), tokens(reference)
    common = sum((a & b).values())
    if not a or not b:
        return float(a == b)
    precision, recall = common / sum(a.values()), common / sum(b.values())
    return 2 * precision * recall / (precision + recall) if common else 0.0


def judge_answer(judge, question_text, state, reference):
    results = {}
    for criterion in CRITERIA:
        try:
            results[criterion] = judge.judge(
                criterion,
                question_text,
                state.get("answer", ""),
                [e.text for e in state.get("evidence", [])],
                reference,
            )
        except Exception as exc:
            results[criterion] = {
                "passed": None,
                "error": True,
                "reason": type(exc).__name__,
            }
    return results


def agent_run(
    data,
    index,
    input_mode="history",
    model=None,
    judge=None,
    limit=None,
    max_attempts=2,
    evidence_k=5,
    progress=None,
):
    selected = sorted(data.tasks)
    if input_mode == "rewrite":
        selected = [qid for qid in selected if qid in data.queries]
    if limit is not None:
        selected = selected[:limit]
    if not selected:
        raise ValueError("No selected tasks")
    counter = CountingBrain(model or RuleBrain([], "search_cloud"))
    # Public benchmark histories exceed the demo's short-question limit. No other policy is disabled.
    graph = build_graph(
        counter,
        [index.tool(data.corpus, evidence_k)],
        max_attempts=max_attempts,
        guardrails=Guardrails(max_question_chars=16000),
    )
    rows = []
    for qid in selected:
        task = data.tasks[qid]
        label = task["Answerability"][0]
        reference = task["targets"][0]["text"]
        prompt = question(task, input_mode, data.queries.get(qid))
        started, before = time.perf_counter(), counter.total
        error = None
        try:
            state = ask(graph, prompt)
        except Exception as exc:
            error, state = type(exc).__name__, {"status": "error", "answer": ""}
        evidence = {e.id for e in state.get("evidence", [])}
        cited = set(state.get("citations", []))
        relevant = {p for p, score in data.qrels.get(qid, {}).items() if score > 0}
        expected = {
            "ANSWERABLE": "answered",
            "UNANSWERABLE": "abstained",
            "CONVERSATIONAL": "direct",
        }.get(label)
        row = {
            "id": qid,
            "conversation_id": task["conversation_id"],
            "answerability": label,
            "status": state.get("status"),
            "status_ok": state.get("status") == expected if expected else None,
            "error": error,
            "answer": state.get("answer", ""),
            "reference_token_f1": (
                token_f1(state.get("answer", ""), reference)
                if state.get("status") == "answered"
                else 0.0
            )
            if label in ("ANSWERABLE", "PARTIAL")
            else None,
            "evidence_recall": len(evidence & relevant) / len(relevant)
            if relevant
            else None,
            "citation_recall": len(cited & relevant) / len(relevant)
            if relevant
            else None,
            "citation_precision": len(cited & relevant) / len(cited)
            if relevant and cited
            else None,
            "citation_ids_valid": cited.issubset(evidence),
            "unjudged_kept": len(evidence - relevant),
            "evidence": [asdict(e) for e in state.get("evidence", [])],
            "citations": list(state.get("citations", [])),
            "trace": state.get("trace", []),
            "guardrail_events": state.get("guardrail_events", []),
            "tool_calls": len(state.get("searched", [])),
            "decisions": counter.total - before,
            "rewrites": state.get("attempt", 0),
            "latency_ms": (time.perf_counter() - started) * 1000,
        }
        if judge and state.get("status") == "answered":
            row["judge"] = judge_answer(judge, prompt, state, reference)
        rows.append(row)
        if progress:
            progress(len(rows), len(selected))
    return {
        "input_mode": input_mode,
        "fingerprint": data.fingerprint,
        "backend": "model"
        if model
        else "offline RuleBrain (extractive stand-in, not an LLM)",
        "selected_tasks": len(selected),
        "available_tasks": len(data.tasks),
        "config": {
            "max_attempts": max_attempts,
            "evidence_k": evidence_k,
            "max_question_chars": 16000,
            "teacher_forced_history": input_mode == "history",
        },
        "summary": summarize(rows),
        "rows": rows,
    }


def summarize(rows):
    def mean(key):
        values = [row[key] for row in rows if row.get(key) is not None]
        return sum(values) / len(values) if values else None

    negatives = [r for r in rows if r["answerability"] == "UNANSWERABLE"]
    declines = [r for r in rows if r["status"] == "abstained"]
    correct_declines = sum(r["status"] == "abstained" for r in negatives)
    summary = {
        "tasks": len(rows),
        "errors": sum(r["error"] is not None for r in rows),
        "status_accuracy": mean("status_ok"),
        "reference_token_f1": mean("reference_token_f1"),
        "evidence_recall": mean("evidence_recall"),
        "citation_recall": mean("citation_recall"),
        "citation_precision": mean("citation_precision"),
        "citation_ids_valid": mean("citation_ids_valid"),
        "abstention_precision": sum(
            r["answerability"] == "UNANSWERABLE" for r in declines
        )
        / len(declines)
        if declines
        else None,
        "abstention_recall": correct_declines / len(negatives) if negatives else None,
        "by_answerability": {},
        "mean_tool_calls": mean("tool_calls"),
        "mean_decisions": mean("decisions"),
        "mean_rewrites": mean("rewrites"),
    }
    for label in sorted({r["answerability"] for r in rows}):
        group = [r for r in rows if r["answerability"] == label]
        summary["by_answerability"][label] = {
            "tasks": len(group),
            "statuses": dict(Counter(r["status"] for r in group)),
        }
    judged = [r for r in rows if "judge" in r]
    summary["judge"] = (
        {
            criterion: {
                "attempted": len(judged),
                "passed": sum(r["judge"][criterion]["passed"] is True for r in judged),
                "errors": sum(r["judge"][criterion]["error"] for r in judged),
                "pass_rate_including_errors": sum(
                    r["judge"][criterion]["passed"] is True for r in judged
                )
                / len(judged)
                if judged
                else None,
            }
            for criterion in CRITERIA
        }
        if judged
        else None
    )
    return summary
