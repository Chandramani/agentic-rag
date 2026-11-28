"""Evaluate the whole loop on labelled questions.

Three things are measured separately, because they fail separately:

- outcome:   did it answer when it should, and abstain when it should?
- retrieval: was a passage from the expected document among the kept evidence?
- answer:    does the answer contain the expected facts, and cite its sources?

A case is {"question", "expect_status", "expect_docs": [...], "expect_in_answer": [...]}.
"""
from __future__ import annotations

from .graph import ask


def evaluate(graph, cases: list[dict]) -> dict:
    rows = []
    for case in cases:
        state = ask(graph, case["question"])
        kept = {item.doc_id for item in state.get("evidence", [])}
        cited = {citation.split("#")[0] for citation in state.get("citations", [])}
        answer = state.get("answer", "").lower()
        expected_docs = set(case.get("expect_docs", []))
        row = {"question": case["question"], "status": state.get("status"),
               "attempts": state.get("attempt", 0),
               "status_ok": state.get("status") == case["expect_status"],
               "retrieval_ok": expected_docs <= kept if expected_docs else None,
               "cited_ok": expected_docs <= cited if expected_docs else None,
               "answer_ok": (all(text.lower() in answer for text in case["expect_in_answer"])
                             if case.get("expect_in_answer") else None)}
        row["passed"] = all(value is not False for key, value in row.items() if key.endswith("_ok"))
        rows.append(row)

    def rate(key: str) -> float | None:
        scored = [row[key] for row in rows if row[key] is not None]
        return sum(scored) / len(scored) if scored else None

    return {"cases": len(rows), "passed": sum(row["passed"] for row in rows),
            "outcome_accuracy": rate("status_ok"), "retrieval_hit_rate": rate("retrieval_ok"),
            "citation_hit_rate": rate("cited_ok"), "answer_accuracy": rate("answer_ok"),
            "average_attempts": sum(row["attempts"] for row in rows) / len(rows) if rows else 0.0,
            "rows": rows}


def format_report(report: dict) -> str:
    def percent(value) -> str:
        return "n/a" if value is None else f"{value:.0%}"

    lines = [f"Passed {report['passed']}/{report['cases']}",
             f"Outcome (answered or abstained correctly): {percent(report['outcome_accuracy'])}",
             f"Retrieval (expected document kept):        {percent(report['retrieval_hit_rate'])}",
             f"Citation (expected document cited):        {percent(report['citation_hit_rate'])}",
             f"Answer (expected facts present):           {percent(report['answer_accuracy'])}",
             f"Average rewrites per question:             {report['average_attempts']:.2f}"]
    for row in report["rows"]:
        if not row["passed"]:
            failed = [key[:-3] for key, value in row.items() if key.endswith("_ok") and value is False]
            lines.append(f"  FAIL {row['question']!r}: {', '.join(failed)}")
    return "\n".join(lines)
