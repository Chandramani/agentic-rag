"""Evaluate the agent: the whole loop, each step inside it, and the retrieval under it.

A single "did it get the right answer" number can't tell you what to fix. So the
evaluation is layered, and every layer has a right answer that needs no model:

- End to end: did it answer, abstain or reply directly as it should; was the
  needed document kept and cited; are the expected facts in the answer.
- Per step, read from the trace:
    routing   did the first plan include a tool that can answer the question?
    grading   of the passages kept, how many were relevant (precision); of the
              relevant ones retrieved, how many were kept (recall)?
    rewriting of the questions that needed a rewrite, how many ended correct?
- Abstention: precision (when it declined, was declining right?) and recall
  (of the questions it should have declined, how many did it?).
- Retrieval alone: recall@k and MRR for keyword, semantic and hybrid search, with
  the agent out of the picture.
- Cost: tool calls, decisions and rewrites per question.

What these can't judge, whether an answer is supported and complete, is the
model judge's job (judge.py).

A case is a dict: {"id", "question", "expect_status", "must_retrieve": [doc ids],
"expect_tools": [tools that can answer it], "expect_in_answer": [...],
"reference_answer", "kind", "split"}. The older key "expect_docs" still works.
"""
from __future__ import annotations

import re
from collections import defaultdict

from .brain import terms
from .graph import ask
from .retrieval import HybridRetriever

BRAIN_METHODS = ("plan", "direct", "grade", "rewrite", "generate", "check")


class CountingBrain:
    """Wraps a brain and counts its decisions. With a model-backed brain each one is a model call."""

    def __init__(self, brain):
        self._brain = brain
        self.calls: dict[str, int] = defaultdict(int)

    def __getattr__(self, name):
        target = getattr(self._brain, name)
        if name not in BRAIN_METHODS:
            return target

        def counted(*args, **kwargs):
            self.calls[name] += 1
            return target(*args, **kwargs)
        return counted

    @property
    def total(self) -> int:
        return sum(self.calls.values())


def lexical_support(answer: str, evidence: list) -> float | None:
    """Share of cited sentences whose content words mostly appear in the passage they cite.

    A cheap, exact proxy for groundedness: it catches an answer that cites a
    passage for words the passage doesn't contain. It can't tell a faithful
    paraphrase from an unfaithful one; the model judge is for that.
    """
    checked = supported = 0
    for sentence, number in re.findall(r"([^\[\]]+?)\s*\[(\d+)\]", answer):
        index = int(number) - 1
        words = terms(sentence)
        if not words or not 0 <= index < len(evidence):
            continue
        checked += 1
        passage = terms(f"{evidence[index].title} {evidence[index].text}")
        supported += len(words & passage) / len(words) >= 0.7
    return supported / checked if checked else None


def run_case(graph, case: dict, counter: CountingBrain | None = None) -> dict:
    """Run one case and score everything that can be scored without a model."""
    before = counter.total if counter else 0
    state = ask(graph, case["question"])
    must = set(case.get("must_retrieve", case.get("expect_docs", [])))
    evidence = state.get("evidence", [])
    kept = {item.doc_id for item in evidence}
    cited = {citation.split("#")[0] for citation in state.get("citations", [])}
    answer = state.get("answer", "")
    trace = state.get("trace", [])
    plans = [row for row in trace if row["step"] == "plan"]
    grades = [row for row in trace if row["step"] == "grade"]

    first_tools = set(plans[0].get("tools", [])) if plans else set()
    expected_tools = set(case.get("expect_tools", []))
    relevant_seen = {cid for row in grades for cid in row.get("candidates", []) if cid.split("#")[0] in must}
    kept_ids = {item.id for item in evidence}
    row = {
        "id": case.get("id", case["question"]), "question": case["question"], "kind": case.get("kind", ""),
        "status": state.get("status"), "answer": answer, "attempts": state.get("attempt", 0),
        "tool_calls": len(state.get("searched", [])), "decisions": (counter.total - before) if counter else None,
        "evidence": [{"id": item.id, "title": item.title, "text": item.text} for item in evidence],
        "status_ok": state.get("status") == case["expect_status"],
        "retrieval_ok": must <= kept if must else None,
        "cited_ok": must <= cited if must else None,
        "answer_ok": (all(text.lower() in answer.lower() for text in case["expect_in_answer"])
                      if case.get("expect_in_answer") else None),
        "routing_ok": bool(first_tools & expected_tools) if expected_tools else None,
        "grade_kept": len(kept_ids), "grade_kept_relevant": len(kept_ids & relevant_seen),
        "grade_relevant_seen": len(relevant_seen),
        "support": lexical_support(answer, evidence) if state.get("status") == "answered" else None,
    }
    row["passed"] = all(row[key] is not False for key in ("status_ok", "retrieval_ok", "cited_ok", "answer_ok"))
    return row


def _rate(rows: list[dict], key: str) -> float | None:
    scored = [row[key] for row in rows if row[key] is not None]
    return sum(scored) / len(scored) if scored else None


def evaluate(graph, cases: list[dict], counter: CountingBrain | None = None) -> dict:
    rows = [run_case(graph, case, counter) for case in cases]
    answerable = [row for row, case in zip(rows, cases) if case["expect_status"] == "answered"]
    kept = sum(row["grade_kept"] for row in answerable)
    kept_relevant = sum(row["grade_kept_relevant"] for row in answerable)
    relevant_seen = sum(row["grade_relevant_seen"] for row in answerable)

    declined = [row for row in rows if row["status"] == "abstained"]
    should_decline = [row for row, case in zip(rows, cases) if case["expect_status"] == "abstained"]
    right_declines = [row for row in should_decline if row["status"] == "abstained"]
    rewritten = [row for row in answerable if row["attempts"] > 0]

    by_kind: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_kind[row["kind"] or "unlabelled"].append(row)
    n = len(rows) or 1
    return {
        "cases": len(rows), "passed": sum(row["passed"] for row in rows),
        "outcome_accuracy": _rate(rows, "status_ok"), "retrieval_hit_rate": _rate(rows, "retrieval_ok"),
        "citation_hit_rate": _rate(rows, "cited_ok"), "answer_accuracy": _rate(rows, "answer_ok"),
        "average_attempts": sum(row["attempts"] for row in rows) / n,
        "steps": {
            "routing_accuracy": _rate(rows, "routing_ok"),
            "grader_precision": kept_relevant / kept if kept else None,
            "grader_recall": kept_relevant / relevant_seen if relevant_seen else None,
            "rewrites_needed": len(rewritten),
            "rewrite_recovery_rate": sum(row["passed"] for row in rewritten) / len(rewritten) if rewritten else None,
            "lexical_support": _rate(rows, "support"),
        },
        "abstention": {
            "precision": len(right_declines) / len(declined) if declined else None,
            "recall": len(right_declines) / len(should_decline) if should_decline else None,
            "declined": len(declined), "should_decline": len(should_decline),
        },
        "cost": {
            "tool_calls_per_question": sum(row["tool_calls"] for row in rows) / n,
            "decisions_per_question": (sum(row["decisions"] for row in rows) / n) if counter else None,
            "rewrites_per_question": sum(row["attempts"] for row in rows) / n,
        },
        "by_kind": {kind: {"passed": sum(r["passed"] for r in group), "cases": len(group)}
                    for kind, group in sorted(by_kind.items())},
        "rows": rows,
    }


def evaluate_retrieval(retriever: HybridRetriever, cases: list[dict], modes=("keyword", "semantic", "hybrid"),
                       ks=(1, 3, 5)) -> dict:
    """Recall@k and MRR per search mode, over the whole corpus, with no agent involved.

    Only documents in the retriever count: a case whose answer lives in a database
    table is skipped. Ranks are by document, so two chunks of one document count once.
    """
    scored_cases = []
    for case in cases:
        needed = [d for d in case.get("must_retrieve", []) if any(c.doc_id == d for c in retriever.chunks.values())]
        if needed:
            scored_cases.append((case["question"], set(needed)))
    report = {"cases": len(scored_cases)}
    for mode in modes:
        recalls = {k: 0.0 for k in ks}
        reciprocal = 0.0
        for question, needed in scored_cases:
            ranked: list[str] = []
            for chunk, _ in retriever.search(question, k=30, mode=mode):
                if chunk.doc_id not in ranked:
                    ranked.append(chunk.doc_id)
            for k in ks:
                recalls[k] += len(needed & set(ranked[:k])) / len(needed)
            first = next((position for position, doc in enumerate(ranked, start=1) if doc in needed), None)
            reciprocal += 1 / first if first else 0.0
        count = len(scored_cases) or 1
        report[mode] = {**{f"recall@{k}": recalls[k] / count for k in ks}, "mrr": reciprocal / count}
    return report


def headline(report: dict, retrieval: dict | None = None, judged: dict | None = None) -> dict:
    """The numbers a release gate compares, as one flat dict. Higher is better for every one."""
    numbers = {key: report[key] for key in ("outcome_accuracy", "retrieval_hit_rate", "citation_hit_rate", "answer_accuracy")}
    numbers.update({key: report["steps"][key] for key in ("routing_accuracy", "grader_precision", "grader_recall")})
    numbers.update({f"abstention_{key}": report["abstention"][key] for key in ("precision", "recall")})
    if retrieval:
        numbers.update({"hybrid_recall@3": retrieval["hybrid"]["recall@3"], "hybrid_mrr": retrieval["hybrid"]["mrr"]})
    if judged:
        numbers.update({f"judge_{name}": value["pass_rate"] for name, value in judged["criteria"].items()})
    return {key: round(value, 4) for key, value in numbers.items() if value is not None}


def check_gate(numbers: dict, minimums: dict | None = None, baseline: dict | None = None,
               max_drop: float = 0.02) -> list[str]:
    """Reasons the run should fail a release gate. Empty means it passes."""
    problems = []
    for name, floor in (minimums or {}).items():
        if name not in numbers:
            problems.append(f"{name} was not measured, so its minimum of {floor} can't be met")
        elif numbers[name] < floor:
            problems.append(f"{name} is {numbers[name]:.2f}, below the minimum of {floor:.2f}")
    for name, before in (baseline or {}).items():
        if name in numbers and numbers[name] < before - max_drop:
            problems.append(f"{name} fell from {before:.2f} to {numbers[name]:.2f}")
    return problems


def _percent(value) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def format_report(report: dict, retrieval: dict | None = None) -> str:
    steps, abstention, cost = report["steps"], report["abstention"], report["cost"]
    lines = [f"Passed {report['passed']}/{report['cases']}",
             f"Outcome (answered or abstained correctly): {_percent(report['outcome_accuracy'])}",
             f"Retrieval (expected document kept):        {_percent(report['retrieval_hit_rate'])}",
             f"Citation (expected document cited):        {_percent(report['citation_hit_rate'])}",
             f"Answer (expected facts present):           {_percent(report['answer_accuracy'])}",
             f"Average rewrites per question:             {report['average_attempts']:.2f}", "",
             "By step",
             f"  Routing: first plan had a tool that can answer   {_percent(steps['routing_accuracy'])}",
             f"  Grading: kept passages that were relevant        {_percent(steps['grader_precision'])}",
             f"  Grading: relevant passages that were kept        {_percent(steps['grader_recall'])}",
             f"  Rewriting: questions that needed it              {steps['rewrites_needed']}, "
             f"of which ended correct {_percent(steps['rewrite_recovery_rate'])}",
             f"  Cited sentences supported by their passage       {_percent(steps['lexical_support'])} (word overlap)", "",
             f"Abstention: precision {_percent(abstention['precision'])}, recall {_percent(abstention['recall'])} "
             f"(declined {abstention['declined']}, should have declined {abstention['should_decline']})",
             f"Cost per question: {cost['tool_calls_per_question']:.1f} tool calls, "
             + (f"{cost['decisions_per_question']:.1f} decisions, " if cost["decisions_per_question"] is not None else "")
             + f"{cost['rewrites_per_question']:.2f} rewrites", "",
             "By kind of question: " + ", ".join(f"{kind} {v['passed']}/{v['cases']}" for kind, v in report["by_kind"].items())]
    if retrieval:
        lines += ["", f"Retrieval alone ({retrieval['cases']} questions, whole corpus)",
                  f"  {'mode':<10}{'recall@1':>10}{'recall@3':>10}{'recall@5':>10}{'MRR':>8}"]
        for mode in ("keyword", "semantic", "hybrid"):
            if mode in retrieval:
                m = retrieval[mode]
                lines.append(f"  {mode:<10}{m['recall@1']:>10.0%}{m['recall@3']:>10.0%}{m['recall@5']:>10.0%}{m['mrr']:>8.2f}")
    for row in report["rows"]:
        if not row["passed"]:
            failed = [key[:-3] for key in ("status_ok", "retrieval_ok", "cited_ok", "answer_ok") if row[key] is False]
            lines.append(f"  FAIL {row['question']!r}: {', '.join(failed)}")
    return "\n".join(lines)
