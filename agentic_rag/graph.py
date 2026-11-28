"""The agent loop, as a LangGraph state machine.

    plan -> retrieve -> grade -> generate -> check -> done
      ^                   |                    |
      |                   v                    v
      +---- rewrite <-----+--------------------+
                 (too little evidence, or the answer didn't hold up)

    After `max_attempts` rewrites, or when a new plan holds no search that hasn't
    already been run, the agent abstains instead of guessing.

Each node does one thing and returns only the state it changed:

- plan:     choose tools and queries for this attempt.
- retrieve: run them and pool the evidence, without duplicates.
- grade:    drop evidence that isn't relevant; keep the best few.
- generate: write an answer that cites the kept evidence.
- check:    confirm the answer is grounded and addresses the question.
- rewrite:  change the query using what went wrong, and go round again.
- abstain:  say what was searched and that it wasn't enough.

Two guards run in code, not in the model: citations must point at evidence that
was actually kept, and an answer with no citations is never accepted.

Guardrails (guardrails.py) sit at the three boundaries: the question is screened
before planning, retrieved passages before grading, and the answer before it is
returned. They add a trace row only when one fires.
"""
from __future__ import annotations

import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .brain import Brain, terms
from .corpus import Evidence
from .guardrails import BLOCK, BLOCKED_INPUT, BLOCKED_OUTPUT, Guardrails
from .tools import Tool


class RAGState(TypedDict, total=False):
    question: str
    query: str                 # the current search query; starts as the question
    attempt: int               # rewrites so far
    plan: list[dict]
    searched: list[str]        # "tool: query" for every call made
    candidates: list[Evidence]
    evidence: list[Evidence]   # graded and kept
    answer: str
    citations: list[str]       # ids of the evidence the answer cites
    feedback: str              # why the last attempt fell short
    exhausted: bool            # the last plan held no search that hadn't been run already
    status: str                # "answered", "abstained", "direct" or "blocked"
    guardrail_events: list[dict]   # every guardrail that fired: stage, rule, action, detail
    trace: list[dict]


def _rank(question: str, items: list[Evidence]) -> list[Evidence]:
    """Order evidence from different tools on one scale: coverage of the question's terms."""
    wanted = terms(question)

    def coverage(item: Evidence) -> float:
        return len(wanted & terms(f"{item.title} {item.text}")) / len(wanted) if wanted else 0.0

    return sorted(items, key=lambda item: (-coverage(item), item.id))


def build_graph(brain: Brain, tools: list[Tool], max_attempts: int = 2, max_context: int = 6,
                guardrails: Guardrails | None | bool = True):
    """Compile the loop. `max_attempts` is how many times the query may be rewritten.

    Guardrails are on by default. Pass your own `Guardrails(...)` to change the policy, or
    `guardrails=False` to run without them.
    """
    by_name = {tool.name: tool for tool in tools}
    guard = Guardrails() if guardrails is True else (guardrails or None)

    def step(state: RAGState, name: str, detail: str, **data) -> list[dict]:
        """One trace row. `data` carries the facts an evaluation needs, such as which tools were chosen."""
        return state.get("trace", []) + [{"step": name, "attempt": state.get("attempt", 0), "detail": detail, **data}]

    def fired(state: RAGState, name: str, events: list[dict]) -> dict:
        """State changes for guardrail events: logged in full, and summarised on the trace."""
        if not events:
            return {}
        summary = ", ".join(f"{e['rule']} ({e['action']})" for e in events)
        return {"guardrail_events": state.get("guardrail_events", []) + events,
                "trace": step(state, name, summary)}

    def screen_input(state: RAGState) -> dict:
        if not guard:
            return {}
        decision = guard.check_input(state["question"])
        update = fired(state, "guard_in", decision.events)
        if decision.action == BLOCK:
            return {**update, "answer": BLOCKED_INPUT, "citations": [], "status": "blocked"}
        # From here on the agent only ever sees the redacted question.
        return {**update, "question": decision.text}

    def screen_output(state: RAGState) -> dict:
        if not guard:
            return {}
        decision = guard.check_output(state.get("answer", ""), state.get("evidence", []), state["question"])
        update = fired(state, "guard_out", decision.events)
        if decision.action == BLOCK:
            return {**update, "answer": BLOCKED_OUTPUT, "citations": [], "status": "blocked"}
        return {**update, "answer": decision.text}

    def plan(state: RAGState) -> dict:
        query = state.get("query") or state["question"]
        calls = brain.plan(state["question"], query, tools, state.get("attempt", 0))
        calls = [call for call in calls if call.get("tool") in by_name]
        listing = ", ".join(f"{c['tool']}({c['query']!r})" for c in calls) or "no retrieval needed"
        return {"query": query, "attempt": state.get("attempt", 0), "plan": calls,
                "trace": step(state, "plan", listing, tools=[c["tool"] for c in calls])}

    def answer_directly(state: RAGState) -> dict:
        return {"answer": brain.direct(state["question"]), "citations": [], "status": "direct",
                "trace": step(state, "direct", "answered without retrieval")}

    def retrieve(state: RAGState) -> dict:
        pooled = {item.id: item for item in state.get("evidence", [])}
        searched = list(state.get("searched", []))
        found = new_calls = 0
        events: list[dict] = []
        for call in state["plan"]:
            label = f"{call['tool']}: {call['query']}"
            if label in searched:
                continue  # never repeat an identical call
            if guard and len(searched) >= guard.max_tool_calls:
                events.append({"stage": "tools", "rule": "tool_budget", "action": BLOCK, "detail": label})
                continue
            searched.append(label)
            new_calls += 1
            results = by_name[call["tool"]].run(call["query"])
            if guard:
                # Retrieved text is untrusted. Passages that read like instructions never reach the model.
                results, screened = guard.screen_evidence(results)
                events += screened
            for item in results:
                found += 1
                pooled.setdefault(item.id, item)
        detail = (f"{found} results, {len(pooled)} distinct in the pool" if new_calls
                  else "nothing new to search")
        update = {"candidates": list(pooled.values()), "searched": searched, "exhausted": not new_calls,
                  "trace": step(state, "retrieve", detail)}
        if events:
            summary = ", ".join(f"{e['rule']} ({e['action']}: {e['detail']})" for e in events)
            update["guardrail_events"] = state.get("guardrail_events", []) + events
            update["trace"] = update["trace"] + [{"step": "guard_ev", "attempt": state.get("attempt", 0), "detail": summary}]
        return update

    def grade(state: RAGState) -> dict:
        kept = [item for item in state["candidates"] if brain.grade(state["question"], item)]
        kept = _rank(state["question"], kept)[:max_context]
        feedback = "" if kept else "No relevant evidence was found."
        return {"evidence": kept, "feedback": feedback,
                "trace": step(state, "grade", f"kept {len(kept)} of {len(state['candidates'])}",
                              candidates=[item.id for item in state["candidates"]],
                              kept=[item.id for item in kept])}

    def generate(state: RAGState) -> dict:
        evidence = state["evidence"]
        draft = brain.generate(state["question"], evidence)
        answer = str(draft.get("answer", "")).strip()
        # Guard: a citation counts only if it points at evidence that was kept.
        cited = {n for n in draft.get("citations", []) if isinstance(n, int) and 1 <= n <= len(evidence)}
        cited |= {int(n) for n in re.findall(r"\[(\d+)\]", answer) if 1 <= int(n) <= len(evidence)}
        return {"answer": answer, "citations": [evidence[n - 1].id for n in sorted(cited)],
                "trace": step(state, "generate", f"{len(answer.split())} words, citing {len(cited)} passage(s)")}

    def check(state: RAGState) -> dict:
        if not state["answer"] or not state["citations"]:
            verdict = {"grounded": False, "answers_question": False,
                       "feedback": "The answer cites no evidence."}
        else:
            verdict = brain.check(state["question"], state["answer"], state["evidence"])
        passed = bool(verdict.get("grounded")) and bool(verdict.get("answers_question"))
        feedback = "" if passed else (verdict.get("feedback") or "The answer was not supported.")
        return {"feedback": feedback, "status": "answered" if passed else "",
                "trace": step(state, "check", "accepted" if passed else f"rejected: {feedback}")}

    def rewrite(state: RAGState) -> dict:
        query = brain.rewrite(state["question"], state["query"], state.get("feedback", ""))
        attempt = state.get("attempt", 0) + 1
        return {"query": query, "attempt": attempt, "answer": "", "citations": [],
                "trace": state.get("trace", []) + [{"step": "rewrite", "attempt": attempt,
                                                    "detail": f"new query: {query!r}"}]}

    def abstain(state: RAGState) -> dict:
        searched = "; ".join(state.get("searched", [])) or "nothing"
        return {"answer": "I couldn't find enough support to answer that. "
                          f"I searched: {searched}.",
                "citations": [], "status": "abstained",
                "trace": step(state, "abstain", state.get("feedback", ""))}

    def retry_or_abstain(state: RAGState) -> str:
        """Try again only while attempts remain and the last plan found something new to search."""
        if state.get("attempt", 0) >= max_attempts or state.get("exhausted"):
            return "abstain"
        return "rewrite"

    graph = StateGraph(RAGState)
    for name, node in [("screen_input", screen_input), ("screen_output", screen_output),
                       ("plan", plan), ("answer_directly", answer_directly), ("retrieve", retrieve),
                       ("grade", grade), ("generate", generate), ("check", check),
                       ("rewrite", rewrite), ("abstain", abstain)]:
        graph.add_node(name, node)
    graph.add_edge(START, "screen_input")
    graph.add_conditional_edges("screen_input", lambda s: "blocked" if s.get("status") == "blocked" else "plan",
                                {"blocked": END, "plan": "plan"})
    graph.add_conditional_edges("plan", lambda s: "retrieve" if s["plan"] else "answer_directly",
                                {"retrieve": "retrieve", "answer_directly": "answer_directly"})
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", lambda s: "generate" if s["evidence"] else retry_or_abstain(s),
                                {"generate": "generate", "rewrite": "rewrite", "abstain": "abstain"})
    graph.add_edge("generate", "check")
    graph.add_conditional_edges("check", lambda s: "done" if s.get("status") == "answered" else retry_or_abstain(s),
                                {"done": "screen_output", "rewrite": "rewrite", "abstain": "abstain"})
    graph.add_edge("rewrite", "plan")
    graph.add_edge("answer_directly", "screen_output")
    graph.add_edge("screen_output", END)
    graph.add_edge("abstain", END)
    return graph.compile()


def ask(graph, question: str) -> RAGState:
    """Run one question through the loop and return the final state."""
    return graph.invoke({"question": question}, {"recursion_limit": 60})


def format_trace(state: RAGState) -> str:
    return "\n".join(f"  {row['attempt']}. {row['step']:<9} {row['detail']}" for row in state.get("trace", []))
