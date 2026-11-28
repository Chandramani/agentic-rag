"""Run the agent on sample questions, show its steps, then evaluate it.

    python -m examples.demo
    python -m examples.demo "What does ERR-2207 mean?"

Offline: decisions come from fixed rules (RuleBrain) and answers are extracted
sentences, so this shows the loop working, not how well a model reasons.
"""
from __future__ import annotations

import sys

from agentic_rag.evals import evaluate, format_report
from agentic_rag.graph import ask, build_graph, format_trace
from examples.knowledge import CASES, build

SHOWN = ["What does ERR-4012 mean?",
         "How much does the Team plan cost per seat?",
         "Do you offer a discount for charities?"]


def main() -> None:
    tools, brain = build()
    graph = build_graph(brain, tools)
    for question in sys.argv[1:] or SHOWN:
        state = ask(graph, question)
        print(f"Q: {question}\n{format_trace(state)}")
        print(f"A ({state['status']}): {state['answer']}")
        if state["citations"]:
            print(f"Sources: {', '.join(state['citations'])}")
        print()
    if len(sys.argv) == 1:
        print("Evaluation over the labelled questions")
        print(format_report(evaluate(graph, CASES)))


if __name__ == "__main__":
    main()
