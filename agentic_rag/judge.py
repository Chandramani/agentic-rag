"""A model judge for what rules can't decide, and the check that it can be trusted.

Rules settle whether the right document was retrieved or the right tool chosen.
They can't settle whether an answer is faithful to its sources. For that, a
second model reads the question, the answer and the evidence, and gives a
verdict on one criterion at a time:

- groundedness:  every claim in the answer is supported by the evidence.
- relevance:     the answer addresses the question that was asked.
- completeness:  the answer covers what the reference answer covers.

How the judge is kept honest:

- One criterion per call, with pass and fail both spelled out.
- The reason comes before the verdict, so the verdict follows from it.
- A reply that can't be read is an error. It is never counted as a pass.
- The judge is itself evaluated. `validate` compares it with human labels and
  reports agreement, precision and recall on the failures, and Cohen's kappa.
  A judge is a detector of bad answers, so what matters is how many bad ones it
  catches and how many false alarms it raises, not raw agreement.

`model` is any LangChain chat model, or any object with `invoke(prompt)`.
"""
from __future__ import annotations

from .brain import parse_json

CRITERIA = {
    "groundedness": {
        "question": "Is every claim in the answer supported by the evidence?",
        "pass": "each statement can be found in, or follows directly from, the evidence passages",
        "fail": "any statement adds a fact, number, name or condition that the evidence does not contain",
    },
    "relevance": {
        "question": "Does the answer address the question that was asked?",
        "pass": "the answer responds to what the question asks for",
        "fail": "the answer is about a nearby topic, or is true but doesn't answer the question",
    },
    "completeness": {
        "question": "Does the answer cover what the reference answer covers?",
        "pass": "every point in the reference answer is present in the answer",
        "fail": "a point in the reference answer is missing from the answer",
    },
}

PROMPT = """You are grading one answer from a question-answering system. Judge only the criterion below.

Criterion: {question}
PASS when: {passes}
FAIL when: {fails}

Question:
{asked}

Evidence passages:
{evidence}
{reference}
Answer to grade:
{answer}

Reply with JSON only, reason first: {{"reason": "<one sentence>", "verdict": "pass" or "fail"}}"""


class LLMJudge:
    def __init__(self, model):
        self.model = model

    def judge(self, criterion: str, question: str, answer: str, evidence: list[str], reference: str = "") -> dict:
        """{"passed": True, False or None, "reason": text, "error": bool}. None means the reply was unreadable."""
        if criterion not in CRITERIA:
            raise ValueError(f"criterion must be one of {sorted(CRITERIA)}")
        if criterion == "completeness" and not reference:
            raise ValueError("completeness needs a reference answer")
        spec = CRITERIA[criterion]
        passages = "\n".join(f"[{n}] {text}" for n, text in enumerate(evidence, start=1)) or "(none)"
        prompt = PROMPT.format(question=spec["question"], passes=spec["pass"], fails=spec["fail"], asked=question,
                               evidence=passages, answer=answer,
                               reference=f"\nReference answer:\n{reference}\n" if reference else "")
        reply = self.model.invoke(prompt)
        content = getattr(reply, "content", reply)
        if isinstance(content, list):
            content = "".join(block.get("text", "") for block in content if isinstance(block, dict))
        data = parse_json(str(content))
        verdict = str(data.get("verdict", "")).strip().lower() if isinstance(data, dict) else ""
        if verdict not in ("pass", "fail"):
            return {"passed": None, "reason": "", "error": True}
        return {"passed": verdict == "pass", "reason": str(data.get("reason", "")), "error": False}


def judge_run(judge: LLMJudge, rows: list[dict], cases: list[dict]) -> dict:
    """Judge every answered row of an evaluation. Completeness is judged where a reference exists."""
    references = {case.get("id", case["question"]): case.get("reference_answer", "") for case in cases}
    verdicts = []
    for row in rows:
        if row["status"] != "answered":
            continue
        evidence = [item["text"] for item in row["evidence"]]
        reference = references.get(row["id"], "")
        for criterion in CRITERIA:
            if criterion == "completeness" and not reference:
                continue
            result = judge.judge(criterion, row["question"], row["answer"], evidence, reference)
            verdicts.append({"id": row["id"], "criterion": criterion, **result})
    criteria = {}
    for criterion in CRITERIA:
        readable = [v for v in verdicts if v["criterion"] == criterion and not v["error"]]
        if readable:
            criteria[criterion] = {"pass_rate": sum(v["passed"] for v in readable) / len(readable), "judged": len(readable)}
    return {"criteria": criteria, "errors": sum(v["error"] for v in verdicts), "verdicts": verdicts}


def validate(judge: LLMJudge, labelled: list[dict]) -> dict:
    """Compare the judge with human labels. "Positive" means the answer FAILED the criterion."""
    if not labelled:
        raise ValueError("No labelled answers to compare.")
    pairs, disagreements, errors = [], [], 0
    for item in labelled:
        result = judge.judge(item["criterion"], item["question"], item["answer"], item["evidence"],
                             item.get("reference_answer", ""))
        if result["error"]:
            errors += 1
            continue
        pairs.append((item["human_passed"], result["passed"]))
        if item["human_passed"] != result["passed"]:
            disagreements.append({"id": item["id"], "criterion": item["criterion"],
                                  "human": "pass" if item["human_passed"] else "fail",
                                  "judge": "pass" if result["passed"] else "fail", "judge_reason": result["reason"]})
    n = len(pairs)
    if not n:
        return {"compared": 0, "errors": errors, "agreement": None, "precision": None, "recall": None,
                "kappa": None, "missed_failures": 0, "false_alarms": 0, "disagreements": []}
    both_fail = sum(1 for human, model in pairs if not human and not model)
    both_pass = sum(1 for human, model in pairs if human and model)
    human_fail = sum(1 for human, _ in pairs if not human)
    judge_fail = sum(1 for _, model in pairs if not model)
    observed = (both_fail + both_pass) / n
    chance = (human_fail / n) * (judge_fail / n) + (1 - human_fail / n) * (1 - judge_fail / n)
    return {"compared": n, "errors": errors, "agreement": observed,
            "precision": both_fail / judge_fail if judge_fail else None,
            "recall": both_fail / human_fail if human_fail else None,
            "kappa": 1.0 if chance == 1 else (observed - chance) / (1 - chance),
            "missed_failures": human_fail - both_fail, "false_alarms": judge_fail - both_fail,
            "disagreements": disagreements}


def format_judge(judged: dict | None = None, validation: dict | None = None) -> str:
    lines = []
    if judged:
        lines.append("Model judge")
        for name, value in judged["criteria"].items():
            lines.append(f"  {name:<13} {value['pass_rate']:.0%} pass ({value['judged']} answers)")
        if judged["errors"]:
            lines.append(f"  unreadable verdicts: {judged['errors']} (not counted as passes)")
    if validation:
        lines.append(f"Judge against human labels ({validation['compared']} answers)")
        if validation["compared"]:
            def show(value):
                return "n/a" if value is None else f"{value:.2f}"
            lines.append(f"  agreement {validation['agreement']:.0%}, kappa {show(validation['kappa'])}, "
                         f"failures caught {show(validation['recall'])}, false-alarm-free {show(validation['precision'])}")
            lines.append(f"  missed failures: {validation['missed_failures']}, false alarms: {validation['false_alarms']}")
            for item in validation["disagreements"]:
                lines.append(f"  DISAGREE {item['id']} ({item['criterion']}): human {item['human']}, judge {item['judge']}")
        if validation["errors"]:
            lines.append(f"  unreadable verdicts: {validation['errors']}")
    return "\n".join(lines)
