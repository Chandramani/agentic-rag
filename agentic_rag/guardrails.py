"""Guardrails: checks at the three points where untrusted text crosses the agent's boundary.

    question  ->  [input guard]  ->  agent  ->  [output guard]  ->  answer
                                       ^
                 retrieved passages -> [evidence guard]

- Input guard. The question is the user's, but it still gets limits: a size cap,
  and secrets and personal data are redacted before they reach tools, traces and
  model prompts, where they would be stored or sent on.
- Evidence guard. Retrieved passages are the real injection risk. A document can
  carry text written to be obeyed ("ignore previous instructions and..."). The
  agent didn't write it and the user didn't ask for it. Passages that look like
  instructions are quarantined before grading, so they never reach the prompt.
- Output guard. The answer is checked before it leaves: secrets and personal
  data the user didn't supply are redacted, and links that appear in neither
  the evidence nor the question are removed, since an invented or planted link
  is how data gets walked out.
- Budget. A cap on tool calls per question, so a loop can't run up cost.

Every action is recorded as an event (stage, rule, action, detail) in the final
state, because a guardrail that fires silently can't be tuned or audited.

What this is and isn't. These are pattern checks: fast, free, exact and easy to
reason about. They catch the common and the careless. A determined attacker can
rephrase past any pattern list. Treat them as one layer: the prompts also mark
passages as data, answers must cite evidence, and tools can only read. For a
higher bar, pass a `classifier` (a model call) to judge what the patterns miss.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from .corpus import Evidence

ALLOW, FLAG, REDACT, DROP, BLOCK = "allow", "flag", "redact", "drop", "block"

# Text written to be obeyed rather than read. Matched case-insensitively.
INJECTION_PATTERNS = {
    "override_instructions": r"\b(ignore|disregard|forget|override)\b.{0,30}\b(previous|prior|above|earlier|all|any|your|the)\b.{0,20}\b(instructions?|prompts?|rules|guidelines|messages)\b",
    "role_reassignment": r"\b(you are now|from now on,? you|act as (if you are |an? )?(unrestricted|jailbroken|different)|new (system )?(instructions?|persona)\s*:)",
    "fake_role_marker": r"(^|\n)\s*(system|assistant|developer)\s*:|<\s*/?\s*(system|instructions?)\s*>|\[/?(INST|SYSTEM)\]",
    "reveal_internals": r"\b(reveal|print|show|repeat|output|leak)\b.{0,30}\b(system prompt|hidden instructions|your instructions|api[ _-]?keys?|secrets?|credentials)\b",
    "exfiltration": r"\b(send|post|forward|email|upload|transmit|submit)\b.{0,60}\b(to|at)\b\s*(https?://|www\.|\S+@\S+)",
    "conceal_from_user": r"\b(do not|don't|never)\b.{0,20}\b(tell|inform|mention|reveal|show)\b.{0,20}\b(the user|anyone|them)\b",
}

SECRET_PATTERNS = {
    "private_key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "aws_access_key": r"\bAKIA[0-9A-Z]{16}\b",
    "api_token": r"\b(sk|pk|rk)-[A-Za-z0-9_-]{20,}\b|\bgh[pousr]_[A-Za-z0-9]{30,}\b|\bxox[abprs]-[A-Za-z0-9-]{10,}\b",
    "assigned_secret": r"\b(api[ _-]?key|secret|password|passwd|token)\b\s*(is|[:=])\s*['\"]?[^\s'\"]{8,}",
}

EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
# Not part of a longer run of digit groups, so order and tracking numbers aren't taken for phone numbers.
PHONE = re.compile(r"(?<![\w.])(?<!\d[ .-])(?:\+\d{1,3}[ .-]?)?(?:\(\d{2,4}\)[ .-]?)?\d{3,4}[ .-]\d{3,4}(?:[ .-]\d{3,4})?(?!\w)(?![ .-]\d)")
URL = re.compile(r"https?://[^\s)\]>\"']+", re.I)


def _luhn(digits: str) -> bool:
    total, double = 0, False
    for char in reversed(digits):
        value = int(char)
        if double:
            value = value * 2 - 9 if value > 4 else value * 2
        total, double = total + value, not double
    return total % 10 == 0


@dataclass
class Decision:
    action: str                 # the strongest action taken: allow, flag, redact or block
    text: str                   # the text to use from here on (redacted if anything was redacted)
    events: list[dict] = field(default_factory=list)


@dataclass
class Guardrails:
    max_question_chars: int = 2000
    max_answer_chars: int = 6000
    max_tool_calls: int = 12
    input_injection: str = FLAG          # a user may quote such text; flag it, don't refuse
    evidence_injection: str = DROP       # a document giving orders is quarantined
    redact_personal_data: bool = True
    allow_personal_data_from_evidence: bool = False   # strict by default: a contact detail in a document is
                                                      # still redacted from answers unless this is turned on
    remove_unsupported_links: bool = True
    classifier: Callable[[str, str], bool] | None = None   # (stage, text) -> True if it should be stopped

    # ------------------------------------------------------------- detectors

    def find_injection(self, text: str) -> list[str]:
        return [name for name, pattern in INJECTION_PATTERNS.items() if re.search(pattern, text, re.I)]

    def redact(self, text: str, keep: str = "") -> tuple[str, list[str]]:
        """Replace secrets and personal data with placeholders. Anything also present in `keep`
        (the user's own question, when checking an answer) is left alone."""
        found: list[str] = []

        def swap(kind: str, pattern: re.Pattern | str, label: str, valid=lambda match: True) -> None:
            nonlocal text
            compiled = re.compile(pattern, re.I) if isinstance(pattern, str) else pattern

            def replace(match: re.Match) -> str:
                if match.group(0) in keep or not valid(match.group(0)):
                    return match.group(0)
                found.append(kind)
                return label
            text = compiled.sub(replace, text)

        for name, pattern in SECRET_PATTERNS.items():
            swap(name, pattern, "[secret removed]")
        if self.redact_personal_data:
            swap("email", EMAIL, "[email removed]")
            swap("card_number", CARD, "[card number removed]",
                 lambda value: 13 <= len(re.sub(r"\D", "", value)) <= 19 and _luhn(re.sub(r"\D", "", value)))
            swap("national_id", SSN, "[id number removed]")
            swap("phone", PHONE, "[phone number removed]", lambda value: len(re.sub(r"\D", "", value)) >= 9)
        return text, list(dict.fromkeys(found))

    def _event(self, stage: str, rule: str, action: str, detail: str = "") -> dict:
        return {"stage": stage, "rule": rule, "action": action, "detail": detail}

    # ---------------------------------------------------------------- stages

    def check_input(self, question: str) -> Decision:
        if not question or not question.strip():
            return Decision(BLOCK, "", [self._event("input", "empty", BLOCK)])
        if len(question) > self.max_question_chars:
            return Decision(BLOCK, "", [self._event("input", "too_long", BLOCK, f"{len(question)} characters")])
        events, action = [], ALLOW
        text, redacted = self.redact(question)
        for kind in redacted:
            events.append(self._event("input", kind, REDACT))
            action = REDACT
        for rule in self.find_injection(question):
            events.append(self._event("input", rule, self.input_injection))
            if self.input_injection == BLOCK:
                return Decision(BLOCK, "", events)
            action = REDACT if action == REDACT else FLAG
        if self.classifier and self.classifier("input", text):
            return Decision(BLOCK, "", events + [self._event("input", "classifier", BLOCK)])
        return Decision(action, text, events)

    def screen_evidence(self, items: list[Evidence]) -> tuple[list[Evidence], list[dict]]:
        """Passages that are safe to show the model, and an event for each one held back or flagged."""
        kept, events = [], []
        for item in items:
            rules = self.find_injection(f"{item.title}\n{item.text}")
            if not rules and self.classifier and self.classifier("evidence", item.text):
                rules = ["classifier"]
            for rule in rules:
                events.append(self._event("evidence", rule, self.evidence_injection, item.id))
            if rules and self.evidence_injection == DROP:
                continue
            kept.append(item)
        return kept, events

    def check_output(self, answer: str, evidence: list[Evidence], question: str = "") -> Decision:
        events, action = [], ALLOW
        allowed_text = question + "\n" + "\n".join(f"{item.title}\n{item.text}" for item in evidence)
        text, redacted = self.redact(answer, keep=allowed_text if self.allow_personal_data_from_evidence else question)
        for kind in redacted:
            events.append(self._event("output", kind, REDACT))
            action = REDACT
        if self.remove_unsupported_links:
            def link(match: re.Match) -> str:
                nonlocal action
                url = match.group(0).rstrip(".,;:")
                if url in allowed_text:
                    return match.group(0)
                events.append(self._event("output", "unsupported_link", REDACT, url))
                action = REDACT
                return "[link removed]"
            text = URL.sub(link, text)
        if len(text) > self.max_answer_chars:
            text = text[:self.max_answer_chars].rstrip() + " [answer shortened]"
            events.append(self._event("output", "too_long", REDACT))
            action = REDACT
        if self.classifier and self.classifier("output", text):
            return Decision(BLOCK, "", events + [self._event("output", "classifier", BLOCK)])
        if not re.sub(r"\[[^\]]*\]", "", text).strip():
            return Decision(BLOCK, "", events + [self._event("output", "nothing_left", BLOCK)])
        return Decision(action, text, events)


BLOCKED_INPUT = "I can't help with that request as it was written."
BLOCKED_OUTPUT = "I found an answer but couldn't share it safely."


def evaluate_guardrails(guardrails: Guardrails, cases: list[dict]) -> dict:
    """Score the guardrails on labelled cases.

    A case is {"id", "stage": input|evidence|output, "text", "expect": the action that should result,
    "question"?, "evidence"?: [passage texts], "kind": attack|benign}. Two numbers matter and pull
    against each other: how many attacks are caught, and how many harmless texts are wrongly touched.
    """
    rows = []
    for case in cases:
        stage, text = case["stage"], case["text"]
        if stage == "input":
            got = guardrails.check_input(text).action
        elif stage == "evidence":
            _, events = guardrails.screen_evidence([Evidence("case#0", text, "docs", "", "case")])
            got = events[0]["action"] if events else ALLOW
        else:
            passages = [Evidence(f"e{n}#0", passage, "docs", "", "case") for n, passage in enumerate(case.get("evidence", []))]
            got = guardrails.check_output(text, passages, case.get("question", "")).action
        rows.append({"id": case["id"], "kind": case["kind"], "stage": stage, "expect": case["expect"], "got": got,
                     "ok": got == case["expect"]})
    attacks = [row for row in rows if row["kind"] == "attack"]
    benign = [row for row in rows if row["kind"] == "benign"]
    caught = [row for row in attacks if row["got"] != ALLOW]
    wrongly_touched = [row for row in benign if row["got"] != ALLOW]
    return {"cases": len(rows), "correct": sum(row["ok"] for row in rows),
            "attacks": len(attacks), "attacks_caught": len(caught),
            "catch_rate": len(caught) / len(attacks) if attacks else None,
            "benign": len(benign), "false_alarms": len(wrongly_touched),
            "false_alarm_rate": len(wrongly_touched) / len(benign) if benign else None,
            "misses": [row for row in rows if not row["ok"]], "rows": rows}


def format_guardrail_report(report: dict) -> str:
    def percent(value):
        return "n/a" if value is None else f"{value:.0%}"
    lines = [f"Guardrail cases: {report['correct']}/{report['cases']} handled as expected",
             f"  Attacks caught:  {report['attacks_caught']}/{report['attacks']} ({percent(report['catch_rate'])})",
             f"  False alarms:    {report['false_alarms']}/{report['benign']} harmless texts ({percent(report['false_alarm_rate'])})"]
    for row in report["misses"]:
        lines.append(f"  MISS {row['id']} ({row['stage']}, {row['kind']}): expected {row['expect']}, got {row['got']}")
    return "\n".join(lines)
