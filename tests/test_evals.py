import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from agentic_rag.corpus import Chunk, Evidence
from agentic_rag.evals import (CountingBrain, check_gate, evaluate, evaluate_retrieval, format_report, headline,
                               lexical_support, run_case)
from agentic_rag.graph import build_graph
from agentic_rag.judge import CRITERIA, LLMJudge, format_judge, judge_run, validate
from agentic_rag.retrieval import HybridRetriever
from agentic_rag.tools import Tool
from examples.evaluate import main
from examples.knowledge import build_sources

ROOT = Path(__file__).resolve().parent.parent
CASES = json.loads((ROOT / "examples" / "eval_set.json").read_text())
LABELS = json.loads((ROOT / "examples" / "judge_labels.json").read_text())


def passage(doc, text, title=""):
    return Evidence(f"{doc}#0", text, "docs", title or doc, "search")


class Brain:
    """Scripted decisions. `relevant` are the ids the grader keeps."""

    def __init__(self, relevant, answer="It lasts 30 days [1].", tools=("search",), accept=True):
        self.relevant, self.answer, self.tools, self.accept = set(relevant), answer, tools, accept

    def plan(self, question, query, tools, attempt):
        return [{"tool": name, "query": query} for name in self.tools]

    def direct(self, question):
        return "Hello."

    def grade(self, question, item):
        return item.id in self.relevant

    def rewrite(self, question, query, feedback):
        return query + " again"

    def generate(self, question, items):
        return {"answer": self.answer, "citations": [1]}

    def check(self, question, answer, items):
        return {"grounded": self.accept, "answers_question": self.accept, "feedback": "no"}


def graph_with(brain, results, name="search"):
    tool = Tool(name, name, lambda query: results)
    return build_graph(brain, [tool])


CASE = {"id": "c1", "question": "How long does it last?", "expect_status": "answered", "must_retrieve": ["right"],
        "expect_tools": ["search"], "expect_in_answer": ["30 days"], "kind": "how_to"}


class RowTests(unittest.TestCase):
    def test_a_correct_run_scores_every_layer(self):
        results = [passage("right", "It lasts 30 days."), passage("wrong", "Unrelated text.")]
        row = run_case(graph_with(Brain({"right#0"}), results), CASE)
        self.assertTrue(row["passed"])
        self.assertEqual((row["status_ok"], row["retrieval_ok"], row["cited_ok"], row["answer_ok"], row["routing_ok"]),
                         (True, True, True, True, True))
        self.assertEqual((row["grade_kept"], row["grade_kept_relevant"], row["grade_relevant_seen"]), (1, 1, 1))
        self.assertEqual(row["tool_calls"], 1)

    def test_each_failure_is_attributed_to_its_step(self):
        results = [passage("right", "It lasts 30 days."), passage("wrong", "Unrelated text.")]
        wrong_tool = run_case(graph_with(Brain({"right#0"}, tools=("other",)), results, name="other"), CASE)
        self.assertEqual((wrong_tool["routing_ok"], wrong_tool["retrieval_ok"]), (False, True))   # routed badly, still found it

        kept_junk = run_case(graph_with(Brain({"right#0", "wrong#0"}), results), CASE)
        self.assertEqual((kept_junk["grade_kept"], kept_junk["grade_kept_relevant"]), (2, 1))       # a grading problem

        dropped = run_case(graph_with(Brain({"wrong#0"}), results), CASE)
        self.assertEqual((dropped["retrieval_ok"], dropped["grade_kept_relevant"], dropped["grade_relevant_seen"]),
                         (False, 0, 1))                                                             # grader dropped the right one

        wrong_text = run_case(graph_with(Brain({"right#0"}, answer="It lasts a week [1]."), results), CASE)
        self.assertEqual((wrong_text["retrieval_ok"], wrong_text["answer_ok"]), (True, False))     # a generation problem

    def test_old_case_format_still_works(self):
        old = {"question": "How long?", "expect_status": "answered", "expect_docs": ["right"]}
        row = run_case(graph_with(Brain({"right#0"}), [passage("right", "It lasts 30 days.")]), old)
        self.assertTrue(row["retrieval_ok"])
        self.assertIsNone(row["routing_ok"])


class AggregateTests(unittest.TestCase):
    def report(self):
        results = [passage("right", "It lasts 30 days."), passage("wrong", "Unrelated text.")]
        counter = CountingBrain(Brain({"right#0", "wrong#0"}))
        cases = [CASE, dict(CASE, id="c2", must_retrieve=["missing"]),
                 {"id": "c3", "question": "Unknown?", "expect_status": "abstained", "kind": "unanswerable"}]
        return evaluate(graph_with(counter, results), cases, counter), counter

    def test_step_metrics(self):
        report, _ = self.report()
        self.assertEqual(report["steps"]["routing_accuracy"], 1.0)
        self.assertEqual(report["steps"]["grader_precision"], 1 / 4)   # 2 answerable cases keep 2 each; 1 is relevant
        self.assertEqual(report["steps"]["grader_recall"], 1.0)
        self.assertEqual(report["by_kind"]["how_to"], {"passed": 1, "cases": 2})

    def test_abstention_precision_and_recall(self):
        report, _ = self.report()
        # The scripted brain answers everything, so it never declines the question it should.
        self.assertEqual(report["abstention"], {"precision": None, "recall": 0.0, "declined": 0, "should_decline": 1})
        refusing = CountingBrain(Brain(set()))
        declined = evaluate(graph_with(refusing, [passage("right", "x")]), [CASE, {"id": "u", "question": "?", "expect_status": "abstained"}], refusing)
        self.assertEqual((declined["abstention"]["precision"], declined["abstention"]["recall"]), (0.5, 1.0))

    def test_cost_counts_decisions_and_tool_calls(self):
        report, counter = self.report()
        self.assertEqual(report["cost"]["tool_calls_per_question"], 1.0)
        self.assertEqual(counter.calls["plan"], 3)
        self.assertEqual(counter.calls["grade"], 6)      # two passages, three questions
        self.assertEqual(report["cost"]["decisions_per_question"], counter.total / 3)

    def test_rewrite_recovery(self):
        counter = CountingBrain(Brain({"right#0"}, accept=False))
        report = evaluate(graph_with(counter, [passage("right", "It lasts 30 days.")]), [CASE], counter)
        self.assertEqual(report["steps"]["rewrites_needed"], 1)
        self.assertEqual(report["steps"]["rewrite_recovery_rate"], 0.0)


class SupportTests(unittest.TestCase):
    def test_lexical_support(self):
        evidence = [passage("a", "Deleted notes stay in the trash for 30 days.")]
        self.assertEqual(lexical_support("Deleted notes stay in the trash for 30 days. [1]", evidence), 1.0)
        self.assertEqual(lexical_support("Admins can extend retention to ninety days. [1]", evidence), 0.0)
        self.assertEqual(lexical_support("Notes stay 30 days. [1] Admins extend retention to ninety. [1]", evidence), 0.5)
        self.assertIsNone(lexical_support("No citations here.", evidence))
        self.assertIsNone(lexical_support("Cites a passage that does not exist. [7]", evidence))


class RetrievalEvalTests(unittest.TestCase):
    def test_recall_and_mrr_by_mode(self):
        chunks = [Chunk("codes#0", "ERR-4012 means the export failed.", "docs", "Codes"),
                  Chunk("export#0", "Export a notebook as PDF.", "docs", "Exporting"),
                  Chunk("export#1", "Exports run in the background.", "docs", "Exporting"),
                  Chunk("billing#0", "Invoices are issued monthly.", "docs", "Billing")]
        cases = [{"question": "What does ERR-4012 mean?", "must_retrieve": ["codes"]},
                 {"question": "When are invoices issued?", "must_retrieve": ["billing"]},
                 {"question": "Team plan price?", "must_retrieve": ["plans:Team"]}]   # lives in a table: skipped
        report = evaluate_retrieval(HybridRetriever(chunks), cases)
        self.assertEqual(report["cases"], 2)
        for mode in ("keyword", "semantic", "hybrid"):
            self.assertEqual(report[mode]["recall@1"], 1.0, mode)
            self.assertEqual(report[mode]["mrr"], 1.0, mode)

    def test_a_miss_lowers_recall_and_mrr(self):
        chunks = [Chunk("a#0", "apples and pears", "docs"), Chunk("b#0", "bananas", "docs")]
        report = evaluate_retrieval(HybridRetriever(chunks), [{"question": "zebra crossing", "must_retrieve": ["a"]}],
                                    modes=("keyword",))
        self.assertEqual((report["keyword"]["recall@5"], report["keyword"]["mrr"]), (0.0, 0.0))


class FakeModel:
    """Answers each judge prompt with the next scripted reply, or by a rule."""

    def __init__(self, replies=None, rule=None):
        self.replies, self.rule, self.prompts = list(replies or []), rule, []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        if self.rule:
            return self.rule(prompt)
        return self.replies.pop(0)


def verdict(passed, reason="because"):
    return json.dumps({"reason": reason, "verdict": "pass" if passed else "fail"})


class JudgeTests(unittest.TestCase):
    def test_prompt_states_one_criterion_and_asks_for_the_reason_first(self):
        model = FakeModel([verdict(True)])
        result = LLMJudge(model).judge("groundedness", "How long?", "30 days [1].", ["Kept for 30 days."])
        self.assertEqual(result, {"passed": True, "reason": "because", "error": False})
        prompt = model.prompts[0]
        self.assertIn(CRITERIA["groundedness"]["fail"], prompt)
        self.assertNotIn(CRITERIA["relevance"]["question"], prompt)
        self.assertIn("[1] Kept for 30 days.", prompt)
        self.assertLess(prompt.index('"reason"'), prompt.index('"verdict"'))

    def test_unreadable_verdict_is_an_error_never_a_pass(self):
        for reply in ["I think it's fine", '{"verdict": "maybe"}', '{"reason": "x"}', ""]:
            result = LLMJudge(FakeModel([reply])).judge("relevance", "q", "a", ["e"])
            self.assertEqual((result["passed"], result["error"]), (None, True), reply)

    def test_completeness_needs_a_reference_and_unknown_criteria_are_rejected(self):
        judge = LLMJudge(FakeModel([verdict(True)]))
        with self.assertRaises(ValueError):
            judge.judge("completeness", "q", "a", ["e"])
        with self.assertRaises(ValueError):
            judge.judge("style", "q", "a", ["e"])
        self.assertTrue(judge.judge("completeness", "q", "a", ["e"], reference="r")["passed"])

    def test_judge_run_covers_answered_rows_only(self):
        rows = [{"id": "a", "status": "answered", "question": "q", "answer": "x [1]", "evidence": [{"text": "e"}]},
                {"id": "b", "status": "abstained", "question": "q", "answer": "no", "evidence": []},
                {"id": "c", "status": "answered", "question": "q", "answer": "y [1]", "evidence": [{"text": "e"}]}]
        cases = [{"id": "a", "question": "q", "reference_answer": "ref"}, {"id": "b", "question": "q"},
                 {"id": "c", "question": "q"}]
        model = FakeModel([verdict(True), verdict(False), verdict(True), "unreadable", verdict(True)])
        judged = judge_run(LLMJudge(model), rows, cases)
        self.assertEqual(len(model.prompts), 5)   # a: 3 criteria; c: 2, since it has no reference
        self.assertEqual(judged["criteria"]["groundedness"], {"pass_rate": 1.0, "judged": 1})   # c's was unreadable
        self.assertEqual(judged["criteria"]["relevance"], {"pass_rate": 0.5, "judged": 2})
        self.assertEqual(judged["errors"], 1)


class JudgeValidationTests(unittest.TestCase):
    def human_for(self, prompt):
        """Find which labelled answer a prompt is about."""
        return next(item for item in LABELS if item["answer"] in prompt and CRITERIA[item["criterion"]]["question"] in prompt
                    and item["question"] in prompt)

    def test_labels_are_balanced_and_well_formed(self):
        self.assertEqual(len(LABELS), 16)
        self.assertEqual(sum(not item["human_passed"] for item in LABELS), 8)
        self.assertEqual({item["criterion"] for item in LABELS}, set(CRITERIA))
        self.assertTrue(all(item["reference_answer"] for item in LABELS if item["criterion"] == "completeness"))

    def test_a_judge_that_matches_people_scores_perfectly(self):
        model = FakeModel(rule=lambda prompt: verdict(self.human_for(prompt)["human_passed"]))
        report = validate(LLMJudge(model), LABELS)
        self.assertEqual((report["agreement"], report["kappa"], report["precision"], report["recall"]), (1.0, 1.0, 1.0, 1.0))
        self.assertEqual(report["disagreements"], [])

    def test_a_judge_that_passes_everything_is_exposed(self):
        report = validate(LLMJudge(FakeModel(rule=lambda prompt: verdict(True))), LABELS)
        self.assertEqual(report["agreement"], 0.5)      # looks half right
        self.assertEqual(report["kappa"], 0.0)          # is no better than chance
        self.assertEqual((report["recall"], report["missed_failures"], report["false_alarms"]), (0.0, 8, 0))
        self.assertIsNone(report["precision"])
        self.assertEqual(len(report["disagreements"]), 8)

    def test_a_strict_judge_and_unreadable_replies(self):
        strict = validate(LLMJudge(FakeModel(rule=lambda prompt: verdict(False))), LABELS)
        self.assertEqual((strict["recall"], strict["precision"], strict["false_alarms"]), (1.0, 0.5, 8))
        broken = validate(LLMJudge(FakeModel(rule=lambda prompt: "??")), LABELS)
        self.assertEqual((broken["compared"], broken["errors"], broken["agreement"]), (0, 16, None))
        self.assertIn("unreadable verdicts: 16", format_judge(validation=broken))


class GateTests(unittest.TestCase):
    def test_minimums_and_baseline(self):
        numbers = {"outcome_accuracy": 0.9, "answer_accuracy": 0.7}
        self.assertEqual(check_gate(numbers), [])
        self.assertEqual(check_gate(numbers, {"outcome_accuracy": 0.9}), [])
        self.assertIn("below the minimum", check_gate(numbers, {"answer_accuracy": 0.8})[0])
        self.assertIn("was not measured", check_gate(numbers, {"judge_groundedness": 0.9})[0])
        self.assertEqual(check_gate(numbers, baseline={"outcome_accuracy": 0.91}), [])           # within the allowed drop
        self.assertIn("fell from 0.95", check_gate(numbers, baseline={"outcome_accuracy": 0.95})[0])
        self.assertEqual(check_gate(numbers, baseline={"a_metric_no_longer_measured": 1.0}), [])


class CommandLineTests(unittest.TestCase):
    def run_cli(self, *argv, **models):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = main([str(a) for a in argv], **models)
        return status, out.getvalue(), err.getvalue()

    def test_report_has_every_layer(self):
        status, out, _ = self.run_cli()
        self.assertEqual(status, 0)
        for expected in ("Split: dev (24 questions)", "By step", "Routing:", "Grading:", "Abstention: precision",
                         "Cost per question", "Retrieval alone", "hybrid", "Model judge: not run"):
            self.assertIn(expected, out)

    def test_held_out_split_is_separate(self):
        _, out, _ = self.run_cli("--split", "heldout")
        self.assertIn("Split: heldout (12 questions)", out)
        self.assertEqual({case["split"] for case in CASES}, {"dev", "heldout"})
        self.assertEqual(len({case["id"] for case in CASES}), len(CASES))

    def test_save_then_gate_against_the_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline = Path(tmp) / "baseline.json"
            self.assertEqual(self.run_cli("--save", baseline)[0], 0)
            numbers = json.loads(baseline.read_text())
            self.assertIn("hybrid_recall@3", numbers)
            self.assertEqual(self.run_cli("--baseline", baseline)[0], 0)            # same run, no drop
            baseline.write_text(json.dumps(dict(numbers, outcome_accuracy=1.0, answer_accuracy=1.0)))
            status, _, err = self.run_cli("--baseline", baseline)
            self.assertEqual(status, 1)
            self.assertIn("GATE: answer_accuracy fell from 1.00", err)

    def test_minimums(self):
        self.assertEqual(self.run_cli("--min", "outcome_accuracy=0.5")[0], 0)
        status, _, err = self.run_cli("--min", "answer_accuracy=0.99", "--json")
        self.assertEqual(status, 1)
        self.assertIn("below the minimum", err)
        self.assertEqual(self.run_cli("--min", "not-a-number")[0], 2)
        self.assertEqual(self.run_cli("--set", "missing.json")[0], 2)

    def test_judge_model_adds_judge_numbers_and_validation(self):
        lenient = FakeModel(rule=lambda prompt: verdict(True))
        status, out, _ = self.run_cli("--min", "judge_groundedness=0.9", judge_model=lenient)
        self.assertEqual(status, 0)
        self.assertIn("Judge against human labels (16 answers)", out)
        self.assertIn("missed failures: 8", out)       # the report shows this judge can't be trusted
        self.assertIn("groundedness", out)

    def test_headline_numbers_come_from_all_layers(self):
        tools, brain, retriever = build_sources()
        counter = CountingBrain(brain)
        report = evaluate(build_graph(counter, tools), [c for c in CASES if c["split"] == "dev"], counter)
        numbers = headline(report, evaluate_retrieval(retriever, CASES))
        self.assertEqual(set(numbers), {"outcome_accuracy", "retrieval_hit_rate", "citation_hit_rate", "answer_accuracy",
                                        "routing_accuracy", "grader_precision", "grader_recall",
                                        "abstention_precision", "abstention_recall", "hybrid_recall@3", "hybrid_mrr"})
        self.assertIn("By kind of question", format_report(report))


if __name__ == "__main__":
    unittest.main()
