import unittest

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from agentic_rag.brain import LLMBrain, parse_json
from agentic_rag.corpus import Evidence
from agentic_rag.evals import evaluate
from agentic_rag.graph import ask, build_graph
from agentic_rag.tools import Tool
from examples.knowledge import CASES, build


def evidence(n, text="Exports over 5,000 notes arrive by email."):
    return Evidence(f"doc{n}#0", text, "docs", f"Doc {n}", "search")


class ScriptedBrain:
    """A brain whose every decision is set by the test."""

    def __init__(self, relevant=True, answers=None, verdicts=None, plans=None):
        self.relevant = relevant
        self.answers = list(answers or [{"answer": "They arrive by email [1].", "citations": [1]}])
        self.verdicts = list(verdicts or [{"grounded": True, "answers_question": True, "feedback": ""}])
        self.plans = plans
        self.rewrites = 0
        self.checks = 0

    def plan(self, question, query, tools, attempt):
        if self.plans is not None:
            return self.plans[min(attempt, len(self.plans) - 1)]
        return [{"tool": tools[0].name, "query": query}]

    def direct(self, question):
        return "Hello."

    def grade(self, question, item):
        return self.relevant(item) if callable(self.relevant) else self.relevant

    def rewrite(self, question, query, feedback):
        self.rewrites += 1
        return f"{question} v{self.rewrites}"

    def generate(self, question, items):
        return self.answers[min(self.checks, len(self.answers) - 1)]

    def check(self, question, answer, items):
        self.checks += 1
        return self.verdicts[min(self.checks - 1, len(self.verdicts) - 1)]


def counting_tool(results_by_call):
    calls = []

    def run(query):
        calls.append(query)
        return results_by_call[min(len(calls) - 1, len(results_by_call) - 1)]

    return Tool("search", "search", run), calls


def steps(state):
    return [row["step"] for row in state["trace"]]


class LoopTests(unittest.TestCase):
    def test_answers_on_the_first_pass(self):
        tool, calls = counting_tool([[evidence(1)]])
        state = ask(build_graph(ScriptedBrain(), [tool]), "When do big exports arrive?")
        self.assertEqual(state["status"], "answered")
        self.assertEqual(state["citations"], ["doc1#0"])
        self.assertEqual(steps(state), ["plan", "retrieve", "grade", "generate", "check"])
        self.assertEqual(len(calls), 1)

    def test_rewrites_when_nothing_relevant_is_found_then_answers(self):
        tool, calls = counting_tool([[evidence(1, "Unrelated.")], [evidence(2)]])
        brain = ScriptedBrain(relevant=lambda item: item.id == "doc2#0")
        state = ask(build_graph(brain, [tool]), "When do big exports arrive?")
        self.assertEqual(state["status"], "answered")
        self.assertEqual(state["attempt"], 1)
        self.assertEqual(calls, ["When do big exports arrive?", "When do big exports arrive? v1"])
        self.assertEqual(steps(state), ["plan", "retrieve", "grade", "rewrite",
                                        "plan", "retrieve", "grade", "generate", "check"])

    def test_rejected_answer_triggers_another_round_with_the_feedback(self):
        tool, _ = counting_tool([[evidence(1)], [evidence(2)]])
        brain = ScriptedBrain(verdicts=[{"grounded": False, "answers_question": True, "feedback": "Unsupported claim."},
                                        {"grounded": True, "answers_question": True, "feedback": ""}])
        state = ask(build_graph(brain, [tool]), "When do big exports arrive?")
        self.assertEqual(state["status"], "answered")
        self.assertEqual(brain.checks, 2)
        self.assertIn("rejected: Unsupported claim.", [row["detail"] for row in state["trace"]])
        self.assertEqual({item.id for item in state["evidence"]}, {"doc1#0", "doc2#0"})  # evidence accumulates

    def test_abstains_after_the_attempt_limit(self):
        tool, calls = counting_tool([[evidence(1)], [evidence(2)], [evidence(3)], [evidence(4)]])
        brain = ScriptedBrain(verdicts=[{"grounded": True, "answers_question": False, "feedback": "Off topic."}])
        state = ask(build_graph(brain, [tool], max_attempts=2), "When do big exports arrive?")
        self.assertEqual(state["status"], "abstained")
        self.assertEqual(len(calls), 3)  # the first try and two rewrites, then stop
        self.assertEqual(state["citations"], [])
        self.assertIn("I searched: search: When do big exports arrive?", state["answer"])

    def test_abstains_early_when_a_retry_has_nothing_new_to_search(self):
        tool, calls = counting_tool([[]])
        brain = ScriptedBrain(plans=[[{"tool": "search", "query": "same query"}]])
        state = ask(build_graph(brain, [tool], max_attempts=5), "Anything?")
        self.assertEqual(state["status"], "abstained")
        self.assertEqual(calls, ["same query"])  # the identical call is not repeated
        self.assertEqual(state["attempt"], 1)

    def test_answer_without_citations_is_never_accepted(self):
        tool, _ = counting_tool([[evidence(1)]])
        brain = ScriptedBrain(answers=[{"answer": "They arrive by email.", "citations": []}])
        state = ask(build_graph(brain, [tool], max_attempts=1), "When do big exports arrive?")
        self.assertEqual(state["status"], "abstained")
        self.assertEqual(brain.checks, 0)  # rejected by the guard before the model is asked

    def test_citations_to_evidence_that_does_not_exist_are_dropped(self):
        tool, _ = counting_tool([[evidence(1)]])
        brain = ScriptedBrain(answers=[{"answer": "By email [1], within a day [7].", "citations": [1, 7, "x"]}])
        state = ask(build_graph(brain, [tool]), "When do big exports arrive?")
        self.assertEqual(state["citations"], ["doc1#0"])

    def test_citations_in_the_text_count_even_if_the_list_is_empty(self):
        tool, _ = counting_tool([[evidence(1)]])
        brain = ScriptedBrain(answers=[{"answer": "By email [1].", "citations": []}])
        self.assertEqual(ask(build_graph(brain, [tool]), "When?")["citations"], ["doc1#0"])

    def test_small_talk_skips_retrieval(self):
        tool, calls = counting_tool([[evidence(1)]])
        state = ask(build_graph(ScriptedBrain(plans=[[]]), [tool]), "Hello")
        self.assertEqual((state["status"], state["answer"]), ("direct", "Hello."))
        self.assertEqual(calls, [])

    def test_calls_to_unknown_tools_are_ignored_and_context_is_capped(self):
        many = [evidence(n) for n in range(10)]
        tool, _ = counting_tool([many])
        brain = ScriptedBrain(plans=[[{"tool": "search", "query": "q"}, {"tool": "made_up", "query": "q"}]])
        state = ask(build_graph(brain, [tool], max_context=4), "When do big exports arrive?")
        self.assertEqual(len(state["evidence"]), 4)
        self.assertEqual(state["searched"], ["search: q"])


class LLMBrainTests(unittest.TestCase):
    TOOLS = [Tool("search_docs", "docs", lambda q: []), Tool("plan_lookup", "plans", lambda q: [])]

    def brain(self, *replies):
        return LLMBrain(FakeListChatModel(responses=list(replies)))

    def test_parse_json_tolerates_surrounding_text(self):
        self.assertEqual(parse_json('Sure:\n```json\n{"relevant": true}\n```'), {"relevant": True})
        self.assertEqual(parse_json("[]"), [])
        self.assertIsNone(parse_json("no json here"))
        self.assertIsNone(parse_json("{broken"))

    def test_plan_keeps_only_real_tools(self):
        plan = self.brain('[{"tool": "plan_lookup", "query": "Team price"}, {"tool": "nope", "query": "x"}]') \
            .plan("q", "q", self.TOOLS, 0)
        self.assertEqual(plan, [{"tool": "plan_lookup", "query": "Team price"}])

    def test_empty_plan_means_no_retrieval_but_unreadable_plan_means_search(self):
        self.assertEqual(self.brain("[]").plan("hi", "hi", self.TOOLS, 0), [])
        self.assertEqual(self.brain("I am not sure").plan("q", "q", self.TOOLS, 0),
                         [{"tool": "search_docs", "query": "q"}])

    def test_unreadable_replies_fail_closed(self):
        self.assertFalse(self.brain("maybe").grade("q", evidence(1)))
        self.assertFalse(self.brain('{"relevant": "yes"}').grade("q", evidence(1)))
        self.assertEqual(self.brain("hmm").generate("q", [evidence(1)]), {"answer": "", "citations": []})
        verdict = self.brain("looks fine to me").check("q", "a", [evidence(1)])
        self.assertEqual((verdict["grounded"], verdict["answers_question"]), (False, False))
        self.assertEqual(self.brain("no idea").rewrite("q", "old query", "nothing found"), "old query")

    def test_readable_replies_are_used(self):
        self.assertTrue(self.brain('{"relevant": true}').grade("q", evidence(1)))
        self.assertEqual(self.brain('{"answer": "By email [1].", "citations": [1]}').generate("q", [evidence(1)]),
                         {"answer": "By email [1].", "citations": [1]})
        self.assertEqual(self.brain('{"query": "export email delay"}').rewrite("q", "old", "x"), "export email delay")

    def test_full_loop_with_a_chat_model(self):
        model = FakeListChatModel(responses=[
            '[{"tool": "search", "query": "large export delivery"}]',
            '{"relevant": true}',
            '{"answer": "Large exports arrive by email [1].", "citations": [1]}',
            '{"grounded": true, "answers_question": true, "feedback": ""}'])
        tool, calls = counting_tool([[evidence(1)]])
        state = ask(build_graph(LLMBrain(model), [tool]), "When do big exports arrive?")
        self.assertEqual((state["status"], state["citations"]), ("answered", ["doc1#0"]))
        self.assertEqual(calls, ["large export delivery"])


class SampleTests(unittest.TestCase):
    def test_sample_questions_route_to_the_right_source(self):
        tools, brain = build()
        graph = build_graph(brain, tools)
        self.assertEqual(ask(graph, "What does ERR-2207 mean?")["citations"], ["T-1003#0"])
        self.assertEqual(ask(graph, "How much does the Team plan cost per seat?")["citations"], ["plans:Team"])
        self.assertEqual(ask(graph, "Do you offer a discount for charities?")["status"], "abstained")

    def test_evaluation_scores_each_part_separately(self):
        tools, brain = build()
        report = evaluate(build_graph(brain, tools), CASES)
        self.assertEqual(report["passed"], report["cases"])
        wrong = evaluate(build_graph(brain, tools), [
            {"question": "What does ERR-4012 mean?", "expect_status": "answered",
             "expect_docs": ["T-1001"], "expect_in_answer": ["a fact that is not there"]}])
        self.assertEqual((wrong["retrieval_hit_rate"], wrong["answer_accuracy"], wrong["passed"]), (1.0, 0.0, 0))


if __name__ == "__main__":
    unittest.main()
