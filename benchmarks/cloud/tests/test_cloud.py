import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.cloud.agent import agent_run, judge_answer, token_f1
from benchmarks.cloud.data import COLLECTION, CloudData, question
from benchmarks.cloud.retrieval import CloudIndex, metric_summary, retrieval_run


class CloudTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.corpus = [
            {
                "_id": "p1-0-50",
                "title": "Alpha storage",
                "text": "Alpha provides document storage.",
            },
            {
                "_id": "p1-51-100",
                "title": "Beta networking",
                "text": "Beta networking is private.",
            },
            {
                "_id": "p2-0-30",
                "title": "Gamma billing",
                "text": "Gamma billing is monthly.",
            },
        ]
        tasks = []
        for n, label in enumerate(
            ("ANSWERABLE", "UNANSWERABLE", "PARTIAL", "CONVERSATIONAL")
        ):
            tasks.append(
                {
                    "task_id": str(n),
                    "conversation_id": "c",
                    "Collection": COLLECTION,
                    "Answerability": [label],
                    "contexts": [{"document_id": "p1-0-50"}] if n in (0, 2) else [],
                    "input": [
                        {"speaker": "user", "text": "Earlier question"},
                        {"speaker": "agent", "text": "Earlier response"},
                        {
                            "speaker": "user",
                            "text": "What does Alpha provide?",
                            "metadata": {"created_at": n},
                        },
                    ],
                    "targets": [
                        {"text": "Alpha provides document storage. CURRENT_TARGET_ONLY"}
                    ],
                }
            )
        for name, rows in [
            ("corpus.jsonl", self.corpus),
            ("reference.jsonl", tasks),
            (
                "queries.jsonl",
                [{"_id": str(n), "text": "Alpha storage"} for n in (0, 2)],
            ),
            (
                "lastturn.jsonl",
                [
                    {
                        "_id": str(n),
                        "text": "What does Alpha provide?",
                        "metadata": {"created_at": n},
                    }
                    for n in (0, 2)
                ],
            ),
        ]:
            (self.root / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
        (self.root / "qrels.tsv").write_text(
            "query-id\tcorpus-id\tscore\n0\tp1-0-50\t1\n2\tp1-0-50\t1\n"
        )
        conversations = [
            {
                "domain": COLLECTION,
                "status": "accepted",
                "messages": [
                    {
                        "speaker": "user",
                        "text": "What does Alpha provide?",
                        "timestamp": n,
                    },
                    {
                        "speaker": "agent",
                        "text": "Alpha provides document storage. CURRENT_TARGET_ONLY",
                    },
                ],
            }
            for n in range(4)
        ]
        (self.root / "conversations.json").write_text(json.dumps(conversations))
        self.data = CloudData.load(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_exact_ids_and_official_label_sets(self):
        self.assertEqual(len(self.data.tasks), 4)
        self.assertEqual(len(self.data.queries), 2)
        self.assertIn("p1-0-50", self.data.qrels["0"])
        (self.root / "qrels.tsv").write_text("query-id\tcorpus-id\tscore\n0\tp1\t1\n")
        with self.assertRaisesRegex(ValueError, "Unaligned"):
            CloudData.load(self.root)

    def test_context_preserved_without_current_target_leak(self):
        q = question(self.data.tasks["0"])
        self.assertIn("Earlier response", q)
        self.assertNotIn("CURRENT_TARGET_ONLY", q)
        self.assertEqual(
            question(self.data.tasks["0"], "lastturn"), "What does Alpha provide?"
        )
        with self.assertRaises(ValueError):
            question(self.data.tasks["1"], "rewrite")

    def test_full_index_and_metrics(self):
        index = CloudIndex(self.data, self.root / "index.sqlite")
        try:
            result = retrieval_run(self.data, index, "rewrite")
            self.assertEqual(result["queries"], 2)
            self.assertEqual(result["aggregate"]["nDCG@10"], 1)
            self.assertEqual(result["aggregate"]["MAP@100"], 1)
            self.assertEqual(result["results"]["0"][0]["id"], "p1-0-50")
            self.assertEqual(index.search('" () + *'), [])
        finally:
            index.close()

    def test_metrics_count_empty_queries(self):
        result = metric_summary(
            {"q1": {"p": 1}, "q2": {"x": 1}},
            {"q1": [{"id": "p", "score": 1}], "q2": []},
        )
        self.assertEqual(result["aggregate"]["nDCG@10"], 0.5)
        self.assertEqual(result["aggregate"]["P@5"], 0.1)

    def test_agent_loop_runs_all_types_and_no_forced_partial_status(self):
        index = CloudIndex(self.data, self.root / "index.sqlite")
        try:
            report = agent_run(self.data, index, input_mode="lastturn", max_attempts=0)
            self.assertEqual(report["selected_tasks"], 4)
            self.assertEqual(report["summary"]["errors"], 0)
            partial = next(r for r in report["rows"] if r["answerability"] == "PARTIAL")
            self.assertIsNone(partial["status_ok"])
            self.assertIn("not an LLM", report["backend"])
            rewritten = agent_run(
                self.data, index, input_mode="rewrite", limit=1, max_attempts=0
            )
            self.assertEqual(rewritten["selected_tasks"], 1)
        finally:
            index.close()

    def test_judge_errors_are_recorded(self):
        class Broken:
            def judge(self, *args):
                raise TimeoutError("do not save details")

        result = judge_answer(Broken(), "q", {}, "reference")
        self.assertEqual(len(result), 3)
        self.assertTrue(
            all(r["error"] and r["passed"] is None for r in result.values())
        )
        self.assertNotIn("do not save details", str(result))

    def test_reviewed_reference_mismatch_is_rejected(self):
        file = self.root / "conversations.json"
        conversations = json.loads(file.read_text())
        conversations[0]["messages"][1]["text"] = "different answer"
        file.write_text(json.dumps(conversations))
        with self.assertRaisesRegex(ValueError, "accepted conversation"):
            CloudData.load(self.root)

    def test_agent_errors_remain_in_denominator(self):
        class BrokenBrain:
            def plan(self, *args):
                raise TimeoutError("test")

        index = CloudIndex(self.data, self.root / "broken.sqlite")
        try:
            report = agent_run(self.data, index, model=BrokenBrain(), max_attempts=0)
            self.assertEqual(report["summary"]["errors"], 4)
            self.assertEqual(report["summary"]["status_accuracy"], 0)
            self.assertEqual(report["summary"]["reference_token_f1"], 0)
        finally:
            index.close()

    def test_cli_and_status_gate(self):
        import contextlib
        import io

        from benchmarks.cloud.__main__ import main

        with contextlib.redirect_stdout(io.StringIO()):
            status = main(
                [
                    "--data",
                    str(self.root),
                    "--output",
                    str(self.root / "report"),
                    "--input-mode",
                    "lastturn",
                    "--max-attempts",
                    "0",
                    "--min-status",
                    "1",
                ]
            )
        self.assertEqual(status, 2)
        self.assertTrue((self.root / "report/report.html").exists())

    def test_bad_judge_calibration_blocks_quality_scores(self):
        import contextlib
        import io
        from unittest.mock import patch

        from benchmarks.cloud.__main__ import main

        class Lenient:
            def invoke(self, prompt):
                return '{"verdict":"pass","reason":"test"}'

        with (
            patch("benchmarks.cloud.__main__.load_model", return_value=Lenient()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            status = main(
                [
                    "--data",
                    str(self.root),
                    "--output",
                    str(self.root / "judged"),
                    "--judge-model",
                    "test",
                ]
            )
        self.assertEqual(status, 1)
        self.assertFalse((self.root / "judged/report.json").exists())

    def test_token_f1_is_diagnostic(self):
        self.assertEqual(token_f1("alpha beta [1]", "alpha beta"), 1)
        self.assertEqual(token_f1("unrelated", "alpha beta"), 0)


class GateTests(unittest.TestCase):
    def test_judge_errors_stay_in_denominator(self):
        from benchmarks.cloud.agent import summarize

        rows = []
        for passed, error in ((True, False), (None, True)):
            rows.append(
                {
                    "answerability": "ANSWERABLE",
                    "status": "answered",
                    "error": None,
                    "status_ok": True,
                    "reference_token_f1": 0.5,
                    "evidence_recall": 1,
                    "citation_recall": 1,
                    "citation_precision": 1,
                    "citation_ids_valid": True,
                    "tool_calls": 1,
                    "decisions": 1,
                    "rewrites": 0,
                    "judge": {
                        c: {"passed": passed, "error": error}
                        for c in ("groundedness", "relevance", "completeness")
                    },
                }
            )
        score = summarize(rows)["judge"]["groundedness"]
        self.assertEqual(score["attempted"], 2)
        self.assertEqual(score["errors"], 1)
        self.assertEqual(score["pass_rate_including_errors"], 0.5)


if __name__ == "__main__":
    unittest.main()
