import sqlite3
import unittest

from agentic_rag.corpus import Chunk, chunk_document
from agentic_rag.retrieval import (HybridRetriever, KeywordIndex, SemanticIndex,
                                   reciprocal_rank_fusion, tokens)
from agentic_rag.tools import search_tool, table_tool

CHUNKS = [
    Chunk("export#0", "Export a notebook as PDF or CSV from the notebook menu.", "docs", "Exporting notes"),
    Chunk("sso#0", "Single sign-on works with Okta and Google Workspace.", "docs", "Single sign-on"),
    Chunk("T-1#0", "CSV export stopped with error ERR-4012 because of a large attachment.", "tickets", "Export fails"),
    Chunk("T-2#0", "The mobile app showed ERR-2207 when syncing.", "tickets", "Sync conflict"),
]


class ChunkingTests(unittest.TestCase):
    def test_chunks_overlap_and_keep_their_document(self):
        text = " ".join(f"w{n}" for n in range(200))
        chunks = chunk_document("guide", text, "docs", "Guide", max_words=80, overlap=15)
        self.assertEqual([c.id for c in chunks], ["guide#0", "guide#1", "guide#2"])
        self.assertEqual(chunks[0].text.split()[-15:], chunks[1].text.split()[:15])
        self.assertEqual(chunks[-1].text.split()[-1], "w199")
        self.assertEqual({c.doc_id for c in chunks}, {"guide"})
        self.assertEqual(chunk_document("empty", "  ", "docs"), [])


class RetrievalTests(unittest.TestCase):
    def test_codes_are_kept_whole(self):
        self.assertIn("err-4012", tokens("What does ERR-4012 mean?"))

    def test_keyword_search_finds_the_exact_code(self):
        hits = KeywordIndex(CHUNKS).search("ERR-2207")
        self.assertEqual(hits[0][0].id, "T-2#0")
        self.assertEqual(KeywordIndex(CHUNKS).search("zebra"), [])

    def test_semantic_search_finds_a_word_variant_that_keyword_search_misses(self):
        query = "exported notebooks"
        self.assertEqual(KeywordIndex(CHUNKS).search(query), [])
        self.assertEqual(SemanticIndex(CHUNKS).search(query)[0][0].id, "export#0")

    def test_hybrid_gets_both_kinds_of_match(self):
        retriever = HybridRetriever(CHUNKS)
        self.assertEqual(retriever.search("ERR-4012")[0][0].id, "T-1#0")
        self.assertEqual(retriever.search("exported notebooks")[0][0].id, "export#0")

    def test_source_filter_is_applied_before_ranking(self):
        retriever = HybridRetriever(CHUNKS)
        hits = retriever.search("CSV export", where={"source": "tickets"})
        self.assertTrue(hits)
        self.assertEqual({chunk.source for chunk, _ in hits}, {"tickets"})

    def test_reranker_decides_the_final_order(self):
        retriever = HybridRetriever(CHUNKS, reranker=lambda q, chunks: [1.0 if c.id == "sso#0" else 0.0 for c in chunks])
        self.assertEqual(retriever.search("export CSV okta")[0][0].id, "sso#0")

    def test_fusion_rewards_agreement_between_rankings(self):
        fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a"], ["b", "d"]])
        self.assertEqual(fused[0][0], "b")
        self.assertEqual({item for item, _ in fused}, {"a", "b", "c", "d"})

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            HybridRetriever(CHUNKS).search("x", mode="fuzzy")


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.connection = sqlite3.connect(":memory:")
        self.connection.execute("CREATE TABLE plans (plan TEXT, price INTEGER, single_sign_on TEXT)")
        self.connection.executemany("INSERT INTO plans VALUES (?, ?, ?)",
                                    [("Free", 0, "no"), ("Team", 12, "no"), ("Enterprise", 30, "yes")])
        self.plans = table_tool("plan_lookup", "plans", self.connection, "plans", "plan")

    def test_search_tool_labels_its_evidence(self):
        tool = search_tool("search_tickets", "tickets", HybridRetriever(CHUNKS), "hybrid", "tickets")
        evidence = tool.run("ERR-4012")
        self.assertEqual((evidence[0].id, evidence[0].tool, evidence[0].source), ("T-1#0", "search_tickets", "tickets"))

    def test_table_tool_returns_the_named_row(self):
        evidence = self.plans.run("How much is the Team plan?")
        self.assertEqual([e.id for e in evidence], ["plans:Team"])
        self.assertIn("price: 12", evidence[0].text)

    def test_table_tool_returns_all_rows_for_a_comparison(self):
        self.assertEqual(len(self.plans.run("which plan has single sign on")), 3)

    def test_query_text_never_reaches_sql(self):
        self.plans.run("Team'; DROP TABLE plans; --")
        self.assertEqual(self.connection.execute("SELECT COUNT(*) FROM plans").fetchone()[0], 3)
        with self.assertRaises(ValueError):
            table_tool("x", "x", self.connection, "plans; DROP TABLE plans", "plan")


if __name__ == "__main__":
    unittest.main()
