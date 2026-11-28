"""Full-corpus SQLite BM25; no toy embeddings or label-dependent retrieval."""

from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path

import ir_measures
from ir_measures import AP, RR, Judged, P, R, Success, nDCG

from agentic_rag.corpus import Evidence
from agentic_rag.retrieval import STOPWORDS
from agentic_rag.tools import Tool

MEASURES = [
    nDCG @ 10,
    P @ 5,
    P @ 10,
    R @ 5,
    R @ 10,
    R @ 50,
    RR @ 10,
    AP @ 100,
    Success @ 3,
    Judged @ 10,
]


class CloudIndex:
    def __init__(self, data, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS metadata(fingerprint TEXT)")
        saved = self.db.execute("SELECT fingerprint FROM metadata").fetchone()
        if not saved or saved[0] != data.fingerprint:
            with self.db:
                self.db.execute("DROP TABLE IF EXISTS passages")
                self.db.execute(
                    "CREATE VIRTUAL TABLE passages USING fts5("
                    "passage_id UNINDEXED,title,text,tokenize='porter unicode61')"
                )
                self.db.executemany(
                    "INSERT INTO passages VALUES(?,?,?)",
                    (
                        (pid, row.get("title", ""), row["text"])
                        for pid, row in data.corpus.items()
                    ),
                )
                self.db.execute("DELETE FROM metadata")
                self.db.execute("INSERT INTO metadata VALUES(?)", (data.fingerprint,))

    def search(self, query, k=100):
        tokens = list(
            dict.fromkeys(
                t for t in re.findall(r"\w+", query.lower()) if t not in STOPWORDS
            )
        )[:128]
        if not tokens:
            return []
        match = " OR ".join('"' + t + '"' for t in tokens)
        return [
            {"id": row[0], "score": -row[1]}
            for row in self.db.execute(
                "SELECT passage_id,bm25(passages,0,1,1) AS distance FROM passages "
                "WHERE passages MATCH ? ORDER BY distance,passage_id LIMIT ?",
                (match, k),
            )
        ]

    def tool(self, corpus, k=5):
        def retrieve(query):
            return [
                Evidence(
                    h["id"],
                    corpus[h["id"]]["text"],
                    "cloud",
                    corpus[h["id"]].get("title", ""),
                    "search_cloud",
                    h["score"],
                )
                for h in self.search(query, k)
            ]

        return Tool(
            "search_cloud",
            "Search IBM Cloud technical documentation for product facts, "
            "configuration, troubleshooting and how-to instructions.",
            retrieve,
        )

    def close(self):
        self.db.close()


def metric_summary(qrels, results):
    refs = [
        ir_measures.Qrel(q, p, score)
        for q, docs in qrels.items()
        for p, score in docs.items()
    ]
    scored = [
        ir_measures.ScoredDoc(q, h["id"], float(len(hits) - rank))
        for q, hits in results.items()
        for rank, h in enumerate(hits)
    ]
    per_query = {q: {} for q in qrels}
    for item in ir_measures.iter_calc(MEASURES, refs, scored):
        per_query[item.query_id][str(item.measure)] = item.value
    for row in per_query.values():
        for measure in MEASURES:
            row.setdefault(str(measure), 0.0)
    mean = {
        str(m): sum(row[str(m)] for row in per_query.values()) / len(per_query)
        for m in MEASURES
    }
    mean["MAP@100"] = mean.pop("AP@100")
    return {"aggregate": mean, "per_query": per_query}


def retrieval_run(data, index, variant):
    queries = data.queries if variant == "rewrite" else data.lastturn
    results, errors, timings = {}, {}, {}
    for qid, row in queries.items():
        start = time.perf_counter()
        try:
            results[qid] = index.search(row["text"])
        except Exception as exc:
            results[qid], errors[qid] = [], type(exc).__name__
        timings[qid] = (time.perf_counter() - start) * 1000
    metrics = metric_summary(data.qrels, results)
    metrics["aggregate"]["error_rate"] = len(errors) / len(queries)
    return {
        "variant": variant,
        "queries": len(queries),
        "fingerprint": data.fingerprint,
        "backend": "SQLite FTS5 BM25",
        "config": {
            "k": 100,
            "tokenizer": "porter unicode61",
            "query_terms_max": 128,
            "title_weight": 1,
            "stopwords": sorted(STOPWORDS),
        },
        **metrics,
        "errors": errors,
        "latency_ms": timings,
        "results": results,
    }
