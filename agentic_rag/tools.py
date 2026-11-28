"""The tools the agent chooses between. Each one is a different kind of search.

A tool takes a query string and returns evidence. Its description is what the
planner reads when deciding which tool fits the question, so descriptions say
what the tool is good for and what it is not.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Callable

from .corpus import Evidence
from .retrieval import HybridRetriever, tokens


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    run: Callable[[str], list[Evidence]]


def search_tool(name: str, description: str, retriever: HybridRetriever, mode: str = "hybrid",
                source: str | None = None, k: int = 4) -> Tool:
    """A search over the document collections, in one retrieval mode, optionally one source."""
    where = {"source": source} if source else None

    def run(query: str) -> list[Evidence]:
        return [Evidence(c.id, c.text, c.source, c.title, name, float(score))
                for c, score in retriever.search(query, k=k, mode=mode, where=where)]

    return Tool(name, description, run)


def table_tool(name: str, description: str, connection: sqlite3.Connection, table: str,
               key_column: str, k: int = 3) -> Tool:
    """A lookup in a database table, for facts that live in rows and not in prose.

    The query is never turned into SQL. Rows are read with a fixed statement,
    and the rows whose values share words with the query are returned, best
    match first. If the query names nothing in the table, every row is returned
    so a comparison question still has data.
    """
    if not table.isidentifier() or not key_column.isidentifier():
        raise ValueError("table and key_column must be plain identifiers")

    def run(query: str) -> list[Evidence]:
        cursor = connection.execute(f"SELECT * FROM {table}")
        columns = [d[0] for d in cursor.description]
        rows = [dict(zip(columns, row)) for row in cursor.fetchall()]
        wanted = set(tokens(query))
        scored = []
        for row in rows:
            text = "; ".join(f"{column.replace('_', ' ')}: {value}" for column, value in row.items())
            named = bool(wanted & set(tokens(str(row[key_column]))))
            overlap = len(wanted & set(tokens(text)))
            scored.append((named, overlap, row, text))
        if any(named for named, *_ in scored):
            scored = [item for item in scored if item[0]]
        scored.sort(key=lambda item: (-item[1], str(item[2][key_column])))
        return [Evidence(f"{table}:{row[key_column]}", text, table, f"{table}: {row[key_column]}",
                         name, float(overlap)) for _, overlap, row, text in scored[:k]]

    return Tool(name, description, run)
