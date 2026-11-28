# agentic-rag

Retrieval-augmented generation as an agent loop on LangGraph. The agent picks which kind of search to run, checks what comes back, rewrites the query when it falls short, and only answers when the answer is supported. When it can't support an answer, it says so.

Plain RAG runs one search and writes whatever it gets. That fails in predictable ways: the wrong source is searched, the passages are off-topic, or the model fills a gap from memory. Each step in this loop exists to catch one of those.

```
plan -> retrieve -> grade -> generate -> check -> done
  ^                   |                    |
  |                   v                    v
  +---- rewrite <-----+--------------------+
```

| Step | What it does | The failure it catches |
|---|---|---|
| plan | Chooses tools and queries. Skips retrieval for small talk. | Searching the wrong source, or searching when there's nothing to look up |
| retrieve | Runs the tools and pools the evidence without duplicates | The same passage arriving from two tools |
| grade | Drops evidence that isn't relevant and keeps the best few | Off-topic passages reaching the answer |
| generate | Writes an answer that cites the kept evidence | Claims with no source |
| check | Confirms the answer is grounded and addresses the question | Unsupported claims, and answers to a nearby question |
| rewrite | Changes the query using what went wrong, and goes round again | A first query that used the wrong words |
| abstain | Says what was searched and that it wasn't enough | A confident answer with nothing behind it |

## Run it

Python 3.10 or later.

```
pip install -r requirements.txt
python -m examples.demo
python -m examples.demo "What does ERR-2207 mean?"
```

The demo answers questions about a made-up product from three sources: help articles, support tickets and a plans table.

```
Q: What does ERR-4012 mean?
  0. plan      exact_lookup('What does ERR-4012 mean?')
  0. retrieve  2 results, 2 distinct in the pool
  0. grade     kept 1 of 2
  0. generate  21 words, citing 1 passage(s)
  0. check     accepted
A (answered): Customer reported that CSV export stopped with error ERR-4012. [1] Cause: the export included an attachment larger than 200 MB. [1]
Sources: T-1001#0

Q: How much does the Team plan cost per seat?
  0. plan      plan_lookup('How much does the Team plan cost per seat?')
  0. retrieve  1 results, 1 distinct in the pool
  0. grade     kept 1 of 1
  0. generate  25 words, citing 1 passage(s)
  0. check     accepted
A (answered): plan: Team; price per seat usd per month: 12; seat limit: 50; storage: 100 GB; single sign on: no; api requests per minute: 600 [1]
Sources: plans:Team

Q: Do you offer a discount for charities?
  0. plan      search_docs('Do you offer a discount for charities?')
  0. retrieve  4 results, 4 distinct in the pool
  0. grade     kept 0 of 4
  1. rewrite   new query: 'offer discount charities'
  1. plan      search_docs('offer discount charities'), search_tickets('offer discount charities'), exact_lookup('offer discount charities'), plan_lookup('offer discount charities')
  1. retrieve  10 results, 10 distinct in the pool
  1. grade     kept 0 of 10
  2. rewrite   new query: 'offer discount charities'
  2. plan      search_docs('offer discount charities'), search_tickets('offer discount charities'), exact_lookup('offer discount charities'), plan_lookup('offer discount charities')
  2. retrieve  nothing new to search
  2. grade     kept 0 of 0
  2. abstain   No relevant evidence was found.
A (abstained): I couldn't find enough support to answer that. I searched: search_docs: Do you offer a discount for charities?; search_docs: offer discount charities; search_tickets: offer discount charities; exact_lookup: offer discount charities; plan_lookup: offer discount charities.

Evaluation over the labelled questions
Passed 9/9
Outcome (answered or abstained correctly): 100%
Retrieval (expected document kept):        100%
Citation (expected document cited):        100%
Answer (expected facts present):           100%
Average rewrites per question:             0.33
```

The demo runs offline. Its decisions come from fixed rules and its answers are sentences lifted from the evidence, so it shows the loop working, not how well a model reasons. The nine evaluation questions were written alongside those rules. A perfect score there shows the pieces fit together and is not a benchmark.

## Tools: one per kind of search

| Tool in the example | Kind of search | Good for |
|---|---|---|
| `search_docs` | Hybrid, help articles only | How-to questions |
| `search_tickets` | Hybrid, support tickets only | Errors and their workarounds |
| `exact_lookup` | Keyword only, every source | Error codes and other exact strings |
| `plan_lookup` | Database table | Facts that live in rows: prices, limits |

The planner reads each tool's description to choose, so descriptions say what the tool is for. Add a source by adding a tool: `search_tool` for a document collection, `table_tool` for a database table, or any function that takes a query and returns evidence.

## Hybrid retrieval

- **Keyword search (BM25)** is exact. It finds `ERR-4012` and misses paraphrases.
- **Semantic search (embeddings)** finds paraphrases and is vague about exact strings.
- **Hybrid** runs both and merges the rankings with reciprocal rank fusion, which uses ranks and so needs no score tuning.
- **Reranking** then reorders the merged candidates against the question.
- **Filters** narrow a search to one source before ranking.

The default embedding and reranker need no model: a hashed bag-of-words embedding and a term-coverage reranker. They let everything run and be tested offline. For real use, pass your own to `HybridRetriever(chunks, embed=..., reranker=...)`.

## Use a real model

The loop asks a "brain" for its five decisions. `RuleBrain` is the offline stand-in. `LLMBrain` asks any LangChain chat model:

```python
from langchain.chat_models import init_chat_model
from agentic_rag.brain import LLMBrain
from agentic_rag.graph import ask, build_graph
from examples.knowledge import build

tools, _ = build()
graph = build_graph(LLMBrain(init_chat_model("anthropic:claude-sonnet-4-6")), tools)
state = ask(graph, "People can't log in since we turned on single sign-on. What do we do?")
print(state["answer"], state["citations"])
```

That needs `pip install langchain langchain-anthropic` and an API key. `LLMBrain` has been tested against a scripted chat model, not a live one.

## Practices built in

**Route before retrieving.** Different questions need different sources. The planner picks tools per question and can split a question across several.

**Grade evidence before generating.** Retrieval returns the nearest passages, relevant or not. Irrelevant ones are dropped before the model sees them, so they can't be woven into an answer.

**Check the answer after generating.** Two separate questions: is every claim supported, and does it answer what was asked?

**Bound the loop.** At most `max_attempts` rewrites (two by default). An identical search is never repeated, and the loop stops early when a new plan holds nothing new to search.

**Abstain over guessing.** When evidence or checks fail to the end, the agent says it couldn't support an answer and lists what it searched.

**Guard citations in code.** A citation counts only if it points at evidence that was kept. An answer with no citations is rejected without asking the model.

**Fail closed.** A model reply that can't be read counts as "not relevant" or "not grounded", never as a pass.

**Keep queries out of SQL.** The table tool reads rows with a fixed statement and matches them in Python. The model's text is never executed.

**Keep context small.** Evidence from all tools is ranked on one scale and capped at `max_context` passages.

**Trace every step.** The final state carries each step, attempt and decision, which is what you read when an answer is wrong.

**Evaluate the parts separately.** `agentic_rag/evals.py` scores outcome, retrieval, citation and answer on their own, so a failure points at the step that caused it.

## Files

| File | Contents |
|---|---|
| `agentic_rag/graph.py` | The LangGraph state machine |
| `agentic_rag/brain.py` | The decision interface, `RuleBrain` and `LLMBrain` |
| `agentic_rag/retrieval.py` | Keyword, semantic and hybrid search, fusion and reranking |
| `agentic_rag/tools.py` | Search tools and the table tool |
| `agentic_rag/corpus.py` | Chunking with overlap |
| `agentic_rag/evals.py` | End-to-end evaluation |
| `examples/` | Sample sources, routes, questions and the demo |

## Limits

- Not run against a live model. Latency, cost and real answer quality are unmeasured.
- The indexes are in memory and scan every chunk. Use a vector database beyond a few thousand chunks.
- The default embedding matches word variants, not meaning. "Bill" won't find "invoice" until you pass a real embedding model.
- Each decision is a separate model call, so one question can cost a dozen calls. Batch the grading or use a smaller model for it when that matters.
- Questions are handled one at a time with no conversation memory.
- Web search isn't included. Add it as another tool.

## Tests

```
python -m unittest discover -s tests
```
