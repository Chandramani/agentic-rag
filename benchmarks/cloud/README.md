# Public MTRAG Cloud benchmark

This is a separate benchmark suite alongside the fictional-product regression tests. It exercises the **existing LangGraph agent** on the complete public IBM Cloud corpus, with upstream retrieval judgments, accepted conversation answers and answerability labels.

## Run

From the repository root, with Python 3.11+ and SQLite FTS5:

```sh
pip install -r requirements-benchmark.txt
python -m benchmarks.cloud --prepare
```

The first run downloads about 39 MB of compressed corpus and annotation files from an immutable upstream Git commit, verifies SHA-256 hashes, and builds a local SQLite FTS5 index. Extracted data and the index need additional disk space. Subsequent runs work offline. Raw documents and generated run outputs are excluded from Git.

Output: `runs/mtrag-cloud/report.json` and `runs/mtrag-cloud/report.html`. The HTML includes aggregate metrics and per-task answers and traces. A completed command is not a claim that the agent is good: inspect the actual scores, errors and configuration.

Useful variants:

```sh
# All retrieval queries, no generation
python -m benchmarks.cloud --prepare --retrieval-only --output runs/cloud-retrieval

# Smoke-test five agent tasks; retrieval still evaluates every retrieval query
python -m benchmarks.cloud --prepare --limit 5 --output runs/cloud-smoke

# Original latest question only, without earlier conversation
python -m benchmarks.cloud --input-mode lastturn --output runs/cloud-lastturn

# Standalone upstream rewrites: only 188 answerable/partial cases are eligible
python -m benchmarks.cloud --input-mode rewrite --output runs/cloud-rewritten
```

Default agent input mode is `history`: the current question plus the original earlier conversation. This is **teacher-forced history**, not an autonomous multi-turn rollout. The current reference answer is never included in the prompt. Current-task reference passages and qrels are used only for scoring; the agent searches the entire corpus and receives only its own retrieved passages.

## Exact data alignment

Pinned upstream revision: `e0970de1b1207c2a9506adf238e6e1a22037e38a` in [IBM/mt-rag-benchmark](https://github.com/IBM/mt-rag-benchmark).

Verified counts in this snapshot:

- **72,442 unique corpus passage IDs**, indexed without re-chunking or changing offsets.
- **188 retrieval queries**, with last-turn and upstream standalone rewritten versions.
- **415 distinct positively judged passage IDs**, all present exactly in the corpus.
- **205 Cloud conversation tasks**: 177 answerable, 11 partial, 14 unanswerable and 3 conversational, from 26 accepted conversations.

The corpus archive's actual count differs from the current upstream README's 61,022-passage description. We report the validated artifact count rather than silently dropping passages to fit the description. The loader rejects duplicate IDs, missing judged passages, mismatched query sets, malformed tasks and reference targets that do not match an accepted original conversation answer.

Reference targets have **model author metadata**. Every target is also checked against the matching answer in the accepted human-review conversation records, using the exact user text and timestamp. These are model-assisted, reviewed references; they are not represented as independently human-written gold answers.

Upstream calls the retrieval split `dev`. It is public evaluation data, not an unseen private test set. Do not tune on this set and then describe the same results as held-out generalization.

## What is measured

### Retrieval, with generation removed

The full corpus is searched with SQLite FTS5 BM25 at depth 100. We evaluate both last-turn and upstream rewritten inputs against the same 188 query judgments. Metrics use `ir-measures`/`pytrec_eval`:

- nDCG@10, Precision@5/10, Recall@5/10/50, MRR@10, MAP@100, Success@3 and Judged@10.
- Per-query result IDs, scores, metrics, timings and errors.
- Empty and failed searches remain in the denominator.

Scores are **passage-level**, not document-level. We do not strip passage offsets or give a hit credit merely for coming from the same parent document. Sparse judgments mean an unjudged passage can still be useful; low precision should not be read as a comprehensive human assessment of every result.

This is one lexical baseline, not a semantic retrieval comparison. Upstream rewritten queries are supplied by the dataset: gains are not attributed to this agent's rewrite step. SQLite tokenization and ranking differ from upstream Elasticsearch experiments, so these are not reproductions of the upstream baseline.

### Existing agent loop

The graph uses a `search_cloud` tool backed by the full index. It retains its existing planning, evidence grading, rewriting, generation, checking, citation validation and guardrails. The benchmark increases the maximum question length to 16,000 characters to accommodate public conversation histories; other guardrail policies remain enabled. It retrieves five candidates per tool call, keeps at most six context passages, and permits two rewrites by default.

- Outcome accuracy on answerable, unanswerable and conversational tasks.
- Partial tasks are reported separately without forcing an answered/abstained correctness target.
- Evidence recall and citation recall against known reference passages.
- Citation precision against known reference IDs, conditional on having citations. Unjudged IDs are not automatically semantically false citations.
- Citation-ID validity, abstention precision/recall, tool calls, decisions, rewrites, errors and per-task latency.
- Reference token F1 on answerable/partial tasks, with nonanswers/errors scoring zero. This is a **lexical diagnostic, not correctness or faithfulness**.

All task errors are recorded, not silently skipped. Scores and status distributions are broken down by answerability. Cases are sorted by ID; `--limit` is a deterministic smoke sample, not a representative benchmark.

By default the brain is the repo's offline `RuleBrain`: extractive answers and fixed rules, **not an LLM**. A large corpus and real queries do not turn that into a model-quality evaluation.

## Run with real models

Install `langchain` and the provider's integration package, configure its API key, and provide explicit model IDs:

```sh
pip install langchain langchain-anthropic
export ANTHROPIC_API_KEY='your-key'
python -m benchmarks.cloud --prepare --limit 5 \
  --model anthropic:YOUR_AGENT_MODEL \
  --judge-model anthropic:YOUR_JUDGE_MODEL \
  --output runs/cloud-model-smoke
```

Remove `--limit` to evaluate all selected tasks. Calls incur provider charges and send public benchmark content to that provider. The model is configured with temperature zero, no automatic retries and a 60-second provider timeout; graph and guardrail budgets also apply. Counting decisions is not a dollar/token-cost measurement.

The independent judge scores groundedness, relevance and completeness on answered tasks, using the upstream reference answer for completeness. Judge errors stay in pass-rate denominators, and judge coverage is visible. Abstained tasks are measured through outcomes and abstention, not silently treated as good generated answers.

Before scoring, the judge must pass calibration on the existing 16 labeled examples with at least 80% agreement and zero unreadable judgments. These small examples are from the fictional demo domain, so passing is a basic sanity check, not proof of Cloud-domain judge reliability. Supply a larger domain-appropriate file with `--judge-labels` as it becomes available. `--judge-min-agreement` changes the explicit threshold.

Exit codes: **0** completed without query/agent/judge errors and satisfied any supplied status minimum; **1** setup/data/calibration failure; **2** execution errors or a failed `--min-status` threshold. Without `--min-status`, weak relevance or answer scores do not cause an automatic quality pass/fail. No semantic answer-quality score is claimed when no judge is configured.

## Executed baseline

See [the actual baseline measurements](results/README.md) and checked-in per-query/per-task results.

## Tests

```sh
python -m unittest discover -s tests -q
python -m unittest discover -s benchmarks/cloud/tests -q
```

The existing suite remains independent of the optional benchmark dependencies. Benchmark tests use small fixtures and no API calls or downloads: exact chunk-ID matching, all answerability labels, history without target leakage, metric denominators, a real SQLite index, agent execution and judge failures.

## Sources and data terms

- [MTRAG human benchmark](https://github.com/IBM/mt-rag-benchmark/tree/main/mtrag-human)
- [Retrieval task format](https://github.com/IBM/mt-rag-benchmark/blob/main/mtrag-human/retrieval_tasks/README.md)
- [Corpus format](https://github.com/IBM/mt-rag-benchmark/tree/main/corpora)
- [Upstream license](https://github.com/IBM/mt-rag-benchmark/blob/main/LICENSE)

Preserve upstream attribution and applicable source-document terms. Downloaded IBM Cloud content is not relicensed by this project. Checked-in result summaries contain measurements and IDs; raw documents, reference answers and generated answer text remain in local `data/` and `runs/` directories.
