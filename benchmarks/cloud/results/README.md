# Executed Cloud benchmark

These measurements were produced by running `python -m benchmarks.cloud --prepare` on the complete pinned Cloud corpus and task set. See `summary.json` for settings, versions, counts and aggregate results.

| Retrieval input | nDCG@10 | Precision@5 | Recall@50 | MAP@100 |
|---|---:|---:|---:|---:|
| Last user turn | 0.2110 | 0.0979 | 0.4786 | 0.1828 |
| Upstream standalone rewrite | 0.2315 | 0.1053 | 0.5440 | 0.2010 |

Both runs used all 188 judged queries and all 72,442 exact corpus passage IDs, with zero execution errors. The rewritten input is supplied by the dataset; this comparison is not evidence that the agent's own rewrite mechanism improves quality. No uncertainty interval or significance claim is made for the difference.

The existing offline RuleBrain was run on all 205 Cloud tasks with teacher-forced history and two permitted rewrites. It produced **zero execution errors**, but expected-status accuracy was **25.3%** over the 194 non-partial tasks. It abstained on 140/177 answerable tasks. Reference token F1 was **0.0521**, a lexical diagnostic, not an answer-correctness score. All 11 partial tasks remain visible in the report and are excluded only from the strict status target.

| Label | Tasks | Answered | Abstained |
|---|---:|---:|---:|
| Answerable | 177 | 37 | 140 |
| Partial | 11 | 2 | 9 |
| Unanswerable | 14 | 2 | 12 |
| Conversational | 3 | 0 | 3 |

No real embedding model, generative LLM or semantic judge was run for these measurements. They show the limitations of the repo's offline stand-in on a larger public dataset, not the quality of a deployed LLM agent. The unchanged fictional-product regression suite remains useful for checking control flow.

Files:

- `*.run.json`: ranked passage IDs and scores, without source text.
- `*.metrics.json`: per-query retrieval measurements, or per-task agent measurements.
- `summary.json`: aggregate outcomes and configuration.
- `data-manifest.json`: upstream revision, source paths and SHA-256 checksums.
- `environment-lock.txt`: exact Python packages used; environment metadata includes Python and SQLite versions.

Downloaded documents, reference answers, generated answers and full traces are kept in ignored local directories. Re-run the command to regenerate the detailed HTML/JSON report. Dataset credit: IBM MTRAG, Katsis et al., TACL 2025. The original dataset and source-document terms continue to apply.
