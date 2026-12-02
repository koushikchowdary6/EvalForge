# Historical provider evaluations

The general evaluation compared Claude Haiku 4.5 and GPT-4o-mini on the same 19 cases. The tracked [aggregate report](../results/report.json) records 38 evaluations. These were external provider calls. Model responses, judge decisions and latency can change, so a new run is not exactly reproducible.

| Passing cases | Claude | GPT |
|---|---:|---:|
| Exact match | 0/19 | 0/19 |
| Rule-based | 11/19 | 9/19 |
| LLM judge | 13/19 | 13/19 |

Inspect the recorded counts with `python -m json.tool results/report.json`. Exact match requires a literal match. The difference between graders on these cases does not establish that either grader is generally better. The aggregate report does not provide enough information to independently verify the previously quoted average latencies.

The [historical RAG report](../results/rag_report.json) covers a three-question smoke run at k=3 and predates a change to the precision denominator. The [agent report](../results/agent_report.json) covers six targeted tasks with the dedicated defense prompt disabled. Neither artifact establishes performance on the full evaluation suite. The current offline demo evaluates retrieval independently of these historical runs.
