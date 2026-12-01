# Benchmark Results: 1,000 Unfiltered Quora Question Pairs (Xenova/all-MiniLM-L6-v2)

**Embedding Model:** `Xenova/all-MiniLM-L6-v2` (384-dimensional dense vectors, synchronous inference in Node.js via `@huggingface/transformers`)  
**Dataset:** 1,000 randomly sampled unfiltered pairs from `SetFit/qqp` (`random_state=42`: 500 duplicate pairs, 500 non-duplicate pairs)  
**Workload:** 250 exact repeats (18.5%), 500 paraphrases (37%), 500 non-duplicates (37%), 100 novel (7.4%).  
**False-Hit Denominator:** `falseHits / 500 non-duplicate queries`  
**Cost Saved Assumption:** `(validHits / totalQueries) * 100`. Assumes uniform cost per query across all LLM calls.  
**Latency:** Real measured execution time in Node.js, including synchronous query embedding for every Tier 1 miss. (Remote LLM baseline latency is not measured in this offline suite; prior 962ms figures were simulated baseline latency (not measured).)

---

## Summary at Threshold = 0.92

Workload: 250 exact repeats (18.5%), 500 paraphrases (37%), 500 non-duplicates (37%), 100 novel (7.4%).

| Metric | Measured Value |
| :--- | :--- |
| **Exact Hit Rate** | 18.7% (253/1350) |
| **Semantic Hit Rate** | 13.5% (182/1350) |
| **False-Hit Rate (over 500 non-duplicates)** | 6% (30/500) |
| **Total Hit Rate** | 32.2% (435/1350) |
| **Cost Saved** | 32.2% (Assumes uniform cost per query across all LLM calls.) |
| **Cache-Hit p50 Latency** | 0 ms |
| **Cache-Hit p95 Latency** | 4.51 ms |
| **Semantic-Hit p95 Latency (incl. sync embedding)** | 4.92 ms |

---

## Threshold Sweep (0.80 - 0.98)

Workload: 250 exact repeats (18.5%), 500 paraphrases (37%), 500 non-duplicates (37%), 100 novel (7.4%).

| Threshold | Exact Hit Rate | Semantic Hit Rate | False-Hit Rate (of 500 non-dups) | Total Hit Rate | Cost Saved | Cache-Hit p50 | Cache-Hit p95 | Semantic-Hit p95 (incl. embedding) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.80 | 18.7% | 29.6% | 26.2% (131/500) | 48.4% | 48.4% (Assumes uniform cost per query across all LLM calls.) | 3.51 ms | 13.76 ms | 17.68 ms |
| 0.85 | 18.7% | 23.7% | 18% (90/500) | 42.4% | 42.4% (Assumes uniform cost per query across all LLM calls.) | 3.14 ms | 7.81 ms | 9.89 ms |
| 0.88 | 18.7% | 20.1% | 13.2% (66/500) | 38.8% | 38.8% (Assumes uniform cost per query across all LLM calls.) | 3.54 ms | 8.57 ms | 14.98 ms |
| 0.90 | 18.7% | 16.9% | 10.2% (51/500) | 35.6% | 35.6% (Assumes uniform cost per query across all LLM calls.) | 0 ms | 5.81 ms | 7.78 ms |
| 0.92 | 18.7% | 13.5% | 6% (30/500) | 32.2% | 32.2% (Assumes uniform cost per query across all LLM calls.) | 0 ms | 4.51 ms | 4.92 ms |
| 0.95 | 18.7% | 7.6% | 2.8% (14/500) | 26.4% | 26.4% (Assumes uniform cost per query across all LLM calls.) | 0 ms | 4.34 ms | 5.77 ms |
| 0.98 | 18.7% | 3% | 0.8% (4/500) | 21.7% | 21.7% (Assumes uniform cost per query across all LLM calls.) | 0 ms | 4.74 ms | 10.24 ms |
