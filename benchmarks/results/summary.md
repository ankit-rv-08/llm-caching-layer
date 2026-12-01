# Benchmark Results: 1,000 Unfiltered Quora Question Pairs (Xenova/all-MiniLM-L6-v2)

**Embedding Model:** `Xenova/all-MiniLM-L6-v2` (384-dimensional dense vectors, synchronous inference in Node.js via `@huggingface/transformers`)  
**Dataset:** 1,000 unfiltered pairs from `SetFit/qqp` (500 duplicate pairs, 500 non-duplicate pairs)  
**Evaluation Stream:** 1350 queries (250 exact repeats, 500 duplicate paraphrases, 500 non-duplicate queries, 100 novel queries)  
**False-Hit Denominator:** `falseHits / 500 non-duplicate queries`  
**Cost Saved Formula:** `(validHits / totalQueries) * 100` under uniform per-query cost  
**Latency:** Real measured execution time in Node.js, including synchronous query embedding for every Tier 1 miss.

---

## Summary at Threshold = 0.92

| Metric | Measured Value |
| :--- | :--- |
| **Exact Hit Rate** | 19% (257/1350) |
| **Semantic Hit Rate** | 13% (176/1350) |
| **False-Hit Rate (over 500 non-duplicates)** | 3.6% (18/500) |
| **Total Hit Rate** | 32.1% (433/1350) |
| **Cost Saved** | 32.1% |
| **Cache-Hit p50 Latency** | 0 ms |
| **Cache-Hit p95 Latency** | 10.14 ms |
| **Semantic-Hit p95 Latency (incl. sync embedding)** | 14.99 ms |

---

## Threshold Sweep (0.80 - 0.98)

| Threshold | Exact Hit Rate | Semantic Hit Rate | False-Hit Rate (of 500 non-dups) | Total Hit Rate | Cost Saved | Cache-Hit p50 | Cache-Hit p95 | Semantic-Hit p95 (incl. embedding) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.80 | 19% | 29% | 22.6% (113/500) | 48.1% | 48.1% | 3.58 ms | 8.29 ms | 9.42 ms |
| 0.85 | 19% | 23.6% | 14.4% (72/500) | 42.7% | 42.7% | 4.19 ms | 12.85 ms | 17.69 ms |
| 0.88 | 19% | 19.2% | 9% (45/500) | 38.2% | 38.2% | 3.09 ms | 6.19 ms | 8.85 ms |
| 0.90 | 19% | 16.1% | 6% (30/500) | 35.2% | 35.2% | 0.01 ms | 7.39 ms | 8.44 ms |
| 0.92 | 19% | 13% | 3.6% (18/500) | 32.1% | 32.1% | 0 ms | 10.14 ms | 14.99 ms |
| 0.95 | 19% | 8.1% | 1.4% (7/500) | 27.2% | 27.2% | 0 ms | 11.59 ms | 16.82 ms |
| 0.98 | 19% | 2.6% | 0% (0/500) | 21.6% | 21.6% | 0 ms | 6.91 ms | 26.85 ms |
