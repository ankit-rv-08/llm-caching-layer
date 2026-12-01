# Benchmark Results: 1,000 Unfiltered Quora Question Pairs (Xenova/all-MiniLM-L6-v2)

**Embedding Model:** `Xenova/all-MiniLM-L6-v2` (384-dimensional dense vectors, synchronous ONNX inference in Node.js via `@huggingface/transformers`)  
**Hardware:** Embeddings were computed locally using ONNX on ASUS ROG Flow X13 (AMD Ryzen 9 5900HS, Windows).  
**Dataset:** 1,000 randomly sampled unfiltered pairs from `SetFit/qqp` (`random_state=42`: 500 duplicate pairs, 500 non-duplicate pairs)  
**QQP Label Note:** QQP labels contain crowd-sourcing noise; some 'false hits' are actually semantically valid. We report them conservatively.  
**Workload:** 250 exact repeats (18.5%), 500 paraphrases (37%), 500 non-duplicates (37%), 100 novel (7.4%).  
**False-Hit & Recall Definitions:** False-hit rate = `falseHits / 500 non-duplicates`; Paraphrase recall = `(semantic true hits / 500 duplicates) * 100`.  
**Cost Saved Assumption:** `(validHits / totalQueries) * 100`. Assumes uniform cost per query across all LLM calls.  
**Latency:** Primary metric is semantic-hit p50/p95 (real measured execution time in Node.js for synchronous query embedding + vector search on Tier 1 miss). Remote LLM baseline latency is not measured in this offline suite.

---

## Reference Point: Threshold = 0.92

At 0.92, false hits are 6.0%. For applications requiring <3% false hits, a threshold of 0.95+ is required, at the cost of lower semantic recall. The finding is the tradeoff curve, not a single default.

Workload: 250 exact repeats (18.5%), 500 paraphrases (37%), 500 non-duplicates (37%), 100 novel (7.4%).

| Metric | Measured Value |
| :--- | :--- |
| **Exact Hit Rate** | 18.7% (253/1350) |
| **Semantic Hit Rate** | 13.5% (182/1350) |
| **False-Hit Rate (over 500 non-duplicates)** | 6.0% (30/500) |
| **Paraphrase Recall (over 500 duplicates)** | 36.4% (182/500) |
| **Total Hit Rate** | 32.2% (435/1350) |
| **Cost Saved** | 32.2% (Assumes uniform cost per query across all LLM calls.) |
| **Semantic-Hit p50 / p95 Latency (incl. sync embedding)** | 3.69 ms / 4.92 ms |
| **Semantic-Hit p99 Latency (incl. sync embedding)** | 9.57 ms |

---

## Threshold Sweep (0.80 - 0.98)

Workload: 250 exact repeats (18.5%), 500 paraphrases (37%), 500 non-duplicates (37%), 100 novel (7.4%). Assumes uniform cost per query across all LLM calls.

| Threshold | Exact Hit Rate | Semantic Hit Rate | False-Hit Rate (of 500 non-dups) | Paraphrase Recall (of 500 dups) | Total Hit Rate | Cost Saved | Semantic-Hit p50 (ms) | Semantic-Hit p95 (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.80 | 18.7% | 29.6% | 26.2% (131/500) | 80.0% (400/500) | 48.4% | 48.4% | 4.86 ms | 17.68 ms |
| 0.85 | 18.7% | 23.7% | 18.0% (90/500) | 64.0% (320/500) | 42.4% | 42.4% | 3.86 ms | 9.89 ms |
| 0.88 | 18.7% | 20.1% | 13.2% (66/500) | 54.2% (271/500) | 38.8% | 38.8% | 4.90 ms | 14.98 ms |
| 0.90 | 18.7% | 16.9% | 10.2% (51/500) | 45.6% (228/500) | 35.6% | 35.6% | 4.00 ms | 7.78 ms |
| 0.92 | 18.7% | 13.5% | 6.0% (30/500) | 36.4% (182/500) | 32.2% | 32.2% | 3.69 ms | 4.92 ms |
| 0.95 | 18.7% | 7.6% | 2.8% (14/500) | 20.6% (103/500) | 26.4% | 26.4% | 3.76 ms | 5.77 ms |
| 0.98 | 18.7% | 3.0% | 0.8% (4/500) | 8.0% (40/500) | 21.7% | 21.7% | 4.36 ms | 10.24 ms |
