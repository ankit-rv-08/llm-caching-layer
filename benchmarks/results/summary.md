# Benchmark Results: 1,000 Unfiltered Quora Question Pairs (Xenova/all-MiniLM-L6-v2)

**Embedding Model:** `Xenova/all-MiniLM-L6-v2` (384-dimensional dense vectors, synchronous ONNX inference in Node.js via `@huggingface/transformers`)  
**Machine:** AMD Ryzen 9 5900HS with Radeon Graphics | OS: Windows 11 Home Single Language (10.0.26300) | Platform: win32 | Node: v24.15.0  
**Dataset:** 1,000 randomly sampled unfiltered pairs from `SetFit/qqp` (`random_state=42`: 500 duplicate pairs, 500 non-duplicate pairs)  
**QQP Label Note:** QQP labels contain crowd-sourcing noise; some 'false hits' are actually semantically valid. We report them conservatively.  
**Workload:** 250 exact repeats (18.5%), 500 paraphrases (37%), 500 non-duplicates (37%), 100 novel (7.4%).  
**True Hit & Recall Definitions:** Paraphrase recall is calculated using TRUE semantic hits only (excluding false matches), where a semantic hit is TRUE only if the cache returns the entry paired with that query's duplicate (`trueSemanticHits / 500`). Hits on the 500 non-duplicates, wrong-entry matches on the 500 duplicates, and hits on the 100 novel queries are all counted as false hits and reported separately.  
**Cost Saved Assumption:** `(trueHits / totalQueries) * 100`, counting true hits only (exact hits + true semantic hits; false hits are excluded). Assumes uniform cost per query across all LLM calls.  
**Latency:** Primary metric is semantic-hit p50/p95 (real measured execution time in Node.js for synchronous query embedding + vector search on Tier 1 miss). Remote LLM baseline latency is not measured in this offline suite.

---

## Reference Point: Threshold = 0.92

At 0.92, non-duplicate false hits are 6.0% (30/500), plus 14 wrong-entry semantic matches on duplicates and 0 hits on novel queries (44 total false hits). For applications requiring <3% non-duplicate false hits, a threshold of 0.95+ is required, at the cost of lower semantic recall. The finding is the tradeoff curve, not a single default.

Workload: 250 exact repeats (18.5%), 500 paraphrases (37%), 500 non-duplicates (37%), 100 novel (7.4%).

| Metric | Measured Value |
| :--- | :--- |
| **Exact Hit Rate** | 18.7% (253/1350) |
| **True Semantic Hit Rate** | 12.4% (168/1350) |
| **Non-Dup False-Hit Rate (over 500 non-duplicates)** | 6.0% (30/500) |
| **Paraphrase Recall (over 500 duplicates)** | 33.6% (168/500) |
| **Wrong-Entry Duplicate False Hits** | 14 / 500 duplicates |
| **Novel-Query False Hits** | 0 / 100 novel queries |
| **Total False Hits (Reported Separately)** | 44 (3.3% of 1350 queries) |
| **True Total Hit Rate** | 31.2% (421/1350) |
| **Cost Saved (True Hits Only)** | 31.2% (Assumes uniform cost per query across all LLM calls.) |
| **Semantic-Hit p50 / p95 Latency (incl. sync embedding)** | 4.92 ms / 6.41 ms |
| **Semantic-Hit p99 Latency (incl. sync embedding)** | 7.56 ms |

---

## Threshold Sweep (0.80 - 0.98)

Paraphrase recall is calculated using TRUE semantic hits only (excluding false matches). Cost saved counts true hits only (`exactHits + trueSemanticHits`) and assumes uniform cost per query across all LLM calls.

Workload: 250 exact repeats (18.5%), 500 paraphrases (37%), 500 non-duplicates (37%), 100 novel (7.4%).

| Threshold | Exact Hit Rate | True Semantic Hit Rate | Non-Dup False-Hit Rate (of 500) | Paraphrase Recall (of 500 dups) | Total False Hits (Non-Dup + Wrong-Dup + Novel) | True Hit Rate | Cost Saved (True Hits) | Semantic-Hit p50 (ms) | Semantic-Hit p95 (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.80 | 18.7% | 26.8% | 26.2% (131/500) | 72.4% (362/500) | 169 (131+38+0) | 45.6% | 45.6% | 5.29 ms | 7.28 ms |
| 0.85 | 18.7% | 21.6% | 18.0% (90/500) | 58.4% (292/500) | 118 (90+28+0) | 40.4% | 40.4% | 5.12 ms | 7.81 ms |
| 0.88 | 18.7% | 18.5% | 13.2% (66/500) | 50.0% (250/500) | 87 (66+21+0) | 37.3% | 37.3% | 4.90 ms | 6.68 ms |
| 0.90 | 18.7% | 15.6% | 10.2% (51/500) | 42.2% (211/500) | 68 (51+17+0) | 34.4% | 34.4% | 4.94 ms | 6.50 ms |
| 0.92 | 18.7% | 12.4% | 6.0% (30/500) | 33.6% (168/500) | 44 (30+14+0) | 31.2% | 31.2% | 4.92 ms | 6.41 ms |
| 0.95 | 18.7% | 7.0% | 2.8% (14/500) | 18.8% (94/500) | 23 (14+9+0) | 25.7% | 25.7% | 4.87 ms | 6.82 ms |
| 0.98 | 18.7% | 2.8% | 0.8% (4/500) | 7.6% (38/500) | 6 (4+2+0) | 21.6% | 21.6% | 5.84 ms | 8.04 ms |

> **Note:** QQP contains crowd-sourcing label noise, and strict paired-ID scoring also flags cross-pair wrong-duplicate hits that are actually near-equivalent questions in the dataset (for example, *"How do I improve my English writing skills?"* matching *"how can i improve my english writing skills?"* at 0.997 cosine similarity, or *"Why does Quora always mark my questions as needing improvement?"* matching *"why does quora mark my questions as needing improvement?"* at 0.986, alongside genuine entity mismatches such as Syrian Desert vs. Gibson Desert). Some flagged 'false hits' are therefore semantically valid answers, so the reported paraphrase recall is a lower bound and the false-hit rate is an upper bound.
