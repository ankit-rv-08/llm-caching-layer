# LLM Caching Layer

A production-grade, modular dual-tier caching and routing engine for Large Language Model applications. It combines exact key-value matching with vector cosine semantic matching to cut inference latency from seconds to milliseconds while eliminating redundant API expenses.

---

## The Problem

1. **High Tail Latency**: Direct LLM generation takes seconds to dozens of seconds depending on model size, load, and token volume.
2. **Compound API Costs**: Repetitive and paraphrased queries continuously burn token budgets without adding value.
3. **The Semantic Drift Trap**: Naive vector caching without strict gating serves disastrous false positives (for instance, returning the cached response for *"How do I add a user?"* when asked *"How do I delete a user?"*).

`llm-caching-layer` resolves this with a two-tier gatekeeper and an asynchronous background write pipeline.

---

## Architecture

```mermaid
flowchart TD
    UserQuery(["Incoming Query"]) --> Normalize["String Normalization"]
    
    Normalize --> Tier1{"Tier 1: Exact Cache<br/>Upstash Redis"}
    Tier1 -- "Exact Hit" --> ReturnExact["Return Cached Answer<br/>&lt; 2ms - $0 Cost"]
    
    Tier1 -- "Miss" --> Embed["Generate Vector Embedding"]
    Embed --> Tier2{"Tier 2: Semantic Cache<br/>Supabase pgvector"}
    
    Tier2 -- "Similarity >= Threshold" --> ReturnSemantic["Return Semantic Hit<br/>Safe Match - $0 Cost"]
    
    Tier2 -- "Miss / Below Threshold" --> CallLLM["Invoke Fallback LLM<br/>e.g., Gemini / OpenAI"]
    
    CallLLM --> ReturnFresh["Return Fresh Response to User"]
    
    CallLLM -.->|"Decoupled Async Write"| BgWrite["Background Worker"]
    BgWrite -.-> SetRedis[("Update Redis KV")]
    BgWrite -.-> SetVector[("Insert Vector Embeddings")]
```

### Decoupled Async Background Write Path

When a novel query misses both cache tiers, the LLM generates a response. Waiting for embedding generation and database persistence before responding to the user would introduce artificial latency. 

`llm-caching-layer` dispatches the cache write (`cache.setAsync`) asynchronously in the background. The user receives the completion immediately, while embeddings and indexes are created out of band.

---

## Quickstart (< 10 Lines)

```typescript
import { LLMRouter, MemoryKVStore, MemoryVectorStore, MockEmbeddingProvider, MockLLMProvider } from "llm-caching-layer";

const router = new LLMRouter({
  exactStore: new MemoryKVStore(),
  vectorStore: new MemoryVectorStore(),
  embeddingProvider: new MockEmbeddingProvider(64),
  llmProvider: new MockLLMProvider(),
  similarityThreshold: 0.95, // tune using the false-hit vs. recall tradeoff curve below
});

const res = await router.complete("How do I improve my speaking fluency?");
console.log(res.answer, res.source, `${res.tokensSaved} tokens saved`);
```

---

## Production Benchmarks (SFORGER)

In a production environment using Upstash Redis and Supabase pgvector, the dual-cache pipeline achieved a **7.3s -> 576ms latency reduction** and a **60% cost cut on repeated queries**.

| Metric | Production Result | Notes |
| :--- | :--- | :--- |
| **Latency Reduction** | **7.3s -> 576ms** | Combined Redis exact match + Supabase pgvector retrieval |
| **Token Cost Reduction** | **60% Cost Cut** | Eliminates redundant token generation on recurring queries |
| **Storage Architecture** | Upstash Redis + Supabase pgvector | Distributed edge KV store + PostgreSQL vector indexing |

---

## Benchmarks (Open-Source Library)

These benchmarks use local in-memory stores with real 384-dimensional `Xenova/all-MiniLM-L6-v2` embeddings on 1,000 randomly sampled unfiltered QQP pairs (`random_state=42`) to test the core routing logic. Every Tier 1 exact-cache miss synchronously embeds the incoming query before searching the vector store. They do not reflect network latency of live cloud APIs.

- **Dataset & Label Noise:** Evaluated on **1,000 randomly sampled unfiltered pairs from the Quora Question Pairs (QQP) dataset** (`random_state=42`: 500 duplicate pairs and 500 non-duplicate pairs, totaling 1,350 evaluated queries). QQP labels contain crowd-sourcing noise; some 'false hits' are actually semantically valid. We report them conservatively.
- **True-Hit & Recall Accounting:** Paraphrase recall is calculated using TRUE semantic hits only (excluding false matches). A semantic hit is counted as TRUE only if the cache returned the entry paired with that query's duplicate. Hits on non-duplicates, wrong-entry matches on duplicates, and hits on the 100 novel queries are counted as false hits and excluded from cost savings.
- **Threshold Tradeoff:** At 0.92, false hits are 6.0%. For applications requiring <3% false hits, a threshold of 0.95+ is required, at the cost of lower semantic recall. The finding is the tradeoff curve, not a single default.
- **Primary Latency Metric:** We report **semantic-hit p50/p95** (see measured values below) as the headline latency, since that is the actual cost of a synchronous query embedding plus vector search (rather than an all-hit p50 that collapses to 0 ms due to exact KV hits). Remote LLM baseline latency is not measured in this offline suite.

Raw benchmark records are saved in [`benchmarks/results/benchmark_results.json`](benchmarks/results/benchmark_results.json).

<!-- BENCHMARK_START -->
- **Local ONNX Hardware (Auto-Recorded):** `AMD Ryzen 9 5900HS with Radeon Graphics` | OS: `Windows 11 Home Single Language (10.0.26300)` | Platform: `win32` | Node: `v24.15.0`.

### 1. Reference Snapshot (Threshold = 0.92)

> At 0.92, non-duplicate false hits are 6.0% (30/500), plus 14 wrong-entry semantic matches on duplicates and 0 hits on novel queries (44 total false hits). For applications requiring <3% non-duplicate false hits, a threshold of 0.95+ is required, at the cost of lower semantic recall. The finding is the tradeoff curve, not a single default.

Paraphrase recall is calculated using TRUE semantic hits only (excluding false matches). Cost saved counts true hits only (`exactHits + trueSemanticHits`); false hits are excluded from savings and reported separately.

Workload: 250 exact repeats (18.5%), 500 paraphrases (37%), 500 non-duplicates (37%), 100 novel (7.4%).

| Metric | Measured Value | Notes |
| :--- | :--- | :--- |
| **Exact Hit Rate** | **18.7%** (253 / 1350 queries) | Served from in-memory KV tier |
| **True Semantic Hit Rate** | **12.4%** (168 / 1350 queries) | Duplicate paraphrases matched to their paired `q1` entry via cosine similarity |
| **Non-Dup False-Hit Rate** | **6.0%** (30 / 500 non-duplicates) | Non-duplicate queries matched at >= 0.92 (denominator: 500 non-duplicate pairs) |
| **Paraphrase Recall** | **33.6%** (168 / 500 duplicates) | `(true semantic hits / 500 duplicates) * 100` (TRUE semantic hits only, excluding false matches) |
| **Wrong-Entry Duplicate False Hits** | **14** / 500 duplicates | Duplicate queries that matched a different `q1` entry (excluded from recall & cost saved) |
| **Novel-Query False Hits** | **0** / 100 novel queries | Novel queries that falsely matched the cache (penalized as false hits) |
| **Total False Hits (Reported Separately)** | **44** (3.3% of 1350 queries) | 30 non-dup + 14 wrong-dup + 0 novel |
| **True Total Hit Rate** | **31.2%** (421 / 1350 queries) | Exact hits + true semantic hits only |
| **Cost Saved (True Hits Only)** | **31.2%** | `(trueHits / totalQueries) * 100`. Excludes all false hits; assumes uniform cost per query. |
| **Tokens Saved (True Hits Only)** | **25,260 tokens** | Out of 81,000 total workload tokens (True hits only; assumes uniform cost per query.) |
| **Semantic-Hit p50 / p95 Latency** | **4.92 ms / 6.41 ms** | Primary latency metric: synchronous `all-MiniLM-L6-v2` query embedding + vector search |
| **Semantic-Hit p99 Latency** | **7.56 ms** | Tail latency for synchronous query embedding + vector search |

---

### 2. Threshold Sweep (0.80 to 0.98): Hit-Rate vs. False-Hit Tradeoff

All values below are generated directly from [`benchmarks/results/benchmark_results.json`](benchmarks/results/benchmark_results.json). Paraphrase recall is calculated using TRUE semantic hits only (excluding false matches), where a semantic hit is TRUE only if the cache returned the entry paired with that query's duplicate. Cost saved counts true hits only (`exactHits + trueSemanticHits`) and assumes uniform cost per query across all LLM calls. False hits (non-duplicates, wrong-entry duplicate matches, and novel-query hits) are reported separately.

Workload: 250 exact repeats (18.5%), 500 paraphrases (37%), 500 non-duplicates (37%), 100 novel (7.4%).

| Threshold | Exact Hit Rate | True Semantic Hit Rate | Non-Dup False-Hit Rate (of 500) | Paraphrase Recall (of 500 dups) | Total False Hits (Non-Dup + Wrong-Dup + Novel) | True Hit Rate | Cost Saved (True Hits) | Semantic-Hit p50 (ms) | Semantic-Hit p95 (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.80** | 18.7% | 26.8% | **26.2%** (131/500) | **72.4%** (362/500) | 169 (131+38+0) | 45.6% | 45.6% | 5.29 ms | 7.28 ms |
| **0.85** | 18.7% | 21.6% | **18.0%** (90/500) | **58.4%** (292/500) | 118 (90+28+0) | 40.4% | 40.4% | 5.12 ms | 7.81 ms |
| **0.88** | 18.7% | 18.5% | **13.2%** (66/500) | **50.0%** (250/500) | 87 (66+21+0) | 37.3% | 37.3% | 4.90 ms | 6.68 ms |
| **0.90** | 18.7% | 15.6% | **10.2%** (51/500) | **42.2%** (211/500) | 68 (51+17+0) | 34.4% | 34.4% | 4.94 ms | 6.50 ms |
| **0.92** | 18.7% | 12.4% | **6.0%** (30/500) | **33.6%** (168/500) | 44 (30+14+0) | 31.2% | 31.2% | 4.92 ms | 6.41 ms |
| **0.95** | 18.7% | 7.0% | **2.8%** (14/500) | **18.8%** (94/500) | 23 (14+9+0) | 25.7% | 25.7% | 4.87 ms | 6.82 ms |
| **0.98** | 18.7% | 2.8% | **0.8%** (4/500) | **7.6%** (38/500) | 6 (4+2+0) | 21.6% | 21.6% | 5.84 ms | 8.04 ms |

> **Note:** QQP contains crowd-sourcing label noise, and strict paired-ID scoring also flags cross-pair wrong-duplicate hits that are actually near-equivalent questions in the dataset (for example, *"How do I improve my English writing skills?"* matching *"how can i improve my english writing skills?"* at 0.997 cosine similarity, or *"Why does Quora always mark my questions as needing improvement?"* matching *"why does quora mark my questions as needing improvement?"* at 0.986, alongside genuine entity mismatches such as Syrian Desert vs. Gibson Desert). Some flagged 'false hits' are therefore semantically valid answers, so the reported paraphrase recall is a lower bound and the false-hit rate is an upper bound.
<!-- BENCHMARK_END -->

---

## When NOT to Use Semantic Caching

Semantic caching is not suitable for:
1. **User-Specific / PII Data**: Queries containing authentication tokens, private user records, or tenant-specific isolation requirements.
2. **High-Stakes Inversion Tasks**: Legal, medical, or administrative commands where single-word opposites (*"approve"* vs *"reject"*, *"add"* vs *"delete"*) carry high risk.
3. **Real-Time Dynamic Data**: Information that shifts continuously (live stock quotes, weather telemetry, current timestamps).
4. **Non-Deterministic Creative Requests**: Use cases where variation and sampling temperature diversity are intentionally required.

---

## Pluggable Storage & Providers

- **Exact Cache Stores**: `UpstashRedisStore`, `MemoryKVStore`
- **Vector Stores**: `SupabaseVectorStore` (pgvector), `MemoryVectorStore`
- **Embedding Providers**: `GeminiEmbeddingProvider`, `MockEmbeddingProvider`
- **LLM Providers**: `GeminiLLMProvider`, `MockLLMProvider`

---

## Development & Testing

```bash
# Run unit and integration tests
npm test

# Run real 1,000-pair QQP benchmark and threshold sweep
npm run benchmark

# Compile library package (CJS, ESM, Types)
npm run build:lib

# Build Next.js telemetry dashboard
npm run build
....
```
