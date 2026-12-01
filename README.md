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
    UserQuery([Incoming Query]) --> Normalize[String Normalization]
    
    Normalize --> Tier1{Tier 1: Exact Cache\nUpstash Redis}
    Tier1 -- Exact Hit --> ReturnExact[Return Cached Answer\n< 2ms | $0 Cost]
    
    Tier1 -- Miss --> Embed[Generate Vector Embedding]
    Embed --> Tier2{Tier 2: Semantic Cache\nSupabase pgvector}
    
    Tier2 -- Similarity >= Threshold --> ReturnSemantic[Return Semantic Hit\nSafe Match | $0 Cost]
    
    Tier2 -- Miss / Below Threshold --> CallLLM[Invoke Fallback LLM\ne.g., Gemini / OpenAI]
    
    CallLLM --> ReturnFresh[Return Fresh Response to User]
    
    CallLLM -.->|Decoupled Async Write| BgWrite[Background Worker]
    BgWrite -.-> SetRedis[(Update Redis KV)]
    BgWrite -.-> SetVector[(Insert Vector Embeddings)]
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
- **Local ONNX Hardware:** Embeddings were computed locally using ONNX on ASUS ROG Flow X13 (AMD Ryzen 9 5900HS, Windows).
- **Threshold Tradeoff:** At 0.92, false hits are 6.0%. For applications requiring <3% false hits, a threshold of 0.95+ is required, at the cost of lower semantic recall. The finding is the tradeoff curve, not a single default.
- **Primary Latency Metric:** We report **semantic-hit p50/p95** (**3.69 ms / 4.92 ms** at 0.92) as the headline latency, since that is the actual cost of a synchronous query embedding plus vector search (rather than an all-hit p50 that collapses to 0 ms due to exact KV hits). Remote LLM baseline latency is not measured in this offline suite.

Raw benchmark records are saved in [`benchmarks/results/benchmark_results.json`](benchmarks/results/benchmark_results.json).

<!-- BENCHMARK_START -->
### 1. Reference Snapshot (Threshold = 0.92)

> At 0.92, false hits are 6.0%. For applications requiring <3% false hits, a threshold of 0.95+ is required, at the cost of lower semantic recall. The finding is the tradeoff curve, not a single default.

Workload: 250 exact repeats (18.5%), 500 paraphrases (37%), 500 non-duplicates (37%), 100 novel (7.4%).

| Metric | Measured Value | Notes |
| :--- | :--- | :--- |
| **Exact Hit Rate** | **18.7%** (253 / 1350 queries) | Served from in-memory KV tier |
| **Semantic Hit Rate** | **13.5%** (182 / 1350 queries) | Duplicate paraphrases matched via cosine similarity across all 1,350 queries |
| **False-Hit Rate** | **6.0%** (30 / 500 non-duplicates) | Non-duplicate queries matched at >= 0.92 (denominator: 500 non-duplicate pairs) |
| **Paraphrase Recall** | **36.4%** (182 / 500 duplicates) | `(semantic true hits / 500 duplicates) * 100` |
| **Total Hit Rate** | **32.2%** (435 / 1350 queries) | Exact + valid semantic hits |
| **Cost Saved** | **32.2%** | `(hits / totalQueries) * 100`. Assumes uniform cost per query across all LLM calls. |
| **Tokens Saved** | **26,100 tokens** | Out of 81,000 total workload tokens (Assumes uniform cost per query across all LLM calls.) |
| **Semantic-Hit p50 / p95 Latency** | **3.69 ms / 4.92 ms** | Primary latency metric: synchronous `all-MiniLM-L6-v2` query embedding + vector search |
| **Semantic-Hit p99 Latency** | **9.57 ms** | Tail latency for synchronous query embedding + vector search |

---

### 2. Threshold Sweep (0.80 to 0.98): Hit-Rate vs. False-Hit Tradeoff

All values below are generated directly from [`benchmarks/results/benchmark_results.json`](benchmarks/results/benchmark_results.json). False-hit rate is measured over the **500 unfiltered non-duplicate QQP queries** (`falseHits / 500`), paired with **Paraphrase Recall** over the **500 duplicate QQP queries** (`semantic true hits / 500`). Cost saved assumes uniform cost per query across all LLM calls.

Workload: 250 exact repeats (18.5%), 500 paraphrases (37%), 500 non-duplicates (37%), 100 novel (7.4%).

| Threshold | Exact Hit Rate | Semantic Hit Rate | False-Hit Rate (of 500 non-dups) | Paraphrase Recall (of 500 dups) | Total Hit Rate | Cost Saved | Semantic-Hit p50 (ms) | Semantic-Hit p95 (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.80** | 18.7% | 29.6% | **26.2%** (131/500) | **80.0%** (400/500) | 48.4% | 48.4% | 4.86 ms | 17.68 ms |
| **0.85** | 18.7% | 23.7% | **18.0%** (90/500) | **64.0%** (320/500) | 42.4% | 42.4% | 3.86 ms | 9.89 ms |
| **0.88** | 18.7% | 20.1% | **13.2%** (66/500) | **54.2%** (271/500) | 38.8% | 38.8% | 4.90 ms | 14.98 ms |
| **0.90** | 18.7% | 16.9% | **10.2%** (51/500) | **45.6%** (228/500) | 35.6% | 35.6% | 4.00 ms | 7.78 ms |
| **0.92** | 18.7% | 13.5% | **6.0%** (30/500) | **36.4%** (182/500) | 32.2% | 32.2% | 3.69 ms | 4.92 ms |
| **0.95** | 18.7% | 7.6% | **2.8%** (14/500) | **20.6%** (103/500) | 26.4% | 26.4% | 3.76 ms | 5.77 ms |
| **0.98** | 18.7% | 3.0% | **0.8%** (4/500) | **8.0%** (40/500) | 21.7% | 21.7% | 4.36 ms | 10.24 ms |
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
```
