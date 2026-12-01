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
  similarityThreshold: 0.92,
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

These benchmarks use local in-memory stores with real 384-dimensional all-MiniLM-L6-v2 embeddings on 1,000 unfiltered QQP pairs to test the core routing logic. Every Tier 1 exact-cache miss synchronously embeds the incoming query before searching the vector store. They do not reflect network latency of live cloud APIs.

Evaluated on **1,000 unfiltered pairs from the Quora Question Pairs (QQP) dataset** (500 duplicate pairs and 500 non-duplicate pairs, totaling 1,350 evaluated queries) with live synchronous embeddings from `Xenova/all-MiniLM-L6-v2`. Raw benchmark records are saved in [`benchmarks/results/benchmark_results.json`](benchmarks/results/benchmark_results.json).

<!-- BENCHMARK_START -->
### 1. Default Configuration (Threshold = 0.92)

| Metric | Measured Value | Notes |
| :--- | :--- | :--- |
| **Exact Hit Rate** | **19%** (257 / 1350 queries) | Served from in-memory KV tier |
| **Semantic Hit Rate** | **13%** (176 / 1350 queries) | Duplicate paraphrases matched via cosine similarity |
| **False-Hit Rate** | **3.6%** (18 / 500 non-duplicates) | Non-duplicate queries matched at >= 0.92 (denominator: 500 non-duplicate pairs) |
| **Total Hit Rate** | **32.1%** (433 / 1350 queries) | Exact + valid semantic hits |
| **Cost Saved** | **32.1%** | `(hits / totalQueries) * 100` under uniform per-query cost |
| **Tokens Saved** | **25,980 tokens** | Out of 81,000 total workload tokens |
| **Cache-Hit p50 Latency** | **0 ms** | Exact + semantic hits (includes synchronous embedding on Tier 1 miss) |
| **Cache-Hit p95 Latency** | **10.14 ms** | Exact + semantic hits (includes synchronous embedding on Tier 1 miss) |
| **Cache-Hit p99 Latency** | **16.21 ms** | Exact + semantic hits (includes synchronous embedding on Tier 1 miss) |
| **Semantic-Hit p50 / p95 Latency** | **5.96 ms** / **14.99 ms** | Synchronous `all-MiniLM-L6-v2` query embedding + vector search |

---

### 2. Threshold Sweep (0.80 to 0.98): Hit-Rate vs. False-Hit Tradeoff

All values below are generated directly from [`benchmarks/results/benchmark_results.json`](benchmarks/results/benchmark_results.json). False-hit rate is measured over the **500 unfiltered non-duplicate QQP queries** (`falseHits / 500`).

| Threshold | Exact Hit Rate | Semantic Hit Rate | False-Hit Rate (of 500 non-dups) | Total Hit Rate | Cost Saved | Cache-Hit p50 (ms) | Cache-Hit p95 (ms) | Semantic-Hit p95 (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.80** | 19% | 29% | **22.6%** (113/500) | 48.1% | 48.1% | 3.58 ms | 8.29 ms | 9.42 ms |
| **0.85** | 19% | 23.6% | **14.4%** (72/500) | 42.7% | 42.7% | 4.19 ms | 12.85 ms | 17.69 ms |
| **0.88** | 19% | 19.2% | **9%** (45/500) | 38.2% | 38.2% | 3.09 ms | 6.19 ms | 8.85 ms |
| **0.90** | 19% | 16.1% | **6%** (30/500) | 35.2% | 35.2% | 0.01 ms | 7.39 ms | 8.44 ms |
| **0.92** | 19% | 13% | **3.6%** (18/500) | 32.1% | 32.1% | 0 ms | 10.14 ms | 14.99 ms |
| **0.95** | 19% | 8.1% | **1.4%** (7/500) | 27.2% | 27.2% | 0 ms | 11.59 ms | 16.82 ms |
| **0.98** | 19% | 2.6% | **0%** (0/500) | 21.6% | 21.6% | 0 ms | 6.91 ms | 26.85 ms |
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
