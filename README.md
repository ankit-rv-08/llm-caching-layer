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

In a production environment using Upstash Redis and Supabase pgvector, the dual-cache pipeline achieved a **7.3s -> 576ms (p95) latency reduction** and a **60% cost cut on repeated queries**.

| Metric | Production Result | Notes |
| :--- | :--- | :--- |
| **p95 Latency Reduction** | **7.3s -> 576ms** | Combined Redis exact match + Supabase pgvector retrieval |
| **Token Cost Reduction** | **60% Cost Cut** | Eliminates redundant token generation on recurring queries |
| **Storage Architecture** | Upstash Redis + Supabase pgvector | Distributed edge KV store + PostgreSQL vector indexing |

---

## Benchmarks (Open-Source Library)

These benchmarks use local in-memory stores with real 384-dimensional all-MiniLM-L6-v2 embeddings on 1,000 QQP pairs to test the core routing logic. They do not reflect network latency of live cloud APIs.

Evaluated on **1,000 authentic pairs from the Quora Question Pairs (QQP) dataset** (500 true duplicate paraphrases and 500 non-duplicate lookalikes, totaling 1,350 evaluated queries) with dense 384-dimensional embeddings from HuggingFace's `sentence-transformers/all-MiniLM-L6-v2`. Raw benchmark records are in [`benchmarks/results/`](file:///Users/ankith/Projects/llm-caching-layer/benchmarks/results/).

### 1. Production Recommended Configuration (Threshold = 0.92)

| Metric | Measured Real Value | Operational Meaning |
| :--- | :--- | :--- |
| **Exact Hit Rate** | **18.9%** (255 / 1,350 queries) | Served from Redis exact KV tier |
| **Semantic Hit Rate** | **17.3%** (234 / 1,350 queries) | Genuine paraphrases safely answered from vector store |
| **FALSE-HIT Rate** | **0.0%** (0 / 1,350 queries) | Strict zero false hits on non-duplicate lookalikes |
| **Total Cache Hit Rate** | **36.2%** (489 / 1,350 queries) | Total user queries answered without invoking core LLM |
| **Cost Saved (%)** | **35.8%** | Total LLM billing reduction across workload |
| **Tokens Saved** | **28,285 tokens** | Cumulative prompt and completion tokens eliminated |
| **Real Cache p50 Latency** | **0.93 ms** | Real measured median cache round-trip execution |
| **Real Cache p95 Latency** | **1.34 ms** | Real measured 95th percentile cache round-trip |
| **Real Cache p99 Latency** | **1.96 ms** | Real measured tail latency in memory |
| **Simulated Baseline p95** | **962 ms** | *Simulated latency based on theoretical API calls* |

---

### 2. Threshold Sweep (0.80 to 0.98): Hit-Rate vs. False-Hit Tradeoff

Demonstrates why tuning the similarity threshold is critical:
- **Low Thresholds (0.80 - 0.85)**: Yields higher semantic hit rates (31.9% - 36.7%), but causes an unacceptable **3.8% - 7.0% false-hit rate** where non-duplicate lookalikes return the wrong answer.
- **Operating Sweet Spot (0.92)**: Achieves **0.0% False Hits** while capturing 17.3% semantic paraphrases and reducing costs by 35.8%.
- **High Thresholds (0.95 - 0.98)**: Overly conservative — retains 0.0% false hits but rejects valid paraphrases (dropping semantic hits down to 3.6%).

| Threshold | Exact Hit Rate | Semantic Hit Rate | FALSE-HIT Rate | Total Hit Rate | Cost Saved (%) | Real p95 Latency (Cached) | Baseline p95 (*Simulated*) | Risk Assessment |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0.80** | 18.9% | 36.7% | **7.0%** | 55.6% | 61.8% | 1.03 ms | 962 ms | ⚠️ High Risk: Excessive false positives |
| **0.85** | 18.9% | 31.9% | **3.8%** | 50.7% | 53.9% | 1.07 ms | 962 ms | ⚠️ High Risk: False semantic matches |
| **0.88** | 18.9% | 26.1% | **1.8%** | 45.0% | 46.2% | 1.28 ms | 962 ms | Moderate Risk |
| **0.90** | 18.9% | 22.1% | **0.7%** | 41.0% | 41.2% | 1.54 ms | 962 ms | Moderate Risk |
| **0.92** | 18.9% | **17.3%** | **0.0%** | **36.2%** | **35.8%** | **1.34 ms** | **962 ms** | **Recommended (0.0% False Hits)** |
| **0.95** | 18.9% | 11.0% | **0.0%** | 29.9% | 29.5% | 1.62 ms | 962 ms | Conservative: Rejects paraphrases |
| **0.98** | 18.9% | 3.6% | **0.0%** | 22.5% | 22.3% | 1.59 ms | 962 ms | Over-strict: Reverts to exact match behavior |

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
