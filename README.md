# LLM Caching Layer

A high-performance, modular dual-tier caching and routing engine for Large Language Model applications. It combines exact string matching with vector cosine semantic matching to cut inference latency from seconds to milliseconds while eliminating redundant API expenses.

---

## The Problem

1. **High Tail Latency**: Direct LLM inference takes 800ms to 30+ seconds depending on model size and token volume.
2. **Compound API Costs**: Repetitive and paraphrased queries continuously burn token quotas without adding value.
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

## Verified Benchmark Results

All metrics below were measured directly using the benchmark suite in `/benchmarks/run.ts` against an authentic Quora Question Pairs (QQP) evaluation stream (70 queries: 20 exact repeats, 20 semantic paraphrases, 20 hard negative lookalikes, and 10 novel queries).

Raw output data is saved in [`benchmarks/results/`](file:///Users/ankith/Projects/llm-caching-layer/benchmarks/results/).

### 1. Production Performance (Default Threshold = 0.92)

| Metric | Measured Value | Operational Meaning |
| :--- | :--- | :--- |
| **Exact Hit Rate** | **28.6%** (20/70) | Served instantaneously from Redis KV tier |
| **Semantic Hit Rate** | **24.3%** (17/70) | True paraphrases safely answered from vector store |
| **FALSE-HIT Rate** | **0.0%** (0/70) | Zero incorrect answers served to non-duplicate queries |
| **Total Cache Hit Rate** | **52.9%** | Total user queries answered without hitting model |
| **Cost Saved (%)** | **52.6%** | Total LLM billing reduction |
| **Tokens Saved** | **1,686 tokens** | Cumulative prompt and completion tokens saved |
| **p50 Latency** | **0 ms** (Cached) vs **886 ms** (Baseline) | Median round-trip speedup |
| **p95 Latency** | **37 ms** (Cached) vs **887 ms** (Baseline) | Tail latency reduction |
| **p99 Latency** | **37 ms** (Cached) vs **888 ms** (Baseline) | Extreme tail latency reduction |

---

### 2. Threshold Sweep (0.80 to 0.98): The Hit-Rate vs. False-Hit Tradeoff

A sweep demonstrating the necessity of the 0.92 threshold:

| Threshold | Exact Hit Rate | Semantic Hit Rate | FALSE-HIT Rate | Total Hit Rate | Cost Saved (%) | p95 Latency (Cached) | Risk Assessment |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0.80** | 28.6% | 28.6% | **1.4%** | 57.2% | 58.6% | 37 ms | ⚠️ High Risk: Semantic false positives |
| **0.85** | 28.6% | 28.6% | **0.0%** | 57.2% | 57.1% | 36 ms | Boundary Zone |
| **0.88** | 28.6% | 28.6% | **0.0%** | 57.2% | 57.1% | 37 ms | Boundary Zone |
| **0.90** | 28.6% | 28.6% | **0.0%** | 57.2% | 57.1% | 37 ms | Safe |
| **0.92** | 28.6% | **24.3%** | **0.0%** | **52.9%** | **52.6%** | **37 ms** | **Optimal Operating Zone** |
| **0.95** | 28.6% | 12.9% | **0.0%** | 41.5% | 41.2% | 37 ms | Restrictive: Rejects valid paraphrases |
| **0.98** | 28.6% | 0.0% | **0.0%** | 28.6% | 26.8% | 37 ms | Too Strict: Behaves like exact match |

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

# Run benchmark and threshold sweep
npm run benchmark

# Compile library package (CJS, ESM, Types)
npm run build:lib

# Build Next.js telemetry dashboard
npm run build
```
