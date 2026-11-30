import { describe, it, expect } from "vitest";
import { LLMRouter } from "../../src/router";
import { MemoryKVStore, MemoryVectorStore } from "../../src/stores/memory";
import { MockEmbeddingProvider, MockLLMProvider } from "../../src/providers/mock";

describe("End-to-End Dual-Cache Lifecycle Integration Test", () => {
  it("executes the full dual-tier lifecycle with exact and semantic hits", async () => {
    const exactStore = new MemoryKVStore();
    const vectorStore = new MemoryVectorStore();
    const embeddingProvider = new MockEmbeddingProvider(4);
    const llmProvider = new MockLLMProvider({ latencyMs: 20 });

    // Setup embeddings for semantic matching
    // Q1 and Q1_paraphrase have 0.98 similarity
    embeddingProvider.setCustomEmbedding(
      "how do i reset my password",
      [1.0, 0.0, 0.0, 0.0]
    );
    embeddingProvider.setCustomEmbedding(
      "where can i change my password",
      [0.98, 0.20, 0.0, 0.0]
    );
    // Q2 is completely different
    embeddingProvider.setCustomEmbedding(
      "what is the refund policy",
      [0.0, 1.0, 0.0, 0.0]
    );

    const router = new LLMRouter({
      exactStore,
      vectorStore,
      embeddingProvider,
      llmProvider,
      similarityThreshold: 0.92,
    });

    // Step 1: Initial query (Cache Miss -> Calls LLM -> Background Write)
    const step1 = await router.complete("how do i reset my password");
    expect(step1.source).toBe("llm_fresh");
    expect(step1.latencyMs).toBeGreaterThanOrEqual(15);
    expect(step1.costUsd).toBeGreaterThan(0);

    // Wait for the decoupled background write to persist
    await new Promise((r) => setTimeout(r, 60));

    // Step 2: Identical query (Tier 1 Exact Hit via KV Store)
    const step2 = await router.complete("how do i reset my password");
    expect(step2.source).toBe("exact_cache");
    expect(step2.answer).toBe(step1.answer);
    expect(step2.costUsd).toBe(0);
    expect(step2.tokensSaved).toBeGreaterThan(0);
    expect(step2.latencyMs).toBeLessThan(15); // Fast sub-millisecond in memory

    // Step 3: Paraphrased query (Tier 2 Semantic Hit via Vector Store)
    const step3 = await router.complete("where can i change my password");
    expect(step3.source).toBe("semantic_cache");
    expect(step3.answer).toBe(step1.answer); // Served cached answer!
    expect(step3.similarity).toBeGreaterThanOrEqual(0.92);
    expect(step3.costUsd).toBe(0);
    expect(step3.tokensSaved).toBeGreaterThan(0);

    // Step 4: Unrelated query (Cache Miss -> New LLM Call)
    const step4 = await router.complete("what is the refund policy");
    expect(step4.source).toBe("llm_fresh");
    expect(step4.answer).not.toBe(step1.answer);
    expect(step4.costUsd).toBeGreaterThan(0);
  });
});
