import { describe, it, expect } from "vitest";
import { LLMCache } from "../../src/cache";
import { MemoryKVStore, MemoryVectorStore } from "../../src/stores/memory";
import { MockEmbeddingProvider } from "../../src/providers/mock";

describe("LLMCache unit tests", () => {
  it("stores and retrieves exact match entries", async () => {
    const exactStore = new MemoryKVStore();
    const vectorStore = new MemoryVectorStore();
    const embeddingProvider = new MockEmbeddingProvider(8);

    const cache = new LLMCache({
      exactStore,
      vectorStore,
      embeddingProvider,
      similarityThreshold: 0.92,
    });

    await cache.set("What is React?", "React is a JavaScript library for building UIs.");

    const result = await cache.get("What is React?");
    expect(result).not.toBeNull();
    expect(result?.source).toBe("exact_cache");
    expect(result?.answer).toBe("React is a JavaScript library for building UIs.");
  });

  it("retrieves semantic match when similarity exceeds threshold", async () => {
    const exactStore = new MemoryKVStore();
    const vectorStore = new MemoryVectorStore();
    const embeddingProvider = new MockEmbeddingProvider(4);

    // Provide custom embeddings: query1 and query2 have high cosine similarity (0.97)
    embeddingProvider.setCustomEmbedding("tell me about python", [1, 0, 0, 0]);
    embeddingProvider.setCustomEmbedding("what is python programming", [0.97, 0.24, 0, 0]); // cos ~ 0.97
    embeddingProvider.setCustomEmbedding("how to bake bread", [0, 1, 0, 0]); // orthogonal

    const cache = new LLMCache({
      exactStore,
      vectorStore,
      embeddingProvider,
      similarityThreshold: 0.92,
    });

    await cache.set("tell me about python", "Python is a high-level language.");

    // Query with paraphrase
    const match = await cache.get("what is python programming");
    expect(match).not.toBeNull();
    expect(match?.source).toBe("semantic_cache");
    expect(match?.answer).toBe("Python is a high-level language.");
    expect(match?.similarity).toBeGreaterThanOrEqual(0.92);

    // Query with unrelated prompt
    const miss = await cache.get("how to bake bread");
    expect(miss).toBeNull();
  });

  it("respects similarity threshold gating", async () => {
    const exactStore = new MemoryKVStore();
    const vectorStore = new MemoryVectorStore();
    const embeddingProvider = new MockEmbeddingProvider(4);

    embeddingProvider.setCustomEmbedding("how do i add a user", [1, 0, 0, 0]);
    embeddingProvider.setCustomEmbedding("how do i delete a user", [0.85, 0.52, 0, 0]); // cos ~ 0.85

    const cache = new LLMCache({
      exactStore,
      vectorStore,
      embeddingProvider,
      similarityThreshold: 0.92, // Strict threshold
    });

    await cache.set("how do i add a user", "Navigate to Users > Add User.");

    // Strict threshold 0.92 rejects 0.85 match (prevents false positive!)
    const strictResult = await cache.get("how do i delete a user");
    expect(strictResult).toBeNull();

    // Lowering threshold to 0.80 allows it
    cache.setThreshold(0.8);
    const lenientResult = await cache.get("how do i delete a user");
    expect(lenientResult).not.toBeNull();
    expect(lenientResult?.source).toBe("semantic_cache");
  });

  it("expires entries after TTL in KV store", async () => {
    const exactStore = new MemoryKVStore();
    const vectorStore = new MemoryVectorStore();
    const embeddingProvider = new MockEmbeddingProvider(4);

    const cache = new LLMCache({
      exactStore,
      vectorStore,
      embeddingProvider,
      ttlSeconds: 1, // 1 second TTL
    });

    // Write via LLMCache with configured 1-second TTL
    await cache.set("quick key", "quick value");
    expect((await cache.get("quick key"))?.answer).toBe("quick value");

    // Wait 1.1s for expiration
    await new Promise((r) => setTimeout(r, 1100));
    expect(await exactStore.get("quick key")).toBeNull();
  });

  it("decouples background write via setAsync", async () => {
    const exactStore = new MemoryKVStore();
    const vectorStore = new MemoryVectorStore();
    const embeddingProvider = new MockEmbeddingProvider(4);

    const cache = new LLMCache({
      exactStore,
      vectorStore,
      embeddingProvider,
    });

    const { promise } = cache.setAsync("async prompt", "async answer");
    expect(promise).toBeInstanceOf(Promise);

    // Wait for the async write to complete
    await promise;

    const hit = await cache.get("async prompt");
    expect(hit?.answer).toBe("async answer");
  });
});
