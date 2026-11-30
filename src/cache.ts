import {
  CacheResult,
  EmbeddingProvider,
  KeyValueStore,
  LLMCacheConfig,
  VectorStore,
} from "./types";
import { defaultNormalizePrompt } from "./utils/math";

export class LLMCache {
  private exactStore: KeyValueStore;
  private vectorStore: VectorStore;
  private embeddingProvider: EmbeddingProvider;
  private similarityThreshold: number;
  private ttlSeconds: number;
  private normalize: (prompt: string) => string;

  constructor(config: LLMCacheConfig) {
    this.exactStore = config.exactStore;
    this.vectorStore = config.vectorStore;
    this.embeddingProvider = config.embeddingProvider;
    this.similarityThreshold = config.similarityThreshold ?? 0.92;
    this.ttlSeconds = config.ttlSeconds ?? 86400; // 24 hours
    this.normalize = config.normalizePrompt ?? defaultNormalizePrompt;
  }

  getThreshold(): number {
    return this.similarityThreshold;
  }

  setThreshold(threshold: number): void {
    if (threshold < 0 || threshold > 1) {
      throw new Error(`Similarity threshold must be between 0 and 1, got ${threshold}`);
    }
    this.similarityThreshold = threshold;
  }

  getTTL(): number {
    return this.ttlSeconds;
  }

  /**
   * Look up prompt in cache:
   * 1. Check exact match in KV store (sub-millisecond / Redis speed).
   * 2. If missed, generate vector embedding and query vector store (Supabase/pgvector).
   * 3. Return CacheResult or null if not found.
   */
  async get(prompt: string): Promise<CacheResult | null> {
    const startTime = Date.now();
    const normalized = this.normalize(prompt);

    // Tier 1: Exact Match
    try {
      const exactAnswer = await this.exactStore.get(normalized);
      if (exactAnswer !== null && exactAnswer !== undefined) {
        return {
          source: "exact_cache",
          answer: exactAnswer,
          latencyMs: Date.now() - startTime,
          cachedQuery: normalized,
        };
      }
    } catch (err) {
      console.error("[LLMCache] Exact match lookup error:", err);
    }

    // Tier 2: Semantic Match
    try {
      const embedding = await this.embeddingProvider.embed(normalized);
      const matches = await this.vectorStore.query(embedding, this.similarityThreshold, 1);

      if (matches.length > 0 && matches[0].similarity >= this.similarityThreshold) {
        return {
          source: "semantic_cache",
          answer: matches[0].answer,
          similarity: matches[0].similarity,
          latencyMs: Date.now() - startTime,
          cachedQuery: matches[0].query,
          queryEmbedding: embedding,
        };
      }

      // If no match above threshold, we still return null but caller can optionally reuse queryEmbedding
      return null;
    } catch (err) {
      console.error("[LLMCache] Semantic match lookup error:", err);
      return null;
    }
  }

  /**
   * Synchronously writes to both exact and vector cache.
   */
  async set(
    prompt: string,
    answer: string,
    options?: { embedding?: number[]; ttlSeconds?: number }
  ): Promise<void> {
    const normalized = this.normalize(prompt);
    const ttl = options?.ttlSeconds ?? this.ttlSeconds;

    // 1. Write exact KV
    const exactPromise = this.exactStore.set(normalized, answer, ttl);

    // 2. Write vector store
    const vectorPromise = (async () => {
      try {
        const embedding = options?.embedding ?? (await this.embeddingProvider.embed(normalized));
        await this.vectorStore.insert({
          query: normalized,
          answer,
          embedding,
        });
      } catch (err) {
        console.error("[LLMCache] Vector store write error:", err);
      }
    })();

    await Promise.all([exactPromise, vectorPromise]);
  }

  /**
   * Asynchronous background write path.
   * Decouples vector embedding generation and database persistence from the request path.
   * Kicks off the write tasks immediately in the background and returns a handle.
   */
  setAsync(
    prompt: string,
    answer: string,
    options?: {
      embedding?: number[];
      ttlSeconds?: number;
      onError?: (err: unknown) => void;
    }
  ): { promise: Promise<void> } {
    const normalized = this.normalize(prompt);
    const ttl = options?.ttlSeconds ?? this.ttlSeconds;

    const promise = (async () => {
      try {
        const tasks: Promise<unknown>[] = [];

        // Exact KV store write
        tasks.push(this.exactStore.set(normalized, answer, ttl));

        // Vector store write (embeds if embedding not already precomputed)
        tasks.push(
          (async () => {
            const embedding =
              options?.embedding ?? (await this.embeddingProvider.embed(normalized));
            await this.vectorStore.insert({
              query: normalized,
              answer,
              embedding,
            });
          })()
        );

        await Promise.all(tasks);
      } catch (err) {
        if (options?.onError) {
          options.onError(err);
        } else {
          console.error("[LLMCache] Async background write failed:", err);
        }
      }
    })();

    return { promise };
  }
}
