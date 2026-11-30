import { KeyValueStore, VectorStore, VectorStoreEntry, VectorStoreMatch } from "../types";
import { cosineSimilarity } from "../utils/math";

interface MemoryEntry {
  value: string;
  expiresAt: number | null;
}

export class MemoryKVStore implements KeyValueStore {
  private store = new Map<string, MemoryEntry>();

  async get(key: string): Promise<string | null> {
    const item = this.store.get(key);
    if (!item) return null;
    if (item.expiresAt !== null && item.expiresAt <= Date.now()) {
      this.store.delete(key);
      return null;
    }
    return item.value;
  }

  async set(key: string, value: string, ttlSeconds?: number): Promise<void> {
    const expiresAt = ttlSeconds && ttlSeconds > 0 ? Date.now() + ttlSeconds * 1000 : null;
    this.store.set(key, { value, expiresAt });
  }

  async delete(key: string): Promise<void> {
    this.store.delete(key);
  }

  async clear(): Promise<void> {
    this.store.clear();
  }

  size(): number {
    return this.store.size;
  }
}

export class MemoryVectorStore implements VectorStore {
  private entries: VectorStoreEntry[] = [];

  async insert(entry: VectorStoreEntry): Promise<void> {
    this.entries.push({
      query: entry.query,
      answer: entry.answer,
      embedding: [...entry.embedding],
      metadata: entry.metadata ? { ...entry.metadata } : undefined,
    });
  }

  async query(embedding: number[], threshold: number, limit: number = 1): Promise<VectorStoreMatch[]> {
    const matches: VectorStoreMatch[] = [];

    for (const entry of this.entries) {
      const similarity = cosineSimilarity(embedding, entry.embedding);
      if (similarity >= threshold) {
        matches.push({
          query: entry.query,
          answer: entry.answer,
          similarity,
          metadata: entry.metadata,
        });
      }
    }

    matches.sort((a, b) => b.similarity - a.similarity);
    return matches.slice(0, limit);
  }

  async clear(): Promise<void> {
    this.entries = [];
  }

  size(): number {
    return this.entries.length;
  }
}
