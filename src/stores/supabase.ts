import { SupabaseClient, createClient } from "@supabase/supabase-js";
import { VectorStore, VectorStoreEntry, VectorStoreMatch } from "../types";

export interface SupabaseVectorStoreOptions {
  client?: SupabaseClient;
  url?: string;
  anonOrServiceKey?: string;
  tableName?: string;
  matchRpcName?: string;
}

export class SupabaseVectorStore implements VectorStore {
  private client: SupabaseClient;
  private tableName: string;
  private matchRpcName: string;

  constructor(options: SupabaseVectorStoreOptions = {}) {
    if (options.client) {
      this.client = options.client;
    } else {
      const url = options.url || process.env.SUPABASE_URL || process.env.NEXT_PUBLIC_SUPABASE_URL;
      const key =
        options.anonOrServiceKey ||
        process.env.SUPABASE_SERVICE_ROLE_KEY ||
        process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY;
      if (!url || !key) {
        throw new Error(
          "[SupabaseVectorStore] Missing Supabase URL or Key. Provide client or environment variables."
        );
      }
      this.client = createClient(url, key);
    }
    this.tableName = options.tableName || "semantic_cache";
    this.matchRpcName = options.matchRpcName || "match_cache";
  }

  async query(
    embedding: number[],
    threshold: number,
    limit: number = 1
  ): Promise<VectorStoreMatch[]> {
    try {
      const { data, error } = await this.client.rpc(this.matchRpcName, {
        query_embedding: embedding,
        match_threshold: threshold,
        match_count: limit,
      });

      if (error) {
        console.error("[SupabaseVectorStore] RPC error:", error);
        return [];
      }

      if (!data || !Array.isArray(data)) return [];

      return data.map((item: { query_text?: string; query?: string; response_text?: string; answer?: string; similarity: number; metadata?: Record<string, unknown> }) => ({
        query: item.query_text || item.query || "",
        answer: item.response_text || item.answer || "",
        similarity: Number(item.similarity),
        metadata: item.metadata,
      }));
    } catch (err) {
      console.error("[SupabaseVectorStore] Query exception:", err);
      return [];
    }
  }

  async insert(entry: VectorStoreEntry): Promise<void> {
    try {
      const { error } = await this.client.from(this.tableName).insert({
        query_text: entry.query,
        response_text: entry.answer,
        embedding: entry.embedding,
        ...(entry.metadata ? { metadata: entry.metadata } : {}),
      });

      if (error) {
        console.error("[SupabaseVectorStore] Insert error:", error);
      }
    } catch (err) {
      console.error("[SupabaseVectorStore] Insert exception:", err);
    }
  }
}
