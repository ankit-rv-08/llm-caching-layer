export interface KeyValueStore {
  get(key: string): Promise<string | null>;
  set(key: string, value: string, ttlSeconds?: number): Promise<void>;
  delete?(key: string): Promise<void>;
  clear?(): Promise<void>;
}

export interface VectorStoreMatch {
  query: string;
  answer: string;
  similarity: number;
  metadata?: Record<string, unknown>;
}

export interface VectorStoreEntry {
  query: string;
  answer: string;
  embedding: number[];
  metadata?: Record<string, unknown>;
}

export interface VectorStore {
  query(embedding: number[], threshold: number, limit?: number): Promise<VectorStoreMatch[]>;
  insert(entry: VectorStoreEntry): Promise<void>;
  clear?(): Promise<void>;
}

export interface EmbeddingProvider {
  embed(text: string): Promise<number[]>;
  embedBatch?(texts: string[]): Promise<number[][]>;
}

export interface LLMResponse {
  text: string;
  promptTokens?: number;
  completionTokens?: number;
  totalTokens?: number;
}

export interface LLMProvider {
  generate(prompt: string): Promise<LLMResponse>;
}

export type CacheSource = "exact_cache" | "semantic_cache";

export interface CacheResult {
  source: CacheSource;
  answer: string;
  similarity?: number;
  latencyMs: number;
  cachedQuery?: string;
  queryEmbedding?: number[];
}

export type CompleteSource = "exact_cache" | "semantic_cache" | "llm_fresh";

export interface CompleteResult {
  answer: string;
  source: CompleteSource;
  latencyMs: number;
  similarity?: number;
  costUsd: number;
  promptTokens: number;
  completionTokens: number;
  totalTokens: number;
  tokensSaved: number;
  cachedQuery?: string;
}

export interface RouterTraceEvent {
  stage: "exact_lookup" | "semantic_lookup" | "llm_generation" | "background_write";
  query: string;
  source?: CompleteSource;
  latencyMs?: number;
  similarity?: number;
  error?: unknown;
}

export interface LLMCacheConfig {
  exactStore: KeyValueStore;
  vectorStore: VectorStore;
  embeddingProvider: EmbeddingProvider;
  similarityThreshold?: number; // default: 0.92
  ttlSeconds?: number; // default: 86400 (24 hours)
  normalizePrompt?: (prompt: string) => string;
}

export interface LLMRouterConfig extends LLMCacheConfig {
  llmProvider: LLMProvider;
  inputCostPerMillion?: number; // default: 0.075 ($/M tokens)
  outputCostPerMillion?: number; // default: 0.30 ($/M tokens)
  onBackgroundWriteError?: (error: unknown) => void;
  onTrace?: (event: RouterTraceEvent) => void;
}
