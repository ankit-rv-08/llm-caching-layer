import { LLMCache } from "./cache";
import {
  CompleteResult,
  LLMProvider,
  LLMRouterConfig,
  RouterTraceEvent,
} from "./types";
import { defaultNormalizePrompt, estimateTokens } from "./utils/math";

export class LLMRouter {
  readonly cache: LLMCache;
  private llmProvider: LLMProvider;
  private inputCostPerMillion: number;
  private outputCostPerMillion: number;
  private onBackgroundWriteError?: (error: unknown) => void;
  private onTrace?: (event: RouterTraceEvent) => void;
  private normalize: (prompt: string) => string;

  constructor(config: LLMRouterConfig) {
    this.cache = new LLMCache({
      exactStore: config.exactStore,
      vectorStore: config.vectorStore,
      embeddingProvider: config.embeddingProvider,
      similarityThreshold: config.similarityThreshold,
      ttlSeconds: config.ttlSeconds,
      normalizePrompt: config.normalizePrompt,
    });
    this.llmProvider = config.llmProvider;
    this.inputCostPerMillion = config.inputCostPerMillion ?? 0.075;
    this.outputCostPerMillion = config.outputCostPerMillion ?? 0.3;
    this.onBackgroundWriteError = config.onBackgroundWriteError;
    this.onTrace = config.onTrace;
    this.normalize = config.normalizePrompt ?? defaultNormalizePrompt;
  }

  private calculateCost(promptTokens: number, completionTokens: number): number {
    return (
      (promptTokens * this.inputCostPerMillion +
        completionTokens * this.outputCostPerMillion) /
      1_000_000
    );
  }

  /**
   * Routes query through dual-cache tiers:
   * 1. Exact Match Cache (Redis)
   * 2. Semantic Match Cache (pgvector)
   * 3. Fallback LLM generation (e.g. Gemini / OpenAI)
   * On cache miss, fresh LLM response is returned immediately while the
   * embedding and cache write happen asynchronously in the background.
   */
  async complete(prompt: string): Promise<CompleteResult> {
    const startTime = Date.now();
    const normalized = this.normalize(prompt);
    const promptTokens = estimateTokens(normalized);

    // 1 & 2: Check Cache (Exact + Semantic)
    this.onTrace?.({ stage: "exact_lookup", query: normalized });
    const cached = await this.cache.get(prompt);

    if (cached) {
      const completionTokens = estimateTokens(cached.answer);
      const totalTokens = promptTokens + completionTokens;
      const latencyMs = Date.now() - startTime;

      this.onTrace?.({
        stage: cached.source === "exact_cache" ? "exact_lookup" : "semantic_lookup",
        query: normalized,
        source: cached.source,
        latencyMs,
        similarity: cached.similarity,
      });

      return {
        answer: cached.answer,
        source: cached.source,
        latencyMs,
        similarity: cached.similarity,
        costUsd: 0,
        promptTokens,
        completionTokens: 0,
        totalTokens: promptTokens,
        tokensSaved: totalTokens,
        cachedQuery: cached.cachedQuery,
      };
    }

    // 3: Fallback to LLM
    this.onTrace?.({ stage: "llm_generation", query: normalized });
    const llmStart = Date.now();
    const llmRes = await this.llmProvider.generate(prompt);
    const answer = llmRes.text;

    const actualPromptTokens = llmRes.promptTokens ?? promptTokens;
    const actualCompletionTokens =
      llmRes.completionTokens ?? estimateTokens(answer);
    const actualTotalTokens =
      llmRes.totalTokens ?? actualPromptTokens + actualCompletionTokens;
    const costUsd = this.calculateCost(actualPromptTokens, actualCompletionTokens);
    const latencyMs = Date.now() - startTime;

    // 4: Async Background Cache Write (Decoupled from request path)
    this.onTrace?.({ stage: "background_write", query: normalized });
    this.cache.setAsync(prompt, answer, {
      onError: (err) => {
        this.onTrace?.({ stage: "background_write", query: normalized, error: err });
        this.onBackgroundWriteError?.(err);
      },
    });

    return {
      answer,
      source: "llm_fresh",
      latencyMs,
      similarity: undefined,
      costUsd,
      promptTokens: actualPromptTokens,
      completionTokens: actualCompletionTokens,
      totalTokens: actualTotalTokens,
      tokensSaved: 0,
      cachedQuery: undefined,
    };
  }
}
