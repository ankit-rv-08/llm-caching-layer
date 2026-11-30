import { EmbeddingProvider, LLMProvider, LLMResponse } from "../types";
import { estimateTokens } from "../utils/math";

export class MockEmbeddingProvider implements EmbeddingProvider {
  private dimension: number;
  private customEmbeddings: Map<string, number[]>;

  constructor(dimension: number = 64) {
    this.dimension = dimension;
    this.customEmbeddings = new Map();
  }

  setCustomEmbedding(text: string, embedding: number[]) {
    this.customEmbeddings.set(text.toLowerCase().trim(), embedding);
  }

  async embed(text: string): Promise<number[]> {
    const key = text.toLowerCase().trim();
    if (this.customEmbeddings.has(key)) {
      return [...this.customEmbeddings.get(key)!];
    }

    // Deterministic n-gram bag-of-words / hashing embedding
    const vector = new Array(this.dimension).fill(0);
    const words = key.split(/\s+/).filter(Boolean);

    for (let i = 0; i < words.length; i++) {
      const word = words[i];
      let hash = 0;
      for (let j = 0; j < word.length; j++) {
        hash = (hash << 5) - hash + word.charCodeAt(j);
        hash |= 0;
      }
      const index = Math.abs(hash) % this.dimension;
      vector[index] += 1;

      // also hash bigrams
      if (i > 0) {
        const bigram = `${words[i - 1]}_${word}`;
        let biHash = 0;
        for (let j = 0; j < bigram.length; j++) {
          biHash = (biHash << 5) - biHash + bigram.charCodeAt(j);
          biHash |= 0;
        }
        vector[Math.abs(biHash) % this.dimension] += 0.5;
      }
    }

    // Normalize vector to unit length
    let norm = 0;
    for (const val of vector) norm += val * val;
    norm = Math.sqrt(norm);
    if (norm > 0) {
      for (let i = 0; i < vector.length; i++) {
        vector[i] /= norm;
      }
    } else {
      vector[0] = 1;
    }

    return vector;
  }

  async embedBatch(texts: string[]): Promise<number[][]> {
    const out: number[][] = [];
    for (const t of texts) {
      out.push(await this.embed(t));
    }
    return out;
  }
}

export class MockLLMProvider implements LLMProvider {
  private customResponses: Map<string, string>;
  private defaultResponse: string;
  private latencyMs: number;

  constructor(options: { defaultResponse?: string; latencyMs?: number } = {}) {
    this.customResponses = new Map();
    this.defaultResponse = options.defaultResponse || "Mock LLM Response";
    this.latencyMs = options.latencyMs || 0;
  }

  setResponse(prompt: string, response: string) {
    this.customResponses.set(prompt.toLowerCase().trim(), response);
  }

  async generate(prompt: string): Promise<LLMResponse> {
    if (this.latencyMs > 0) {
      await new Promise((r) => setTimeout(r, this.latencyMs));
    }

    const key = prompt.toLowerCase().trim();
    const text = this.customResponses.get(key) || `${this.defaultResponse}: "${prompt}"`;
    const promptTokens = estimateTokens(prompt);
    const completionTokens = estimateTokens(text);

    return {
      text,
      promptTokens,
      completionTokens,
      totalTokens: promptTokens + completionTokens,
    };
  }
}
