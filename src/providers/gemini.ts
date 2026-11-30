import { GoogleGenAI } from "@google/genai";
import { EmbeddingProvider, LLMProvider, LLMResponse } from "../types";
import { estimateTokens } from "../utils/math";

export interface GeminiProviderOptions {
  apiKey?: string;
  client?: GoogleGenAI;
  embeddingModel?: string;
  llmModel?: string;
}

export class GeminiEmbeddingProvider implements EmbeddingProvider {
  private client: GoogleGenAI;
  private model: string;

  constructor(options: GeminiProviderOptions = {}) {
    const apiKey = options.apiKey || process.env.GEMINI_API_KEY;
    if (options.client) {
      this.client = options.client;
    } else if (apiKey) {
      this.client = new GoogleGenAI({ apiKey });
    } else {
      throw new Error("[GeminiEmbeddingProvider] GEMINI_API_KEY is required.");
    }
    this.model = options.embeddingModel || process.env.GEMINI_EMBEDDING_MODEL || "gemini-embedding-001";
  }

  async embed(text: string): Promise<number[]> {
    const response = await this.client.models.embedContent({
      model: this.model,
      contents: text,
    });

    if (!response.embeddings || response.embeddings.length === 0 || !response.embeddings[0].values) {
      throw new Error(`[GeminiEmbeddingProvider] No embedding returned for text: "${text.slice(0, 30)}..."`);
    }

    return response.embeddings[0].values;
  }

  async embedBatch(texts: string[]): Promise<number[][]> {
    const results: number[][] = [];
    for (const text of texts) {
      results.push(await this.embed(text));
    }
    return results;
  }
}

export class GeminiLLMProvider implements LLMProvider {
  private client: GoogleGenAI;
  private model: string;

  constructor(options: GeminiProviderOptions = {}) {
    const apiKey = options.apiKey || process.env.GEMINI_API_KEY;
    if (options.client) {
      this.client = options.client;
    } else if (apiKey) {
      this.client = new GoogleGenAI({ apiKey });
    } else {
      throw new Error("[GeminiLLMProvider] GEMINI_API_KEY is required.");
    }
    this.model = options.llmModel || process.env.GEMINI_MODEL || "gemini-2.5-flash";
  }

  async generate(prompt: string): Promise<LLMResponse> {
    const response = await this.client.models.generateContent({
      model: this.model,
      contents: prompt,
    });

    const text = response.text || "";
    const usage = (response as typeof response & {
      usageMetadata?: {
        promptTokenCount?: number;
        candidatesTokenCount?: number;
        totalTokenCount?: number;
      };
    }).usageMetadata;

    const promptTokens = usage?.promptTokenCount ?? estimateTokens(prompt);
    const completionTokens = usage?.candidatesTokenCount ?? estimateTokens(text);
    const totalTokens = usage?.totalTokenCount ?? (promptTokens + completionTokens);

    return {
      text,
      promptTokens,
      completionTokens,
      totalTokens,
    };
  }
}
