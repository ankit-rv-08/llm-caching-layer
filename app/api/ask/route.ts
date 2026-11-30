import { NextResponse } from "next/server";
import { Langfuse } from "langfuse";
import {
  LLMRouter,
  UpstashRedisStore,
  MemoryKVStore,
  SupabaseVectorStore,
  MemoryVectorStore,
  GeminiEmbeddingProvider,
  GeminiLLMProvider,
  MockEmbeddingProvider,
  MockLLMProvider,
  KeyValueStore,
  VectorStore,
  EmbeddingProvider,
  LLMProvider,
} from "@/src";

// Initialize Langfuse Telemetry
const langfuse = new Langfuse({
  publicKey: process.env.LANGFUSE_PUBLIC_KEY,
  secretKey: process.env.LANGFUSE_SECRET_KEY,
  baseUrl: process.env.LANGFUSE_BASE_URL || process.env.LANGFUSE_BASEURL,
});

async function flushTelemetry() {
  try {
    await langfuse.flushAsync();
  } catch (error) {
    console.error("Langfuse Flush Error:", error);
  }
}

// Instantiate storage and providers with resilient fallbacks
function getStoresAndProviders(): {
  exactStore: KeyValueStore;
  vectorStore: VectorStore;
  embeddingProvider: EmbeddingProvider;
  llmProvider: LLMProvider;
} {
  const isDevMode =
    process.env.DEV_MODE && String(process.env.DEV_MODE).toLowerCase() !== "false";
  const hasGeminiKey = Boolean(process.env.GEMINI_API_KEY) && !isDevMode;
  const hasRedisKey =
    Boolean(process.env.UPSTASH_REDIS_REST_URL && process.env.UPSTASH_REDIS_REST_TOKEN) &&
    !isDevMode;
  const hasSupabaseKey =
    Boolean(
      (process.env.SUPABASE_URL || process.env.NEXT_PUBLIC_SUPABASE_URL) &&
        (process.env.SUPABASE_SERVICE_ROLE_KEY || process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY)
    ) && !isDevMode;

  const exactStore: KeyValueStore = hasRedisKey
    ? new UpstashRedisStore()
    : new MemoryKVStore();

  const vectorStore: VectorStore = hasSupabaseKey
    ? new SupabaseVectorStore()
    : new MemoryVectorStore();

  const embeddingProvider: EmbeddingProvider = hasGeminiKey
    ? new GeminiEmbeddingProvider({
        embeddingModel: process.env.GEMINI_EMBEDDING_MODEL || "gemini-embedding-001",
      })
    : new MockEmbeddingProvider(64);

  const llmProvider: LLMProvider = hasGeminiKey
    ? new GeminiLLMProvider({
        llmModel: process.env.GEMINI_MODEL || "gemini-2.5-flash",
      })
    : new MockLLMProvider({
        defaultResponse:
          "Demo response (DEV_MODE / mock provider active). Set GEMINI_API_KEY for live LLM completions.",
      });

  return { exactStore, vectorStore, embeddingProvider, llmProvider };
}

// Router Singleton
let routerInstance: LLMRouter | null = null;
function getRouter(): LLMRouter {
  if (!routerInstance) {
    const { exactStore, vectorStore, embeddingProvider, llmProvider } =
      getStoresAndProviders();

    routerInstance = new LLMRouter({
      exactStore,
      vectorStore,
      embeddingProvider,
      llmProvider,
      similarityThreshold: 0.92,
      ttlSeconds: 86400,
      inputCostPerMillion: Number(process.env.GEMINI_INPUT_COST_PER_MILLION || "0.075"),
      outputCostPerMillion: Number(process.env.GEMINI_OUTPUT_COST_PER_MILLION || "0.3"),
      onBackgroundWriteError: (err) => {
        console.error("[Route] Background cache write error:", err);
      },
    });
  }
  return routerInstance;
}

export async function POST(req: Request) {
  const { question } = await req.json();

  if (!question || typeof question !== "string") {
    return NextResponse.json({ error: "Missing or invalid question parameter" }, { status: 400 });
  }

  const trace = langfuse.trace({
    name: "SFCollab_LLM_Router",
    input: question,
  });

  try {
    const router = getRouter();
    const result = await router.complete(question);

    // Map internal library source to UI HUD expected source codes
    let uiSource = "GEMINI_API_FRESH";
    if (result.source === "exact_cache") {
      uiSource = "REDIS_EXACT_MATCH";
    } else if (result.source === "semantic_cache") {
      uiSource = "SUPABASE_SEMANTIC_MATCH";
    }

    const thresholdLabel =
      result.source === "exact_cache"
        ? "1.0 (Exact)"
        : result.similarity !== undefined
        ? result.similarity.toFixed(3)
        : "N/A";

    // Update telemetry
    trace.update({
      output: result.answer,
      tags: [
        uiSource,
        result.source === "llm_fresh" ? "Fresh_API_Call" : "Cost_Saved",
      ],
    });
    await flushTelemetry();

    return NextResponse.json({
      answer: result.answer,
      source: uiSource,
      latencyMs: result.latencyMs,
      costSaved: result.source !== "llm_fresh",
      threshold: thresholdLabel,
      cost_usd: result.costUsd,
      prompt_tokens: result.promptTokens,
      completion_tokens: result.completionTokens,
      tokens_used: result.totalTokens,
      tokens_saved: result.tokensSaved,
      trace_id: trace.id,
      trace_url: trace.getTraceUrl(),
    });
  } catch (error) {
    console.error("Routing Error:", error);
    trace.update({ tags: ["Error"] });
    await flushTelemetry();
    return NextResponse.json({ error: "Internal Server Error" }, { status: 500 });
  }
}
