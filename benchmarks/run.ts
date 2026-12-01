import * as fs from "fs";
import * as path from "path";
import { pipeline, env } from "@huggingface/transformers";
import { LLMCache } from "../src/cache";
import { MemoryKVStore, MemoryVectorStore } from "../src/stores/memory";
import { EmbeddingProvider } from "../src/types";

interface QQPItem {
  id: number;
  qqp_idx?: number;
  q1: string;
  q2: string;
  is_duplicate: number;
  answer: string;
}

interface QueryEvent {
  query: string;
  type: "exact_repeat" | "semantic_paraphrase" | "hard_negative" | "novel";
  groundTruthAnswer?: string;
}

interface LatencyStats {
  p50: number;
  p95: number;
  p99: number;
  min: number;
  max: number;
  avg: number;
}

export interface RunMetrics {
  threshold: number;
  totalQueries: number;
  duplicateQueries: number;
  nonDuplicateQueries: number;
  exactHits: number;
  semanticHits: number;
  falseHits: number;
  misses: number;
  exactHitRate: number;
  semanticHitRate: number;
  falseHitRate: number; // falseHits / nonDuplicateQueries (500) * 100
  totalHitRate: number; // (exactHits + semanticHits) / totalQueries * 100
  missRate: number;
  costSavedPercent: number; // (hits / totalQueries) * 100 under uniform per-query cost
  costWithCacheUsd: number;
  costWithoutCacheUsd: number;
  costSavedUsd: number;
  tokensSaved: number;
  tokensWithoutCache: number;
  cacheHitLatencyMs: LatencyStats; // includes exact hits + semantic hits (with synchronous embedding)
  exactHitLatencyMs: LatencyStats;
  semanticHitLatencyMs: LatencyStats; // synchronous embedding + vector search
  allQueriesLatencyMs: LatencyStats;
}

class LiveMiniLMEmbeddingProvider implements EmbeddingProvider {
  private extractor: Awaited<ReturnType<typeof pipeline>> | null = null;

  async init(): Promise<void> {
    if (!this.extractor) {
      env.allowRemoteModels = true;
      this.extractor = await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2");
      // Warmup run so ONNX session compilation is excluded from per-query timings
      await this.embed("warmup query");
    }
  }

  async embed(text: string): Promise<number[]> {
    if (!this.extractor) {
      await this.init();
    }
    const output = await (this.extractor as CallableFunction)(text, {
      pooling: "mean",
      normalize: true,
    });
    return Array.from(output.data as Float32Array);
  }
}

function calculatePercentiles(latencies: number[]): LatencyStats {
  if (latencies.length === 0) {
    return { p50: 0, p95: 0, p99: 0, min: 0, max: 0, avg: 0 };
  }
  const sorted = [...latencies].sort((a, b) => a - b);
  const p50 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.5))];
  const p95 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))];
  const p99 = sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.99))];
  const min = sorted[0];
  const max = sorted[sorted.length - 1];
  const avg = Number((sorted.reduce((sum, v) => sum + v, 0) / sorted.length).toFixed(2));
  return { p50, p95, p99, min, max, avg };
}

async function runBenchmark() {
  console.log("==================================================================");
  console.log("  UNFILTERED BENCHMARK: Xenova/all-MiniLM-L6-v2 + 1,000 QQP PAIRS ");
  console.log("==================================================================\n");

  const dataDir = path.join(__dirname, "data");
  const datasetPath = path.join(dataDir, "qqp_1000.json");

  if (!fs.existsSync(datasetPath)) {
    throw new Error(
      `Dataset file not found at ${datasetPath}. Run "python3 benchmarks/prepare_dataset.py" first.`
    );
  }

  const rawData: QQPItem[] = JSON.parse(fs.readFileSync(datasetPath, "utf8"));
  const duplicates = rawData.filter((d) => d.is_duplicate === 1);
  const nonDuplicates = rawData.filter((d) => d.is_duplicate === 0);

  console.log(`Loaded ${rawData.length} unfiltered question pairs from Quora Question Pairs (QQP).`);
  console.log(`  - Duplicate Paraphrases (is_duplicate=1): ${duplicates.length}`);
  console.log(`  - Non-Duplicate Pairs (is_duplicate=0):   ${nonDuplicates.length}\n`);

  const embeddingProvider = new LiveMiniLMEmbeddingProvider();
  console.log("Initializing live Node.js ONNX model (Xenova/all-MiniLM-L6-v2)...");
  await embeddingProvider.init();
  console.log("Model ready.\n");

  // Pre-compute embeddings only for seeding the initial 1,000 Q1 entries into MemoryVectorStore
  // (during evaluation, cache.get() calls embeddingProvider.embed() LIVE synchronously for every exact-miss query)
  console.log("Computing seed embeddings for the 1,000 Q1 entries...");
  const seedEmbeddings = new Map<string, number[]>();
  for (const item of rawData) {
    const normalized = item.q1.toLowerCase().trim().replace(/\s+/g, " ");
    if (!seedEmbeddings.has(normalized)) {
      seedEmbeddings.set(normalized, await embeddingProvider.embed(normalized));
    }
  }
  console.log(`Computed ${seedEmbeddings.size} unique seed embeddings.\n`);

  // Build evaluation workload (1,350 queries):
  // - 250 Exact repeats
  // - 500 Semantic paraphrases (is_duplicate = 1)
  // - 500 Non-duplicate lookalikes (is_duplicate = 0)
  // - 100 Novel queries
  const evalStream: QueryEvent[] = [];

  for (let i = 0; i < 250; i++) {
    evalStream.push({
      query: rawData[i].q1,
      type: "exact_repeat",
      groundTruthAnswer: rawData[i].answer,
    });
  }

  for (const item of duplicates) {
    evalStream.push({
      query: item.q2,
      type: "semantic_paraphrase",
      groundTruthAnswer: item.answer,
    });
  }

  for (const item of nonDuplicates) {
    evalStream.push({
      query: item.q2,
      type: "hard_negative",
    });
  }

  for (let i = 1; i <= 100; i++) {
    evalStream.push({
      query: `Novel scientific benchmark query #${i}: Explain non-equilibrium thermodynamic entropy cycle ${i}.`,
      type: "novel",
    });
  }

  console.log(`Prepared evaluation stream of ${evalStream.length} total queries:`);
  console.log(`  - 250 Exact repeats`);
  console.log(`  - ${duplicates.length} Duplicate paraphrases (is_duplicate=1)`);
  console.log(`  - ${nonDuplicates.length} Non-duplicate queries (is_duplicate=0)`);
  console.log(`  - 100 Novel queries\n`);

  // Uniform per-query LLM cost model (15 input + 45 output = 60 tokens per query)
  const UNIFORM_TOKENS_PER_QUERY = 60;
  const UNIFORM_COST_PER_QUERY_USD = (15 * 0.075 + 45 * 0.3) / 1_000_000;

  const thresholds = [0.80, 0.85, 0.88, 0.90, 0.92, 0.95, 0.98];
  const allResults: RunMetrics[] = [];

  for (const threshold of thresholds) {
    console.log(`Running live threshold sweep at ${threshold.toFixed(2)}...`);
    const exactStore = new MemoryKVStore();
    const vectorStore = new MemoryVectorStore();

    const cache = new LLMCache({
      exactStore,
      vectorStore,
      embeddingProvider,
      similarityThreshold: threshold,
    });

    // Seed cache with q1 from all 1,000 QQP pairs
    for (const item of rawData) {
      const normalized = item.q1.toLowerCase().trim().replace(/\s+/g, " ");
      await cache.set(item.q1, item.answer, {
        embedding: seedEmbeddings.get(normalized),
      });
    }

    let exactHits = 0;
    let semanticHits = 0;
    let falseHits = 0;
    let misses = 0;

    const allLatencies: number[] = [];
    const cacheHitLatencies: number[] = [];
    const exactHitLatencies: number[] = [];
    const semanticHitLatencies: number[] = [];

    for (const ev of evalStream) {
      const startT = performance.now();
      // cache.get() performs Tier 1 KV lookup; on miss, synchronously embeds query via Xenova/all-MiniLM-L6-v2 and searches MemoryVectorStore
      const hit = await cache.get(ev.query);
      const elapsedMs = Number((performance.now() - startT).toFixed(2));

      allLatencies.push(elapsedMs);

      if (hit) {
        if (hit.source === "exact_cache") {
          exactHits++;
          cacheHitLatencies.push(elapsedMs);
          exactHitLatencies.push(elapsedMs);
        } else if (hit.source === "semantic_cache") {
          if (ev.type === "hard_negative") {
            falseHits++;
          } else {
            semanticHits++;
            cacheHitLatencies.push(elapsedMs);
            semanticHitLatencies.push(elapsedMs);
          }
        }
      } else {
        misses++;
      }
    }

    const totalQueries = evalStream.length;
    const validHits = exactHits + semanticHits;
    const nonDupCount = nonDuplicates.length;

    const exactHitRate = Number(((exactHits / totalQueries) * 100).toFixed(1));
    const semanticHitRate = Number(((semanticHits / totalQueries) * 100).toFixed(1));
    const falseHitRate = Number(((falseHits / nonDupCount) * 100).toFixed(1));
    const totalHitRate = Number(((validHits / totalQueries) * 100).toFixed(1));
    const missRate = Number(((misses / totalQueries) * 100).toFixed(1));

    // Uniform cost calculation: costSavedPercent = (hits / totalQueries) * 100
    const costSavedPercent = Number(((validHits / totalQueries) * 100).toFixed(1));
    const costWithoutCacheUsd = Number((totalQueries * UNIFORM_COST_PER_QUERY_USD).toFixed(6));
    const costSavedUsd = Number((validHits * UNIFORM_COST_PER_QUERY_USD).toFixed(6));
    const costWithCacheUsd = Number(((totalQueries - validHits) * UNIFORM_COST_PER_QUERY_USD).toFixed(6));
    const tokensWithoutCache = totalQueries * UNIFORM_TOKENS_PER_QUERY;
    const tokensSaved = validHits * UNIFORM_TOKENS_PER_QUERY;

    allResults.push({
      threshold,
      totalQueries,
      duplicateQueries: duplicates.length,
      nonDuplicateQueries: nonDupCount,
      exactHits,
      semanticHits,
      falseHits,
      misses,
      exactHitRate,
      semanticHitRate,
      falseHitRate,
      totalHitRate,
      missRate,
      costSavedPercent,
      costWithCacheUsd,
      costWithoutCacheUsd,
      costSavedUsd,
      tokensSaved,
      tokensWithoutCache,
      cacheHitLatencyMs: calculatePercentiles(cacheHitLatencies),
      exactHitLatencyMs: calculatePercentiles(exactHitLatencies),
      semanticHitLatencyMs: calculatePercentiles(semanticHitLatencies),
      allQueriesLatencyMs: calculatePercentiles(allLatencies),
    });
  }

  const resultsDir = path.join(__dirname, "results");
  if (!fs.existsSync(resultsDir)) {
    fs.mkdirSync(resultsDir, { recursive: true });
  }

  fs.writeFileSync(
    path.join(resultsDir, "benchmark_results.json"),
    JSON.stringify(allResults, null, 2)
  );

  const sweepTable = allResults.map((r) => ({
    threshold: r.threshold,
    exactHitRate: `${r.exactHitRate}%`,
    semanticHitRate: `${r.semanticHitRate}%`,
    falseHitRate: `${r.falseHitRate}% (${r.falseHits}/${r.nonDuplicateQueries})`,
    totalHitRate: `${r.totalHitRate}%`,
    costSaved: `${r.costSavedPercent}%`,
    cacheHitP50Ms: `${r.cacheHitLatencyMs.p50}ms`,
    cacheHitP95Ms: `${r.cacheHitLatencyMs.p95}ms`,
    semanticHitP95Ms: `${r.semanticHitLatencyMs.p95}ms`,
  }));

  fs.writeFileSync(
    path.join(resultsDir, "threshold_sweep.json"),
    JSON.stringify(sweepTable, null, 2)
  );

  const m92 = allResults.find((r) => r.threshold === 0.92) || allResults[0];

  let summaryMd = `# Benchmark Results: 1,000 Unfiltered Quora Question Pairs (Xenova/all-MiniLM-L6-v2)

**Embedding Model:** \`Xenova/all-MiniLM-L6-v2\` (384-dimensional dense vectors, synchronous inference in Node.js via \`@huggingface/transformers\`)  
**Dataset:** 1,000 randomly sampled unfiltered pairs from \`SetFit/qqp\` (\`random_state=42\`: ${duplicates.length} duplicate pairs, ${nonDuplicates.length} non-duplicate pairs)  
**Workload:** 250 exact repeats (18.5%), 500 paraphrases (37%), 500 non-duplicates (37%), 100 novel (7.4%).  
**False-Hit Denominator:** \`falseHits / ${m92.nonDuplicateQueries} non-duplicate queries\`  
**Cost Saved Assumption:** \`(validHits / totalQueries) * 100\`. Assumes uniform cost per query across all LLM calls.  
**Latency:** Real measured execution time in Node.js, including synchronous query embedding for every Tier 1 miss. (Remote LLM baseline latency is not measured in this offline suite; prior 962ms figures were simulated baseline latency (not measured).)

---

## Summary at Threshold = 0.92

Workload: 250 exact repeats (18.5%), 500 paraphrases (37%), 500 non-duplicates (37%), 100 novel (7.4%).

| Metric | Measured Value |
| :--- | :--- |
| **Exact Hit Rate** | ${m92.exactHitRate}% (${m92.exactHits}/${m92.totalQueries}) |
| **Semantic Hit Rate** | ${m92.semanticHitRate}% (${m92.semanticHits}/${m92.totalQueries}) |
| **False-Hit Rate (over ${m92.nonDuplicateQueries} non-duplicates)** | ${m92.falseHitRate}% (${m92.falseHits}/${m92.nonDuplicateQueries}) |
| **Total Hit Rate** | ${m92.totalHitRate}% (${m92.exactHits + m92.semanticHits}/${m92.totalQueries}) |
| **Cost Saved** | ${m92.costSavedPercent}% (Assumes uniform cost per query across all LLM calls.) |
| **Cache-Hit p50 Latency** | ${m92.cacheHitLatencyMs.p50} ms |
| **Cache-Hit p95 Latency** | ${m92.cacheHitLatencyMs.p95} ms |
| **Semantic-Hit p95 Latency (incl. sync embedding)** | ${m92.semanticHitLatencyMs.p95} ms |

---

## Threshold Sweep (0.80 - 0.98)

Workload: 250 exact repeats (18.5%), 500 paraphrases (37%), 500 non-duplicates (37%), 100 novel (7.4%).

| Threshold | Exact Hit Rate | Semantic Hit Rate | False-Hit Rate (of ${m92.nonDuplicateQueries} non-dups) | Total Hit Rate | Cost Saved | Cache-Hit p50 | Cache-Hit p95 | Semantic-Hit p95 (incl. embedding) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
`;

  for (const r of allResults) {
    summaryMd += `| ${r.threshold.toFixed(2)} | ${r.exactHitRate}% | ${r.semanticHitRate}% | ${r.falseHitRate}% (${r.falseHits}/${r.nonDuplicateQueries}) | ${r.totalHitRate}% | ${r.costSavedPercent}% (Assumes uniform cost per query across all LLM calls.) | ${r.cacheHitLatencyMs.p50} ms | ${r.cacheHitLatencyMs.p95} ms | ${r.semanticHitLatencyMs.p95} ms |\n`;
  }

  fs.writeFileSync(path.join(resultsDir, "summary.md"), summaryMd);

  console.log("\n==================================================================");
  console.log("                     BENCHMARK SUMMARY TABLE                      ");
  console.log("==================================================================");
  console.table(sweepTable);
  console.log("\nSaved results to:");
  console.log(`  - ${path.join(resultsDir, "benchmark_results.json")}`);
  console.log(`  - ${path.join(resultsDir, "threshold_sweep.json")}`);
  console.log(`  - ${path.join(resultsDir, "summary.md")}\n`);
}

runBenchmark().catch((err) => {
  console.error("Benchmark failed:", err);
  process.exit(1);
});
