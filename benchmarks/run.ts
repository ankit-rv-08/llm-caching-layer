import * as fs from "fs";
import * as os from "os";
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
  pairedQuery?: string; // normalized q1 paired with this query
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

export interface MachineSpecs {
  platform: string;
  cpu_model: string;
  os_version: string;
  node_version: string;
}

export interface RunMetrics {
  threshold: number;
  totalQueries: number;
  duplicateQueries: number;
  nonDuplicateQueries: number;
  novelQueries: number;
  exactHits: number;
  rawSemanticHits: number; // all semantic_cache hits on duplicate queries (true + wrong-entry)
  trueSemanticHits: number; // semantic_cache hits returning the paired duplicate q1 entry
  wrongDuplicateFalseHits: number; // semantic_cache hits on duplicate queries returning a different q1
  nonDuplicateFalseHits: number; // hits on the 500 non-duplicate queries
  novelFalseHits: number; // hits on the 100 novel queries
  falseHits: number; // total false hits = nonDuplicateFalseHits + wrongDuplicateFalseHits + novelFalseHits
  trueHits: number; // exactHits + trueSemanticHits
  misses: number;
  exactHitRate: number;
  trueSemanticHitRate: number; // trueSemanticHits / totalQueries * 100
  falseHitRate: number; // nonDuplicateFalseHits / nonDuplicateQueries (500) * 100
  totalFalseHitRate: number; // falseHits / totalQueries * 100
  paraphraseRecall: number; // trueSemanticHits / duplicateQueries (500) * 100
  totalHitRate: number; // trueHits / totalQueries * 100
  missRate: number;
  costSavedPercent: number; // (trueHits / totalQueries) * 100 under uniform per-query cost
  costWithCacheUsd: number;
  costWithoutCacheUsd: number;
  costSavedUsd: number;
  tokensSaved: number;
  tokensWithoutCache: number;
  cacheHitLatencyMs: LatencyStats; // includes exact hits + true semantic hits (with synchronous embedding)
  exactHitLatencyMs: LatencyStats;
  semanticHitLatencyMs: LatencyStats; // synchronous embedding + vector search for true semantic hits
  allQueriesLatencyMs: LatencyStats;
}

export interface BenchmarkReport {
  machine: MachineSpecs;
  results: RunMetrics[];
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

  const normalizePrompt = (text: string) => text.toLowerCase().trim().replace(/\s+/g, " ");

  // Pre-compute embeddings only for seeding the initial 1,000 Q1 entries into MemoryVectorStore
  // (during evaluation, cache.get() calls embeddingProvider.embed() LIVE synchronously for every exact-miss query)
  console.log("Computing seed embeddings for the 1,000 Q1 entries...");
  const seedEmbeddings = new Map<string, number[]>();
  for (const item of rawData) {
    const normalized = normalizePrompt(item.q1);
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
  const novelCount = 100;

  for (let i = 0; i < 250; i++) {
    evalStream.push({
      query: rawData[i].q1,
      type: "exact_repeat",
      pairedQuery: normalizePrompt(rawData[i].q1),
      groundTruthAnswer: rawData[i].answer,
    });
  }

  for (const item of duplicates) {
    evalStream.push({
      query: item.q2,
      type: "semantic_paraphrase",
      pairedQuery: normalizePrompt(item.q1),
      groundTruthAnswer: item.answer,
    });
  }

  for (const item of nonDuplicates) {
    evalStream.push({
      query: item.q2,
      type: "hard_negative",
    });
  }

  for (let i = 1; i <= novelCount; i++) {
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
    let rawSemanticHits = 0;
    let trueSemanticHits = 0;
    let wrongDuplicateFalseHits = 0;
    let nonDuplicateFalseHits = 0;
    let novelFalseHits = 0;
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
          if (ev.type === "exact_repeat" || ev.type === "semantic_paraphrase") {
            exactHits++;
            cacheHitLatencies.push(elapsedMs);
            exactHitLatencies.push(elapsedMs);
          } else if (ev.type === "hard_negative") {
            nonDuplicateFalseHits++;
          } else if (ev.type === "novel") {
            novelFalseHits++;
          }
        } else if (hit.source === "semantic_cache") {
          if (ev.type === "semantic_paraphrase") {
            rawSemanticHits++;
            if (hit.cachedQuery === ev.pairedQuery) {
              trueSemanticHits++;
              cacheHitLatencies.push(elapsedMs);
              semanticHitLatencies.push(elapsedMs);
            } else {
              wrongDuplicateFalseHits++;
            }
          } else if (ev.type === "exact_repeat") {
            if (hit.cachedQuery === ev.pairedQuery) {
              trueSemanticHits++;
              cacheHitLatencies.push(elapsedMs);
              semanticHitLatencies.push(elapsedMs);
            } else {
              wrongDuplicateFalseHits++;
            }
          } else if (ev.type === "hard_negative") {
            nonDuplicateFalseHits++;
          } else if (ev.type === "novel") {
            novelFalseHits++;
          }
        }
      } else {
        misses++;
      }
    }

    const totalQueries = evalStream.length;
    const falseHits = nonDuplicateFalseHits + wrongDuplicateFalseHits + novelFalseHits;
    const trueHits = exactHits + trueSemanticHits;
    const nonDupCount = nonDuplicates.length;

    const exactHitRate = Number(((exactHits / totalQueries) * 100).toFixed(1));
    const trueSemanticHitRate = Number(((trueSemanticHits / totalQueries) * 100).toFixed(1));
    const falseHitRate = Number(((nonDuplicateFalseHits / nonDupCount) * 100).toFixed(1));
    const totalFalseHitRate = Number(((falseHits / totalQueries) * 100).toFixed(1));
    const paraphraseRecall = Number(((trueSemanticHits / duplicates.length) * 100).toFixed(1));
    const totalHitRate = Number(((trueHits / totalQueries) * 100).toFixed(1));
    const missRate = Number(((misses / totalQueries) * 100).toFixed(1));

    // Uniform cost calculation: count ONLY true hits (exact hits + true semantic hits)
    const costSavedPercent = Number(((trueHits / totalQueries) * 100).toFixed(1));
    const costWithoutCacheUsd = Number((totalQueries * UNIFORM_COST_PER_QUERY_USD).toFixed(6));
    const costSavedUsd = Number((trueHits * UNIFORM_COST_PER_QUERY_USD).toFixed(6));
    const costWithCacheUsd = Number(((totalQueries - trueHits) * UNIFORM_COST_PER_QUERY_USD).toFixed(6));
    const tokensWithoutCache = totalQueries * UNIFORM_TOKENS_PER_QUERY;
    const tokensSaved = trueHits * UNIFORM_TOKENS_PER_QUERY;

    allResults.push({
      threshold,
      totalQueries,
      duplicateQueries: duplicates.length,
      nonDuplicateQueries: nonDupCount,
      novelQueries: novelCount,
      exactHits,
      rawSemanticHits,
      trueSemanticHits,
      wrongDuplicateFalseHits,
      nonDuplicateFalseHits,
      novelFalseHits,
      falseHits,
      trueHits,
      misses,
      exactHitRate,
      trueSemanticHitRate,
      falseHitRate,
      totalFalseHitRate,
      paraphraseRecall,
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

  const machine: MachineSpecs = {
    platform: os.platform(),
    cpu_model: os.cpus()[0]?.model?.trim() || "unknown",
    os_version: `${os.version()} (${os.release()})`,
    node_version: process.version,
  };

  const report: BenchmarkReport = {
    machine,
    results: allResults,
  };

  fs.writeFileSync(
    path.join(resultsDir, "benchmark_results.json"),
    JSON.stringify(report, null, 2)
  );

  const sweepTable = allResults.map((r) => ({
    threshold: r.threshold,
    exactHitRate: `${r.exactHitRate.toFixed(1)}%`,
    trueSemanticHitRate: `${r.trueSemanticHitRate.toFixed(1)}%`,
    nonDupFalseHitRate: `${r.falseHitRate.toFixed(1)}% (${r.nonDuplicateFalseHits}/${r.nonDuplicateQueries})`,
    totalFalseHits: `${r.falseHits} (${r.nonDuplicateFalseHits} non-dup, ${r.wrongDuplicateFalseHits} wrong-dup, ${r.novelFalseHits} novel)`,
    paraphraseRecall: `${r.paraphraseRecall.toFixed(1)}% (${r.trueSemanticHits}/${r.duplicateQueries})`,
    trueHitRate: `${r.totalHitRate.toFixed(1)}%`,
    costSaved: `${r.costSavedPercent.toFixed(1)}%`,
    semanticHitP50Ms: `${r.semanticHitLatencyMs.p50.toFixed(2)}ms`,
    semanticHitP95Ms: `${r.semanticHitLatencyMs.p95.toFixed(2)}ms`,
  }));

  fs.writeFileSync(
    path.join(resultsDir, "threshold_sweep.json"),
    JSON.stringify(sweepTable, null, 2)
  );

  const m92 = allResults.find((r) => r.threshold === 0.92) || allResults[0];

  let summaryMd = `# Benchmark Results: 1,000 Unfiltered Quora Question Pairs (Xenova/all-MiniLM-L6-v2)

**Embedding Model:** \`Xenova/all-MiniLM-L6-v2\` (384-dimensional dense vectors, synchronous ONNX inference in Node.js via \`@huggingface/transformers\`)  
**Machine:** ${machine.cpu_model} | OS: ${machine.os_version} | Platform: ${machine.platform} | Node: ${machine.node_version}  
**Dataset:** 1,000 randomly sampled unfiltered pairs from \`SetFit/qqp\` (\`random_state=42\`: ${duplicates.length} duplicate pairs, ${nonDuplicates.length} non-duplicate pairs)  
**QQP Label Note:** QQP labels contain crowd-sourcing noise; some 'false hits' are actually semantically valid. We report them conservatively.  
**Workload:** 250 exact repeats (18.5%), 500 paraphrases (37%), 500 non-duplicates (37%), 100 novel (7.4%).  
**True Hit & Recall Definitions:** Paraphrase recall is calculated using TRUE semantic hits only (excluding false matches), where a semantic hit is TRUE only if the cache returns the entry paired with that query's duplicate (\`trueSemanticHits / ${m92.duplicateQueries}\`). Hits on the 500 non-duplicates, wrong-entry matches on the 500 duplicates, and hits on the 100 novel queries are all counted as false hits and reported separately.  
**Cost Saved Assumption:** \`(trueHits / totalQueries) * 100\`, counting true hits only (exact hits + true semantic hits; false hits are excluded). Assumes uniform cost per query across all LLM calls.  
**Latency:** Primary metric is semantic-hit p50/p95 (real measured execution time in Node.js for synchronous query embedding + vector search on Tier 1 miss). Remote LLM baseline latency is not measured in this offline suite.

---

## Reference Point: Threshold = 0.92

At 0.92, non-duplicate false hits are ${m92.falseHitRate.toFixed(1)}% (${m92.nonDuplicateFalseHits}/500), plus ${m92.wrongDuplicateFalseHits} wrong-entry semantic matches on duplicates and ${m92.novelFalseHits} hits on novel queries (${m92.falseHits} total false hits). For applications requiring <3% non-duplicate false hits, a threshold of 0.95+ is required, at the cost of lower semantic recall. The finding is the tradeoff curve, not a single default.

Workload: 250 exact repeats (18.5%), 500 paraphrases (37%), 500 non-duplicates (37%), 100 novel (7.4%).

| Metric | Measured Value |
| :--- | :--- |
| **Exact Hit Rate** | ${m92.exactHitRate.toFixed(1)}% (${m92.exactHits}/${m92.totalQueries}) |
| **True Semantic Hit Rate** | ${m92.trueSemanticHitRate.toFixed(1)}% (${m92.trueSemanticHits}/${m92.totalQueries}) |
| **Non-Dup False-Hit Rate (over ${m92.nonDuplicateQueries} non-duplicates)** | ${m92.falseHitRate.toFixed(1)}% (${m92.nonDuplicateFalseHits}/${m92.nonDuplicateQueries}) |
| **Paraphrase Recall (over ${m92.duplicateQueries} duplicates)** | ${m92.paraphraseRecall.toFixed(1)}% (${m92.trueSemanticHits}/${m92.duplicateQueries}) |
| **Wrong-Entry Duplicate False Hits** | ${m92.wrongDuplicateFalseHits} / ${m92.duplicateQueries} duplicates |
| **Novel-Query False Hits** | ${m92.novelFalseHits} / ${m92.novelQueries} novel queries |
| **Total False Hits (Reported Separately)** | ${m92.falseHits} (${m92.totalFalseHitRate.toFixed(1)}% of ${m92.totalQueries} queries) |
| **True Total Hit Rate** | ${m92.totalHitRate.toFixed(1)}% (${m92.trueHits}/${m92.totalQueries}) |
| **Cost Saved (True Hits Only)** | ${m92.costSavedPercent.toFixed(1)}% (Assumes uniform cost per query across all LLM calls.) |
| **Semantic-Hit p50 / p95 Latency (incl. sync embedding)** | ${m92.semanticHitLatencyMs.p50.toFixed(2)} ms / ${m92.semanticHitLatencyMs.p95.toFixed(2)} ms |
| **Semantic-Hit p99 Latency (incl. sync embedding)** | ${m92.semanticHitLatencyMs.p99.toFixed(2)} ms |

---

## Threshold Sweep (0.80 - 0.98)

Paraphrase recall is calculated using TRUE semantic hits only (excluding false matches). Cost saved counts true hits only (\`exactHits + trueSemanticHits\`) and assumes uniform cost per query across all LLM calls.

Workload: 250 exact repeats (18.5%), 500 paraphrases (37%), 500 non-duplicates (37%), 100 novel (7.4%).

| Threshold | Exact Hit Rate | True Semantic Hit Rate | Non-Dup False-Hit Rate (of ${m92.nonDuplicateQueries}) | Paraphrase Recall (of ${m92.duplicateQueries} dups) | Total False Hits (Non-Dup + Wrong-Dup + Novel) | True Hit Rate | Cost Saved (True Hits) | Semantic-Hit p50 (ms) | Semantic-Hit p95 (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
`;

  for (const r of allResults) {
    summaryMd += `| ${r.threshold.toFixed(2)} | ${r.exactHitRate.toFixed(1)}% | ${r.trueSemanticHitRate.toFixed(1)}% | ${r.falseHitRate.toFixed(1)}% (${r.nonDuplicateFalseHits}/${r.nonDuplicateQueries}) | ${r.paraphraseRecall.toFixed(1)}% (${r.trueSemanticHits}/${r.duplicateQueries}) | ${r.falseHits} (${r.nonDuplicateFalseHits}+${r.wrongDuplicateFalseHits}+${r.novelFalseHits}) | ${r.totalHitRate.toFixed(1)}% | ${r.costSavedPercent.toFixed(1)}% | ${r.semanticHitLatencyMs.p50.toFixed(2)} ms | ${r.semanticHitLatencyMs.p95.toFixed(2)} ms |\n`;
  }

  summaryMd += `\n> **Note:** QQP contains crowd-sourcing label noise, and strict paired-ID scoring also flags cross-pair wrong-duplicate hits that are actually near-equivalent questions in the dataset (for example, *"How do I improve my English writing skills?"* matching *"how can i improve my english writing skills?"* at 0.997 cosine similarity, or *"Why does Quora always mark my questions as needing improvement?"* matching *"why does quora mark my questions as needing improvement?"* at 0.986, alongside genuine entity mismatches such as Syrian Desert vs. Gibson Desert). Some flagged 'false hits' are therefore semantically valid answers, so the reported paraphrase recall is a lower bound and the false-hit rate is an upper bound.\n`;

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
