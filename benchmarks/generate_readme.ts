import * as fs from "fs";
import * as path from "path";
import type { RunMetrics } from "./run";

function getParaphraseRecall(r: RunMetrics): number {
  return r.paraphraseRecall ?? Number(((r.semanticHits / r.duplicateQueries) * 100).toFixed(1));
}

function generateBenchmarkSection(results: RunMetrics[]): string {
  const m92 = results.find((r) => r.threshold === 0.92) || results[0];
  const validHits92 = m92.exactHits + m92.semanticHits;
  const recall92 = getParaphraseRecall(m92);

  let section = `<!-- BENCHMARK_START -->
### 1. Reference Snapshot (Threshold = ${m92.threshold.toFixed(2)})

> At 0.92, false hits are ${m92.falseHitRate.toFixed(1)}%. For applications requiring <3% false hits, a threshold of 0.95+ is required, at the cost of lower semantic recall. The finding is the tradeoff curve, not a single default.

Workload: 250 exact repeats (18.5%), 500 paraphrases (37%), 500 non-duplicates (37%), 100 novel (7.4%).

| Metric | Measured Value | Notes |
| :--- | :--- | :--- |
| **Exact Hit Rate** | **${m92.exactHitRate.toFixed(1)}%** (${m92.exactHits} / ${m92.totalQueries} queries) | Served from in-memory KV tier |
| **Semantic Hit Rate** | **${m92.semanticHitRate.toFixed(1)}%** (${m92.semanticHits} / ${m92.totalQueries} queries) | Duplicate paraphrases matched via cosine similarity across all ${m92.totalQueries.toLocaleString()} queries |
| **False-Hit Rate** | **${m92.falseHitRate.toFixed(1)}%** (${m92.falseHits} / ${m92.nonDuplicateQueries} non-duplicates) | Non-duplicate queries matched at >= ${m92.threshold.toFixed(2)} (denominator: ${m92.nonDuplicateQueries} non-duplicate pairs) |
| **Paraphrase Recall** | **${recall92.toFixed(1)}%** (${m92.semanticHits} / ${m92.duplicateQueries} duplicates) | \`(semantic true hits / ${m92.duplicateQueries} duplicates) * 100\` |
| **Total Hit Rate** | **${m92.totalHitRate.toFixed(1)}%** (${validHits92} / ${m92.totalQueries} queries) | Exact + valid semantic hits |
| **Cost Saved** | **${m92.costSavedPercent.toFixed(1)}%** | \`(hits / totalQueries) * 100\`. Assumes uniform cost per query across all LLM calls. |
| **Tokens Saved** | **${m92.tokensSaved.toLocaleString()} tokens** | Out of ${m92.tokensWithoutCache.toLocaleString()} total workload tokens (Assumes uniform cost per query across all LLM calls.) |
| **Semantic-Hit p50 / p95 Latency** | **${m92.semanticHitLatencyMs.p50.toFixed(2)} ms / ${m92.semanticHitLatencyMs.p95.toFixed(2)} ms** | Primary latency metric: synchronous \`all-MiniLM-L6-v2\` query embedding + vector search |
| **Semantic-Hit p99 Latency** | **${m92.semanticHitLatencyMs.p99.toFixed(2)} ms** | Tail latency for synchronous query embedding + vector search |

---

### 2. Threshold Sweep (0.80 to 0.98): Hit-Rate vs. False-Hit Tradeoff

All values below are generated directly from [\`benchmarks/results/benchmark_results.json\`](benchmarks/results/benchmark_results.json). False-hit rate is measured over the **${m92.nonDuplicateQueries} unfiltered non-duplicate QQP queries** (\`falseHits / ${m92.nonDuplicateQueries}\`), paired with **Paraphrase Recall** over the **${m92.duplicateQueries} duplicate QQP queries** (\`semantic true hits / ${m92.duplicateQueries}\`). Cost saved assumes uniform cost per query across all LLM calls.

Workload: 250 exact repeats (18.5%), 500 paraphrases (37%), 500 non-duplicates (37%), 100 novel (7.4%).

| Threshold | Exact Hit Rate | Semantic Hit Rate | False-Hit Rate (of ${m92.nonDuplicateQueries} non-dups) | Paraphrase Recall (of ${m92.duplicateQueries} dups) | Total Hit Rate | Cost Saved | Semantic-Hit p50 (ms) | Semantic-Hit p95 (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
`;

  for (const r of results) {
    const recall = getParaphraseRecall(r);
    section += `| **${r.threshold.toFixed(2)}** | ${r.exactHitRate.toFixed(1)}% | ${r.semanticHitRate.toFixed(1)}% | **${r.falseHitRate.toFixed(1)}%** (${r.falseHits}/${r.nonDuplicateQueries}) | **${recall.toFixed(1)}%** (${r.semanticHits}/${r.duplicateQueries}) | ${r.totalHitRate.toFixed(1)}% | ${r.costSavedPercent.toFixed(1)}% | ${r.semanticHitLatencyMs.p50.toFixed(2)} ms | ${r.semanticHitLatencyMs.p95.toFixed(2)} ms |\n`;
  }

  section += `<!-- BENCHMARK_END -->`;
  return section;
}

function updateReadme() {
  const resultsPath = path.join(__dirname, "results", "benchmark_results.json");
  const readmePath = path.join(__dirname, "..", "README.md");

  if (!fs.existsSync(resultsPath)) {
    throw new Error(`Missing benchmark_results.json at ${resultsPath}`);
  }

  const results: RunMetrics[] = JSON.parse(fs.readFileSync(resultsPath, "utf8"));
  const readme = fs.readFileSync(readmePath, "utf8");

  const startMarker = "<!-- BENCHMARK_START -->";
  const endMarker = "<!-- BENCHMARK_END -->";

  const startIdx = readme.indexOf(startMarker);
  const endIdx = readme.indexOf(endMarker);

  if (startIdx === -1 || endIdx === -1) {
    throw new Error("README.md is missing <!-- BENCHMARK_START --> / <!-- BENCHMARK_END --> markers.");
  }

  const generatedSection = generateBenchmarkSection(results);
  const updatedReadme =
    readme.slice(0, startIdx) +
    generatedSection +
    readme.slice(endIdx + endMarker.length);

  fs.writeFileSync(readmePath, updatedReadme, "utf8");
  console.log("Regenerated README.md benchmark tables directly from benchmark_results.json.");
}

updateReadme();
