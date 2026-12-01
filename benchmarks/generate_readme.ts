import * as fs from "fs";
import * as path from "path";
import type { RunMetrics } from "./run";

function generateBenchmarkSection(results: RunMetrics[]): string {
  const m92 = results.find((r) => r.threshold === 0.92) || results[0];
  const validHits92 = m92.exactHits + m92.semanticHits;

  let section = `<!-- BENCHMARK_START -->
### 1. Default Configuration (Threshold = ${m92.threshold.toFixed(2)})

Workload: 250 exact repeats (18.5%), 500 paraphrases (37%), 500 non-duplicates (37%), 100 novel (7.4%).

| Metric | Measured Value | Notes |
| :--- | :--- | :--- |
| **Exact Hit Rate** | **${m92.exactHitRate}%** (${m92.exactHits} / ${m92.totalQueries} queries) | Served from in-memory KV tier |
| **Semantic Hit Rate** | **${m92.semanticHitRate}%** (${m92.semanticHits} / ${m92.totalQueries} queries) | Duplicate paraphrases matched via cosine similarity |
| **False-Hit Rate** | **${m92.falseHitRate}%** (${m92.falseHits} / ${m92.nonDuplicateQueries} non-duplicates) | Non-duplicate queries matched at >= ${m92.threshold.toFixed(2)} (denominator: ${m92.nonDuplicateQueries} non-duplicate pairs) |
| **Total Hit Rate** | **${m92.totalHitRate}%** (${validHits92} / ${m92.totalQueries} queries) | Exact + valid semantic hits |
| **Cost Saved** | **${m92.costSavedPercent}%** | \`(hits / totalQueries) * 100\`. Assumes uniform cost per query across all LLM calls. |
| **Tokens Saved** | **${m92.tokensSaved.toLocaleString()} tokens** | Out of ${m92.tokensWithoutCache.toLocaleString()} total workload tokens (Assumes uniform cost per query across all LLM calls.) |
| **Cache-Hit p50 Latency** | **${m92.cacheHitLatencyMs.p50} ms** | Exact + semantic hits (includes synchronous embedding on Tier 1 miss) |
| **Cache-Hit p95 Latency** | **${m92.cacheHitLatencyMs.p95} ms** | Exact + semantic hits (includes synchronous embedding on Tier 1 miss) |
| **Cache-Hit p99 Latency** | **${m92.cacheHitLatencyMs.p99} ms** | Exact + semantic hits (includes synchronous embedding on Tier 1 miss) |
| **Semantic-Hit p50 / p95 Latency** | **${m92.semanticHitLatencyMs.p50} ms** / **${m92.semanticHitLatencyMs.p95} ms** | Synchronous \`all-MiniLM-L6-v2\` query embedding + vector search |

---

### 2. Threshold Sweep (0.80 to 0.98): Hit-Rate vs. False-Hit Tradeoff

All values below are generated directly from [\`benchmarks/results/benchmark_results.json\`](benchmarks/results/benchmark_results.json). False-hit rate is measured over the **${m92.nonDuplicateQueries} unfiltered non-duplicate QQP queries** (\`falseHits / ${m92.nonDuplicateQueries}\`).

Workload: 250 exact repeats (18.5%), 500 paraphrases (37%), 500 non-duplicates (37%), 100 novel (7.4%).

| Threshold | Exact Hit Rate | Semantic Hit Rate | False-Hit Rate (of ${m92.nonDuplicateQueries} non-dups) | Total Hit Rate | Cost Saved | Cache-Hit p50 (ms) | Cache-Hit p95 (ms) | Semantic-Hit p95 (ms) |
| :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
`;

  for (const r of results) {
    section += `| **${r.threshold.toFixed(2)}** | ${r.exactHitRate}% | ${r.semanticHitRate}% | **${r.falseHitRate}%** (${r.falseHits}/${r.nonDuplicateQueries}) | ${r.totalHitRate}% | ${r.costSavedPercent}% (Assumes uniform cost per query across all LLM calls.) | ${r.cacheHitLatencyMs.p50} ms | ${r.cacheHitLatencyMs.p95} ms | ${r.semanticHitLatencyMs.p95} ms |\n`;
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
