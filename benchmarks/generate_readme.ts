import * as fs from "fs";
import * as path from "path";
import type { BenchmarkReport, MachineSpecs, RunMetrics } from "./run";

function generateBenchmarkSection(results: RunMetrics[], machine?: MachineSpecs): string {
  const m92 = results.find((r) => r.threshold === 0.92) || results[0];
  const recall92 = m92.paraphraseRecall;
  const machineLine = machine
    ? `- **Local ONNX Hardware (Auto-Recorded):** \`${machine.cpu_model}\` | OS: \`${machine.os_version}\` | Platform: \`${machine.platform}\` | Node: \`${machine.node_version}\`.`
    : "";

  let section = `<!-- BENCHMARK_START -->
${machineLine ? machineLine + "\n\n" : ""}### 1. Reference Snapshot (Threshold = ${m92.threshold.toFixed(2)})

> At 0.92, non-duplicate false hits are ${m92.falseHitRate.toFixed(1)}% (${m92.nonDuplicateFalseHits}/${m92.nonDuplicateQueries}), plus ${m92.wrongDuplicateFalseHits} wrong-entry semantic matches on duplicates and ${m92.novelFalseHits} hits on novel queries (${m92.falseHits} total false hits). For applications requiring <3% non-duplicate false hits, a threshold of 0.95+ is required, at the cost of lower semantic recall. The finding is the tradeoff curve, not a single default.

Paraphrase recall is calculated using TRUE semantic hits only (excluding false matches). Cost saved counts true hits only (\`exactHits + trueSemanticHits\`); false hits are excluded from savings and reported separately.

Workload: 250 exact repeats (18.5%), 500 paraphrases (37%), 500 non-duplicates (37%), 100 novel (7.4%).

| Metric | Measured Value | Notes |
| :--- | :--- | :--- |
| **Exact Hit Rate** | **${m92.exactHitRate.toFixed(1)}%** (${m92.exactHits} / ${m92.totalQueries} queries) | Served from in-memory KV tier |
| **True Semantic Hit Rate** | **${m92.trueSemanticHitRate.toFixed(1)}%** (${m92.trueSemanticHits} / ${m92.totalQueries} queries) | Duplicate paraphrases matched to their paired \`q1\` entry via cosine similarity |
| **Non-Dup False-Hit Rate** | **${m92.falseHitRate.toFixed(1)}%** (${m92.nonDuplicateFalseHits} / ${m92.nonDuplicateQueries} non-duplicates) | Non-duplicate queries matched at >= ${m92.threshold.toFixed(2)} (denominator: ${m92.nonDuplicateQueries} non-duplicate pairs) |
| **Paraphrase Recall** | **${recall92.toFixed(1)}%** (${m92.trueSemanticHits} / ${m92.duplicateQueries} duplicates) | \`(true semantic hits / ${m92.duplicateQueries} duplicates) * 100\` (TRUE semantic hits only, excluding false matches) |
| **Wrong-Entry Duplicate False Hits** | **${m92.wrongDuplicateFalseHits}** / ${m92.duplicateQueries} duplicates | Duplicate queries that matched a different \`q1\` entry (excluded from recall & cost saved) |
| **Novel-Query False Hits** | **${m92.novelFalseHits}** / ${m92.novelQueries} novel queries | Novel queries that falsely matched the cache (penalized as false hits) |
| **Total False Hits (Reported Separately)** | **${m92.falseHits}** (${m92.totalFalseHitRate.toFixed(1)}% of ${m92.totalQueries} queries) | ${m92.nonDuplicateFalseHits} non-dup + ${m92.wrongDuplicateFalseHits} wrong-dup + ${m92.novelFalseHits} novel |
| **True Total Hit Rate** | **${m92.totalHitRate.toFixed(1)}%** (${m92.trueHits} / ${m92.totalQueries} queries) | Exact hits + true semantic hits only |
| **Cost Saved (True Hits Only)** | **${m92.costSavedPercent.toFixed(1)}%** | \`(trueHits / totalQueries) * 100\`. Excludes all false hits; assumes uniform cost per query. |
| **Tokens Saved (True Hits Only)** | **${m92.tokensSaved.toLocaleString()} tokens** | Out of ${m92.tokensWithoutCache.toLocaleString()} total workload tokens (True hits only; assumes uniform cost per query.) |
| **Semantic-Hit p50 / p95 Latency** | **${m92.semanticHitLatencyMs.p50.toFixed(2)} ms / ${m92.semanticHitLatencyMs.p95.toFixed(2)} ms** | Primary latency metric: synchronous \`all-MiniLM-L6-v2\` query embedding + vector search |
| **Semantic-Hit p99 Latency** | **${m92.semanticHitLatencyMs.p99.toFixed(2)} ms** | Tail latency for synchronous query embedding + vector search |

---

### 2. Threshold Sweep (0.80 to 0.98): Hit-Rate vs. False-Hit Tradeoff

All values below are generated directly from [\`benchmarks/results/benchmark_results.json\`](benchmarks/results/benchmark_results.json). Paraphrase recall is calculated using TRUE semantic hits only (excluding false matches), where a semantic hit is TRUE only if the cache returned the entry paired with that query's duplicate. Cost saved counts true hits only (\`exactHits + trueSemanticHits\`) and assumes uniform cost per query across all LLM calls. False hits (non-duplicates, wrong-entry duplicate matches, and novel-query hits) are reported separately.

Workload: 250 exact repeats (18.5%), 500 paraphrases (37%), 500 non-duplicates (37%), 100 novel (7.4%).

| Threshold | Exact Hit Rate | True Semantic Hit Rate | Non-Dup False-Hit Rate (of ${m92.nonDuplicateQueries}) | Paraphrase Recall (of ${m92.duplicateQueries} dups) | Total False Hits (Non-Dup + Wrong-Dup + Novel) | True Hit Rate | Cost Saved (True Hits) | Semantic-Hit p50 (ms) | Semantic-Hit p95 (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
`;

  for (const r of results) {
    section += `| **${r.threshold.toFixed(2)}** | ${r.exactHitRate.toFixed(1)}% | ${r.trueSemanticHitRate.toFixed(1)}% | **${r.falseHitRate.toFixed(1)}%** (${r.nonDuplicateFalseHits}/${r.nonDuplicateQueries}) | **${r.paraphraseRecall.toFixed(1)}%** (${r.trueSemanticHits}/${r.duplicateQueries}) | ${r.falseHits} (${r.nonDuplicateFalseHits}+${r.wrongDuplicateFalseHits}+${r.novelFalseHits}) | ${r.totalHitRate.toFixed(1)}% | ${r.costSavedPercent.toFixed(1)}% | ${r.semanticHitLatencyMs.p50.toFixed(2)} ms | ${r.semanticHitLatencyMs.p95.toFixed(2)} ms |\n`;
  }

  section += `\n> **Note:** QQP contains crowd-sourcing label noise, and strict paired-ID scoring also flags cross-pair wrong-duplicate hits that are actually near-equivalent questions in the dataset (for example, *"How do I improve my English writing skills?"* matching *"how can i improve my english writing skills?"* at 0.997 cosine similarity, or *"Why does Quora always mark my questions as needing improvement?"* matching *"why does quora mark my questions as needing improvement?"* at 0.986, alongside genuine entity mismatches such as Syrian Desert vs. Gibson Desert). Some flagged 'false hits' are therefore semantically valid answers, so the reported paraphrase recall is a lower bound and the false-hit rate is an upper bound.\n<!-- BENCHMARK_END -->`;
  return section;
}

function updateReadme() {
  const resultsPath = path.join(__dirname, "results", "benchmark_results.json");
  const readmePath = path.join(__dirname, "..", "README.md");

  if (!fs.existsSync(resultsPath)) {
    throw new Error(`Missing benchmark_results.json at ${resultsPath}`);
  }

  const parsed: BenchmarkReport | RunMetrics[] = JSON.parse(fs.readFileSync(resultsPath, "utf8"));
  const results = Array.isArray(parsed) ? parsed : parsed.results;
  const machine = Array.isArray(parsed) ? undefined : parsed.machine;

  const readme = fs.readFileSync(readmePath, "utf8");

  const startMarker = "<!-- BENCHMARK_START -->";
  const endMarker = "<!-- BENCHMARK_END -->";

  const startIdx = readme.indexOf(startMarker);
  const endIdx = readme.indexOf(endMarker);

  if (startIdx === -1 || endIdx === -1) {
    throw new Error("README.md is missing <!-- BENCHMARK_START --> / <!-- BENCHMARK_END --> markers.");
  }

  const generatedSection = generateBenchmarkSection(results, machine);
  const updatedReadme =
    readme.slice(0, startIdx) +
    generatedSection +
    readme.slice(endIdx + endMarker.length);

  fs.writeFileSync(readmePath, updatedReadme, "utf8");
  console.log("Regenerated README.md benchmark tables directly from benchmark_results.json.");
}

updateReadme();
