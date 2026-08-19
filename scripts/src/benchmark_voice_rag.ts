type QueryResponse = {
  latency?: { totalMs?: number };
  error?: string;
};

function option(name: string, fallback: string): string {
  const index = process.argv.indexOf(name);
  return index >= 0 && process.argv[index + 1] ? process.argv[index + 1] : fallback;
}

function percentile(values: number[], fraction: number): number | null {
  if (!values.length) return null;
  const sorted = [...values].sort((left, right) => left - right);
  return Number(sorted[Math.min(sorted.length - 1, Math.ceil(sorted.length * fraction) - 1)].toFixed(2));
}

async function main(): Promise<void> {
  const baseUrl = option("--url", "http://localhost:8080/api/voice-rag/query");
  const question = option("--question", "What is photosynthesis?");
  const language = option("--language", "en-IN");
  const runs = Number(option("--runs", "5"));
  if (!Number.isInteger(runs) || runs < 1 || runs > 100) {
    throw new Error("--runs must be an integer between 1 and 100.");
  }

  const elapsed: number[] = [];
  const errors: string[] = [];
  for (let run = 0; run < runs; run += 1) {
    const started = performance.now();
    const response = await fetch(baseUrl, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ question, language }),
    });
    const payload = (await response.json()) as QueryResponse;
    const measuredMs = performance.now() - started;
    if (!response.ok) {
      errors.push(`run ${run + 1}: HTTP ${response.status} ${payload.error ?? "unknown error"}`);
      continue;
    }
    elapsed.push(payload.latency?.totalMs ?? measuredMs);
  }

  console.log(
    JSON.stringify(
      {
        url: baseUrl,
        question,
        language,
        requestedRuns: runs,
        successfulRuns: elapsed.length,
        errors,
        measuredMs: {
          p50: percentile(elapsed, 0.5),
          p70: percentile(elapsed, 0.7),
          p100: elapsed.length ? Number(Math.max(...elapsed).toFixed(2)) : null,
        },
        note: "Values are measured from successful live requests; failed runs are reported, not replaced.",
      },
      null,
      2,
    ),
  );
  if (errors.length) process.exitCode = 1;
}

main().catch((error) => {
  console.error(error instanceof Error ? error.message : error);
  process.exitCode = 1;
});