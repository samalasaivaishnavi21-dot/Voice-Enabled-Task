import fs from "node:fs";
import path from "node:path";

const EMBEDDING_DIMENSIONS = 128;
const TOKEN_PATTERN = /[\p{L}\p{N}]+/gu;

type InputDocument = {
  id: string;
  title: string;
  source: string;
  language?: string;
  text: string;
};

type IndexedChunk = InputDocument & {
  chunkId: string;
  strategy: string;
  start: number;
  end: number;
  tokens: string[];
  embedding: number[];
};

function usage(): never {
  console.error(
    "Usage: pnpm --filter @workspace/scripts ingest:dataset -- --input <json-or-jsonl> [--output <index.json>] [--max-chars <number>]",
  );
  process.exit(1);
}

function option(name: string, fallback?: string): string | undefined {
  const index = process.argv.indexOf(name);
  return index >= 0 ? process.argv[index + 1] : fallback;
}

function workspacePath(value: string): string {
  return path.resolve(process.env.INIT_CWD ?? process.cwd(), value);
}

function tokenize(text: string): string[] {
  return (text.toLocaleLowerCase().match(TOKEN_PATTERN) ?? []).filter(
    (token) => token.length > 1,
  );
}

function hashToken(token: string): number {
  let hash = 2166136261;
  for (let index = 0; index < token.length; index += 1) {
    hash ^= token.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return Math.abs(hash);
}

function embed(tokens: string[]): number[] {
  const vector = Array.from({ length: EMBEDDING_DIMENSIONS }, () => 0);
  for (const token of tokens) {
    const hash = hashToken(token);
    vector[hash % EMBEDDING_DIMENSIONS] += 1;
    vector[Math.floor(hash / EMBEDDING_DIMENSIONS) % EMBEDDING_DIMENSIONS] -= 0.35;
  }
  const norm = Math.sqrt(vector.reduce((sum, value) => sum + value * value, 0));
  return norm === 0 ? vector : vector.map((value) => value / norm);
}

function textValue(value: unknown): string {
  return typeof value === "string" ? value.trim() : "";
}

function normalizeDocument(value: unknown, index: number): InputDocument | null {
  if (!value || typeof value !== "object") return null;
  const record = value as Record<string, unknown>;
  const text =
    textValue(record.text) ||
    textValue(record.passage) ||
    textValue(record.contents) ||
    textValue(record.document);
  if (!text) return null;
  const id =
    textValue(record.id) ||
    textValue(record.docid) ||
    textValue(record.document_id) ||
    `document-${index + 1}`;
  return {
    id,
    title: textValue(record.title) || id,
    source: textValue(record.source) || "MSMARCO-XI",
    language: textValue(record.language) || undefined,
    text,
  };
}

function readDocuments(inputPath: string): InputDocument[] {
  const raw = fs.readFileSync(inputPath, "utf8").trim();
  if (!raw) throw new Error(`Dataset file is empty: ${inputPath}`);

  let values: unknown[];
  if (inputPath.endsWith(".jsonl") || inputPath.endsWith(".ndjson")) {
    values = raw
      .split(/\r?\n/u)
      .filter(Boolean)
      .map((line) => JSON.parse(line) as unknown);
  } else {
    const parsed = JSON.parse(raw) as unknown;
    if (Array.isArray(parsed)) values = parsed;
    else if (parsed && typeof parsed === "object" && Array.isArray((parsed as { data?: unknown[] }).data)) {
      values = (parsed as { data: unknown[] }).data;
    } else {
      throw new Error("JSON input must be an array or an object with a data array.");
    }
  }

  const documents = values
    .map((value, index) => normalizeDocument(value, index))
    .filter((document): document is InputDocument => document !== null);
  if (!documents.length) throw new Error("No documents with text were found in the dataset.");
  return documents;
}

function sentenceRanges(text: string): Array<{ text: string; start: number; end: number }> {
  const ranges: Array<{ text: string; start: number; end: number }> = [];
  const pattern = /[^.!?]+[.!?]+|[^.!?]+$/gu;
  for (const match of text.matchAll(pattern)) {
    const sentence = match[0].trim();
    if (!sentence) continue;
    const start = match.index ?? 0;
    ranges.push({ text: sentence, start, end: start + match[0].length });
  }
  return ranges;
}

function chunkDocument(document: InputDocument, maxChars: number): IndexedChunk[] {
  const sentences = sentenceRanges(document.text);
  const chunks: IndexedChunk[] = [];
  let startIndex = 0;
  let chunkIndex = 1;

  while (startIndex < sentences.length) {
    let endIndex = startIndex;
    let length = 0;
    while (
      endIndex < sentences.length &&
      (endIndex === startIndex || length + sentences[endIndex].text.length + 1 <= maxChars)
    ) {
      length += sentences[endIndex].text.length + (endIndex === startIndex ? 0 : 1);
      endIndex += 1;
    }

    const selected = sentences.slice(startIndex, endIndex);
    const text = selected.map((sentence) => sentence.text).join(" ");
    const tokens = tokenize(text);
    chunks.push({
      ...document,
      text,
      chunkId: `${document.id}-${chunkIndex}`,
      strategy: "sentence-window-overlap",
      start: selected[0].start,
      end: selected[selected.length - 1].end,
      tokens,
      embedding: embed(tokens),
    });

    chunkIndex += 1;
    const consumed = endIndex - startIndex;
    startIndex = consumed > 1 ? endIndex - 1 : endIndex;
  }
  return chunks;
}

function main(): void {
  const input = option("--input");
  if (!input) usage();
  const output = option("--output", "indexes/msmarco-xi/index.json") as string;
  const maxChars = Number(option("--max-chars", "700"));
  if (!Number.isInteger(maxChars) || maxChars < 100) {
    throw new Error("--max-chars must be an integer of at least 100.");
  }

  const inputPath = workspacePath(input);
  const outputPath = workspacePath(output);
  const documents = readDocuments(inputPath);
  const chunks = documents.flatMap((document) => chunkDocument(document, maxChars));
  fs.mkdirSync(path.dirname(outputPath), { recursive: true });
  fs.writeFileSync(
    outputPath,
    `${JSON.stringify(
      {
        dataset: "ai4bharat/MSMARCO-XI",
        sourcePath: inputPath,
        createdAt: new Date().toISOString(),
        chunking: {
          strategy: "sentence-window-overlap",
          maxChars,
          overlapSentences: 1,
        },
        documents: documents.length,
        chunks: chunks,
      },
      null,
      2,
    )}\n`,
  );
  console.log(
    JSON.stringify(
      { output: outputPath, documents: documents.length, chunks: chunks.length, maxChars },
      null,
      2,
    ),
  );
}

main();