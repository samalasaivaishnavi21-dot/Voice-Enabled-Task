import { Router, type IRouter } from "express";
import { RunVoiceRagQueryBody } from "@workspace/api-zod";
import {
  getMetrics,
  getStatus,
  runQuery,
  transcribeAudio,
} from "../services/voice-rag";

const router: IRouter = Router();

router.get("/voice-rag/status", (_req, res) => {
  res.json(getStatus());
});

router.get("/voice-rag/metrics", (_req, res) => {
  res.json(getMetrics());
});

router.post("/voice-rag/query", async (req, res) => {
  const parsed = RunVoiceRagQueryBody.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: "Invalid query. Provide a question and supported language code." });
    return;
  }

  try {
    res.json(await runQuery(parsed.data.question, parsed.data.language));
  } catch (error) {
    req.log.warn({ err: error }, "Voice RAG query rejected");
    const message = error instanceof Error ? error.message : "Voice RAG query failed.";
    const status = /not configured|not available|not-indexed/i.test(message) ? 503 : 422;
    res.status(status).json({ error: message });
  }
});

router.post("/voice-rag/transcribe", async (req, res) => {
  const language = typeof req.query.language === "string" ? req.query.language : "";
  const contentType =
    typeof req.headers["content-type"] === "string"
      ? req.headers["content-type"].split(";")[0]
      : "application/octet-stream";
  const audio = Buffer.isBuffer(req.body) ? req.body : Buffer.alloc(0);

  try {
    res.json(await transcribeAudio(audio, language, contentType));
  } catch (error) {
    req.log.warn({ err: error }, "Voice transcription failed");
    const message = error instanceof Error ? error.message : "Voice transcription failed.";
    const status = /not configured|Sarvam returned HTTP 401|Sarvam returned HTTP 403/i.test(message)
      ? 503
      : 422;
    res.status(status).json({ error: message });
  }
});

export default router;