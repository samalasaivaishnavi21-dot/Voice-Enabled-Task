import { useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowUpRight,
  CheckCircle2,
  CircleStop,
  Clock3,
  FileAudio,
  FileText,
  Gauge,
  Headphones,
  type LucideIcon,
  Loader2,
  Mic,
  Radio,
  Search,
  ShieldCheck,
  Sparkles,
  Square,
  Database,
} from "lucide-react";
import {
  getGetVoiceRagMetricsQueryKey,
  getGetVoiceRagStatusQueryKey,
  useGetVoiceRagMetrics,
  useGetVoiceRagStatus,
  useRunVoiceRagQuery,
} from "@workspace/api-client-react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import type {
  Evidence,
  VoiceRagQueryInputLanguage,
  VoiceRagQueryResponse,
} from "@workspace/api-client-react";
import { type ReactNode } from "react";
import { Route, Router as WouterRouter, Switch, useLocation } from "wouter";
import { ErrorBoundary } from "@/components/error-boundary";
import NotFound from "@/pages/not-found";

const languages: Array<{ code: VoiceRagQueryInputLanguage; label: string }> = [
  { code: "en-IN", label: "English" },
  { code: "hi-IN", label: "हिन्दी" },
  { code: "te-IN", label: "తెలుగు" },
  { code: "ta-IN", label: "தமிழ்" },
  { code: "kn-IN", label: "ಕನ್ನಡ" },
];
const queryClient = new QueryClient();

function getErrorMessage(error: unknown): string {
  if (error instanceof Error) return error.message.replace(/^Error:\s*/u, "");
  return "The request could not be completed.";
}

async function transcribeAudio(
  audio: Blob,
  language: VoiceRagQueryInputLanguage,
): Promise<{ transcript: string; latencyMs: number }> {
  const response = await fetch(
    `/api/voice-rag/transcribe?language=${encodeURIComponent(language)}`,
    {
      method: "POST",
      headers: { "content-type": audio.type || "application/octet-stream" },
      body: audio,
    },
  );
  const payload = (await response.json()) as { transcript?: string; latencyMs?: number; error?: string };
  if (!response.ok) throw new Error(payload.error ?? `Transcription failed with HTTP ${response.status}.`);
  if (!payload.transcript) throw new Error("Sarvam returned an empty transcript.");
  return { transcript: payload.transcript, latencyMs: payload.latencyMs ?? 0 };
}

function StatusPill({ tone, children }: { tone: "green" | "amber" | "slate"; children: ReactNode }) {
  return <span className={`status-pill status-${tone}`} data-testid="status-pill">{children}</span>;
}

function Metric({ label, value, suffix = "ms" }: { label: string; value: number | null | undefined; suffix?: string }) {
  return (
    <div className="metric">
      <span className="metric-label">{label}</span>
      <strong data-testid={`metric-${label.toLowerCase().replaceAll(" ", "-")}`}>
        {value === null || value === undefined ? "—" : `${value}${suffix}`}
      </strong>
    </div>
  );
}

function EvidenceCard({ item, index }: { item: Evidence; index: number }) {
  return (
    <article className="evidence-card" data-testid={`card-evidence-${item.id}`}>
      <div className="evidence-number">0{index + 1}</div>
      <div className="evidence-content">
        <div className="evidence-heading">
          <div>
            <h3>{item.title}</h3>
            <p>{item.source}</p>
          </div>
          <span className="score">{item.score.toFixed(3)}</span>
        </div>
        <p className="evidence-snippet">{item.snippet}</p>
        <span className="strategy">{item.strategy}</span>
      </div>
    </article>
  );
}

function Home() {
  const [language, setLanguage] = useState<VoiceRagQueryInputLanguage>("en-IN");
  const [question, setQuestion] = useState("");
  const [transcript, setTranscript] = useState("");
  const [recordingMs, setRecordingMs] = useState(0);
  const [recording, setRecording] = useState(false);
  const [audioError, setAudioError] = useState("");
  const [sttMs, setSttMs] = useState<number | null>(null);
  const [answer, setAnswer] = useState<VoiceRagQueryResponse | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const startedAtRef = useRef(0);

  const statusQuery = useGetVoiceRagStatus({
    query: {
      queryKey: getGetVoiceRagStatusQueryKey(),
      refetchInterval: 15000,
    },
  });
  const metricsQuery = useGetVoiceRagMetrics({
    query: {
      queryKey: getGetVoiceRagMetricsQueryKey(),
      refetchInterval: 15000,
    },
  });
  const queryMutation = useRunVoiceRagQuery();

  const status = statusQuery.data;
  const metrics = metricsQuery.data;
  const ready = Boolean(status?.dataset.chunks && status?.generation.mode !== "not-configured");

  useEffect(() => {
    if (!recording) return;
    const timer = window.setInterval(() => setRecordingMs(Date.now() - startedAtRef.current), 100);
    return () => window.clearInterval(timer);
  }, [recording]);

  function ask(nextQuestion: string): void {
    const normalized = nextQuestion.trim();
    if (!normalized) return;
    setAudioError("");
    setAnswer(null);
    queryMutation.mutate(
      { data: { question: normalized, language } },
      { onSuccess: (result) => setAnswer(result) },
    );
  }

  async function beginRecording(): Promise<void> {
    setAudioError("");
    if (!navigator.mediaDevices?.getUserMedia) {
      setAudioError("This browser does not expose microphone capture.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mimeType = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg"].find((type) =>
        MediaRecorder.isTypeSupported(type),
      );
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      audioChunksRef.current = [];
      recorder.ondataavailable = (event) => {
        if (event.data.size) audioChunksRef.current.push(event.data);
      };
      recorder.onstop = async () => {
        stream.getTracks().forEach((track) => track.stop());
        const blob = new Blob(audioChunksRef.current, { type: recorder.mimeType || "audio/webm" });
        if (!blob.size) {
          setAudioError("The recording was empty.");
          return;
        }
        try {
          const result = await transcribeAudio(blob, language);
          setTranscript(result.transcript);
          setQuestion(result.transcript);
          setSttMs(result.latencyMs);
          ask(result.transcript);
        } catch (error) {
          setAudioError(getErrorMessage(error));
        }
      };
      mediaRecorderRef.current = recorder;
      startedAtRef.current = Date.now();
      setRecordingMs(0);
      setRecording(true);
      recorder.start();
    } catch (error) {
      setAudioError(getErrorMessage(error));
    }
  }

  function stopRecording(): void {
    mediaRecorderRef.current?.stop();
    setRecording(false);
  }

  const errorMessage = audioError || (queryMutation.error ? getErrorMessage(queryMutation.error) : "");
  const generationLabel = status?.generation.mode === "not-configured"
    ? "Provider not configured"
    : status?.generation.model ?? "Checking provider";

  return (
    <main className="app-shell">
      <header className="topbar">
        <div className="brand-lockup">
          <div className="brand-mark"><Radio size={18} /></div>
          <div>
            <span className="eyebrow">NEHH · GOA 2026 / TASK 2</span>
            <strong>Voice RAG Studio</strong>
          </div>
        </div>
        <div className="topbar-meta">
          <StatusPill tone={ready ? "green" : "amber"}>
            <span className="dot" /> {ready ? "Live pipeline" : "Setup required"}
          </StatusPill>
          <span className="build-label">Measured, grounded answers</span>
        </div>
      </header>

      <section className="hero">
        <div className="hero-copy">
          <div className="kicker"><Sparkles size={14} /> Speak to your corpus</div>
          <h1>Ask in your language.<br /><em>Trust the evidence.</em></h1>
          <p className="hero-description">
            A voice-first retrieval pipeline for Indian languages. Sarvam transcribes, hybrid search retrieves, and a server-side model answers only when grounding passes.
          </p>
          <div className="pipeline" aria-label="Pipeline stages">
            {([
              { number: "01", label: "Capture", Icon: Mic },
              { number: "02", label: "Retrieve", Icon: Search },
              { number: "03", label: "Ground", Icon: ShieldCheck },
            ] as Array<{ number: string; label: string; Icon: LucideIcon }>).map(({ number, label, Icon }) => (
              <div className="pipeline-step" key={label}>
                <span>{number}</span><Icon size={15} /><b>{label}</b>
              </div>
            ))}
          </div>
        </div>
        <div className="readiness-card">
          <div className="readiness-header"><span>System readiness</span><Activity size={16} /></div>
          <div className="readiness-state">
            <div className={`readiness-icon ${ready ? "is-ready" : ""}`}>{ready ? <CheckCircle2 size={22} /> : <AlertTriangle size={22} />}</div>
            <div>
              <strong>{ready ? "Ready for live queries" : "Waiting for production inputs"}</strong>
              <p>{statusQuery.isLoading ? "Checking services…" : status?.dataset.mode === "not-indexed" ? "MSMARCO-XI index not installed" : generationLabel}</p>
            </div>
          </div>
          <div className="readiness-rows">
            <div><span><Database size={14} /> Corpus</span><b>{status?.dataset.chunks ?? "—"} chunks</b></div>
            <div><span><Headphones size={14} /> Sarvam STT</span><b className={status?.sarvamConfigured ? "text-green" : ""}>{status?.sarvamConfigured ? "Connected" : "Not configured"}</b></div>
            <div><span><Sparkles size={14} /> Generation</span><b>{generationLabel}</b></div>
          </div>
        </div>
      </section>

      <section className="workspace-grid">
        <div className="query-panel">
          <div className="section-heading">
            <div><span className="section-index">01</span><div><h2>Ask the corpus</h2><p>Record a question or type it below.</p></div></div>
            <StatusPill tone="slate"><Clock3 size={13} /> {recording ? "Recording" : "Ready"}</StatusPill>
          </div>
          <div className="language-row">
            <label htmlFor="language-select">Response language</label>
            <select id="language-select" data-testid="select-language" value={language} onChange={(event) => setLanguage(event.target.value as VoiceRagQueryInputLanguage)}>
              {languages.map((item) => <option value={item.code} key={item.code}>{item.label} · {item.code}</option>)}
            </select>
          </div>
          <button
            className={`record-button ${recording ? "is-recording" : ""}`}
            data-testid="button-record"
            onClick={recording ? stopRecording : beginRecording}
            type="button"
          >
            <span className="record-icon">{recording ? <Square size={20} fill="currentColor" /> : <Mic size={24} />}</span>
            <span><b>{recording ? "Stop and transcribe" : "Start voice question"}</b><small>{recording ? `${(recordingMs / 1000).toFixed(1)}s · tap to finish` : "Microphone → Sarvam Saaras v3"}</small></span>
            {recording && <span className="recording-wave"><i /><i /><i /><i /></span>}
          </button>
          <div className="or-divider"><span>or type a question</span></div>
          <form className="question-form" onSubmit={(event) => { event.preventDefault(); ask(question); }}>
            <textarea data-testid="input-question" value={question} onChange={(event) => setQuestion(event.target.value)} placeholder="What would you like to learn from the indexed corpus?" maxLength={1000} />
            <div className="form-footer">
              <span>{question.length}/1000</span>
              <button className="ask-button" data-testid="button-ask" disabled={!question.trim() || queryMutation.isPending} type="submit">
                {queryMutation.isPending ? <Loader2 size={16} className="spin" /> : <ArrowUpRight size={17} />}
                {queryMutation.isPending ? "Running pipeline…" : "Run grounded query"}
              </button>
            </div>
          </form>
          {transcript && <div className="transcript" data-testid="text-transcript"><FileAudio size={15} /><div><span>Latest transcript</span><p>{transcript}</p></div></div>}
          {errorMessage && <div className="error-banner" data-testid="status-error"><AlertTriangle size={16} /><span>{errorMessage}</span></div>}
        </div>

        <div className="answer-panel">
          <div className="section-heading">
            <div><span className="section-index">02</span><div><h2>Grounded answer</h2><p>Generated only after retrieval and verification.</p></div></div>
            {answer && <StatusPill tone="green"><CheckCircle2 size={13} /> Verified</StatusPill>}
          </div>
          {!answer && !queryMutation.isPending ? (
            <div className="empty-answer" data-testid="status-empty-answer">
              <div className="empty-orbit"><ShieldCheck size={28} /></div>
              <h3>Your answer will appear here</h3>
              <p>Evidence, claim support, and measured latency will be shown after a successful live query.</p>
            </div>
          ) : queryMutation.isPending ? (
            <div className="empty-answer loading-answer"><Loader2 size={28} className="spin" /><h3>Checking the evidence…</h3><p>Retrieval and grounding verification are running.</p></div>
          ) : answer ? (
            <div className="answer-result" data-testid="text-answer">
              <p className="answer-text">{answer.answer}</p>
              <div className="answer-meta">
                <span><ShieldCheck size={14} /> {answer.grounding.supportedClaims} supported claim{answer.grounding.supportedClaims === 1 ? "" : "s"}</span>
                <span><Sparkles size={14} /> {answer.generationMode}</span>
              </div>
            </div>
          ) : null}
        </div>
      </section>

      <section className="observability-grid">
        <div className="observability-card">
          <div className="section-heading compact"><div><span className="section-index">03</span><div><h2>Evidence trail</h2><p>Top retrieved passages with hybrid scores.</p></div></div><FileText size={17} /></div>
          {answer?.evidence?.length ? <div className="evidence-list">{answer.evidence.map((item, index) => <EvidenceCard item={item} index={index} key={item.id} />)}</div> : <div className="no-evidence"><Search size={18} /><span>Evidence appears after a grounded answer is available.</span></div>}
        </div>
        <div className="metrics-card">
          <div className="section-heading compact"><div><span className="section-index">04</span><div><h2>Latency lab</h2><p>Live samples, never fabricated.</p></div></div><Gauge size={17} /></div>
          <div className="metrics-highlight"><strong>{metrics?.percentiles.p70 ?? "—"}<small>ms</small></strong><span>p70 query latency</span></div>
          <div className="metric-grid">
            <Metric label="p50" value={metrics?.percentiles.p50} />
            <Metric label="p100" value={metrics?.percentiles.p100} />
            <Metric label="samples" value={metrics?.sampleCount} suffix="" />
            <Metric label="target" value={metrics?.targetMs} />
          </div>
          <div className="metric-note"><Activity size={14} /> {metrics?.targetDefinition ?? "Waiting for measured query samples."}</div>
          {sttMs !== null && <div className="stt-note"><Headphones size={14} /> Latest Sarvam STT: <b>{sttMs}ms</b></div>}
        </div>
      </section>

      <footer className="footer"><span>Voice RAG Studio</span><span>MSMARCO-XI · Sarvam Saaras v3 · hybrid retrieval</span></footer>
    </main>
  );
}

function Router() {
  return (
    <Switch>
      <Route path="/" component={Home} />
      <Route component={NotFound} />
    </Switch>
  );
}

function RoutedErrorBoundary({ children }: { children: ReactNode }) {
  const [location] = useLocation();
  return <ErrorBoundary resetKey={location}>{children}</ErrorBoundary>;
}

function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <WouterRouter base={import.meta.env.BASE_URL.replace(/\/$/, "")}>
        <RoutedErrorBoundary><Router /></RoutedErrorBoundary>
      </WouterRouter>
    </QueryClientProvider>
  );
}

export default App;