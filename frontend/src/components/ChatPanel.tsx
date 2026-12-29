import {
  Eye,
  ImagePlus,
  Loader2,
  Menu,
  RotateCcw,
  Send,
  Sparkles,
  X,
  Zap,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { ChatItem, PipelineMode } from "../types";
import { TraceBar } from "./TraceBar";

interface ChatPanelProps {
  messages: ChatItem[];
  selectedMessageId: string | null;
  mode: PipelineMode;
  topK: number;
  loading: boolean;
  evidenceOpen: boolean;
  evidenceCount: number;
  onModeChange: (mode: PipelineMode) => void;
  onTopKChange: (topK: number) => void;
  onNewThread: () => void;
  onSelectMessage: (id: string) => void;
  onSend: (question: string, image: File | null) => void;
  onOpenSidebar: () => void;
  onOpenEvidence: () => void;
}

const STARTER_PROMPTS = [
  {
    kicker: "Chart Reading",
    text: "Which quarter had the highest revenue in the chart, and how does it compare with Q1?",
  },
  {
    kicker: "Table Extraction",
    text: "Compare total cloud segment margin and latency metrics from the benchmark table.",
  },
  {
    kicker: "Diagram Reasoning",
    text: "Walk through the ingestion and retrieval architecture diagram step by step.",
  },
  {
    kicker: "CRAG Self-Correction",
    text: "What was the exact hyperparameter 'rrf_k' used in hybrid fusion, and what is the policy?",
  },
];

export function ChatPanel({
  messages,
  selectedMessageId,
  mode,
  topK,
  loading,
  evidenceOpen,
  evidenceCount,
  onModeChange,
  onTopKChange,
  onNewThread,
  onSelectMessage,
  onSend,
  onOpenSidebar,
  onOpenEvidence,
}: ChatPanelProps) {
  const [question, setQuestion] = useState("");
  const [queryImage, setQueryImage] = useState<File | null>(null);
  const [imagePreview, setImagePreview] = useState<string | null>(null);
  const imgInputRef = useRef<HTMLInputElement>(null);
  const scrollEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    scrollEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const attachImage = (file: File | null) => {
    if (imagePreview) URL.revokeObjectURL(imagePreview);
    if (!file) {
      setQueryImage(null);
      setImagePreview(null);
      return;
    }
    setQueryImage(file);
    setImagePreview(URL.createObjectURL(file));
  };

  const submit = () => {
    const trimmed = question.trim();
    if (!trimmed || loading) return;
    onSend(trimmed, queryImage);
    setQuestion("");
    attachImage(null);
  };

  return (
    <main className="chat-pane">
      <header className="chat-topbar">
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <button
            className="icon-btn mobile-only mobile-sidebar-btn"
            onClick={onOpenSidebar}
            aria-label="Open documents sidebar"
          >
            <Menu size={18} />
          </button>

          <div className="mode-switch" role="group" aria-label="RAG pipeline mode">
            <button
              className={`mode-btn ${mode === "agentic_multimodal" ? "active" : ""}`}
              onClick={() => onModeChange("agentic_multimodal")}
              title="Hybrid Qdrant + BM25 + Vision images + CRAG self-correction"
            >
              <Sparkles size={13} /> Agentic Multimodal
            </button>
            <button
              className={`mode-btn naive ${mode === "naive_text" ? "active" : ""}`}
              onClick={() => onModeChange("naive_text")}
              title="Dense text-only baseline for live side-by-side comparison"
            >
              <Zap size={13} /> Naive Text
            </button>
          </div>
        </div>

        <div className="topbar-right">
          <label className="topk-control" title="Number of retrieved assets">
            <span>K={topK}</span>
            <input
              type="range"
              min={2}
              max={12}
              value={topK}
              onChange={(e) => onTopKChange(Number(e.target.value))}
            />
          </label>
          <button className="ghost-btn" onClick={onNewThread} title="Start new conversation thread">
            <RotateCcw size={13} /> New
          </button>
          {!evidenceOpen && (
            <button
              className="ghost-btn evidence-toggle-btn"
              onClick={onOpenEvidence}
              title="Open Visual Proof & Sources panel"
            >
              <Eye size={13} />
              <span className="label-long">Visual Proof & Sources</span>
              <span className="label-short">Sources</span>
              {evidenceCount > 0 && (
                <span className="evidence-count-badge">{evidenceCount}</span>
              )}
            </button>
          )}
        </div>
      </header>

      <div className="chat-scroll">
        {messages.length === 0 ? (
          <div className="welcome-box">
            <div className="welcome-badge">
              Summary-Indexed Multi-Vector Retriever · LangGraph CRAG
            </div>
            <h1 className="welcome-title">Ask across text, tables, charts & images</h1>
            <p className="welcome-desc">
              Upload PDFs, Markdown/text notes, CSVs, or screenshots on the left. Toggle between{" "}
              <strong>Agentic Multimodal</strong> and <strong>Naive Text</strong> to compare
              retrieval and grounded visual citations live.
            </p>
            <div className="starter-grid">
              {STARTER_PROMPTS.map((item) => (
                <button
                  key={item.kicker}
                  className="starter-card"
                  onClick={() => onSend(item.text, null)}
                >
                  <div className="starter-kicker">{item.kicker}</div>
                  <div className="starter-text">{item.text}</div>
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((msg) => (
            <div
              key={msg.id}
              className={`msg-row ${msg.role} ${
                msg.role === "assistant" && msg.id === selectedMessageId ? "selected" : ""
              }`}
            >
              <div
                className="msg-bubble"
                onClick={() => msg.role === "assistant" && onSelectMessage(msg.id)}
              >
                {msg.queryImagePreview && (
                  <img
                    src={msg.queryImagePreview}
                    alt="Uploaded query visual"
                    className="msg-query-img"
                  />
                )}

                {msg.response && <TraceBar trace={msg.response.trace} />}

                {msg.error ? (
                  <div className="error-box">{msg.error}</div>
                ) : (
                  <div className="markdown-body">
                    <ReactMarkdown remarkPlugins={[remarkGfm]}>{msg.content}</ReactMarkdown>
                  </div>
                )}

                {msg.response && (
                  <div className="msg-meta">
                    <span>{msg.response.mode === "agentic_multimodal" ? "Agentic MM" : "Naive Text"}</span>
                    <span>· {msg.response.latency_ms}ms</span>
                    <span>
                      · {msg.response.retrieved_texts.length} txt/tbl,{" "}
                      {msg.response.retrieved_images_b64.length} img
                    </span>
                    <span>· rel={msg.response.context_score.toFixed(2)}</span>
                    <span>· grd={msg.response.grounded_score.toFixed(2)}</span>
                    {msg.response.retrieval_retries > 0 && (
                      <span style={{ color: "var(--accent-amber)" }}>
                        · rewritten×{msg.response.retrieval_retries}
                      </span>
                    )}
                    {msg.response.used_web_fallback && (
                      <span style={{ color: "var(--accent-violet)" }}>· web fallback</span>
                    )}
                  </div>
                )}
              </div>
            </div>
          ))
        )}

        {loading && (
          <div className="msg-row assistant">
            <div className="msg-bubble" style={{ display: "flex", alignItems: "center", gap: 9 }}>
              <Loader2 size={15} className="spin" color="#22d3ee" />
              <span style={{ color: "var(--text-secondary)", fontSize: 13 }}>
                Running LangGraph retrieval, CRAG grading & multimodal synthesis...
              </span>
            </div>
          </div>
        )}
        <div ref={scrollEndRef} />
      </div>

      <div className="composer-wrap">
        <div className="composer">
          {imagePreview && (
            <div className="composer-preview">
              <img src={imagePreview} alt="Query attachment" />
              <span>{queryImage?.name}</span>
              <button className="icon-btn" onClick={() => attachImage(null)} aria-label="Remove image">
                <X size={13} />
              </button>
            </div>
          )}

          <div className="composer-row">
            <input
              ref={imgInputRef}
              type="file"
              accept=".png,.jpg,.jpeg,.webp"
              hidden
              onChange={(e) => {
                const file = e.target.files?.[0] || null;
                attachImage(file);
                if (imgInputRef.current) imgInputRef.current.value = "";
              }}
            />
            <button
              className="icon-btn"
              title="Attach a query image (e.g. screenshot or diagram to match against your docs)"
              onClick={() => imgInputRef.current?.click()}
              style={{ marginBottom: 4 }}
            >
              <ImagePlus size={18} />
            </button>
            <textarea
              rows={1}
              placeholder="Ask about your documents, tables, or charts… (Enter to send, Shift+Enter for newline)"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  submit();
                }
              }}
              onPaste={(e) => {
                const imgItem = Array.from(e.clipboardData.items).find((it) =>
                  it.type.startsWith("image/")
                );
                if (imgItem) {
                  const file = imgItem.getAsFile();
                  if (file) attachImage(file);
                }
              }}
            />
            <button
              className="send-btn"
              disabled={!question.trim() || loading}
              onClick={submit}
              aria-label="Send question"
            >
              <Send size={16} />
            </button>
          </div>
        </div>
      </div>
    </main>
  );
}
