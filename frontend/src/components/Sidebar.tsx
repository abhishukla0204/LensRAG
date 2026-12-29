import {
  AlertTriangle,
  CheckCircle2,
  Database,
  FileText,
  Image as ImageIcon,
  Loader2,
  Table2,
  Trash2,
  UploadCloud,
  X,
} from "lucide-react";
import { useRef, useState } from "react";
import type { DocumentRecord, IngestFileResult, StatsResponse } from "../types";

interface SidebarProps {
  documents: DocumentRecord[];
  stats: StatsResponse | null;
  uploading: boolean;
  ingestResults: IngestFileResult[];
  mobileOpen: boolean;
  onCloseMobile: () => void;
  onUploadFiles: (files: File[]) => void;
  onDeleteDocument: (docId: string) => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function Sidebar({
  documents,
  stats,
  uploading,
  ingestResults,
  mobileOpen,
  onCloseMobile,
  onUploadFiles,
  onDeleteDocument,
}: SidebarProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  const handleFiles = (list: FileList | null) => {
    if (!list || list.length === 0) return;
    onUploadFiles(Array.from(list));
    if (inputRef.current) inputRef.current.value = "";
  };

  return (
    <aside className={`sidebar ${mobileOpen ? "mobile-open" : ""}`}>
      <div className="brand-header">
        <img
          src="/logo-mark.png"
          alt="LensRAG logo"
          className="brand-logo"
          width={36}
          height={36}
        />
        <div style={{ flex: 1, minWidth: 0 }}>
          <div className="brand-title">LensRAG</div>
          <div className="brand-sub">Multimodal Agentic RAG</div>
        </div>
        <button className="icon-btn mobile-only mobile-sidebar-btn" onClick={onCloseMobile} aria-label="Close sidebar">
          <X size={16} />
        </button>
      </div>

      {stats && (
        <div className={`status-banner ${stats.api_key_configured ? "ok" : "warn"}`}>
          {stats.api_key_configured ? (
            <CheckCircle2 size={14} style={{ flexShrink: 0, marginTop: 1 }} />
          ) : (
            <AlertTriangle size={14} style={{ flexShrink: 0, marginTop: 1 }} />
          )}
          <span>
            {stats.api_key_configured
              ? `Gemini ready · ${
                  stats.qdrant_mode.includes("pgvector")
                    ? stats.qdrant_mode === "neon-pgvector"
                      ? "Neon pgvector"
                      : "Postgres pgvector"
                    : `${stats.qdrant_mode} Qdrant`
                }`
              : "Set GEMINI_API_KEY in .env to ingest & query"}
          </span>
        </div>
      )}

      <div
        className={`dropzone ${dragging ? "dragging" : ""}`}
        onClick={() => !uploading && inputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          handleFiles(e.dataTransfer.files);
        }}
      >
        <input
          ref={inputRef}
          type="file"
          multiple
          hidden
          accept=".pdf,.txt,.md,.markdown,.csv,.png,.jpg,.jpeg,.webp"
          onChange={(e) => handleFiles(e.target.files)}
        />
        {uploading ? (
          <Loader2 size={22} className="spin" color="#22d3ee" />
        ) : (
          <UploadCloud size={22} color="#22d3ee" />
        )}
        <div className="dropzone-title">
          {uploading ? "Parsing & summarizing..." : "Drop files or click to ingest"}
        </div>
        <div className="dropzone-hint">PDF · TXT · MD · CSV · PNG · JPG · WEBP</div>
      </div>

      {ingestResults.length > 0 && (
        <div className="ingest-log">
          {ingestResults.map((res, i) => (
            <div key={`${res.filename}-${i}`} className={`ingest-chip ${res.status}`}>
              <strong>{res.filename}</strong>: {res.message}
            </div>
          ))}
        </div>
      )}

      <div className="section-label">
        <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
          <Database size={12} /> Indexed Corpus ({documents.length})
        </span>
        {stats && <span>{stats.vector_count} vecs</span>}
      </div>

      <div className="doc-list">
        {documents.length === 0 ? (
          <div className="empty-muted">
            No documents indexed yet.
            <br />
            Upload a PDF with tables/charts, an image, or run{" "}
            <code>scripts/create_sample_docs.py</code>.
          </div>
        ) : (
          documents.map((doc) => (
            <div key={doc.document_id} className="doc-card">
              <div className="doc-card-top">
                <div className="doc-name" title={doc.filename}>
                  {doc.filename}
                </div>
                <button
                  className="icon-btn danger"
                  title="Remove document and its vectors"
                  onClick={() => onDeleteDocument(doc.document_id)}
                >
                  <Trash2 size={13} />
                </button>
              </div>
              <div style={{ fontSize: 10.5, color: "var(--text-muted)", marginTop: 2 }}>
                {doc.file_type.toUpperCase()} · {formatBytes(doc.file_size_bytes)}
                {doc.page_count ? ` · ${doc.page_count}p` : ""}
              </div>
              <div className="modality-pills">
                {doc.text_chunks > 0 && (
                  <span className="pill text">
                    <FileText size={9} /> {doc.text_chunks}
                  </span>
                )}
                {doc.table_chunks > 0 && (
                  <span className="pill table">
                    <Table2 size={9} /> {doc.table_chunks}
                  </span>
                )}
                {doc.image_chunks > 0 && (
                  <span className="pill image">
                    <ImageIcon size={9} /> {doc.image_chunks}
                  </span>
                )}
              </div>
            </div>
          ))
        )}
      </div>

      {stats && (
        <div className="telemetry-footer">
          <div className="telemetry-item">
            <span className="telemetry-key">Vision LLM</span>
            <span className="telemetry-val" title={stats.generation_model}>
              {stats.generation_model}
            </span>
          </div>
          <div className="telemetry-item">
            <span className="telemetry-key">Fast Grader</span>
            <span className="telemetry-val" title={stats.fast_model}>
              {stats.fast_model}
            </span>
          </div>
          <div className="telemetry-item">
            <span className="telemetry-key">Embeddings</span>
            <span className="telemetry-val" title={stats.embedding_model}>
              {stats.embedding_model} ({stats.embedding_dimensions}d)
            </span>
          </div>
          <div className="telemetry-item">
            <span className="telemetry-key">Features</span>
            <span className="telemetry-val">
              {stats.hybrid_search_enabled ? "RRF" : "Dense"} ·{" "}
              {stats.langsmith_enabled ? "Tracing ON" : "Trace OFF"}
            </span>
          </div>
        </div>
      )}
    </aside>
  );
}
