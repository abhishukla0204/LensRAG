import { Eye, FileText, Globe, Image as ImageIcon, Table2, X } from "lucide-react";
import { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { QueryResponse, RetrievedEvidence } from "../types";

interface EvidenceDrawerProps {
  response: QueryResponse | null;
  open: boolean;
  onClose: () => void;
}

type FilterKey = "all" | "image" | "table" | "text" | "web";

export function EvidenceDrawer({
  response,
  open,
  onClose,
}: EvidenceDrawerProps) {
  const [filter, setFilter] = useState<FilterKey>("all");
  const [zoomed, setZoomed] = useState<RetrievedEvidence | null>(null);

  if (!open) return null;

  const images = response?.retrieved_images_b64 || [];
  const tables = (response?.retrieved_texts || []).filter((e) => e.modality === "table");
  const texts = (response?.retrieved_texts || []).filter((e) => e.modality === "text");
  const web = response?.web_results || [];

  const showItems: RetrievedEvidence[] =
    filter === "all"
      ? [...images, ...tables, ...texts]
      : filter === "image"
      ? images
      : filter === "table"
      ? tables
      : filter === "text"
      ? texts
      : [];

  return (
    <>
      <div className="evidence-backdrop" onClick={onClose} aria-hidden="true" />
      <aside className="evidence-pane" aria-label="Visual Proof and Sources">
        <div className="evidence-header">
          <div className="evidence-title">
            <Eye size={15} color="#22d3ee" /> Visual Proof & Sources
          </div>
          <button
            className="icon-btn evidence-close-btn"
            onClick={() => {
              setZoomed(null);
              onClose();
            }}
            title="Close Visual Proof & Sources"
            aria-label="Close Visual Proof & Sources"
          >
            <X size={15} />
          </button>
        </div>

        <div className="filter-tabs">
          {(
            [
              ["all", `All (${images.length + tables.length + texts.length + web.length})`],
              ["image", `Img (${images.length})`],
              ["table", `Tbl (${tables.length})`],
              ["text", `Txt (${texts.length})`],
              ["web", `Web (${web.length})`],
            ] as [FilterKey, string][]
          ).map(([key, label]) => (
            <button
              key={key}
              className={`filter-tab ${filter === key ? "active" : ""}`}
              onClick={() => setFilter(key)}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="evidence-list">
          {!response ? (
            <div className="empty-muted">
              Ask a question to inspect the exact retrieved PDF figures, Markdown tables,
              text chunks, and RRF scores used by the Vision LLM.
            </div>
          ) : (
            <>
              {response.query_image_caption && (
                <div className="evidence-card" style={{ borderColor: "rgba(34,211,238,0.3)" }}>
                  <div className="evidence-citation" style={{ color: "var(--accent-cyan)" }}>
                    Query Image Search Caption
                  </div>
                  <div style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
                    {response.query_image_caption}
                  </div>
                </div>
              )}

              {showItems.map((item) => (
                <div key={item.asset_id} className="evidence-card">
                  <div className="evidence-card-head">
                    <span className="evidence-citation">[{item.citation_label}]</span>
                    <span className={`pill ${item.modality}`}>
                      {item.modality === "image" && <ImageIcon size={9} />}
                      {item.modality === "table" && <Table2 size={9} />}
                      {item.modality === "text" && <FileText size={9} />}
                      {item.modality}
                    </span>
                  </div>

                  <div className="evidence-scores">
                    <span>rrf={item.score.toFixed(4)}</span>
                    {item.dense_rank !== null && <span>dense#{item.dense_rank}</span>}
                    {item.sparse_rank !== null && <span>bm25#{item.sparse_rank}</span>}
                  </div>

                  {item.modality === "image" ? (
                    <>
                      <div
                        className="evidence-img-wrap"
                        onClick={() => setZoomed(item)}
                        title="Click to zoom"
                      >
                        <img
                          src={`data:${item.mime_type || "image/png"};base64,${item.raw_content}`}
                          alt={item.citation_label}
                        />
                      </div>
                      <div style={{ fontSize: 11, color: "var(--text-muted)" }}>
                        {item.summary.slice(0, 260)}
                        {item.summary.length > 260 ? "…" : ""}
                      </div>
                    </>
                  ) : item.modality === "table" ? (
                    <div className="evidence-excerpt markdown-body">
                      <ReactMarkdown remarkPlugins={[remarkGfm]}>
                        {item.raw_content}
                      </ReactMarkdown>
                    </div>
                  ) : (
                    <div className="evidence-excerpt">{item.raw_content}</div>
                  )}
                </div>
              ))}

              {(filter === "all" || filter === "web") &&
                web.map((w, idx) => (
                  <div key={`${w.url}-${idx}`} className="evidence-card">
                    <div className="evidence-card-head">
                      <a
                        href={w.url}
                        target="_blank"
                        rel="noreferrer"
                        className="evidence-citation"
                        style={{ color: "var(--accent-emerald)" }}
                      >
                        {w.title}
                      </a>
                      <span className="pill web">
                        <Globe size={9} /> web
                      </span>
                    </div>
                    <div style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
                      {w.snippet}
                    </div>
                  </div>
                ))}

              {showItems.length === 0 && (filter !== "web" || web.length === 0) && (
                <div className="empty-muted">No evidence items in this modality filter.</div>
              )}
            </>
          )}
        </div>
      </aside>

      {zoomed && (
        <div className="lightbox" onClick={() => setZoomed(null)}>
          <img
            src={`data:${zoomed.mime_type || "image/png"};base64,${zoomed.raw_content}`}
            alt={zoomed.citation_label}
            onClick={(e) => e.stopPropagation()}
          />
          <div className="lightbox-caption">
            [{zoomed.citation_label}] · Click anywhere outside to close
          </div>
        </div>
      )}
    </>
  );
}
