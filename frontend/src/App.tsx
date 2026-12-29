import { useCallback, useEffect, useState } from "react";
import {
  deleteDocument,
  fetchDocuments,
  fetchStats,
  ingestFiles,
  runQuery,
} from "./api";
import { ChatPanel } from "./components/ChatPanel";
import { EvidenceDrawer } from "./components/EvidenceDrawer";
import { Sidebar } from "./components/Sidebar";
import type {
  ChatItem,
  DocumentRecord,
  IngestFileResult,
  PipelineMode,
  StatsResponse,
} from "./types";

function newThreadId(): string {
  return `thread-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

export default function App() {
  const [documents, setDocuments] = useState<DocumentRecord[]>([]);
  const [stats, setStats] = useState<StatsResponse | null>(null);
  const [uploading, setUploading] = useState(false);
  const [ingestResults, setIngestResults] = useState<IngestFileResult[]>([]);

  const [threadId, setThreadId] = useState<string>(() => newThreadId());
  const [mode, setMode] = useState<PipelineMode>("agentic_multimodal");
  const [topK, setTopK] = useState<number>(6);
  const [messages, setMessages] = useState<ChatItem[]>([]);
  const [selectedMessageId, setSelectedMessageId] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [evidenceOpen, setEvidenceOpen] = useState(false);

  const refreshCorpus = useCallback(async () => {
    try {
      const [docs, st] = await Promise.all([fetchDocuments(), fetchStats()]);
      setDocuments(docs);
      setStats(st);
    } catch (err) {
      console.error("Failed to refresh corpus:", err);
    }
  }, []);

  useEffect(() => {
    refreshCorpus();
  }, [refreshCorpus]);

  const handleUploadFiles = async (files: File[]) => {
    setUploading(true);
    try {
      const res = await ingestFiles(files);
      setIngestResults(res.results);
      await refreshCorpus();
    } catch (err) {
      setIngestResults([
        {
          filename: files.map((f) => f.name).join(", "),
          status: "error",
          document_id: null,
          text_chunks: 0,
          table_chunks: 0,
          image_chunks: 0,
          total_chunks: 0,
          message: err instanceof Error ? err.message : "Upload failed",
        },
      ]);
    } finally {
      setUploading(false);
    }
  };

  const handleDeleteDocument = async (docId: string) => {
    try {
      await deleteDocument(docId);
      await refreshCorpus();
    } catch (err) {
      console.error("Delete failed:", err);
    }
  };

  const handleSend = async (question: string, image: File | null) => {
    const userId = `u-${Date.now()}`;
    const preview = image ? URL.createObjectURL(image) : undefined;
    setMessages((prev) => [
      ...prev,
      { id: userId, role: "user", content: question, queryImagePreview: preview },
    ]);
    setLoading(true);

    try {
      const resp = await runQuery({
        question,
        threadId,
        mode,
        topK,
        image,
      });
      const asstId = `a-${Date.now()}`;
      setMessages((prev) => [
        ...prev,
        { id: asstId, role: "assistant", content: resp.answer, response: resp },
      ]);
      setSelectedMessageId(asstId);
    } catch (err) {
      const asstId = `e-${Date.now()}`;
      setMessages((prev) => [
        ...prev,
        {
          id: asstId,
          role: "assistant",
          content: "",
          error: err instanceof Error ? err.message : "Query failed.",
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const handleNewThread = () => {
    setThreadId(newThreadId());
    setMessages([]);
    setSelectedMessageId(null);
  };

  const selectedResponse =
    messages.find((m) => m.id === selectedMessageId)?.response ||
    [...messages].reverse().find((m) => m.response)?.response ||
    null;

  const evidenceCount = selectedResponse
    ? selectedResponse.retrieved_images_b64.length +
      selectedResponse.retrieved_texts.length +
      selectedResponse.web_results.length
    : 0;

  return (
    <div className={`app-shell ${evidenceOpen ? "evidence-open" : ""}`}>
      <Sidebar
        documents={documents}
        stats={stats}
        uploading={uploading}
        ingestResults={ingestResults}
        mobileOpen={sidebarOpen}
        onCloseMobile={() => setSidebarOpen(false)}
        onUploadFiles={handleUploadFiles}
        onDeleteDocument={handleDeleteDocument}
      />

      <ChatPanel
        messages={messages}
        selectedMessageId={selectedMessageId}
        mode={mode}
        topK={topK}
        loading={loading}
        evidenceOpen={evidenceOpen}
        evidenceCount={evidenceCount}
        onModeChange={setMode}
        onTopKChange={setTopK}
        onNewThread={handleNewThread}
        onSelectMessage={(id) => {
          setSelectedMessageId(id);
          if (window.innerWidth <= 1180) setEvidenceOpen(true);
        }}
        onSend={handleSend}
        onOpenSidebar={() => setSidebarOpen(true)}
        onOpenEvidence={() => setEvidenceOpen(true)}
      />

      <EvidenceDrawer
        response={selectedResponse}
        open={evidenceOpen}
        onClose={() => setEvidenceOpen(false)}
      />
    </div>
  );
}
