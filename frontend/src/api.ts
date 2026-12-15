import type {
  DocumentRecord,
  IngestResponse,
  PipelineMode,
  QueryResponse,
  StatsResponse,
} from "./types";

const BASE_URL = (import.meta.env.VITE_API_URL || "").replace(/\/$/, "");

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      detail = body.detail || body.message || detail;
    } catch {
      const txt = await res.text();
      if (txt) detail = txt.slice(0, 300);
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export async function fetchStats(): Promise<StatsResponse> {
  const res = await fetch(`${BASE_URL}/stats`);
  return handleJson<StatsResponse>(res);
}

export async function fetchDocuments(): Promise<DocumentRecord[]> {
  const res = await fetch(`${BASE_URL}/documents`);
  return handleJson<DocumentRecord[]>(res);
}

export async function deleteDocument(documentId: string): Promise<void> {
  const res = await fetch(`${BASE_URL}/documents/${encodeURIComponent(documentId)}`, {
    method: "DELETE",
  });
  await handleJson<{ deleted: boolean }>(res);
}

export async function ingestFiles(
  files: File[],
  overwrite = false
): Promise<IngestResponse> {
  const form = new FormData();
  for (const file of files) {
    form.append("files", file);
  }
  form.append("overwrite", String(overwrite));
  const res = await fetch(`${BASE_URL}/ingest`, {
    method: "POST",
    body: form,
  });
  return handleJson<IngestResponse>(res);
}

export async function runQuery(params: {
  question: string;
  threadId: string;
  mode: PipelineMode;
  topK: number;
  image?: File | null;
}): Promise<QueryResponse> {
  const form = new FormData();
  form.append("question", params.question);
  form.append("thread_id", params.threadId);
  form.append("mode", params.mode);
  form.append("top_k", String(params.topK));
  if (params.image) {
    form.append("image", params.image);
  }
  const res = await fetch(`${BASE_URL}/query`, {
    method: "POST",
    body: form,
  });
  return handleJson<QueryResponse>(res);
}
