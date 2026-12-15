export type Modality = "text" | "table" | "image";
export type PipelineMode = "agentic_multimodal" | "naive_text";

export interface DocumentRecord {
  document_id: string;
  filename: string;
  file_type: string;
  file_hash: string;
  file_size_bytes: number;
  page_count: number | null;
  text_chunks: number;
  table_chunks: number;
  image_chunks: number;
  total_chunks: number;
  created_at: string;
}

export interface IngestFileResult {
  filename: string;
  status: "ingested" | "skipped_duplicate" | "error";
  document_id: string | null;
  text_chunks: number;
  table_chunks: number;
  image_chunks: number;
  total_chunks: number;
  message: string;
}

export interface IngestResponse {
  results: IngestFileResult[];
  total_ingested_chunks: number;
}

export interface RetrievedEvidence {
  asset_id: string;
  document_id: string;
  filename: string;
  modality: Modality;
  page_number: number | null;
  element_index: number;
  raw_content: string;
  mime_type: string;
  summary: string;
  score: number;
  dense_rank: number | null;
  sparse_rank: number | null;
  citation_label: string;
}

export interface WebResult {
  title: string;
  url: string;
  snippet: string;
}

export interface TraceStep {
  node: string;
  status: "ok" | "retry" | "fallback" | "skip";
  duration_ms: number;
  detail: string;
}

export interface QueryResponse {
  answer: string;
  thread_id: string;
  mode: PipelineMode;
  search_query: string;
  query_image_caption: string | null;
  context_relevant: boolean;
  context_score: number;
  grounded: boolean;
  grounded_score: number;
  retrieval_retries: number;
  grounded_retries: number;
  used_web_fallback: boolean;
  retrieved_texts: RetrievedEvidence[];
  retrieved_images_b64: RetrievedEvidence[];
  web_results: WebResult[];
  trace: TraceStep[];
  latency_ms: number;
}

export interface StatsResponse {
  document_count: number;
  asset_count: number;
  text_chunks: number;
  table_chunks: number;
  image_chunks: number;
  vector_count: number;
  embedding_mode: string;
  embedding_model: string;
  embedding_dimensions: number;
  generation_model: string;
  fast_model: string;
  qdrant_mode: string;
  hybrid_search_enabled: boolean;
  groundedness_check_enabled: boolean;
  web_fallback_enabled: boolean;
  langsmith_enabled: boolean;
  api_key_configured: boolean;
}

export interface ChatItem {
  id: string;
  role: "user" | "assistant";
  content: string;
  queryImagePreview?: string;
  response?: QueryResponse;
  error?: string;
}
