# LensRAG Engineering Notes & Hyperparameters

## Hybrid Search Configuration
We combine dense semantic search from Qdrant (`gemini-embedding-001`, 768 dimensions, manually L2-normalized) with sparse keyword retrieval via BM25Okapi using Reciprocal Rank Fusion (RRF).

- `rrf_k`: **60** (smoothing constant for rank fusion)
- `dense_weight`: **0.65**
- `sparse_weight`: **0.35**
- `chunk_size`: **800** characters with `chunk_overlap`: **120** characters

## Agentic Self-Correction Policy
1. **CRAG Context Grader**: Evaluates retrieved evidence using `gemini-3.5-flash-lite` structured JSON output. Context passes when `relevant == true` AND `score >= 0.45`.
2. **Query Rewrite Retry**: Triggered at most **1 time** (`MAX_RETRIEVAL_RETRIES=1`) when retrieval fails grading.
3. **Groundedness Audit**: Verifies every numeric claim and citation against retrieved context; triggers at most **1 regeneration pass** if `score < 0.65`.
4. **Credential Rotation Policy**: Rotate production API keys and Qdrant tokens every **90 days**.
