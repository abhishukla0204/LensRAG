# Deployment Guide — Free Tiers ($0/month) & AWS

Every deployment path below uses the exact code and `Dockerfile` already in this repository. Pick the option that matches your goal!

| Option | Cost / Billing Risk | Best For | Storage |
| --- | --- | --- | --- |
| **A. Local + Docker Compose** | $0 (your PC) | Development & live demos | Named Docker volumes + Qdrant server |
| **B. Hugging Face Spaces (Docker)** | **$0, zero card required** | Best permanent resume demo URL (16 GB RAM CPU!) | Embedded Qdrant + SQLite (or Neon/Supabase `pgvector`) |
| **C. Render Web Service + Vercel UI** | $0 (sleeps on idle) | Decoupled React + FastAPI architecture showcase | Embedded Qdrant / Pinecone / Neon `pgvector` |
| **D. AWS Free Tier (ECR + App Runner / EC2 / Lambda)** | Credits / $1 budget alert | Showing AWS cloud experience on your resume | Self-hosted Qdrant Docker / Neon / S3 |

---

## Step 0: Create Free-Tier Cloud Accounts (Recommended for Options B, C, D)

Cloud containers have **ephemeral disks**—if the container restarts or sleeps, local `./data/` files vanish unless backed by free cloud storage:

1. **Google AI Studio (`GEMINI_API_KEY`)** — https://aistudio.google.com/apikey  
   Free tier covers `gemini-helium`, `gemini-3.5-flash-lite`, `gemini-embedding-001`, and `gemini-embedding-2`.
- **Neon Postgres + `pgvector` (Active Cloud Option — \$0, NO Credit Card):** One serverless Postgres database (`DATABASE_URL`) replaces **Qdrant + SQLite DocStore + SQLite Checkpointer** automatically. Includes an HNSW cosine index (`idx_assets_embedding_hnsw`) and `ConnectionPool(min_size=0)` so Neon scales to zero cleanly when idle.
- **Embedded Qdrant (Local Zero-Signup Fallback):** Leave `DATABASE_URL` and `QDRANT_URL` blank to use `QDRANT_PATH=./data/qdrant` + local SQLite.
- **Qdrant Cloud note:** Qdrant Cloud now requires billing details even on its Free Tier, which is why this repo supports **Neon Postgres + `pgvector`** out of the box.
3. **LangSmith (Optional — `LANGSMITH_API_KEY`)** — https://smith.langchain.com  
   Free Developer tier: **5,000 traces/month**. Set `LANGSMITH_TRACING=true`.
4. **Groq (Optional — `GROQ_API_KEY`)** — https://console.groq.com/keys  
   If you hit Gemini free-tier RPM limits, set `GRADER_PROVIDER=groq` to offload CRAG grading & rewriting to `qwen/qwen3.8-27b` (or `openai/gpt-oss-20b`).

*(Tip: Leaving `QDRANT_URL` empty works with zero external vector DB on both local dev and Hugging Face Spaces. For cloud persistence across container rebuilds without adding a card, swap to a no-card provider like Neon/Supabase `pgvector`, Pinecone Starter, or Zilliz Cloud.)*

---

## Option A: Local Docker Compose (FastAPI + React UI + Qdrant Server)

1. Make sure **Docker Desktop** is running.
2. Copy `.env.example` to `.env` and fill in `GEMINI_API_KEY`.
3. From the project root:
   ```bash
   docker compose up --build
   ```
4. Wait ~1–2 minutes for the first build (Node builds `frontend/dist`, Python installs slim CPU wheels).
5. Open:
   - Web App: **http://localhost:8000**
   - API Docs: **http://localhost:8000/docs**
   - Qdrant Dashboard: **http://localhost:6333/dashboard**
6. Stop cleanly (keeps volumes):
   ```bash
   docker compose down
   ```

---

## Option B: Hugging Face Spaces (Easiest $0/month Public Link — Zero Billing Risk)

HF Spaces gives you a **free 2 vCPU / 16 GB RAM Docker container** with **no credit card required**.

1. Push this repo to GitHub (make sure `.env` and `data/` are gitignored!).
2. Go to https://huggingface.co/new-space:
   - **Owner / Space name:** e.g., `lensrag-multimodal`
   - **SDK:** select **Docker** → **Blank**
   - **Hardware:** **CPU basic · 2 vCPU · 16 GB · FREE**
   - **Visibility:** Public
3. Add a YAML header at the top of the `README.md` pushed to your HF Space repo:
   ```yaml
   ---
   title: LensRAG Multimodal Agentic RAG
   emoji: 🔎
   colorFrom: cyan
   colorTo: indigo
   sdk: docker
   app_port: 7860
   ---
   ```
4. In Space **Settings → Variables and secrets**, add:
   - Secret: `GEMINI_API_KEY`
   - Secret (recommended): `QDRANT_URL` and `QDRANT_API_KEY`
   - Secret (optional): `LANGSMITH_API_KEY`, `GROQ_API_KEY`, `TAVILY_API_KEY`
   - Variable: `PORT` = `7860`
   - Variable: `LANGSMITH_TRACING` = `true` (if using LangSmith)
   - Variable: `ENABLE_WEB_FALLBACK` = `true` (optional)
5. Push code to the HF Space git remote (`git remote add hf https://huggingface.co/spaces/<user>/<space>` then `git push hf main`).
6. Wait ~3 minutes for the Docker build — your live full-stack app is available at `https://<user>-<space>.hf.space`!

---

## Option C: Decoupled Hosting (Backend on Render + React UI on Vercel)

Great if you want to showcase separate frontend/backend cloud deployments!

### 1. Deploy Backend on Render
1. Go to https://dashboard.render.com → **New → Web Service** → connect your GitHub repo.
2. **Runtime:** `Docker` (uses root `Dockerfile`).
3. **Instance Type:** `Free` (512 MB RAM — keep `MAX_IMAGE_WIDTH=800` to stay comfy).
4. **Environment Variables:**
   - `GEMINI_API_KEY`
   - `QDRANT_URL`, `QDRANT_API_KEY` (required since Render free disk is ephemeral)
   - `PORT` = `8000`
   - `CORS_ORIGINS` = `https://<your-vercel-app>.vercel.app,http://localhost:5173`
   - `ENABLE_HYBRID_SEARCH` = `true`
5. Deploy and copy your Render URL: `https://lensrag-api.onrender.com`.

### 2. Deploy Frontend on Vercel
1. Go to https://vercel.com/new → import your GitHub repo.
2. Set **Root Directory** to `frontend`.
3. Add **Environment Variable:**
   - `VITE_API_URL` = `https://lensrag-api.onrender.com` (no trailing slash)
4. Deploy! (`frontend/vercel.json` already configures SPA rewrites.)
5. Go back to Render and verify `CORS_ORIGINS` contains your exact Vercel URL, then redeploy Render if you updated it.

---

## Option D: AWS Free Tier (Docker + ECR + Safety Budget Alert)

Follow these cost-safety steps **before** pushing anything to AWS:

### 1. Set a $1.00 Monthly Budget Alert FIRST
1. AWS Console → **Billing and Cost Management → Budgets → Create budget**.
2. Choose **Zero spend / Cost budget** with threshold **$1.00 USD** and your email.

### 2. Push the Image to Amazon ECR (with Lifecycle Policy!)
```bash
export AWS_REGION=us-east-1
export ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)

# Create ECR repository
aws ecr create-repository --repository-name lensrag --region $AWS_REGION

# IMPORTANT: Retain only the latest 1 image (free tier allows 500 MB/month; extra is $0.10/GB-mo)
aws ecr put-lifecycle-policy --repository-name lensrag --region $AWS_REGION \
  --lifecycle-policy-text '{"rules":[{"rulePriority":1,"description":"Keep only latest 1 image","selection":{"tagStatus":"any","countType":"imageCountMoreThan","countNumber":1},"action":{"type":"expire"}}]}'

# Login, build, tag, and push
aws ecr get-login-password --region $AWS_REGION | \
  docker login --username AWS --password-stdin ${ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com

docker build -t lensrag:latest .
docker tag lensrag:latest ${ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/lensrag:latest
docker push ${ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com/lensrag:latest
```

### 3. Run on AWS (Two Clean Free-Tier Paths)
- **AWS EC2 (`t2.micro` / `t3.micro` Free-Tier Eligible):** Launch Ubuntu 24.04, open port `8000` (or `80`/`443` via Caddy/Nginx) in Security Group, install Docker, pull from ECR (or `git clone` + `docker compose up -d`). Avoid NAT Gateways!
- **AWS App Runner / Lambda Web Adapter:** Point directly to the ECR image with `PORT=8000` and env secrets (`GEMINI_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`). Check your AWS account's active free-tier credit allowance before leaving App Runner running continuously.

---

## Troubleshooting Checklist

| Issue | Fix |
| --- | --- |
| `GEMINI_API_KEY is missing` | Copy `.env.example` → `.env` (or add secret in HF/Render dashboard) and restart. |
| `429 Rate Limit` during PDF ingestion | Free tier enforces RPM limits; our `tenacity` backoff retries automatically. For many images/tables, wait 60s or set `GRADER_PROVIDER=groq`. |
| `Qdrant collection has dimension X, expected Y` | You switched `EMBEDDING_DIMENSIONS` or `EMBEDDING_MODEL` after indexing. Delete `./data/qdrant/` (or recreate the Qdrant Cloud collection) and re-ingest. |
| `CORS error` from Vercel frontend | Ensure `CORS_ORIGINS` on backend includes the exact `https://...vercel.app` URL (no trailing slash). |
| PDF charts weren't extracted | Tiny icons (<100px) are filtered out. If a vector chart wasn't caught, lower `min_drawings` in `backend/app/ingestion/parsers.py` or upload a screenshot PNG directly. |
| Local `docker` command fails to connect | Start **Docker Desktop** on Windows and wait until the engine icon shows running. |
