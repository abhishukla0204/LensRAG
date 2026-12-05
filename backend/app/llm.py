"""Unified LLM & Embedding client built on the current `google-genai` SDK.

Uses:
- `client.interactions.create(...)` for multimodal generation, vision summarization,
  and Pydantic structured outputs (`response_format`).
- `client.models.embed_content(...)` for `gemini-embedding-001` (with L2 normalization
  when `output_dimensionality < 3072`) or `gemini-embedding-2` (native multimodal).
- Optional Groq REST offloading for fast CRAG grading/rewriting (`GRADER_PROVIDER=groq`).
"""

from __future__ import annotations

import logging
from typing import Any, Protocol, TypeVar

import httpx
import numpy as np
from google import genai
from google.genai import types
from pydantic import BaseModel
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.config import Settings

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


def _is_retryable_error(exc: BaseException) -> bool:
    """Retry transient rate limits (429), dropped keep-alive connections, and server blips."""
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status in {429, 500, 502, 503, 504}:
        return True
    msg = f"{type(exc).__name__} {exc}".lower()
    return any(
        tok in msg
        for tok in (
            "429",
            "rate limit",
            "quota",
            "503",
            "unavailable",
            "timeout",
            "disconnected",
            "remoteprotocolerror",
            "apiconnectionerror",
            "connection reset",
        )
    )


def l2_normalize(vector: list[float]) -> list[float]:
    """L2-normalize an embedding vector (required for gemini-embedding-001 when dim < 3072)."""
    arr = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr.tolist()
    return (arr / norm).tolist()


class LLMServiceProtocol(Protocol):
    """Protocol used by ingestion, LangGraph nodes, and tests (easy to mock)."""

    def embed_documents(self, texts: list[str], titles: list[str] | None = None) -> list[list[float]]: ...
    def embed_query(self, query: str) -> list[float]: ...
    def embed_image(self, image_bytes: bytes, mime_type: str, caption_hint: str = "") -> list[float]: ...
    def generate_text(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        images: list[tuple[str, str]] | None = None,
        fast: bool = False,
        temperature: float | None = None,
    ) -> str: ...
    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        system_instruction: str | None = None,
        fast: bool = True,
    ) -> T: ...


class GeminiLLMService:
    """Production client wrapping Google GenAI SDK v3+ and optional Groq grader."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._client: genai.Client | None = None

    @property
    def client(self) -> genai.Client:
        if self._client is None:
            if not self.settings.has_gemini_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is missing. Copy `.env.example` to `.env` and add your "
                    "Google AI Studio key from https://aistudio.google.com/apikey."
                )
            self._client = genai.Client(
                api_key=self.settings.gemini_api_key,
                http_options={"timeout": 25_000, "retry_options": {"attempts": 1}},
            )
        return self._client

    @property
    def is_native_embedding(self) -> bool:
        return self.settings.embedding_model == "gemini-embedding-2"

    def _should_normalize_manually(self) -> bool:
        # Official docs: gemini-embedding-2 auto-normalizes smaller MRL dims;
        # gemini-embedding-001 requires manual L2 normalization below 3072 dims.
        return (not self.is_native_embedding) and self.settings.embedding_dimensions < 3072

    @retry(
        retry=retry_if_exception(_is_retryable_error),
        wait=wait_exponential(multiplier=1.5, min=2, max=20),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def _embed_call(self, contents: Any, config: types.EmbedContentConfig) -> Any:
        return self.client.models.embed_content(
            model=self.settings.embedding_model,
            contents=contents,
            config=config,
        )

    def embed_documents(
        self, texts: list[str], titles: list[str] | None = None
    ) -> list[list[float]]:
        """Embed document chunks/summaries using the configured model conventions."""
        if not texts:
            return []

        dims = self.settings.embedding_dimensions
        if self.is_native_embedding:
            # IMPORTANT: gemini-embedding-2 aggregates a flat list into ONE embedding,
            # so embed each document item separately with inline task formatting.
            vectors: list[list[float]] = []
            config = types.EmbedContentConfig(output_dimensionality=dims)
            for idx, text in enumerate(texts):
                title = (titles[idx] if titles and idx < len(titles) else "Document").strip()
                formatted = f"title: {title} | text: {text}"
                resp = self._embed_call(contents=formatted, config=config)
                vectors.append(list(resp.embeddings[0].values))
            return vectors

        # gemini-embedding-001 returns one vector per string in a batch.
        vectors = []
        batch_size = 16
        config = types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=dims,
        )
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            resp = self._embed_call(contents=batch, config=config)
            for emb in resp.embeddings:
                vec = list(emb.values)
                if self._should_normalize_manually():
                    vec = l2_normalize(vec)
                vectors.append(vec)
        return vectors

    def embed_query(self, query: str) -> list[float]:
        """Embed a search query matching the document embedding convention."""
        dims = self.settings.embedding_dimensions
        if self.is_native_embedding:
            formatted = f"task: question answering | query: {query}"
            resp = self._embed_call(
                contents=formatted,
                config=types.EmbedContentConfig(output_dimensionality=dims),
            )
            return list(resp.embeddings[0].values)

        resp = self._embed_call(
            contents=query,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_QUERY",
                output_dimensionality=dims,
            ),
        )
        vec = list(resp.embeddings[0].values)
        if self._should_normalize_manually():
            vec = l2_normalize(vec)
        return vec

    def embed_image(self, image_bytes: bytes, mime_type: str, caption_hint: str = "") -> list[float]:
        """Embed an image natively (gemini-embedding-2) or via caption fallback."""
        dims = self.settings.embedding_dimensions
        if self.is_native_embedding:
            parts: list[Any] = [types.Part.from_bytes(data=image_bytes, mime_type=mime_type)]
            if caption_hint.strip():
                parts.insert(0, caption_hint.strip())
            resp = self._embed_call(
                contents=parts,
                config=types.EmbedContentConfig(output_dimensionality=dims),
            )
            return list(resp.embeddings[0].values)
        return self.embed_documents([caption_hint or "Image asset"])[0]

    def _call_groq_text(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        images: list[tuple[str, str]] | None = None,
        temperature: float | None = None,
    ) -> str:
        """Optional Groq vision/text fallback when Gemini returns transient 503/timeout."""
        messages: list[dict[str, Any]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        if images:
            content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
            for b64_data, mime_type in images:
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{b64_data}"},
                    }
                )
            messages.append({"role": "user", "content": content})
        else:
            messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.settings.groq_model,
            "messages": messages,
        }
        if temperature is not None:
            payload["temperature"] = temperature

        with httpx.Client(timeout=httpx.Timeout(45.0, write=60.0)) as http:
            resp = http.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.settings.groq_api_key}"},
                json=payload,
            )
            resp.raise_for_status()
            return str(resp.json()["choices"][0]["message"]["content"]).strip()

    @retry(
        retry=retry_if_exception(_is_retryable_error),
        wait=wait_exponential(multiplier=1.0, min=1, max=4),
        stop=stop_after_attempt(2),
        reraise=True,
    )
    def _interaction_call(self, kwargs: dict[str, Any]) -> Any:
        return self.client.interactions.create(**kwargs)

    def generate_text(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        images: list[tuple[str, str]] | None = None,
        fast: bool = False,
        temperature: float | None = None,
    ) -> str:
        """Generate text (optionally multimodal) via the Interactions API.

        Falls back automatically to `gemini_fast_model` (and then Groq Vision if configured)
        if the primary model hits transient 503/timeout errors on free tiers.
        """
        primary_model = self.settings.gemini_fast_model if fast else self.settings.gemini_model

        if images:
            content_input: Any = [{"type": "text", "text": prompt}]
            for b64_data, mime_type in images:
                content_input.append(
                    {"type": "image", "data": b64_data, "mime_type": mime_type}
                )
        else:
            content_input = prompt

        kwargs: dict[str, Any] = {
            "model": primary_model,
            "input": content_input,
            "store": False,
        }
        if system_instruction:
            kwargs["system_instruction"] = system_instruction

        gen_cfg: dict[str, Any] = {}
        if temperature is not None:
            gen_cfg["temperature"] = temperature
        if (not fast) and self.settings.gemini_thinking_level.strip():
            gen_cfg["thinking_level"] = self.settings.gemini_thinking_level.strip()
        if gen_cfg:
            kwargs["generation_config"] = gen_cfg

        try:
            interaction = self._interaction_call(kwargs)
            return (interaction.output_text or "").strip()
        except Exception as exc:
            if not _is_retryable_error(exc):
                raise
            if primary_model != self.settings.gemini_fast_model:
                logger.warning(
                    "Primary model %s hit transient error (%s); falling back to %s.",
                    primary_model,
                    type(exc).__name__,
                    self.settings.gemini_fast_model,
                )
                try:
                    fallback_kwargs = dict(kwargs)
                    fallback_kwargs["model"] = self.settings.gemini_fast_model
                    fallback_cfg = {k: v for k, v in gen_cfg.items() if k != "thinking_level"}
                    if fallback_cfg:
                        fallback_kwargs["generation_config"] = fallback_cfg
                    else:
                        fallback_kwargs.pop("generation_config", None)
                    interaction = self._interaction_call(fallback_kwargs)
                    return (interaction.output_text or "").strip()
                except Exception as exc2:
                    exc = exc2
            if self.settings.groq_api_key.strip():
                logger.warning(
                    "Gemini hit transient error (%s); falling back to Groq %s.",
                    type(exc).__name__,
                    self.settings.groq_model,
                )
                return self._call_groq_text(
                    prompt,
                    system_instruction=system_instruction,
                    images=images,
                    temperature=temperature,
                )
            raise

    def _call_groq_structured(
        self, prompt: str, schema: type[T], system_instruction: str | None = None
    ) -> T:
        """Optional Groq JSON-mode call for fast free-tier CRAG grading/rewriting."""
        messages: list[dict[str, str]] = []
        sys_prompt = (system_instruction or "") + (
            "\nRespond strictly with a single valid JSON object matching this JSON Schema:\n"
            f"{schema.model_json_schema()}"
        )
        messages.append({"role": "system", "content": sys_prompt.strip()})
        messages.append({"role": "user", "content": prompt})

        with httpx.Client(timeout=httpx.Timeout(45.0, write=60.0)) as http:
            resp = http.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.settings.groq_api_key}"},
                json={
                    "model": self.settings.groq_model,
                    "messages": messages,
                    "response_format": {"type": "json_object"},
                    "temperature": 0.0,
                },
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            return schema.model_validate_json(content)

    @retry(
        retry=retry_if_exception(_is_retryable_error),
        wait=wait_exponential(multiplier=1.5, min=2, max=20),
        stop=stop_after_attempt(4),
        reraise=True,
    )
    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        system_instruction: str | None = None,
        fast: bool = True,
    ) -> T:
        """Generate a validated Pydantic object using strict JSON Schema output."""
        if (
            fast
            and self.settings.grader_provider == "groq"
            and self.settings.groq_api_key.strip()
        ):
            try:
                return self._call_groq_structured(prompt, schema, system_instruction)
            except Exception as exc:
                logger.warning("Groq grader failed (%s); falling back to Gemini.", exc)

        model = self.settings.gemini_fast_model if fast else self.settings.gemini_model
        kwargs: dict[str, Any] = {
            "model": model,
            "input": prompt,
            "store": False,
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
                "schema": schema.model_json_schema(),
            },
        }
        if system_instruction:
            kwargs["system_instruction"] = system_instruction

        interaction = self.client.interactions.create(**kwargs)
        return schema.model_validate_json(interaction.output_text or "{}")
