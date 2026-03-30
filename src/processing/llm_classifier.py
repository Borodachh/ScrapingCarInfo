"""LLM-based classification of car failure records.

Supports two backends:
- OpenRouter API (free models like Llama, Gemma)
- Ollama (local inference)

Switching is controlled by config/sources.yaml -> llm.backend.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Protocol

import httpx
import structlog
import yaml
from pydantic import BaseModel, Field

from src.utils.rate_limiter import RateLimiter

logger = structlog.get_logger()

MAX_RETRIES = 3
RETRY_BACKOFF_BASE = 2.0


class ClassificationResult(BaseModel):
    """Structured result of LLM classification for a single text."""

    component: str = "OTHER"
    sub_component: str | None = None
    failure_type: str = "OTHER"
    severity: str = "MEDIUM"
    is_warranty: bool | None = None
    mileage_km: int | None = None
    repair_cost_rub: float | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Backend Protocol & Implementations
# ---------------------------------------------------------------------------


class LLMBackend(Protocol):
    """Protocol for LLM inference backends."""

    async def complete(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.1,
    ) -> str: ...


class OpenRouterBackend:
    """OpenRouter API backend (OpenAI-compatible)."""

    def __init__(
        self,
        api_key: str,
        model: str,
        fallback_model: str | None = None,
        base_url: str = "https://openrouter.ai/api/v1",
    ) -> None:
        self.model = model
        self.fallback_model = fallback_model
        self.client = httpx.AsyncClient(
            base_url=base_url,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            timeout=60.0,
        )

    async def complete(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.1,
    ) -> str:
        """Send completion request to OpenRouter."""
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        try:
            return await self._call(payload)
        except Exception as e:
            if self.fallback_model:
                logger.warning("openrouter_fallback", error=str(e), fallback=self.fallback_model)
                payload["model"] = self.fallback_model
                return await self._call(payload)
            raise

    async def _call(self, payload: dict[str, object]) -> str:
        import asyncio

        last_error: Exception | None = None
        for attempt in range(MAX_RETRIES):
            try:
                resp = await self.client.post("/chat/completions", json=payload)
                resp.raise_for_status()
                data = resp.json()
                return data["choices"][0]["message"]["content"]  # type: ignore[no-any-return]
            except (httpx.HTTPStatusError, httpx.RequestError, KeyError, IndexError) as e:
                last_error = e
                wait = RETRY_BACKOFF_BASE ** (attempt + 1)
                logger.warning("openrouter_retry", attempt=attempt + 1, error=str(e), wait=wait)
                await asyncio.sleep(wait)

        raise RuntimeError(f"OpenRouter: all {MAX_RETRIES} retries exhausted") from last_error

    async def close(self) -> None:
        await self.client.aclose()


class OllamaBackend:
    """Ollama local inference backend."""

    def __init__(
        self,
        model: str = "llama3.1:8b",
        base_url: str = "http://localhost:11434",
    ) -> None:
        self.model = model
        self.client = httpx.AsyncClient(base_url=base_url, timeout=120.0)

    async def complete(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 512,
        temperature: float = 0.1,
    ) -> str:
        """Send completion request to Ollama."""
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
            },
        }

        resp = await self.client.post("/api/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()
        return data["message"]["content"]  # type: ignore[no-any-return]

    async def close(self) -> None:
        await self.client.aclose()


# ---------------------------------------------------------------------------
# LLM Classifier
# ---------------------------------------------------------------------------


def _load_prompts() -> dict[str, object]:
    """Load NLP prompts from config."""
    path = Path("config/nlp_prompts.yaml")
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _extract_json(text: str) -> str | None:
    """Extract JSON array or object from LLM response text."""
    # Try array first
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        return match.group(0)
    # Try single object
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        return match.group(0)
    return None


class LLMClassifier:
    """Classifies car failure texts using LLM.

    Supports batched classification for token efficiency.
    Backend is selected from config (openrouter or ollama).

    Args:
        config: LLM configuration dict from sources.yaml -> llm section.
    """

    def __init__(self, config: dict[str, object]) -> None:
        self.config = config
        self.backend = self._create_backend(config)
        self.prompts = _load_prompts()
        self.batch_size = int(config.get(str(config.get("backend", "openrouter")), {}).get("batch_size", 5))  # type: ignore[union-attr]
        rpm = int(config.get(str(config.get("backend", "openrouter")), {}).get("requests_per_minute", 20))  # type: ignore[union-attr]
        self.rate_limiter = RateLimiter(requests_per_second=rpm / 60.0)

    def _create_backend(self, config: dict[str, object]) -> LLMBackend:
        backend_name = str(config.get("backend", "openrouter"))

        if backend_name == "openrouter":
            or_cfg = config.get("openrouter", {})
            api_key = os.getenv(str(or_cfg.get("api_key_env", "OPENROUTER_API_KEY")), "")  # type: ignore[union-attr]
            if not api_key:
                raise ValueError("OPENROUTER_API_KEY env var is not set")
            return OpenRouterBackend(
                api_key=api_key,
                model=str(or_cfg.get("model", "meta-llama/llama-3.1-8b-instruct:free")),  # type: ignore[union-attr]
                fallback_model=or_cfg.get("fallback_model"),  # type: ignore[arg-type, union-attr]
                base_url=str(or_cfg.get("base_url", "https://openrouter.ai/api/v1")),  # type: ignore[union-attr]
            )
        elif backend_name == "ollama":
            ol_cfg = config.get("ollama", {})
            return OllamaBackend(
                model=str(ol_cfg.get("model", "llama3.1:8b")),  # type: ignore[union-attr]
                base_url=str(ol_cfg.get("base_url", "http://localhost:11434")),  # type: ignore[union-attr]
            )
        else:
            raise ValueError(f"Unknown LLM backend: {backend_name}")

    async def classify(self, text: str) -> ClassificationResult:
        """Classify a single text."""
        results = await self.classify_batch([text])
        return results[0] if results else ClassificationResult()

    async def classify_batch(self, texts: list[str]) -> list[ClassificationResult]:
        """Classify a batch of texts.

        Splits into sub-batches of batch_size and sends to LLM.
        """
        all_results: list[ClassificationResult] = []

        for i in range(0, len(texts), self.batch_size):
            sub_batch = texts[i : i + self.batch_size]
            results = await self._classify_sub_batch(sub_batch)
            all_results.extend(results)

        return all_results

    async def _classify_sub_batch(self, texts: list[str]) -> list[ClassificationResult]:
        """Send a sub-batch to LLM and parse results."""
        prompt_cfg = self.prompts.get("batch_classification", {}) if len(texts) > 1 else self.prompts.get("component_classification", {})

        system_msg = str(prompt_cfg.get("system", "Classify car failure texts. Return JSON."))  # type: ignore[union-attr]

        if len(texts) > 1:
            numbered = "\n".join(f"{i+1}. \"{t[:500]}\"" for i, t in enumerate(texts))
            user_template = str(prompt_cfg.get("user_template", "Texts:\n{texts}\nReturn JSON array of {count} objects."))  # type: ignore[union-attr]
            user_msg = user_template.format(texts=numbered, count=len(texts))
        else:
            user_template = str(prompt_cfg.get("user_template", 'Text: "{text}"\nReturn JSON.'))  # type: ignore[union-attr]
            user_msg = user_template.format(text=texts[0][:1000])

        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]

        async with self.rate_limiter:
            try:
                response_text = await self.backend.complete(messages)
                return self._parse_response(response_text, len(texts))
            except Exception as e:
                logger.error("llm_classify_error", error=str(e), batch_size=len(texts))
                return [ClassificationResult() for _ in texts]

    def _parse_response(self, response_text: str, expected_count: int) -> list[ClassificationResult]:
        """Parse LLM response into ClassificationResult objects."""
        json_str = _extract_json(response_text)
        if not json_str:
            logger.warning("llm_no_json_found", response=response_text[:200])
            return [ClassificationResult() for _ in range(expected_count)]

        try:
            parsed = json.loads(json_str)
        except json.JSONDecodeError:
            logger.warning("llm_json_parse_error", response=json_str[:200])
            return [ClassificationResult() for _ in range(expected_count)]

        # Normalize to list
        if isinstance(parsed, dict):
            parsed = [parsed]

        results: list[ClassificationResult] = []
        for item in parsed:
            if not isinstance(item, dict):
                results.append(ClassificationResult())
                continue
            try:
                # Normalize is_warranty field
                warranty = item.get("is_warranty")
                if isinstance(warranty, str):
                    if warranty.lower() in ("unknown", "null", "none", ""):
                        warranty = None
                    else:
                        warranty = warranty.lower() in ("true", "yes", "да")

                results.append(ClassificationResult(
                    component=str(item.get("component", "OTHER")).upper(),
                    sub_component=item.get("sub_component"),
                    failure_type=str(item.get("failure_type", "OTHER")).upper(),
                    severity=str(item.get("severity", "MEDIUM")).upper(),
                    is_warranty=warranty,
                    mileage_km=int(item["mileage_km"]) if item.get("mileage_km") is not None else None,
                    repair_cost_rub=float(item["repair_cost_rub"]) if item.get("repair_cost_rub") is not None else None,
                    confidence=min(1.0, max(0.0, float(item.get("confidence", 0.5)))),
                ))
            except (ValueError, TypeError, KeyError) as e:
                logger.warning("llm_result_parse_error", error=str(e), item=str(item)[:200])
                results.append(ClassificationResult())

        # Pad or trim to expected count
        while len(results) < expected_count:
            results.append(ClassificationResult())
        return results[:expected_count]

    async def close(self) -> None:
        """Close the backend HTTP client."""
        if hasattr(self.backend, "close"):
            await self.backend.close()  # type: ignore[union-attr]
