"""Centralized Groq LLM client for NoteWise Study Assistant.

All LLM calls in the project go through this module so the provider or model
can be swapped in one place. Never logs or prints the API key.
"""

from __future__ import annotations

import os
import random
import re
import time
from dataclasses import dataclass
from typing import Iterator

from dotenv import load_dotenv
from groq import APIConnectionError, APIError, APITimeoutError, AuthenticationError, Groq, RateLimitError

# Load .env from the project folder or current working directory if present.
load_dotenv()

DEFAULT_MODEL = "llama-3.3-70b-versatile"

# Approximate Groq USD pricing per 1M tokens (used for bonus cost counter).
# Rates are estimates; check Groq pricing page for up-to-date figures.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "mixtral-8x7b-32768": (0.24, 0.24),
    "gemma2-9b-it": (0.20, 0.20),
}


class LLMError(Exception):
    """User-friendly error raised when an LLM call cannot complete."""


@dataclass
class LLMResponse:
    """Structured result of a single LLM call including usage and latency."""

    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    approx_cost_usd: float = 0.0
    latency_s: float = 0.0


def get_model_name() -> str:
    """Return the configured Groq model name."""
    return os.getenv("GROQ_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def is_api_key_configured() -> bool:
    """Check whether GROQ_API_KEY is present without exposing its value."""
    key = os.getenv("GROQ_API_KEY", "").strip()
    return bool(key) and key != "your_groq_api_key_here"


def _mask_secrets(message: str) -> str:
    """Redact anything shaped like a Groq API key before displaying errors."""
    return re.sub(r"gsk_[A-Za-z0-9_\-]{10,}", "gsk_***REDACTED***", message)


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate approximate USD cost for a call based on token counts."""
    input_rate, output_rate = MODEL_PRICING_PER_1M.get(model, (0.59, 0.79))
    cost = (prompt_tokens * input_rate + completion_tokens * output_rate) / 1_000_000.0
    return round(cost, 8)


def _create_client(timeout: float = 45.0) -> Groq:
    """Create a configured Groq client or raise a friendly LLMError."""
    if not is_api_key_configured():
        raise LLMError(
            "GROQ_API_KEY is not set. Add it to your environment or a .env file "
            "(see .env.example) and try again."
        )
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    return Groq(api_key=api_key, timeout=timeout)


def _retry_delay(attempt: int, base_delay: float = 1.5) -> float:
    """Short exponential backoff with jitter for 429 / transient retries."""
    return base_delay * (2 ** attempt) + random.uniform(0.0, 0.4)


def generate(
    messages: list[dict[str, str]],
    temperature: float = 0.1,
    max_tokens: int = 1024,
    json_mode: bool = False,
    timeout: float = 45.0,
    max_retries: int = 3,
    model: str | None = None,
) -> LLMResponse:
    """Run a chat completion via Groq with retry/backoff on 429 rate limits."""
    model_name = model or get_model_name()
    client = _create_client(timeout=timeout)

    kwargs: dict = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    start = time.perf_counter()
    last_error: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            completion = client.chat.completions.create(**kwargs)
            latency = time.perf_counter() - start
            text = (completion.choices[0].message.content or "").strip()
            usage = getattr(completion, "usage", None)
            prompt_toks = int(getattr(usage, "prompt_tokens", 0) or 0)
            completion_toks = int(getattr(usage, "completion_tokens", 0) or 0)
            total_toks = int(getattr(usage, "total_tokens", prompt_toks + completion_toks) or 0)
            return LLMResponse(
                text=text,
                model=model_name,
                prompt_tokens=prompt_toks,
                completion_tokens=completion_toks,
                total_tokens=total_toks,
                approx_cost_usd=estimate_cost_usd(model_name, prompt_toks, completion_toks),
                latency_s=latency,
            )
        except AuthenticationError:
            raise LLMError(
                "Groq authentication failed. Please double-check that your GROQ_API_KEY is valid."
            ) from None
        except RateLimitError as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(_retry_delay(attempt))
                continue
        except (APITimeoutError, APIConnectionError) as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(_retry_delay(attempt, base_delay=1.0))
                continue
        except APIError as exc:
            status = getattr(exc, "status_code", None)
            last_error = exc
            if status in (429, 500, 502, 503, 504) and attempt < max_retries:
                time.sleep(_retry_delay(attempt))
                continue
            raise LLMError(f"Groq API error: {_mask_secrets(str(exc))}") from None
        except Exception as exc:  # pragma: no cover - defensive guard
            raise LLMError(f"Unexpected LLM error: {_mask_secrets(str(exc))}") from None

    if isinstance(last_error, RateLimitError):
        raise LLMError(
            "Groq rate limit reached (HTTP 429) even after retrying. "
            "Please wait a few seconds and try again."
        ) from None
    if isinstance(last_error, APITimeoutError):
        raise LLMError("The Groq request timed out. Please try again.") from None
    raise LLMError(f"Failed to contact Groq API: {_mask_secrets(str(last_error))}") from None


def generate_stream(
    messages: list[dict[str, str]],
    temperature: float = 0.1,
    max_tokens: int = 1024,
    timeout: float = 45.0,
    max_retries: int = 2,
    model: str | None = None,
) -> Iterator[tuple[str, LLMResponse | None]]:
    """Stream tokens from Groq.

    Yields (partial_text_delta, None) for each chunk, then ("", final_LLMResponse).
    Falls back cleanly if the provider returns a transient 429 before streaming begins.
    """
    model_name = model or get_model_name()
    client = _create_client(timeout=timeout)
    start = time.perf_counter()

    stream = None
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            stream = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
            )
            break
        except AuthenticationError:
            raise LLMError(
                "Groq authentication failed. Please double-check that your GROQ_API_KEY is valid."
            ) from None
        except RateLimitError as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(_retry_delay(attempt))
                continue
        except (APITimeoutError, APIConnectionError) as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(_retry_delay(attempt, base_delay=1.0))
                continue
        except APIError as exc:
            status = getattr(exc, "status_code", None)
            last_error = exc
            if status in (429, 500, 502, 503, 504) and attempt < max_retries:
                time.sleep(_retry_delay(attempt))
                continue
            raise LLMError(f"Groq API error: {_mask_secrets(str(exc))}") from None

    if stream is None:
        if isinstance(last_error, RateLimitError):
            raise LLMError("Groq rate limit reached (HTTP 429). Please wait and try again.") from None
        raise LLMError(f"Failed to start Groq stream: {_mask_secrets(str(last_error))}") from None

    collected: list[str] = []
    prompt_toks = 0
    completion_toks = 0
    total_toks = 0

    try:
        for chunk in stream:
            delta = ""
            if chunk.choices:
                delta = chunk.choices[0].delta.content or ""
            if delta:
                collected.append(delta)
                yield delta, None

            # Groq attaches x_groq.usage on the final streamed chunk when available.
            x_groq = getattr(chunk, "x_groq", None)
            usage = getattr(x_groq, "usage", None) or getattr(chunk, "usage", None)
            if usage:
                prompt_toks = int(getattr(usage, "prompt_tokens", 0) or 0)
                completion_toks = int(getattr(usage, "completion_tokens", 0) or 0)
                total_toks = int(getattr(usage, "total_tokens", prompt_toks + completion_toks) or 0)
    except Exception as exc:
        raise LLMError(f"Error while streaming response: {_mask_secrets(str(exc))}") from None

    full_text = "".join(collected).strip()
    latency = time.perf_counter() - start

    # Rough fallback estimate if streaming chunk lacked explicit usage metadata.
    if total_toks == 0:
        prompt_chars = sum(len(m.get("content", "")) for m in messages)
        prompt_toks = max(1, prompt_chars // 4)
        completion_toks = max(1, len(full_text) // 4) if full_text else 0
        total_toks = prompt_toks + completion_toks

    yield "", LLMResponse(
        text=full_text,
        model=model_name,
        prompt_tokens=prompt_toks,
        completion_tokens=completion_toks,
        total_tokens=total_toks,
        approx_cost_usd=estimate_cost_usd(model_name, prompt_toks, completion_toks),
        latency_s=latency,
    )
