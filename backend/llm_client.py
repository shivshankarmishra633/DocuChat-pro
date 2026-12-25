"""OpenAI-compatible LLM client wrapper supporting standard and streaming completions."""

from __future__ import annotations

from typing import Dict, Generator, List, Optional

from openai import APIConnectionError, APIError, AuthenticationError, OpenAI, RateLimitError


class LLMClientError(Exception):
    """Raised when an OpenAI-compatible LLM request fails."""


class OpenAICompatibleClient:
    """Thin wrapper over the official OpenAI Python SDK for any OpenAI-compatible endpoint."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout: float = 60.0,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        effective_key = api_key.strip() if api_key else "not-required-for-local"

        self.client = OpenAI(
            api_key=effective_key,
            base_url=base_url.strip() if base_url else "https://api.openai.com/v1",
            timeout=timeout,
        )

    def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Execute a synchronous chat completion and return the assistant text."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,  # type: ignore[arg-type]
                temperature=self.temperature if temperature is None else temperature,
                max_tokens=self.max_tokens if max_tokens is None else max_tokens,
            )
            content = response.choices[0].message.content
            return (content or "").strip()
        except AuthenticationError as exc:
            raise LLMClientError(
                "LLM authentication failed. Check OPENAI_API_KEY in your .env or Settings."
            ) from exc
        except RateLimitError as exc:
            raise LLMClientError(
                "LLM API rate limit or quota exceeded. Please try again shortly."
            ) from exc
        except APIConnectionError as exc:
            raise LLMClientError(
                "Could not connect to the LLM endpoint. Verify OPENAI_BASE_URL and network access."
            ) from exc
        except APIError as exc:
            raise LLMClientError(f"LLM API returned an error: {exc}") from exc
        except Exception as exc:
            raise LLMClientError(f"Unexpected error calling LLM: {exc}") from exc

    def stream_generate(
        self,
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Generator[str, None, None]:
        """Stream assistant tokens incrementally from an OpenAI-compatible endpoint."""
        try:
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=messages,  # type: ignore[arg-type]
                temperature=self.temperature if temperature is None else temperature,
                max_tokens=self.max_tokens if max_tokens is None else max_tokens,
                stream=True,
            )
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta and delta.content:
                    yield delta.content
        except AuthenticationError as exc:
            raise LLMClientError(
                "LLM authentication failed. Check OPENAI_API_KEY in your .env or Settings."
            ) from exc
        except RateLimitError as exc:
            raise LLMClientError(
                "LLM API rate limit or quota exceeded. Please try again shortly."
            ) from exc
        except APIConnectionError as exc:
            raise LLMClientError(
                "Could not connect to the LLM endpoint. Verify OPENAI_BASE_URL and network access."
            ) from exc
        except APIError as exc:
            raise LLMClientError(f"LLM API returned an error: {exc}") from exc
        except Exception as exc:
            raise LLMClientError(f"Unexpected streaming error calling LLM: {exc}") from exc
