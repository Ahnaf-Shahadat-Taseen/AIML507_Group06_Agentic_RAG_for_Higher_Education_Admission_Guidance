"""Google Gemini API wrapper using the official google-genai SDK."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Optional, Type, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError

from src.config import AppConfig, get_config

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMConfigurationError(RuntimeError):
    """Raised when Gemini API credentials are missing or invalid."""


@dataclass
class LLMCallResult:
    """Container for an LLM response along with token/usage accounting."""

    parsed: Any
    raw_text: str
    input_tokens: int = 0
    output_tokens: int = 0
    calls_made: int = 1


class GeminiClient:
    """Thin, reliable wrapper around google-genai with Pydantic schema validation."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or get_config()
        self._client: Optional[genai.Client] = None

    @property
    def is_configured(self) -> bool:
        return self.config.has_valid_api_key

    def _get_client(self) -> genai.Client:
        if not self.is_configured:
            raise LLMConfigurationError(
                "GEMINI_API_KEY is missing or still set to the placeholder value. "
                "Please add your valid Gemini API key to the local .env file."
            )
        if self._client is None:
            self._client = genai.Client(api_key=self.config.gemini_api_key)
        return self._client

    @staticmethod
    def _extract_json_block(text: str) -> str:
        """Strip markdown code fences if present."""
        cleaned = text.strip()
        fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
        if fence_match:
            return fence_match.group(1).strip()
        return cleaned

    @staticmethod
    def _extract_usage(response: Any) -> tuple[int, int]:
        usage = getattr(response, "usage_metadata", None)
        if usage is None:
            return 0, 0
        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
        return in_tok, out_tok

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_schema: Type[T],
        temperature: float = 0.1,
        max_attempts: int = 2,
    ) -> LLMCallResult:
        """Call Gemini and validate the response against a Pydantic model."""
        client = self._get_client()
        total_in = 0
        total_out = 0
        calls = 0
        last_error: Optional[Exception] = None
        last_raw = ""

        prompt_to_send = user_prompt
        for attempt in range(1, max_attempts + 1):
            calls += 1
            try:
                response = client.models.generate_content(
                    model=self.config.gemini_model,
                    contents=prompt_to_send,
                    config=types.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=temperature,
                        response_mime_type="application/json",
                        response_schema=response_schema,
                    ),
                )
                in_tok, out_tok = self._extract_usage(response)
                total_in += in_tok
                total_out += out_tok
                last_raw = response.text or ""
                cleaned = self._extract_json_block(last_raw)
                data = json.loads(cleaned)
                parsed = response_schema.model_validate(data)
                return LLMCallResult(
                    parsed=parsed,
                    raw_text=last_raw,
                    input_tokens=total_in,
                    output_tokens=total_out,
                    calls_made=calls,
                )
            except (json.JSONDecodeError, ValidationError, Exception) as exc:
                last_error = exc
                logger.warning(
                    "Structured Gemini call attempt %d/%d failed: %s",
                    attempt,
                    max_attempts,
                    exc,
                )
                if attempt < max_attempts:
                    prompt_to_send = (
                        f"{user_prompt}\n\n"
                        f"IMPORTANT: Your previous output failed schema validation ({exc}). "
                        "Return ONLY valid JSON matching the exact requested schema."
                    )

        raise RuntimeError(
            f"Gemini structured generation failed after {max_attempts} attempts: {last_error}"
        )

    def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
    ) -> LLMCallResult:
        """Call Gemini for plain-text generation (used by Traditional RAG baseline)."""
        client = self._get_client()
        response = client.models.generate_content(
            model=self.config.gemini_model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
            ),
        )
        in_tok, out_tok = self._extract_usage(response)
        text = response.text or ""
        return LLMCallResult(
            parsed=text,
            raw_text=text,
            input_tokens=in_tok,
            output_tokens=out_tok,
            calls_made=1,
        )
