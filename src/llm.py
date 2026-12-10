"""LLM adapter. Tests use MockProvider; real requests use OpenAI when configured."""
from __future__ import annotations

import json
import os
from typing import Any, Protocol

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from .schemas import DetectiveAnswer, parse_answer, validate_evidence


class LLMUnavailableError(RuntimeError):
    """Raised when the configured language model cannot be reached."""


class Provider(Protocol):
    def generate(self, system_prompt: str, user_prompt: str) -> str: ...


class MockProvider:
    """Deterministic provider for offline development and automated tests."""
    def __init__(self, response: str | dict[str, Any] | None = None):
        self.response = response or {
            "answer": "В 16:05:14 по UTC+3.",
            "status": "entailed",
            "confidence": 0.95,
            "evidence_ids": ["C05", "C08"],
            "counterevidence_ids": [],
            "explanation": "Технический журнал фиксирует время принудительного обновления.",
        }

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        return self.response if isinstance(self.response, str) else json.dumps(self.response, ensure_ascii=False)


class OpenAIProvider:
    def __init__(self, api_key: str | None = None, model: str | None = None, timeout: float = 45.0):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        self.timeout = timeout
        if not self.api_key:
            raise LLMUnavailableError("OPENAI_API_KEY is not set")

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=self.api_key, timeout=self.timeout)
            result = client.chat.completions.create(
                model=self.model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            content = result.choices[0].message.content
            if not content:
                raise LLMUnavailableError("The model returned an empty response")
            return content
        except LLMUnavailableError:
            raise
        except Exception as exc:
            raise LLMUnavailableError(f"LLM request failed: {exc}") from exc


def _load_system_prompt(path: str | None = None) -> str:
    prompt_path = path or os.path.join(os.path.dirname(os.path.dirname(__file__)), "prompts", "system_prompt.txt")
    try:
        with open(prompt_path, encoding="utf-8") as file:
            return file.read()
    except OSError as exc:
        raise FileNotFoundError(f"Cannot read system prompt: {prompt_path}") from exc


def run_llm(
    question: str,
    context: dict[str, Any],
    provider: Provider | None = None,
    prompt_path: str | None = None,
) -> DetectiveAnswer:
    """Generate, parse and validate one answer against the supplied context."""
    provider = provider or OpenAIProvider()
    system_prompt = _load_system_prompt(prompt_path)
    user_prompt = json.dumps({"question": question, "context": context}, ensure_ascii=False, indent=2)
    raw = provider.generate(system_prompt, user_prompt)
    answer = parse_answer(raw)
    return validate_evidence(answer, context)
