"""Small generation provider contract and an OpenAI-compatible HTTP implementation."""

import asyncio
import json
import os
from dataclasses import dataclass, field
from typing import Protocol

import httpx
import tiktoken


class GenerationFailure(RuntimeError):
    pass


@dataclass(frozen=True)
class GenerationSettings:
    model: str
    encoding: str
    context_tokens: int
    output_tokens: int = 1024
    temperature: float = 0.1
    timeout: float = 30
    retries: int = 2
    base_url: str = "https://api.openai.com/v1"
    api_key: str = field(default="", repr=False)
    framing_reserve: int = 256

    def __post_init__(self):
        if not self.model or not self.encoding:
            raise ValueError("Configure the generation model and its tokenizer.")
        if min(self.context_tokens, self.output_tokens, self.timeout) <= 0:
            raise ValueError("Generation budgets and timeout must be positive.")
        if self.output_tokens + self.framing_reserve >= self.context_tokens:
            raise ValueError("Output and framing reserve exhaust the context budget.")
        if not 0 <= self.retries <= 4 or not 0 <= self.temperature <= 2 or self.framing_reserve < 64:
            raise ValueError("Invalid generation parameters.")

    @classmethod
    def environment(cls):
        return cls(
            model=os.getenv("LLM_MODEL", ""), encoding=os.getenv("LLM_TOKENIZER", ""),
            context_tokens=int(os.getenv("LLM_CONTEXT_TOKENS", "8192")),
            output_tokens=int(os.getenv("LLM_OUTPUT_TOKENS", "1024")),
            temperature=float(os.getenv("LLM_TEMPERATURE", "0.1")),
            timeout=float(os.getenv("LLM_TIMEOUT", "30")), retries=int(os.getenv("LLM_RETRIES", "2")),
            base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
            api_key=os.getenv("LLM_API_KEY", ""),
        )


@dataclass
class Completion:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None


class LLMProvider(Protocol):
    settings: GenerationSettings

    def count(self, messages: list[dict]) -> int: ...

    async def generate(self, messages: list[dict]) -> Completion: ...


class ChatProvider:
    def __init__(self, settings: GenerationSettings, transport=None):
        self.settings = settings
        self.encoding = tiktoken.get_encoding(settings.encoding)
        self.transport = transport

    def count(self, messages):
        # Count the complete serialization plus conservative message framing.
        text = json.dumps(messages, ensure_ascii=False)
        return len(self.encoding.encode_ordinary(text)) + self.settings.framing_reserve + 8 * len(messages)

    async def generate(self, messages):
        settings = self.settings
        if self.count(messages) + settings.output_tokens > settings.context_tokens:
            raise GenerationFailure("Generation input exceeds the configured context budget.")
        if settings.base_url.startswith("https://api.openai.com") and not settings.api_key:
            raise GenerationFailure("LLM_API_KEY is not configured.")
        headers = {"Authorization": f"Bearer {settings.api_key}"} if settings.api_key else {}
        for attempt in range(settings.retries + 1):
            try:
                async with httpx.AsyncClient(timeout=settings.timeout, transport=self.transport) as client:
                    response = await client.post(settings.base_url.rstrip("/") + "/chat/completions",
                        headers=headers, json={
                            "model": settings.model, "messages": messages,
                            "max_completion_tokens": settings.output_tokens,
                            "temperature": settings.temperature, "response_format": {"type": "json_object"},
                        })
                if response.status_code in {408, 429, 500, 502, 503, 504}:
                    if attempt < settings.retries:
                        await asyncio.sleep(0.2 * 2**attempt)
                        continue
                    raise GenerationFailure(f"Provider unavailable (HTTP {response.status_code}).")
                if response.is_error:
                    raise GenerationFailure(f"Provider rejected generation (HTTP {response.status_code}).")
                data = response.json()
                choice = data["choices"][0]
                if choice.get("finish_reason") != "stop":
                    raise GenerationFailure("Provider did not return a complete answer.")
                usage = data.get("usage", {})
                return Completion(choice["message"]["content"], usage.get("prompt_tokens"),
                                  usage.get("completion_tokens"))
            except httpx.TransportError:
                if attempt == settings.retries:
                    raise GenerationFailure("Provider connection failed or timed out.") from None
                await asyncio.sleep(0.2 * 2**attempt)
            except (KeyError, ValueError, TypeError, IndexError):
                raise GenerationFailure("Provider returned an invalid response.") from None
        raise GenerationFailure("Generation failed.")
