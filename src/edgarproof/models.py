"""Model factories: LLMs (OpenAI-compatible or fake) and embedding models.

Tests and CI use :class:`FakeLLM` and :class:`HashEmbedding` so they run fully
offline and deterministically.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Any

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms import (
    CompletionResponse,
    CompletionResponseGen,
    CustomLLM,
    LLMMetadata,
)
from llama_index.core.llms.callbacks import llm_completion_callback
from llama_index.core.llms.llm import LLM
from pydantic import Field, PrivateAttr

from edgarproof.config import Settings
from edgarproof.errors import ConfigError

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class HashEmbedding(BaseEmbedding):
    """Deterministic feature-hashing embedding (offline, no model download).

    Not semantically strong, but stable across runs and platforms, which makes it
    ideal for unit tests and smoke tests.
    """

    dim: int = Field(default=256, gt=0)

    @classmethod
    def class_name(cls) -> str:
        return "HashEmbedding"

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for token in _TOKEN_RE.findall(text.lower()):
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[bucket] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embed(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._embed(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embed(text)

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]


class FakeLLM(CustomLLM):
    """Deterministic scripted LLM for tests.

    Routing, in order of precedence:

    * ``script``: maps a marker substring (e.g. "TASK: PLAN") to a queue of replies;
      the first marker found in the prompt is used and its last reply repeats;
    * ``responses``: replies in order (cycling);
    * otherwise echoes a fixed prefix plus the tail of the prompt.
    """

    responses: list[str] = Field(default_factory=list)
    script: dict[str, list[str]] = Field(default_factory=dict)
    _script_pos: dict[str, int] = PrivateAttr(default_factory=dict)
    context_window: int = 32_768
    _calls: int = PrivateAttr(default=0)
    _prompts: list[str] = PrivateAttr(default_factory=list)

    @classmethod
    def class_name(cls) -> str:
        return "FakeLLM"

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            model_name="fake", context_window=self.context_window, is_chat_model=False
        )

    @property
    def prompts(self) -> Sequence[str]:
        """Prompts received so far (for assertions)."""
        return tuple(self._prompts)

    def _next(self, prompt: str) -> str:
        self._prompts.append(prompt)
        for marker, replies in self.script.items():
            if marker in prompt and replies:
                pos = self._script_pos.get(marker, 0)
                self._script_pos[marker] = pos + 1
                self._calls += 1
                return replies[min(pos, len(replies) - 1)]
        if self.responses:
            text = self.responses[self._calls % len(self.responses)]
        else:
            text = "FAKE: " + prompt[-200:]
        self._calls += 1
        return text

    @llm_completion_callback()
    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        return CompletionResponse(text=self._next(prompt))

    @llm_completion_callback()
    def stream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponseGen:
        text = self._next(prompt)

        def gen() -> CompletionResponseGen:
            acc = ""
            for word in text.split(" "):
                delta = word if not acc else " " + word
                acc += delta
                yield CompletionResponse(text=acc, delta=delta)

        return gen()


def build_llm(settings: Settings) -> LLM:
    """Build the configured LLM.

    Any OpenAI-compatible server works (OpenAI, DeepSeek, Qwen/DashScope, vLLM,
    Ollama, LM Studio, ...) through ``EDGARPROOF_LLM_BASE_URL``/``_API_KEY``/``_MODEL``.
    """
    if settings.llm_provider == "fake":
        return FakeLLM()
    if not settings.llm_base_url or not settings.llm_model:
        raise ConfigError(
            "No LLM configured. Set EDGARPROOF_LLM_BASE_URL and EDGARPROOF_LLM_MODEL "
            "(and EDGARPROOF_LLM_API_KEY if required), or EDGARPROOF_LLM_PROVIDER=fake."
        )
    from llama_index.llms.openai_like import OpenAILike

    api_key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else "EMPTY"
    llm: LLM = OpenAILike(
        model=settings.llm_model,
        api_base=settings.llm_base_url,
        api_key=api_key,
        temperature=settings.llm_temperature,
        context_window=settings.llm_context_window,
        timeout=settings.llm_timeout_s,
        is_chat_model=True,
        is_function_calling_model=True,
    )
    return llm


def build_embed_model(settings: Settings) -> BaseEmbedding:
    """Build the configured embedding model (local CPU by default, no API key)."""
    if settings.embed_provider == "hash":
        return HashEmbedding(dim=settings.hash_embed_dim)
    from llama_index.embeddings.fastembed import FastEmbedEmbedding

    settings.model_cache_dir.mkdir(parents=True, exist_ok=True)
    embed: BaseEmbedding = FastEmbedEmbedding(
        model_name=settings.embed_model, cache_dir=str(settings.model_cache_dir)
    )
    return embed
