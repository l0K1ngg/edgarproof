"""Call an LLM and parse a JSON object into a pydantic model (one repair retry)."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, TypeVar

from llama_index.core.base.llms.types import CompletionResponse
from llama_index.core.llms.llm import LLM
from pydantic import BaseModel, ValidationError

from edgarproof.errors import EdgarProofError

T = TypeVar("T", bound=BaseModel)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


class StructuredOutputError(EdgarProofError):
    """The model did not return valid JSON for the expected schema."""


@dataclass
class UsageMeter:
    """Token and call counts of the LLM calls made inside one graph node."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated: bool = False

    def record(self, prompt: str, response: CompletionResponse) -> None:
        self.calls += 1
        usage = usage_from_response(response)
        if usage is None:
            # Provider reported nothing (e.g. FakeLLM, some local servers): ~4 chars/token.
            self.estimated = True
            usage = (math.ceil(len(prompt) / 4), math.ceil(len(response.text) / 4))
        self.prompt_tokens += usage[0]
        self.completion_tokens += usage[1]


_CURRENT_METER: ContextVar[UsageMeter | None] = ContextVar("edgarproof_usage_meter", default=None)


@contextmanager
def metered() -> Iterator[UsageMeter]:
    """Collect usage of every :func:`complete_json` call made in this context."""
    meter = UsageMeter()
    token = _CURRENT_METER.set(meter)
    try:
        yield meter
    finally:
        _CURRENT_METER.reset(token)


def _get(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


def usage_from_response(response: CompletionResponse) -> tuple[int, int] | None:
    """(prompt, completion) tokens reported by an OpenAI-compatible provider, if any."""
    usage = _get(response.raw, "usage") if response.raw is not None else None
    if usage is None:
        usage = response.additional_kwargs or None
    if usage is None:
        return None
    prompt, completion = _get(usage, "prompt_tokens"), _get(usage, "completion_tokens")
    if isinstance(prompt, int) and isinstance(completion, int):
        return prompt, completion
    return None


def extract_json(text: str) -> str:
    """Return the JSON object embedded in a model reply (handles code fences, prose)."""
    fenced = _FENCE.search(text)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise StructuredOutputError(f"No JSON object in model output: {text[:200]!r}")
    try:  # the first complete object, so a second object or trailing text is ignored
        _, stop = json.JSONDecoder().raw_decode(text, start)
        return text[start:stop]
    except json.JSONDecodeError:
        return text[start : end + 1]


def complete_json(llm: LLM, prompt: str, schema: type[T], retries: int = 1) -> tuple[T, int]:
    """Return (parsed object, number of LLM calls made)."""
    current = prompt
    last_error = ""
    for attempt in range(retries + 1):
        response = llm.complete(current)
        meter = _CURRENT_METER.get()
        if meter is not None:
            meter.record(current, response)
        reply = response.text
        try:
            return schema.model_validate(json.loads(extract_json(reply))), attempt + 1
        except (StructuredOutputError, json.JSONDecodeError, ValidationError) as exc:
            last_error = str(exc)[:500]
            current = (
                f"{prompt}\n\nYour previous reply was invalid ({last_error}). "
                "Reply with a single valid JSON object only."
            )
    raise StructuredOutputError(f"{schema.__name__}: {last_error}")
