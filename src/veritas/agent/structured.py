"""Call an LLM and parse a JSON object into a pydantic model (one repair retry)."""

from __future__ import annotations

import json
import re
from typing import TypeVar

from llama_index.core.llms.llm import LLM
from pydantic import BaseModel, ValidationError

from veritas.errors import VeritasError

T = TypeVar("T", bound=BaseModel)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


class StructuredOutputError(VeritasError):
    """The model did not return valid JSON for the expected schema."""


def extract_json(text: str) -> str:
    """Return the JSON object embedded in a model reply (handles code fences, prose)."""
    fenced = _FENCE.search(text)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        raise StructuredOutputError(f"No JSON object in model output: {text[:200]!r}")
    return text[start : end + 1]


def complete_json(llm: LLM, prompt: str, schema: type[T], retries: int = 1) -> tuple[T, int]:
    """Return (parsed object, number of LLM calls made)."""
    current = prompt
    last_error = ""
    for attempt in range(retries + 1):
        reply = llm.complete(current).text
        try:
            return schema.model_validate(json.loads(extract_json(reply))), attempt + 1
        except (StructuredOutputError, json.JSONDecodeError, ValidationError) as exc:
            last_error = str(exc)[:500]
            current = (
                f"{prompt}\n\nYour previous reply was invalid ({last_error}). "
                "Reply with a single valid JSON object only."
            )
    raise StructuredOutputError(f"{schema.__name__}: {last_error}")
