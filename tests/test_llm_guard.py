"""Hard LLM-call timeouts, bounded retries and run resumption: nothing here may hang."""

from __future__ import annotations

import time
from typing import Any

import pytest
from llama_index.core.base.llms.types import CompletionResponse, LLMMetadata

from edgarproof.config import Settings
from edgarproof.errors import ConfigError, LLMTimeoutError
from edgarproof.models import GuardedLLM, build_llm, call_with_deadline


class _Stub:
    """Stands in for the real client: scripted per-call behaviour."""

    metadata = LLMMetadata(model_name="stub")

    def __init__(self, *steps: Any) -> None:
        self.steps = list(steps)
        self.calls = 0

    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        step = self.steps[min(self.calls, len(self.steps) - 1)]
        self.calls += 1
        if callable(step):
            return step()  # type: ignore[no-any-return]
        raise step


def _guard(stub: _Stub, **kw: Any) -> tuple[GuardedLLM, list[float]]:
    slept: list[float] = []
    llm = GuardedLLM(inner=stub, **kw)
    llm._sleep = slept.append
    return llm, slept


def test_call_with_deadline_returns_raises_and_times_out() -> None:
    assert call_with_deadline(lambda: 7, 1.0) == 7
    with pytest.raises(ValueError, match="boom"):
        call_with_deadline(lambda: (_ for _ in ()).throw(ValueError("boom")), 1.0)
    start = time.perf_counter()
    with pytest.raises(TimeoutError):
        call_with_deadline(lambda: time.sleep(3), 0.1)
    assert time.perf_counter() - start < 1.0  # gave up at the deadline, did not wait for the call


def _hang() -> CompletionResponse:
    time.sleep(3)
    return CompletionResponse(text="late")


def test_hung_call_times_out_after_bounded_retries_with_backoff() -> None:
    stub = _Stub(_hang)
    llm, slept = _guard(stub, timeout_s=0.05, max_retries=2, backoff_s=0.5)
    with pytest.raises(LLMTimeoutError, match="3 attempt"):
        llm.complete("p")
    assert stub.calls == 3
    assert slept == [0.5, 1.0]  # doubles each time, none after the last attempt


def test_transient_failure_is_retried_then_succeeds() -> None:
    ok = lambda: CompletionResponse(text="ok")  # noqa: E731
    stub = _Stub(ConnectionError("reset"), ok)
    llm, slept = _guard(stub, timeout_s=5, max_retries=2, backoff_s=1.0)
    assert llm.complete("p").text == "ok"
    assert stub.calls == 2 and slept == [1.0]


def test_client_errors_are_not_retried() -> None:
    class UnauthorizedError(Exception):
        status_code = 401

    stub = _Stub(UnauthorizedError("bad key"))
    llm, slept = _guard(stub, timeout_s=5, max_retries=3, backoff_s=1.0)
    with pytest.raises(UnauthorizedError):
        llm.complete("p")
    assert stub.calls == 1 and slept == []


def test_build_llm_wires_the_timeout_and_disables_client_side_retries() -> None:
    assert Settings.model_fields["llm_timeout_s"].default == 180.0
    settings = Settings(
        llm_base_url="http://127.0.0.1:9/v1", llm_model="m", llm_timeout_s=42, llm_max_retries=2
    )
    llm = build_llm(settings)
    assert isinstance(llm, GuardedLLM)
    assert llm.timeout_s == 42.0 and llm.max_retries == 2
    assert llm.inner.timeout == 42.0
    assert llm.inner.max_retries == 0  # otherwise 4 x timeout could pass before the error
    with pytest.raises(ConfigError):
        build_llm(Settings())


def test_build_llm_caps_generated_tokens_per_call() -> None:
    assert Settings.model_fields["llm_max_tokens"].default == 2048
    url = "http://127.0.0.1:9/v1"
    llm = build_llm(Settings(llm_base_url=url, llm_model="m"))
    assert isinstance(llm, GuardedLLM)
    assert llm.inner.max_tokens == 2048
    for cap, expected in ((512, 512), (0, None)):
        capped = build_llm(Settings(llm_base_url=url, llm_model="m", llm_max_tokens=cap))
        assert isinstance(capped, GuardedLLM)
        assert capped.inner.max_tokens == expected
