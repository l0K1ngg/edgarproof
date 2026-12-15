from __future__ import annotations

import math

import pytest

from edgarproof.config import Settings
from edgarproof.errors import ConfigError
from edgarproof.models import FakeLLM, HashEmbedding, build_embed_model, build_llm


def test_fake_llm_scripted_and_deterministic() -> None:
    llm = FakeLLM(responses=["a", "b"])
    assert [llm.complete("x").text for _ in range(3)] == ["a", "b", "a"]
    assert llm.prompts == ("x", "x", "x")


def test_fake_llm_stream() -> None:
    chunks = list(FakeLLM(responses=["hello big world"]).stream_complete("q"))
    assert chunks[-1].text == "hello big world"
    assert "".join(c.delta or "" for c in chunks) == "hello big world"


def test_build_llm_requires_config() -> None:
    with pytest.raises(ConfigError):
        build_llm(Settings())
    assert isinstance(build_llm(Settings(llm_provider="fake")), FakeLLM)


def test_build_llm_openai_compatible() -> None:
    llm = build_llm(
        Settings(llm_base_url="http://localhost:8000/v1", llm_model="m", llm_api_key="k")
    )
    assert llm.metadata.model_name == "m"
    assert llm.metadata.is_chat_model


def test_hash_embedding_properties() -> None:
    emb = HashEmbedding(dim=64)
    a = emb.get_text_embedding("supply chain risk")
    assert a == emb.get_text_embedding("supply chain risk")
    assert len(a) == 64
    assert math.isclose(sum(v * v for v in a), 1.0, rel_tol=1e-9)
    assert isinstance(build_embed_model(Settings(embed_provider="hash")), HashEmbedding)
