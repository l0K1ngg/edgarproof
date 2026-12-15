"""Cross-encoder reranking as a LlamaIndex node postprocessor."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import MetadataMode, NodeWithScore, QueryBundle
from pydantic import Field, PrivateAttr

#: ``scorer(query, passages) -> relevance scores`` (higher is better).
Scorer = Callable[[str, Sequence[str]], list[float]]


def fastembed_scorer(model_name: str, cache_dir: Path | None = None) -> Scorer:
    """ONNX cross-encoder via fastembed (CPU, no PyTorch)."""
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    model = TextCrossEncoder(model_name=model_name, cache_dir=str(cache_dir) if cache_dir else None)

    def score(query: str, passages: Sequence[str]) -> list[float]:
        return [float(s) for s in model.rerank(query, list(passages))]

    return score


class CrossEncoderRerank(BaseNodePostprocessor):
    """Rescore candidates with a cross-encoder and keep the best ``top_n``."""

    top_n: int = Field(default=5, gt=0)
    _scorer: Scorer = PrivateAttr()

    def __init__(self, scorer: Scorer, top_n: int = 5) -> None:
        super().__init__(top_n=top_n)
        self._scorer = scorer

    @classmethod
    def class_name(cls) -> str:
        return "CrossEncoderRerank"

    def _postprocess_nodes(
        self, nodes: list[NodeWithScore], query_bundle: QueryBundle | None = None
    ) -> list[NodeWithScore]:
        if query_bundle is None:
            raise ValueError("CrossEncoderRerank needs a query")
        if not nodes:
            return []
        passages = [n.node.get_content(metadata_mode=MetadataMode.EMBED) for n in nodes]
        scores = self._scorer(query_bundle.query_str, passages)
        rescored = [NodeWithScore(node=n.node, score=s) for n, s in zip(nodes, scores, strict=True)]
        rescored.sort(key=lambda n: -(n.score or 0.0))
        return rescored[: self.top_n]
