"""LlamaIndex retriever backed by compartment-confined search.

Same split as the LangChain adapter: :class:`ClearanceRetrieverCore` carries the
logic with no framework dependency, and this module only wraps it.

LlamaIndex agents commonly persist long-term memory, which is exactly the
derivative channel the benchmark shows a pre-filter cannot protect. Retrieval
through this adapter is compartment-confined, but **that alone does not make an
agent built on it safe**: anything the agent writes back must also be recorded
with :meth:`clearance.lineage.LineageGraph.derive`, or the revocation GC has no
edge to follow. :func:`lineage_recording_hook` is provided for that, and the
point is called out here because it is the easy thing to forget.
"""

from __future__ import annotations

from typing import Any, Callable

from ..lineage import ArtifactKind, LineageGraph, Span
from .langchain_retriever import ClearanceRetrieverCore


def make_llamaindex_retriever(core: ClearanceRetrieverCore) -> Any:
    """Wrap a core in the installed LlamaIndex ``BaseRetriever``.

    Claim: leak-containment.
    """
    try:
        from llama_index.core.retrievers import BaseRetriever
        from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
    except ImportError as exc:  # pragma: no cover - exercised only when installed
        raise ImportError(
            "LlamaIndex is not installed. `pip install llama-index-core` to use "
            "make_llamaindex_retriever; ClearanceRetrieverCore works without it."
        ) from exc

    class ClearanceLlamaRetriever(BaseRetriever):
        """Compartment-confined LlamaIndex retriever.

        Claim: leak-containment.
        """

        def __init__(self, core: ClearanceRetrieverCore) -> None:
            self._core = core
            super().__init__()

        def _retrieve(self, query_bundle: "QueryBundle") -> list["NodeWithScore"]:
            hits = self._core.retrieve(query_bundle.query_str)
            self._core.assert_authorised([h[0] for h in hits])
            return [
                NodeWithScore(
                    node=TextNode(text=text, id_=cid, metadata=meta), score=score
                )
                for cid, text, score, meta in hits
            ]

    return ClearanceLlamaRetriever(core)


def lineage_recording_hook(lineage: LineageGraph, owner: str,
                           kind: ArtifactKind = ArtifactKind.MEMORY
                           ) -> Callable[[str, list[str], float], str]:
    """Return a callback that records agent-written text into the lineage DAG.

    Wire this into whatever an agent uses to persist memory. Without it, memory
    entries have no ancestors, the revocation walk finds nothing to purge, and
    the system behaves exactly like the leaking baseline -- while looking, from
    the outside, as if Clearance were installed.

    The returned callable takes ``(text, source_chunk_ids, timestamp)`` and
    returns the new artifact id. Attribution is whole-text: without offsets from
    the caller, the safe assumption is that every source touched every byte, so
    revoking any one source redacts the entry rather than part of it.

    Claim: revocation-propagation.
    """

    def record(text: str, source_chunk_ids: list[str], at: float) -> str:
        """Persist agent text with its source attribution attached.

        Claim: revocation-propagation.
        """
        spans = [Span(0, len(text), cid) for cid in source_chunk_ids]
        art = lineage.derive(kind, text, spans, source_chunk_ids, at=at, owner=owner)
        return art.aid

    return record


__all__ = ["lineage_recording_hook", "make_llamaindex_retriever"]
