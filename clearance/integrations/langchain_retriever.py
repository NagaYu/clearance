"""LangChain retriever backed by compartment-confined search.

The adapter is split in two on purpose:

* :class:`ClearanceRetrieverCore` holds all the logic and has **no LangChain
  dependency**, so it is unit-testable in an environment with no framework
  installed -- which is where the isolation properties actually get verified.
* :func:`make_langchain_retriever` wraps that core in whatever
  ``BaseRetriever`` the installed LangChain version provides.

The security-relevant detail is the ``resolve_subject`` callable. LangChain
chains are typically built once and invoked many times; a retriever holding a
captured ``Subject`` would keep serving a user's pre-revocation authority for
the lifetime of the chain. Resolving per call makes a revocation take effect on
the very next query.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from ..ann import HighSelectivityANN
from ..index import StructuralIsolationIndex
from ..leak_guard import ExistenceLeakGuard, GuardConfig
from ..types import Corpus, Hit, Subject


@dataclass
class ClearanceRetrieverCore:
    """Framework-free retriever: embed, search inside the subject's compartments.

    Claim: leak-containment, recall-preservation.
    """

    index: StructuralIsolationIndex
    corpus: Corpus
    embed: Callable[[str], np.ndarray]
    resolve_subject: Callable[[], Subject]
    k: int = 4
    guard: ExistenceLeakGuard | None = None

    def __post_init__(self) -> None:
        self.ann = HighSelectivityANN(self.index)
        self.guard = self.guard or ExistenceLeakGuard(GuardConfig())

    def retrieve(self, query: str) -> list[tuple[str, str, float, dict]]:
        """Return ``(chunk_id, text, score, metadata)`` for one query.

        Authority is resolved *now*, not at construction time.

        Claim: leak-containment.
        """
        subj = self.resolve_subject()
        qv = self.embed(query)
        hits = self.ann.search(subj, qv, k=self.k)
        out = []
        scores = self.guard.normalise([s for _, s, _ in hits])
        for (row, _, cid), score in zip(hits, scores):
            ch = self.corpus.chunks[row]
            out.append((ch.chunk_id, ch.text, float(score), {
                "chunk_id": ch.chunk_id,
                "doc_id": ch.doc_id,
                "compartment": int(cid),
                "sensitivity": ch.sensitivity,
                "source": self.corpus.documents[ch.doc_id].title,
            }))
        return out

    def assert_authorised(self, chunk_ids: list[str]) -> None:
        """Defence in depth: re-check every returned id against the policy.

        Structural isolation already makes an unauthorised result unreachable,
        so this should never fire. It exists because a silent regression in the
        index would otherwise be invisible at the framework boundary, and a
        loud failure is preferable to a quiet leak.

        Claim: leak-containment.
        """
        subj = self.resolve_subject()
        bad = [c for c in chunk_ids if not self.corpus.chunk(c).policy.permits(subj)]
        if bad:
            raise RuntimeError(
                f"Clearance invariant violated: unauthorised chunks returned {bad}")


def make_langchain_retriever(core: ClearanceRetrieverCore) -> Any:
    """Wrap a core in the installed LangChain ``BaseRetriever``.

    Raises a clear ``ImportError`` naming the package to install rather than
    failing deep inside an optional import.

    Claim: infrastructure.
    """
    try:
        from langchain_core.callbacks import CallbackManagerForRetrieverRun
        from langchain_core.documents import Document
        from langchain_core.retrievers import BaseRetriever
    except ImportError as exc:  # pragma: no cover - exercised only when installed
        raise ImportError(
            "LangChain is not installed. `pip install langchain-core` to use "
            "make_langchain_retriever; ClearanceRetrieverCore works without it."
        ) from exc

    class ClearanceRetriever(BaseRetriever):
        """Compartment-confined LangChain retriever.

        Claim: leak-containment.
        """

        core_: Any = None

        class Config:
            arbitrary_types_allowed = True

        def _get_relevant_documents(
            self, query: str, *, run_manager: "CallbackManagerForRetrieverRun" = None
        ) -> list["Document"]:
            hits = self.core_.retrieve(query)
            self.core_.assert_authorised([h[0] for h in hits])
            return [Document(page_content=text, metadata={**meta, "score": score})
                    for _cid, text, score, meta in hits]

    return ClearanceRetriever(core_=core)


__all__ = ["ClearanceRetrieverCore", "make_langchain_retriever"]
