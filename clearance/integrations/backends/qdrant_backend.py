"""Qdrant backend: one collection per access-equivalence class.

Why collections rather than a payload filter
--------------------------------------------
Qdrant's documented multi-tenancy pattern is a payload index on a tenant key
plus a filter at query time. That is efficient and, when the filter is written
correctly, returns only permitted points -- but every tenant still shares one
HNSW graph, so the traversal walks *through* other tenants' vectors and the
guarantee rests on the filter being right on every code path.

A collection per compartment gives each access class its own graph. The engine
is never asked about points outside the caller's compartments, so a malformed
filter cannot expose them. Compartment count is bounded by the number of
distinct ACLs (hundreds to low thousands for a realistic corpus), not by the
number of documents or users.

The trade-off is stated rather than hidden: many small collections cost more
per-collection overhead than one large one, and a query fanning out over many
compartments issues more requests. The benchmark's compartment-count and
memory numbers are what tell you whether that trade is worth making for a
given corpus.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import BackendCompartment, BackendStats


def collection_name(cid: int, prefix: str = "clearance") -> str:
    """Deterministic collection name for a compartment.

    Claim: infrastructure.
    """
    return f"{prefix}_c{cid:05d}"


def collection_spec(comp: BackendCompartment, dim: int, prefix: str = "clearance",
                    distance: str = "Cosine", m: int = 16,
                    ef_construct: int = 100) -> dict:
    """The create-collection request, as a plain dict.

    Returned as data so it can be asserted on in tests without a running Qdrant.

    Claim: infrastructure.
    """
    return {
        "collection_name": collection_name(comp.cid, prefix),
        "vectors_config": {"size": int(dim), "distance": distance},
        "hnsw_config": {"m": m, "ef_construct": ef_construct},
        "metadata": comp.payload(),
    }


class QdrantBackend:
    """Compartment-per-collection Qdrant adapter.

    Claim: leak-containment.
    """

    name = "qdrant"

    def __init__(self, client: Any = None, prefix: str = "clearance",
                 url: str | None = None, **client_kwargs) -> None:
        self.prefix = prefix
        self._stats = BackendStats()
        self.compartments: dict[int, BackendCompartment] = {}
        if client is not None:
            self.client = client
        else:
            try:
                from qdrant_client import QdrantClient
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    "qdrant-client is not installed. `pip install qdrant-client`, "
                    "or pass an existing client via QdrantBackend(client=...)."
                ) from exc
            self.client = QdrantClient(url=url or ":memory:", **client_kwargs)

    def create_compartment(self, comp: BackendCompartment, dim: int) -> None:
        """Claim: leak-containment."""
        from qdrant_client.models import Distance, VectorParams  # noqa: PLC0415

        self.compartments[comp.cid] = comp
        self.client.recreate_collection(
            collection_name=collection_name(comp.cid, self.prefix),
            vectors_config=VectorParams(size=int(dim), distance=Distance.COSINE),
        )
        self._stats.n_compartments = len(self.compartments)

    def upsert(self, cid: int, ids: list[str], vectors: np.ndarray,
               payloads: list[dict]) -> None:
        """Claim: infrastructure."""
        from qdrant_client.models import PointStruct  # noqa: PLC0415

        points = [
            PointStruct(id=abs(hash(i)) % (1 << 62), vector=v.tolist(),
                        payload={**p, "chunk_id": i})
            for i, v, p in zip(ids, np.asarray(vectors), payloads)
        ]
        self.client.upsert(collection_name=collection_name(cid, self.prefix),
                           points=points)
        self._stats.n_vectors += len(points)

    def search(self, cids: list[int], query: np.ndarray,
               k: int) -> list[tuple[str, float, int]]:
        """Fan out over the caller's collections and merge.

        Nothing outside ``cids`` is queried, so no filter expression stands
        between the caller and another compartment's vectors.

        Claim: leak-containment.
        """
        self._stats.n_searches += 1
        self._stats.compartments_touched += len(cids)
        merged: list[tuple[float, str, int]] = []
        q = np.asarray(query).tolist()
        for cid in cids:
            res = self.client.search(
                collection_name=collection_name(cid, self.prefix),
                query_vector=q, limit=k)
            for p in res:
                payload = getattr(p, "payload", {}) or {}
                merged.append((float(p.score), str(payload.get("chunk_id", p.id)), cid))
        merged.sort(key=lambda t: (-t[0], t[1]))
        return [(i, s, c) for s, i, c in merged[:k]]

    def drop_compartment(self, cid: int) -> None:
        """Reclassification is a collection drop, not a filtered delete.

        Claim: revocation-propagation.
        """
        self.client.delete_collection(collection_name(cid, self.prefix))
        self.compartments.pop(cid, None)
        self._stats.n_compartments = len(self.compartments)

    def stats(self) -> BackendStats:
        """Counters for the memory comparison.

        Claim: memory-efficiency.
        """
        return self._stats


__all__ = ["QdrantBackend", "collection_name", "collection_spec"]
