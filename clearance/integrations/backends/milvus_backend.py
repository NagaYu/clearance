"""Milvus backend: one partition per access-equivalence class.

Milvus partitions are the closest native match to a Clearance compartment. A
search scoped with ``partition_names`` never loads segments belonging to other
partitions, so entitlement is enforced by which segments are opened rather than
by a boolean expression evaluated per row.

The alternative -- one collection with an ``expr`` filter on an ACL field -- has
the same weakness as every filtered-ANN design: one shared graph, traversal
through non-permitted vectors, and a guarantee that is only as good as the
expression on each code path.

Milvus caps partitions per collection (4,096 by default). That is a real limit,
and it is the reason :func:`partition_plan` exists: it reports whether a corpus
fits, and says what to do when it does not, instead of failing at load time.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import BackendCompartment, BackendStats

MAX_PARTITIONS_DEFAULT = 4096


def partition_name(cid: int, prefix: str = "clr") -> str:
    """Deterministic partition name for a compartment.

    Claim: infrastructure.
    """
    return f"{prefix}_c{cid:05d}"


def partition_plan(n_compartments: int, max_partitions: int = MAX_PARTITIONS_DEFAULT
                   ) -> dict:
    """Check a corpus against Milvus' partition ceiling, with a fallback.

    When compartments exceed the cap, the honest options are to shard across
    collections or to merge the long tail of tiny compartments into one
    "residual" partition **that is then queried with an expression filter**. The
    second option trades some of the structural guarantee for fit, and this
    function labels it as such rather than presenting it as equivalent.

    Claim: memory-efficiency, leak-containment.
    """
    fits = n_compartments <= max_partitions
    return {
        "n_compartments": n_compartments,
        "max_partitions": max_partitions,
        "fits_single_collection": fits,
        "n_collections_required": 1 if fits else -(-n_compartments // max_partitions),
        "fallback": None if fits else (
            "shard compartments across N collections (keeps the structural "
            "guarantee), or merge the smallest compartments into a residual "
            "partition queried with an expr filter (weaker: the residual "
            "partition reverts to filtered search within itself)"),
    }


def collection_schema(dim: int, collection: str = "clearance") -> dict:
    """The collection schema, as a plain dict for offline assertion.

    Claim: infrastructure.
    """
    return {
        "collection_name": collection,
        "fields": [
            {"name": "pk", "dtype": "VARCHAR", "is_primary": True, "max_length": 128},
            {"name": "compartment", "dtype": "INT64"},
            {"name": "doc_id", "dtype": "VARCHAR", "max_length": 64},
            {"name": "vector", "dtype": "FLOAT_VECTOR", "dim": int(dim)},
        ],
        "index": {"index_type": "HNSW", "metric_type": "IP",
                  "params": {"M": 16, "efConstruction": 100}},
    }


class MilvusBackend:
    """Compartment-per-partition Milvus adapter.

    Claim: leak-containment.
    """

    name = "milvus"

    def __init__(self, collection: str = "clearance", prefix: str = "clr",
                 client: Any = None, uri: str | None = None, **kwargs) -> None:
        self.collection = collection
        self.prefix = prefix
        self.compartments: dict[int, BackendCompartment] = {}
        self._stats = BackendStats()
        self._created = False
        if client is not None:
            self.client = client
        else:
            try:
                from pymilvus import MilvusClient
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    "pymilvus is not installed. `pip install pymilvus`, or pass "
                    "an existing client via MilvusBackend(client=...)."
                ) from exc
            self.client = MilvusClient(uri=uri or "./clearance_milvus.db", **kwargs)

    def _ensure_collection(self, dim: int) -> None:
        if self._created:
            return
        if not self.client.has_collection(self.collection):
            self.client.create_collection(collection_name=self.collection,
                                          dimension=int(dim), metric_type="IP",
                                          id_type="string", max_length=128)
        self._created = True

    def create_compartment(self, comp: BackendCompartment, dim: int) -> None:
        """Claim: leak-containment."""
        self._ensure_collection(dim)
        self.compartments[comp.cid] = comp
        name = partition_name(comp.cid, self.prefix)
        if not self.client.has_partition(self.collection, name):
            self.client.create_partition(collection_name=self.collection,
                                         partition_name=name)
        self._stats.n_compartments = len(self.compartments)

    def upsert(self, cid: int, ids: list[str], vectors: np.ndarray,
               payloads: list[dict]) -> None:
        """Claim: infrastructure."""
        rows = [{"id": i, "vector": np.asarray(v).tolist(), "compartment": cid,
                 "doc_id": p.get("doc_id", "")}
                for i, v, p in zip(ids, np.asarray(vectors), payloads)]
        self.client.insert(collection_name=self.collection, data=rows,
                           partition_name=partition_name(cid, self.prefix))
        self._stats.n_vectors += len(rows)

    def search(self, cids: list[int], query: np.ndarray,
               k: int) -> list[tuple[str, float, int]]:
        """Search scoped to the caller's partitions only.

        Claim: leak-containment.
        """
        self._stats.n_searches += 1
        self._stats.compartments_touched += len(cids)
        if not cids:
            return []
        names = [partition_name(c, self.prefix) for c in cids]
        res = self.client.search(
            collection_name=self.collection,
            data=[np.asarray(query).tolist()],
            limit=k, partition_names=names,
            output_fields=["compartment"],
        )
        out: list[tuple[str, float, int]] = []
        for hit in (res[0] if res else []):
            ent = hit.get("entity", {}) if isinstance(hit, dict) else {}
            out.append((str(hit["id"] if isinstance(hit, dict) else hit.id),
                        float(hit["distance"] if isinstance(hit, dict) else hit.distance),
                        int(ent.get("compartment", -1))))
        return out[:k]

    def drop_compartment(self, cid: int) -> None:
        """Claim: revocation-propagation."""
        self.client.drop_partition(collection_name=self.collection,
                                   partition_name=partition_name(cid, self.prefix))
        self.compartments.pop(cid, None)
        self._stats.n_compartments = len(self.compartments)

    def stats(self) -> BackendStats:
        """Counters for the memory comparison.

        Claim: memory-efficiency.
        """
        return self._stats


__all__ = ["MAX_PARTITIONS_DEFAULT", "MilvusBackend", "collection_schema",
           "partition_name", "partition_plan"]
