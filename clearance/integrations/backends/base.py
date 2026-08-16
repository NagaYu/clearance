"""The backend contract: one physical partition per access-equivalence class.

Clearance's central move -- an address space a traversal cannot leave -- has a
direct analogue in every production vector store, and the three adapters use it
rather than emulating it:

===========  ==================  ================================================
Engine       Primitive           Why it is the right mapping
===========  ==================  ================================================
Qdrant       collection          Separate collections have separate HNSW graphs.
                                 A payload filter shares one graph, so traversal
                                 still walks through other tenants' vectors.
Milvus       partition           Partitions are separate segments; a search
                                 scoped to partitions never loads the others.
pgvector     LIST partition      Each partition carries its own index; the
                                 planner prunes the rest before scanning.
===========  ==================  ================================================

In all three the guarantee is structural: the engine is never *asked* about
vectors outside the caller's compartments, so a bug in the filter expression
cannot expose them. That is a stronger property than "the filter was correct",
and it is the one being claimed.

Only :class:`InMemoryBackend` is exercised by the test suite -- the other three
require a running server, and this repository has none. The tests therefore
verify that each adapter *builds the right requests* (collection names,
partition specs, DDL) and that the contract itself is honoured in memory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Protocol, runtime_checkable

import numpy as np

from ...types import AccessPolicy, Subject


@dataclass
class BackendCompartment:
    """One compartment as the backend sees it.

    Claim: leak-containment.
    """

    cid: int
    name: str
    policy: AccessPolicy
    size: int = 0

    def payload(self) -> dict:
        """Compartment metadata stored alongside the vectors.

        Note what is *not* here: no per-vector ACL. The vectors' authorisation is
        the partition they live in, so there is no per-row filter to get wrong.

        Claim: leak-containment.
        """
        return {
            "clearance_compartment": self.cid,
            "allow": sorted(self.policy.allow),
            "min_level": self.policy.min_level,
            "not_before": self.policy.not_before,
            "not_after": self.policy.not_after,
        }


@dataclass
class BackendStats:
    """What a backend reports about itself, for the memory comparison.

    Claim: memory-efficiency.
    """

    n_compartments: int = 0
    n_vectors: int = 0
    n_searches: int = 0
    compartments_touched: int = 0

    def as_dict(self) -> dict:
        """Serialise backend counters.

        Claim: memory-efficiency.
        """
        return {
            "n_compartments": self.n_compartments,
            "n_vectors": self.n_vectors,
            "n_searches": self.n_searches,
            "mean_compartments_per_search": (
                self.compartments_touched / self.n_searches if self.n_searches else 0.0
            ),
        }


@runtime_checkable
class VectorBackend(Protocol):
    """What every Clearance backend must provide.

    Claim: infrastructure.
    """

    def create_compartment(self, comp: BackendCompartment, dim: int) -> None:
        """Create one physical partition for an access-equivalence class.

        Claim: leak-containment.
        """
        ...

    def upsert(self, cid: int, ids: list[str], vectors: np.ndarray,
               payloads: list[dict]) -> None:
        """Write vectors into one compartment.

        Claim: infrastructure.
        """
        ...

    def search(self, cids: list[int], query: np.ndarray,
               k: int) -> list[tuple[str, float, int]]:
        """Search only the named compartments -- never anything outside them.

        Claim: leak-containment.
        """
        ...

    def drop_compartment(self, cid: int) -> None:
        """Remove a whole compartment.

        Claim: revocation-propagation.
        """
        ...

    def stats(self) -> BackendStats:
        """Counters for the memory comparison.

        Claim: memory-efficiency.
        """
        ...


class InMemoryBackend:
    """Reference implementation of the contract. Exact search, no server.

    Used by the test suite to verify the contract itself -- in particular that
    ``search`` restricted to a compartment list can never return an id from
    outside it, which is the property the three real backends inherit from their
    respective partitioning primitives.

    Claim: leak-containment.
    """

    name = "in_memory"

    def __init__(self) -> None:
        self.compartments: dict[int, BackendCompartment] = {}
        self.vectors: dict[int, np.ndarray] = {}
        self.ids: dict[int, list[str]] = {}
        self.payloads: dict[int, list[dict]] = {}
        self._stats = BackendStats()

    def create_compartment(self, comp: BackendCompartment, dim: int) -> None:
        """Claim: leak-containment."""
        self.compartments[comp.cid] = comp
        self.vectors[comp.cid] = np.zeros((0, dim), dtype=np.float32)
        self.ids[comp.cid] = []
        self.payloads[comp.cid] = []
        self._stats.n_compartments = len(self.compartments)

    def upsert(self, cid: int, ids: list[str], vectors: np.ndarray,
               payloads: list[dict]) -> None:
        """Claim: infrastructure."""
        if cid not in self.vectors:
            raise KeyError(f"compartment {cid} does not exist")
        self.vectors[cid] = (np.vstack([self.vectors[cid], vectors])
                             if self.vectors[cid].size else np.asarray(vectors,
                                                                      dtype=np.float32))
        self.ids[cid].extend(ids)
        self.payloads[cid].extend(payloads)
        self.compartments[cid].size = len(self.ids[cid])
        self._stats.n_vectors = sum(len(v) for v in self.ids.values())

    def search(self, cids: list[int], query: np.ndarray,
               k: int) -> list[tuple[str, float, int]]:
        """Search *only* the named compartments.

        Claim: leak-containment.
        """
        self._stats.n_searches += 1
        self._stats.compartments_touched += len(cids)
        acc: list[tuple[float, str, int]] = []
        for cid in cids:
            V = self.vectors.get(cid)
            if V is None or V.shape[0] == 0:
                continue
            sims = V @ query
            for i, s in enumerate(sims):
                acc.append((float(s), self.ids[cid][i], cid))
        acc.sort(key=lambda t: (-t[0], t[1]))
        return [(i, s, c) for s, i, c in acc[:k]]

    def drop_compartment(self, cid: int) -> None:
        """Remove a compartment outright -- the coarse revocation path.

        Reclassifying a whole access class is a partition drop, not a scan for
        matching rows.

        Claim: revocation-propagation.
        """
        for d in (self.compartments, self.vectors, self.ids, self.payloads):
            d.pop(cid, None)
        self._stats.n_compartments = len(self.compartments)
        self._stats.n_vectors = sum(len(v) for v in self.ids.values())

    def stats(self) -> BackendStats:
        """Counters for the memory comparison.

        Claim: memory-efficiency.
        """
        return self._stats


def load_compartments(backend, index, corpus, batch: int = 1024) -> BackendStats:
    """Push a :class:`~clearance.index.StructuralIsolationIndex` into a backend.

    One compartment becomes one physical partition, carrying its policy as
    metadata. No per-vector ACL is written, because the partition *is* the ACL.

    Claim: leak-containment, memory-efficiency.
    """
    for c in index.compartments:
        comp = BackendCompartment(cid=c.cid, name=f"clearance_c{c.cid:05d}",
                                  policy=c.policy, size=c.size)
        backend.create_compartment(comp, index.dim)
        rows = [int(index.perm[p]) for p in range(c.start, c.end)]
        for s in range(0, len(rows), batch):
            part = rows[s:s + batch]
            ids = [corpus.chunks[r].chunk_id for r in part]
            vecs = corpus.vectors[np.array(part, dtype=np.int64)]
            payloads = [{**comp.payload(), "doc_id": corpus.chunks[r].doc_id}
                        for r in part]
            backend.upsert(c.cid, ids, vecs, payloads)
    return backend.stats()


def visible_compartments(index, subj: Subject) -> list[int]:
    """The compartment ids a backend query may be scoped to.

    Claim: leak-containment.
    """
    return [int(c) for c in index.compartments_for(subj)]


__all__ = [
    "BackendCompartment",
    "BackendStats",
    "InMemoryBackend",
    "VectorBackend",
    "load_compartments",
    "visible_compartments",
]
