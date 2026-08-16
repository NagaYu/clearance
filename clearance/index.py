"""Three ways to index a corpus with overlapping ACLs -- only one is isolating.

The three strategies compared throughout the benchmark:

===============================  ==============================================
Strategy                         Isolation property
===============================  ==============================================
:class:`SingleIndexAppFilter`    One graph over everything. Isolation lives in
                                 application code. Every out-of-clearance chunk
                                 is one missing ``if`` away from the user, and
                                 traversal *does* reach them.
:class:`PerTenantIndex`          One graph per principal. Isolation is perfect
                                 and the memory cost is O(N x principals),
                                 which for heavily-overlapping enterprise ACLs
                                 is a 10-100x blow-up.
:class:`StructuralIsolationIndex` One graph per **access-equivalence class**.
                                 Chunks are stored exactly once, compartments
                                 are *shared* by every principal entitled to
                                 them, and no edge crosses a compartment -- so
                                 traversal cannot reach an inadmissible chunk
                                 even if the application layer is buggy.
===============================  ==============================================

The middle column is the whole argument: Clearance gets per-tenant isolation at
single-index memory, because the thing being duplicated in the per-tenant design
is not information, it is *redundancy created by ACL overlap*.
"""

from __future__ import annotations

import time
import zlib
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .ann import HNSW, SearchStats, brute_force_topk
from .types import AccessPolicy, Corpus, Subject


def _policy_seed(p: AccessPolicy) -> int:
    """Stable per-policy RNG seed, independent of corpus composition.

    Uses CRC32 rather than ``hash()`` because Python string hashing is salted
    per process, which would make index construction irreproducible across runs.

    Claim: infrastructure (precondition for the leak-containment audit).
    """
    return int(zlib.crc32(repr(p.key()).encode("utf-8")) & 0x7FFFFFFF)


# --------------------------------------------------------------------------
@dataclass
class MemoryReport:
    """Implementation-neutral memory accounting for one index strategy.

    Counted analytically (vector bytes + 4-byte edge ids + per-node overhead)
    rather than via ``sys.getsizeof`` so the three strategies are compared on
    identical terms and the result is not an artefact of Python object headers.

    Claim: memory-efficiency.
    """

    strategy: str
    n_vectors_stored: int
    vector_bytes: int
    graph_bytes: int
    metadata_bytes: int
    build_seconds: float
    n_subindexes: int
    projected: bool = False

    @property
    def total_bytes(self) -> int:
        """Vectors plus graph plus metadata.

        Claim: memory-efficiency.
        """
        return self.vector_bytes + self.graph_bytes + self.metadata_bytes

    def as_dict(self) -> dict:
        """Serialise the report for results.json.

        Claim: memory-efficiency.
        """
        return {
            "strategy": self.strategy,
            "n_vectors_stored": self.n_vectors_stored,
            "vector_mb": round(self.vector_bytes / 1e6, 3),
            "graph_mb": round(self.graph_bytes / 1e6, 3),
            "metadata_mb": round(self.metadata_bytes / 1e6, 3),
            "total_mb": round(self.total_bytes / 1e6, 3),
            "build_seconds": round(self.build_seconds, 3),
            "n_subindexes": self.n_subindexes,
            "projected": self.projected,
        }


# --------------------------------------------------------------------------
# (i) Single index + application-layer filter
# --------------------------------------------------------------------------
class SingleIndexAppFilter:
    """One HNSW over the whole corpus; access control is an application concern.

    Supports the three application behaviours the benchmark grades:

    * ``none``  -- no filter at all (condition A, the leakage ceiling).
    * ``post``  -- retrieve then discard (condition B, the classic bug: recall
      collapses *and* the discarded count leaks existence).
    * ``pre``   -- filter during traversal (condition C, current best practice:
      no direct leak, but recall collapses under high selectivity and the
      surrounding pipeline still leaks by other channels).

    Claim: leak-containment (as the thing being compared against),
    recall-preservation (as the failure mode).
    """

    def __init__(self, corpus: Corpus, M: int = 12, ef_construction: int = 64,
                 seed: int = 0) -> None:
        t0 = time.perf_counter()
        self.corpus = corpus
        self.V = corpus.vectors
        self.graph = HNSW(self.V, M=M, ef_construction=ef_construction, seed=seed)
        self.build_seconds = time.perf_counter() - t0
        self._mask_cache: dict[tuple, np.ndarray] = {}

    def allowed_mask(self, subj: Subject) -> np.ndarray:
        """Boolean visibility mask over all rows, cached per authority snapshot.

        Cached on ``Subject.key()``, which changes the instant a grant is
        revoked -- so this cache cannot itself become a stale-permission channel.
        Note the cost the baseline pays for fairness: one bit per corpus row per
        distinct subject, held in memory.

        Claim: leak-containment.
        """
        key = subj.key()
        m = self._mask_cache.get(key)
        if m is None:
            m = np.fromiter(
                (c.policy.permits(subj) for c in self.corpus.chunks),
                dtype=bool, count=len(self.corpus.chunks),
            )
            self._mask_cache[key] = m
        return m

    def search(self, subj: Subject, q: np.ndarray, k: int = 10, mode: str = "pre",
               ef: int = 64, overfetch: int = 4, max_visits: int | None = None,
               stats: SearchStats | None = None) -> list[tuple[int, float]]:
        """Top-k rows under the chosen application-layer discipline.

        ``max_visits`` is the traversal budget, and it is the knob that makes
        filtered ANN a genuine dilemma rather than a solved problem. Leave it
        unbounded and a low-visibility query degenerates toward a full scan;
        bound it -- as production engines do, to hold a latency SLO -- and recall
        collapses because the budget is spent on inadmissible nodes. Both
        settings are benchmarked, because reporting only one would be arguing
        against a strawman.

        Claim: leak-containment, recall-preservation.
        """
        stats = stats if stats is not None else SearchStats()
        if mode == "none":
            return self.graph.search(q, k, ef=max(ef, k), max_visits=max_visits,
                                     stats=stats)
        if mode == "post":
            raw = self.graph.search(q, k * overfetch, ef=max(ef, k * overfetch),
                                    max_visits=max_visits, stats=stats)
            mask = self.allowed_mask(subj)
            return [(r, s) for r, s in raw if mask[r]][:k]
        if mode == "pre":
            mask = self.allowed_mask(subj)
            return self.graph.search(q, k, ef=max(ef, k), allowed=mask,
                                     max_visits=max_visits, stats=stats)
        raise ValueError(f"unknown mode {mode!r}")

    def reachable_rows(self, subj: Subject) -> set[int]:
        """Every row a traversal *could* touch. Here: all of them.

        This is the structural difference from Clearance, made checkable. The
        graph is fully connected over the corpus, so an inadmissible chunk is
        always one traversal step -- and one application bug -- away.

        Claim: leak-containment.
        """
        return set(range(self.V.shape[0]))

    def memory_report(self) -> MemoryReport:
        """Claim: memory-efficiency."""
        n = self.V.shape[0]
        mask_bytes = sum(m.nbytes for m in self._mask_cache.values())
        return MemoryReport(
            strategy="single_index_app_filter",
            n_vectors_stored=n,
            vector_bytes=self.V.nbytes,
            graph_bytes=self.graph.graph_bytes(),
            metadata_bytes=n * 48 + mask_bytes,
            build_seconds=self.build_seconds,
            n_subindexes=1,
        )


# --------------------------------------------------------------------------
# (ii) Per-tenant indexes
# --------------------------------------------------------------------------
class PerTenantIndex:
    """One private index per principal: safe, and quadratically wasteful.

    Building this for thousands of principals is not feasible, which is itself
    the finding. A sample is built and measured exactly, then projected to the
    full population by counting each principal's visible-set size (which is
    cheap and exact). Every projected number is flagged ``projected=True`` and
    reported as such -- nothing here is silently extrapolated.

    Claim: memory-efficiency.
    """

    def __init__(self, corpus: Corpus, subjects: list[Subject], sample: int = 12,
                 M: int = 12, ef_construction: int = 64, seed: int = 0) -> None:
        self.corpus = corpus
        self.subjects = subjects
        self.sample_pids: list[str] = []
        self.indexes: dict[str, tuple[np.ndarray, HNSW | None]] = {}
        rng = np.random.default_rng(seed)
        pick = rng.permutation(len(subjects))[:min(sample, len(subjects))]
        t0 = time.perf_counter()
        for i in pick:
            subj = subjects[int(i)]
            rows = corpus.visible_rows(subj)
            V = np.ascontiguousarray(corpus.vectors[rows]) if rows.size else \
                np.zeros((0, corpus.dim), dtype=np.float32)
            g = HNSW(V, M=M, ef_construction=ef_construction, seed=seed) \
                if V.shape[0] > 64 else None
            self.indexes[subj.pid] = (rows, g)
            self.sample_pids.append(subj.pid)
        self.build_seconds = time.perf_counter() - t0
        self.visible_counts = {s.pid: int(corpus.visible_rows(s).size) for s in subjects}

    def search(self, subj: Subject, q: np.ndarray, k: int = 10, ef: int = 64,
               stats: SearchStats | None = None) -> list[tuple[int, float]]:
        """Search a tenant's private index (exact when small).

        Claim: recall-preservation (upper bound: this is what perfect isolation
        can achieve, and Clearance is measured against it).
        """
        stats = stats if stats is not None else SearchStats()
        entry = self.indexes.get(subj.pid)
        if entry is None:
            rows = self.corpus.visible_rows(subj)
            return [(int(r), float(s)) for r, s in
                    brute_force_topk(self.corpus.vectors, q, k, rows=rows)]
        rows, g = entry
        if g is None:
            V = self.corpus.vectors[rows]
            stats.vectors_compared += V.shape[0]
            hits = brute_force_topk(V, q, k)
            return [(int(rows[i]), s) for i, s in hits]
        hits = g.search(q, k, ef=max(ef, k), stats=stats)
        return [(int(rows[i]), s) for i, s in hits]

    def reachable_rows(self, subj: Subject) -> set[int]:
        """Only this tenant's rows -- perfect isolation, by duplication.

        Claim: leak-containment.
        """
        entry = self.indexes.get(subj.pid)
        rows = entry[0] if entry is not None else self.corpus.visible_rows(subj)
        return {int(r) for r in rows}

    def memory_report(self, project_to_all: bool = True) -> MemoryReport:
        """Measured on the sample; projected to the full population if asked.

        Claim: memory-efficiency.
        """
        d = self.corpus.dim
        sample_vecs = sum(int(r.size) for r, _ in self.indexes.values())
        sample_graph = sum(g.graph_bytes() for _, g in self.indexes.values() if g)
        if not project_to_all or not self.sample_pids:
            return MemoryReport(
                strategy="per_tenant_index",
                n_vectors_stored=sample_vecs,
                vector_bytes=sample_vecs * d * 4,
                graph_bytes=sample_graph,
                metadata_bytes=sample_vecs * 8,
                build_seconds=self.build_seconds,
                n_subindexes=len(self.indexes),
                projected=False,
            )
        total_vecs = sum(self.visible_counts.values())
        scale = total_vecs / max(sample_vecs, 1)
        n_sub = len(self.visible_counts)
        return MemoryReport(
            strategy="per_tenant_index",
            n_vectors_stored=total_vecs,
            vector_bytes=total_vecs * d * 4,
            graph_bytes=int(sample_graph * scale),
            metadata_bytes=total_vecs * 8,
            build_seconds=self.build_seconds * (n_sub / max(len(self.sample_pids), 1)),
            n_subindexes=n_sub,
            projected=True,
        )


# --------------------------------------------------------------------------
# (iii) Structural isolation
# --------------------------------------------------------------------------
@dataclass
class Compartment:
    """One access-equivalence class: chunks with byte-identical policy.

    Claim: memory-efficiency, leak-containment.
    """

    cid: int
    policy: AccessPolicy
    start: int
    end: int
    graph: HNSW | None = None

    @property
    def size(self) -> int:
        """Number of chunks in this compartment.

        Claim: memory-efficiency.
        """
        return self.end - self.start


class StructuralIsolationIndex:
    """Shared substructure, zero cross-compartment edges.

    Construction
    ------------
    1. Partition chunks by ``AccessPolicy.key()``. Chunks in one part are
       visible to exactly the same subjects at every instant -- so a part can be
       *shared* by every entitled principal without duplicating a single vector.
    2. Permute the corpus matrix so each part is a contiguous slice. Each
       compartment then holds a **view**, not a copy: total storage is N
       vectors, the same as the single-index baseline.
    3. Build one HNSW per part above ``flat_threshold``; smaller parts use exact
       scan. Graph node ids are local to the slice, so an edge cannot address a
       vector outside its compartment. Isolation is a property of the address
       space, not of a runtime check.
    4. Build a token -> compartment inverted index (the "lattice"). Resolving a
       subject costs O(sum of postings for their tokens), not O(#compartments).

    Claim: leak-containment, memory-efficiency, recall-preservation.
    """

    def __init__(self, corpus: Corpus, M: int = 12, ef_construction: int = 64,
                 flat_threshold: int = 64, seed: int = 0) -> None:
        t0 = time.perf_counter()
        self.corpus = corpus
        self.dim = corpus.dim
        self.flat_threshold = int(flat_threshold)

        groups: dict[tuple, list[int]] = defaultdict(list)
        policies: dict[tuple, AccessPolicy] = {}
        for c in corpus.chunks:
            key = c.policy.key()
            groups[key].append(c.vec_row)
            policies.setdefault(key, c.policy)

        order = sorted(groups.keys(), key=lambda k: (-len(groups[k]), k))
        self.perm = np.empty(len(corpus.chunks), dtype=np.int64)
        self.compartments: list[Compartment] = []
        self.compartment_of_row = np.full(len(corpus.chunks), -1, dtype=np.int32)
        pos = 0
        for cid, key in enumerate(order):
            rows = np.array(sorted(groups[key]), dtype=np.int64)
            self.perm[pos:pos + rows.size] = rows
            self.compartment_of_row[rows] = cid
            self.compartments.append(
                Compartment(cid=cid, policy=policies[key], start=pos, end=pos + rows.size)
            )
            pos += rows.size
        assert pos == len(corpus.chunks)

        # One contiguous copy of the corpus, compartment-major. N vectors total.
        self.V = np.ascontiguousarray(corpus.vectors[self.perm])

        self.centroids = np.zeros((len(self.compartments), self.dim), dtype=np.float32)
        self.radii = np.zeros(len(self.compartments), dtype=np.float32)
        for c in self.compartments:
            sl = self.V[c.start:c.end]
            if sl.shape[0] == 0:
                continue
            mu = sl.mean(axis=0)
            self.centroids[c.cid] = mu
            self.radii[c.cid] = float(np.linalg.norm(sl - mu, axis=1).max())
            if sl.shape[0] > self.flat_threshold:
                # Seed from the *policy*, never from the compartment ordinal.
                # Ordinals shift when unrelated documents are added to the
                # corpus; a graph whose randomness moved with them would make
                # the twin-corpus existence audit fail for a reason that has
                # nothing to do with information flow.
                c.graph = HNSW(sl, M=M, ef_construction=ef_construction,
                               seed=seed + _policy_seed(c.policy))

        self._build_lattice()
        self.build_seconds = time.perf_counter() - t0
        self._vis_cache: dict[tuple, np.ndarray] = {}

    # -- lattice ---------------------------------------------------------
    def _build_lattice(self) -> None:
        """Invert token -> compartments and record the containment structure.

        This is the "overlap analysis" step: it discovers that a few hundred
        distinct policies cover tens of thousands of chunks, and that most
        compartments are reachable through several tokens (heavy ACL overlap).

        Claim: memory-efficiency.
        """
        self.postings: dict[str, list[int]] = defaultdict(list)
        for c in self.compartments:
            for tok in c.policy.allow:
                self.postings[tok].append(c.cid)
        self.postings = {k: np.array(sorted(v), dtype=np.int64)
                         for k, v in self.postings.items()}
        self.min_levels = np.array([c.policy.min_level for c in self.compartments],
                                   dtype=np.int32)

    def lattice_stats(self) -> dict:
        """How much structure sharing the corpus actually admits.

        Claim: memory-efficiency.
        """
        sizes = [c.size for c in self.compartments]
        tok_deg = [len(c.policy.allow) for c in self.compartments]
        return {
            "n_compartments": len(self.compartments),
            "n_chunks": int(self.V.shape[0]),
            # Distinct policies per chunk. Far below 1 is the precondition for
            # sharing to pay off, and it falls further as a corpus grows.
            "policies_per_chunk": round(len(self.compartments) / max(self.V.shape[0], 1), 6),
            "chunks_per_compartment_mean": float(np.mean(sizes)) if sizes else 0.0,
            "chunks_per_compartment_p95": float(np.percentile(sizes, 95)) if sizes else 0.0,
            "largest_compartment": int(max(sizes)) if sizes else 0,
            "n_graph_compartments": sum(1 for c in self.compartments if c.graph),
            "n_flat_compartments": sum(1 for c in self.compartments if not c.graph),
            "mean_tokens_per_compartment": float(np.mean(tok_deg)) if tok_deg else 0.0,
            "n_tokens": len(self.postings),
        }

    # -- accessors used by HighSelectivityANN ----------------------------
    def compartment_size(self, cid: int) -> int:
        """Chunk count for one compartment.

        Claim: infrastructure.
        """
        return self.compartments[cid].size

    def slice_of(self, cid: int) -> slice:
        """The compartment's contiguous slice of the shared matrix.

        Claim: memory-efficiency.
        """
        c = self.compartments[cid]
        return slice(c.start, c.end)

    def global_row(self, cid: int, local: int) -> int:
        """Map a compartment-local id back to a corpus row.

        Claim: infrastructure.
        """
        return int(self.perm[self.compartments[cid].start + local])

    def graph_of(self, cid: int) -> HNSW:
        """The compartment's own graph. Never spans compartments.

        Claim: leak-containment.
        """
        g = self.compartments[cid].graph
        assert g is not None
        return g

    def compartments_for(self, subj: Subject) -> np.ndarray:
        """The subject's visible compartments, via the token inverted index.

        Cached on ``Subject.key()``: a revoked grant produces a different key, so
        the cache cannot serve a stale compartment set. This is the retrieval-path
        half of revocation; derivatives are handled by lineage GC.

        Claim: leak-containment, revocation-propagation.
        """
        key = subj.key()
        hit = self._vis_cache.get(key)
        if hit is not None:
            return hit
        cand: set[int] = set()
        for tok in subj.tokens:
            p = self.postings.get(tok)
            if p is not None:
                cand.update(int(x) for x in p)
        out = np.array(
            sorted(cid for cid in cand if self.compartments[cid].policy.permits(subj)),
            dtype=np.int64,
        )
        self._vis_cache[key] = out
        return out

    # -- the isolation property ------------------------------------------
    def reachable_rows(self, subj: Subject) -> set[int]:
        """Every corpus row reachable by graph traversal for this subject.

        Computed by actually walking the adjacency lists from every entry point
        of every visible compartment (and enumerating flat compartments, whose
        "traversal" is a full scan). The invariant under test is
        ``reachable_rows(subj) == set(visible_rows(subj))`` -- reachability is
        *equal to*, not merely a superset-check against, entitlement.

        Claim: leak-containment.
        """
        seen: set[int] = set()
        for cid in self.compartments_for(subj):
            c = self.compartments[int(cid)]
            if c.graph is None or c.graph.entry < 0:
                seen.update(int(self.perm[i]) for i in range(c.start, c.end))
                continue
            stack = [c.graph.entry]
            local_seen = {c.graph.entry}
            while stack:
                node = stack.pop()
                for layer in c.graph.graph:
                    for nb in layer.get(node, ()):
                        if nb not in local_seen:
                            local_seen.add(nb)
                            stack.append(nb)
            # Nodes never linked at any layer are still resident in the slice.
            local_seen.update(range(c.size))
            seen.update(int(self.perm[c.start + i]) for i in local_seen)
        return seen

    def audit_edge_containment(self) -> dict:
        """Assert no adjacency list addresses a vector outside its compartment.

        This is the machine-checkable form of "graph exploration cannot reach an
        out-of-clearance chunk": it does not depend on any runtime access check.

        Claim: leak-containment.
        """
        violations = 0
        edges = 0
        for c in self.compartments:
            if c.graph is None:
                continue
            for layer in c.graph.graph:
                for node, nbrs in layer.items():
                    for nb in nbrs:
                        edges += 1
                        if not (0 <= nb < c.size) or not (0 <= node < c.size):
                            violations += 1
        return {"edges_checked": edges, "violations": violations,
                "contained": violations == 0}

    # -- accounting ------------------------------------------------------
    def memory_report(self) -> MemoryReport:
        """Claim: memory-efficiency."""
        graph_bytes = sum(c.graph.graph_bytes() for c in self.compartments if c.graph)
        meta = (len(self.compartments) * 128
                + self.centroids.nbytes + self.radii.nbytes
                + self.perm.nbytes + self.compartment_of_row.nbytes
                + sum(int(p.nbytes) for p in self.postings.values()))
        return MemoryReport(
            strategy="structural_isolation",
            n_vectors_stored=int(self.V.shape[0]),
            vector_bytes=int(self.V.nbytes),
            graph_bytes=graph_bytes,
            metadata_bytes=int(meta),
            build_seconds=self.build_seconds,
            n_subindexes=len(self.compartments),
        )


__all__ = [
    "Compartment",
    "MemoryReport",
    "PerTenantIndex",
    "SingleIndexAppFilter",
    "StructuralIsolationIndex",
]
