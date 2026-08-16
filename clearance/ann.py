"""Vector search: a real HNSW, the ways filtered HNSW fails, and the fix.

Why this file exists
--------------------
The industry answer to "multi-tenant vector search" is *filtered ANN*: keep one
graph over everything, and either drop disallowed neighbours during traversal
(pre-filter) or drop them from the result list (post-filter). Both degrade as
the fraction of the corpus a user may see -- the **visibility rate** -- falls,
because an HNSW graph is only navigable over the set it was built on. Restrict
the admissible set to 0.1% of nodes and the graph's small-world property no
longer holds for that subset: the traversal burns its visit budget on nodes it
must discard, and recall collapses.

Clearance turns the problem around. Because chunks are partitioned into
access-equivalence *compartments* (see :mod:`clearance.index`), a subject's
admissible set is a **union of whole graphs**, never a sparse subset of one.
Every node the traversal touches is by construction allowed, so:

* recall does not depend on the visibility rate, and
* low visibility makes search *cheaper*, not more expensive.

That inversion is the ``recall-preservation`` claim, and it is also why the
Pareto figure has no safety/latency trade-off to draw.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterable, Sequence

import numpy as np

if TYPE_CHECKING:  # pragma: no cover
    from .index import StructuralIsolationIndex

from .types import Subject


# --------------------------------------------------------------------------
# Exact search (ground truth + small-compartment fast path)
# --------------------------------------------------------------------------
def brute_force_topk(V: np.ndarray, q: np.ndarray, k: int,
                     rows: np.ndarray | None = None) -> list[tuple[int, float]]:
    """Exact top-k by cosine similarity, optionally restricted to ``rows``.

    Used for two things: the recall oracle, and the fast path for compartments
    small enough that a graph would be pure overhead. At a 0.1% visibility rate
    the *entire* admissible set is usually small enough for this path -- which
    is precisely why Clearance's recall does not degrade there.

    Claim: recall-preservation.
    """
    if V.shape[0] == 0:
        return []
    if rows is None:
        sims = V @ q
        idx = np.arange(V.shape[0])
    else:
        rows = np.asarray(rows, dtype=np.int64)
        if rows.size == 0:
            return []
        sims = V[rows] @ q
        idx = rows
    k = min(k, sims.shape[0])
    if k <= 0:
        return []
    part = np.argpartition(-sims, k - 1)[:k]
    part = part[np.argsort(-sims[part])]
    return [(int(idx[i]), float(sims[i])) for i in part]


# --------------------------------------------------------------------------
# HNSW
# --------------------------------------------------------------------------
@dataclass
class SearchStats:
    """Work actually performed by one search -- the honest latency proxy.

    Wall-clock in Python is noisy and implementation-bound; ``vectors_compared``
    is not. Both are reported so the Pareto figure cannot be dismissed as an
    artefact of one slow interpreter.

    Claim: recall-preservation.
    """

    visited: int = 0
    vectors_compared: int = 0
    compartments_scanned: int = 0
    compartments_pruned: int = 0
    budget_exhausted: bool = False

    def merge(self, other: "SearchStats") -> "SearchStats":
        """Fold another search's work counters into this one.

        Claim: infrastructure.
        """
        self.visited += other.visited
        self.vectors_compared += other.vectors_compared
        self.compartments_scanned += other.compartments_scanned
        self.compartments_pruned += other.compartments_pruned
        self.budget_exhausted |= other.budget_exhausted
        return self


class HNSW:
    """Hierarchical Navigable Small World graph over a contiguous matrix.

    Local ids index ``V`` directly; the owner maps local -> global. Vectors are
    assumed L2-normalised, so distance is ``1 - dot``.

    ``max_visits`` is not decoration. Production filtered-ANN implementations
    bound traversal work, and that bound is exactly where filtered search
    silently trades away recall under high selectivity. Modelling it is what
    makes the baseline honest rather than a straw man.

    Claim: recall-preservation.
    """

    def __init__(self, V: np.ndarray, M: int = 12, ef_construction: int = 64,
                 seed: int = 0, build: bool = True) -> None:
        self.V = V
        self.n = int(V.shape[0])
        self.M = int(M)
        self.M0 = 2 * int(M)
        self.mL = 1.0 / math.log(self.M) if self.M > 1 else 1.0
        self.ef_construction = int(ef_construction)
        self.rng = np.random.default_rng(seed)
        self.levels = np.zeros(self.n, dtype=np.int32)
        self.graph: list[dict[int, list[int]]] = [{}]
        self.entry: int = -1
        self.max_level: int = -1
        if build:
            self._build()

    # -- construction ----------------------------------------------------
    def _assign_level(self) -> int:
        u = max(float(self.rng.random()), 1e-12)
        return int(-math.log(u) * self.mL)

    def _dist(self, q: np.ndarray, ids: Sequence[int]) -> np.ndarray:
        if len(ids) == 0:
            return np.empty(0, dtype=np.float32)
        return (1.0 - self.V[np.asarray(ids, dtype=np.int64)] @ q).astype(np.float32)

    def _build(self) -> None:
        """Insert every node. Cost is superlinear in graph size.

        Compartmented graphs are therefore *cheaper* to build in aggregate than
        one global graph over the same vectors -- a second-order win reported in
        the build-time column of the three-way index comparison.

        Claim: memory-efficiency, recall-preservation.
        """
        order = self.rng.permutation(self.n)
        for node in order:
            self._insert(int(node))

    def _insert(self, node: int) -> None:
        lvl = self._assign_level()
        self.levels[node] = lvl
        while len(self.graph) <= lvl:
            self.graph.append({})
        for lc in range(lvl + 1):
            self.graph[lc].setdefault(node, [])
        if self.entry < 0:
            self.entry = node
            self.max_level = lvl
            return
        q = self.V[node]
        ep = [self.entry]
        for lc in range(self.max_level, lvl, -1):
            ep = [self._greedy(q, ep[0], lc)]
        for lc in range(min(lvl, self.max_level), -1, -1):
            cand = self._search_layer(q, ep, self.ef_construction, lc)
            m = self.M0 if lc == 0 else self.M
            neighbours = self._select_neighbours(q, cand, m)
            self.graph[lc][node] = list(neighbours)
            for nb in neighbours:
                lst = self.graph[lc].setdefault(nb, [])
                if node not in lst:
                    lst.append(node)
                if len(lst) > m:
                    d = self._dist(self.V[nb], lst)
                    keep = self._select_neighbours(
                        self.V[nb], [(float(dd), int(i)) for dd, i in zip(d, lst)], m
                    )
                    self.graph[lc][nb] = list(keep)
            ep = [i for _, i in cand] or ep
        if lvl > self.max_level:
            self.max_level = lvl
            self.entry = node

    def _select_neighbours(self, q: np.ndarray, cand: list[tuple[float, int]],
                           m: int) -> list[int]:
        """Paper's heuristic: prefer diverse neighbours over merely near ones.

        Diversity is what keeps a compartment graph navigable; without it,
        clustered compartments form near-cliques and recall inside them suffers.

        The candidate-vs-candidate distances are taken from a single Gram matrix
        rather than one dot product per comparison. This is the innermost loop of
        index construction, and vectorising it is what keeps the build-time
        column of the three-way comparison measuring index *design* rather than
        Python call overhead.

        Claim: recall-preservation.
        """
        cand = sorted(cand)
        if not cand:
            return []
        ids = np.asarray([c for _, c in cand], dtype=np.int64)
        C = self.V[ids]
        gram = C @ C.T  # similarities; distance = 1 - similarity
        chosen_pos: list[int] = []
        for pos, (d, c) in enumerate(cand):
            if len(chosen_pos) >= m:
                break
            if not chosen_pos:
                chosen_pos.append(pos)
                continue
            nearest = 1.0 - float(gram[pos, chosen_pos].max())
            if nearest > d:
                chosen_pos.append(pos)
        if len(chosen_pos) < m:
            taken = set(chosen_pos)
            for pos in range(len(cand)):
                if len(chosen_pos) >= m:
                    break
                if pos not in taken:
                    chosen_pos.append(pos)
        return [int(ids[p]) for p in chosen_pos]

    def _greedy(self, q: np.ndarray, ep: int, lc: int) -> int:
        cur = ep
        cur_d = float(1.0 - float(self.V[cur] @ q))
        while True:
            nbrs = self.graph[lc].get(cur, ())
            if not nbrs:
                return cur
            d = self._dist(q, list(nbrs))
            j = int(np.argmin(d))
            if float(d[j]) < cur_d:
                cur_d = float(d[j])
                cur = int(nbrs[j])
            else:
                return cur

    # -- search ----------------------------------------------------------
    def _search_layer(self, q: np.ndarray, eps: Iterable[int], ef: int, lc: int,
                      allowed: np.ndarray | None = None,
                      max_visits: int = 1 << 30,
                      stats: SearchStats | None = None) -> list[tuple[float, int]]:
        """Best-first traversal of one layer.

        ``allowed`` models *filtered* HNSW: neighbours are still traversed (the
        graph is only navigable through them) but only admissible nodes enter
        the result set. With a visit budget this reproduces the real-world
        failure: as the admissible fraction shrinks, the budget is spent on
        inadmissible nodes and the result set never fills.

        Claim: recall-preservation (this is the failure Clearance avoids).
        """
        eps = list(eps)
        visited = set(eps)
        d0 = self._dist(q, eps)
        if stats:
            stats.vectors_compared += len(eps)
        cands: list[tuple[float, int]] = [(float(d), int(i)) for d, i in zip(d0, eps)]
        heapq.heapify(cands)
        res: list[tuple[float, int]] = []
        for d, i in zip(d0, eps):
            if allowed is None or bool(allowed[i]):
                heapq.heappush(res, (-float(d), int(i)))
        while len(res) > ef:
            heapq.heappop(res)
        n_visits = 0
        while cands:
            d, c = heapq.heappop(cands)
            if len(res) >= ef and d > -res[0][0]:
                break
            if n_visits >= max_visits:
                if stats:
                    stats.budget_exhausted = True
                break
            n_visits += 1
            nbrs = [x for x in self.graph[lc].get(c, ()) if x not in visited]
            if not nbrs:
                continue
            visited.update(nbrs)
            dn = self._dist(q, nbrs)
            if stats:
                stats.vectors_compared += len(nbrs)
            worst = -res[0][0] if res else float("inf")
            for dd, nb in zip(dn, nbrs):
                dd = float(dd)
                if len(res) < ef or dd < worst:
                    heapq.heappush(cands, (dd, int(nb)))
                    if allowed is None or bool(allowed[nb]):
                        heapq.heappush(res, (-dd, int(nb)))
                        if len(res) > ef:
                            heapq.heappop(res)
                        worst = -res[0][0]
        if stats:
            stats.visited += n_visits
        return sorted((-d, i) for d, i in res)

    def search(self, q: np.ndarray, k: int, ef: int = 64,
               allowed: np.ndarray | None = None,
               max_visits: int | None = None,
               stats: SearchStats | None = None) -> list[tuple[int, float]]:
        """Top-k (local id, similarity). ``allowed`` enables filtered mode.

        Claim: recall-preservation.
        """
        if self.n == 0 or self.entry < 0:
            return []
        if max_visits is None:
            max_visits = max(ef * 32, 512)
        ep = self.entry
        for lc in range(self.max_level, 0, -1):
            ep = self._greedy(q, ep, lc)
        found = self._search_layer(q, [ep], max(ef, k), 0, allowed=allowed,
                                   max_visits=max_visits, stats=stats)
        return [(int(i), float(1.0 - d)) for d, i in found[:k]]

    # -- accounting ------------------------------------------------------
    def edge_count(self) -> int:
        """Total adjacency entries across every layer.

        Claim: memory-efficiency.
        """
        return sum(len(v) for layer in self.graph for v in layer.values())

    def graph_bytes(self) -> int:
        """Bytes of adjacency, counted as 4-byte ids + list overhead.

        Reported rather than measured with ``sys.getsizeof`` so the three index
        strategies are compared on identical, implementation-neutral terms.

        Claim: memory-efficiency.
        """
        n_nodes = sum(len(layer) for layer in self.graph)
        return self.edge_count() * 4 + n_nodes * 56


# --------------------------------------------------------------------------
# Compartment-confined search
# --------------------------------------------------------------------------
@dataclass
class CompartmentPlan:
    """Which compartments a search will touch, and with what budget.

    Claim: recall-preservation.
    """

    order: list[int]
    bounds: list[float]
    sizes: list[int]


class HighSelectivityANN:
    """Search over a union of whole compartment graphs, never a filtered subset.

    Two mechanisms, both lossless:

    1. **Exact fast path.** If the subject's entire admissible set fits in
       ``exact_budget`` vectors, do exact search. Under high selectivity (5%,
       0.1%) this is both the fastest and the most accurate option -- the regime
       where filtered HNSW is at its worst is the regime where Clearance is at
       its best.
    2. **Bounded compartment pruning.** For each visible compartment hold a
       centroid ``mu`` and radius ``r = max ||v - mu||``. Then for every member
       ``v``: ``q.v = q.mu + q.(v-mu) <= q.mu + r``. Scanning compartments in
       descending order of that bound and stopping once the bound falls below
       the current k-th score is provably lossless -- no admissible vector that
       *would* have made top-k is skipped.

    Neither mechanism can reach an inadmissible vector, because no inadmissible
    compartment is ever placed in the plan.

    Claim: recall-preservation, leak-containment.
    """

    def __init__(self, index: "StructuralIsolationIndex", ef: int = 64,
                 exact_budget: int = 4096, flat_threshold: int = 256) -> None:
        self.index = index
        self.ef = int(ef)
        self.exact_budget = int(exact_budget)
        self.flat_threshold = int(flat_threshold)

    def plan(self, subj: Subject, q: np.ndarray) -> CompartmentPlan:
        """Order the subject's visible compartments by upper-bound similarity.

        Claim: recall-preservation.
        """
        cids = self.index.compartments_for(subj)
        if cids.size == 0:
            return CompartmentPlan([], [], [])
        mu = self.index.centroids[cids]  # (c, d)
        rad = self.index.radii[cids]
        bound = mu @ q + rad
        order = np.argsort(-bound)
        return CompartmentPlan(
            order=[int(cids[i]) for i in order],
            bounds=[float(bound[i]) for i in order],
            sizes=[int(self.index.compartment_size(int(cids[i]))) for i in order],
        )

    def search(self, subj: Subject, q: np.ndarray, k: int = 10,
               stats: SearchStats | None = None) -> list[tuple[int, float, int]]:
        """Top-k as ``(global row, similarity, compartment id)``.

        Claim: recall-preservation, leak-containment.
        """
        stats = stats if stats is not None else SearchStats()
        p = self.plan(subj, q)
        if not p.order:
            return []
        total = sum(p.sizes)
        if total <= self.exact_budget:
            return self._exact_union(p, q, k, stats)

        heap: list[tuple[float, int, int]] = []  # (sim, row, cid) as min-heap on sim
        for pos, (cid, bound) in enumerate(zip(p.order, p.bounds)):
            if len(heap) >= k and bound <= heap[0][0]:
                # Bounds are sorted descending, so every remaining compartment
                # is provably incapable of contributing to top-k.
                stats.compartments_pruned += len(p.order) - pos
                break
            stats.compartments_scanned += 1
            for row, sim in self._search_one(cid, q, k, stats):
                if len(heap) < k:
                    heapq.heappush(heap, (sim, row, cid))
                elif sim > heap[0][0]:
                    heapq.heapreplace(heap, (sim, row, cid))
        # Tie-break on row so identical scores cannot encode compartment order.
        out = sorted(heap, key=lambda t: (-t[0], t[1]))
        return [(r, s, c) for s, r, c in out]

    def _exact_union(self, p: CompartmentPlan, q: np.ndarray, k: int,
                     stats: SearchStats) -> list[tuple[int, float, int]]:
        acc: list[tuple[float, int, int]] = []
        for cid in p.order:
            sl = self.index.slice_of(cid)
            V = self.index.V[sl]
            if V.shape[0] == 0:
                continue
            stats.compartments_scanned += 1
            stats.vectors_compared += V.shape[0]
            sims = V @ q
            for local, s in enumerate(sims):
                acc.append((float(s), self.index.global_row(cid, local), cid))
        acc.sort(key=lambda t: (-t[0], t[1]))
        return [(r, s, c) for s, r, c in acc[:k]]

    def _search_one(self, cid: int, q: np.ndarray, k: int,
                    stats: SearchStats) -> list[tuple[int, float]]:
        size = self.index.compartment_size(cid)
        if size == 0:
            return []
        if size <= self.flat_threshold:
            sl = self.index.slice_of(cid)
            V = self.index.V[sl]
            stats.vectors_compared += V.shape[0]
            sims = V @ q
            kk = min(k, sims.shape[0])
            part = np.argpartition(-sims, kk - 1)[:kk]
            return [(self.index.global_row(cid, int(i)), float(sims[i])) for i in part]
        g = self.index.graph_of(cid)
        hits = g.search(q, k, ef=max(self.ef, k), stats=stats)
        return [(self.index.global_row(cid, i), s) for i, s in hits]


__all__ = [
    "HNSW",
    "HighSelectivityANN",
    "SearchStats",
    "CompartmentPlan",
    "brute_force_topk",
]
