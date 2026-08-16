"""Two retrieval pipelines: today's best practice, and Clearance.

Both do the same visible work -- retrieve, summarise, remember, cache, answer --
so that the comparison is about *where isolation lives*, not about feature
parity. The difference is entirely in the plumbing:

============  ==================================  ==============================
              Baseline (conditions A / B / C)     Clearance (condition D)
============  ==================================  ==============================
Index         one global HNSW                     one graph per access class
Access check  application-layer ``if``            address-space partition
Summaries     plain text in a store               lineage-attributed artifact
Agent memory  plain text in a store               lineage-attributed artifact
Cache         keyed on (user, query)              keyed on (user, **authority
                                                  epoch**, query)
Revocation    index stops serving the chunk       index stops serving the chunk
              and every copy keeps serving        *and* GC walks the lineage DAG
Scores        normalised over the pre-ACL pool    normalised over visible only
============  ==================================  ==============================

The cache row is worth reading twice. Keying a cache on the user's authority
epoch instead of just their id is a one-line change that closes an entire leak
channel; the summary and memory rows are the ones that genuinely require
provenance tracking.

No language model is called anywhere. Summaries are extractive and
deterministic, which keeps the benchmark reproducible and keeps the measured
quantity (does revoked content survive in a derivative?) free of sampling noise.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import numpy as np

from .acl import AccessDirectory
from .ann import HighSelectivityANN, SearchStats
from .index import SingleIndexAppFilter, StructuralIsolationIndex
from .leak_guard import ExistenceLeakGuard, GuardConfig, Normalisation
from .lineage import ArtifactKind, LineageGraph, Span, Status
from .revocation import GCMode, RevocationEngine
from .types import Clock, Corpus, Hit, RetrievalResult, Subject, VirtualClock

_SENT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass
class AnswerBundle:
    """Everything one ``ask`` produced, including what it wrote down.

    Claim: revocation-propagation.
    """

    query: str
    result: RetrievalResult
    answer: str
    citations: list[str] = field(default_factory=list)
    derivative_ids: list[str] = field(default_factory=list)
    from_cache: bool = False
    stats: SearchStats | None = None


def extractive_summary(texts: list[tuple[str, str]]) -> tuple[str, list[Span]]:
    """Concatenate one sentence per source, recording byte spans per source.

    Deterministic by design. The spans are the payload: they are what lets a
    later revocation remove the two sentences that came from a withdrawn
    document while leaving the rest of a legitimate summary intact.

    Claim: revocation-propagation.
    """
    out: list[str] = []
    spans: list[Span] = []
    pos = 0
    for chunk_id, text in texts:
        sent = _SENT_RE.split(text.strip())
        take = " ".join(sent[1:3]) if len(sent) > 2 else text.strip()
        take = take.strip()
        if not take:
            continue
        if out:
            out.append(" ")
            pos += 1
        spans.append(Span(pos, pos + len(take), chunk_id))
        out.append(take)
        pos += len(take)
    return "".join(out), spans


# --------------------------------------------------------------------------
class BaselineRAG:
    """Single shared index + application-layer filtering, with plain derivatives.

    ``mode`` selects the benchmark condition:

    * ``"none"`` -> A, no access check at all (the leakage ceiling).
    * ``"post"`` -> B, retrieve-then-discard.
    * ``"pre"``  -> C, filter during traversal (current best practice).

    ``strict_guard`` upgrades C to "C-strict": visible-only score normalisation
    and suppressed counts. C-strict closes the *existence* channel and is
    included so the headline result cannot be dismissed as beating a careless
    implementation -- it still leaks through derivatives, because no amount of
    query-time care reaches a summary that was written yesterday.

    Claim: leak-containment (as the comparison baseline).
    """

    def __init__(self, corpus: Corpus, directory: AccessDirectory, mode: str = "pre",
                 k: int = 10, ef: int = 64, strict_guard: bool = False,
                 clock: Clock | None = None, index: SingleIndexAppFilter | None = None,
                 canaries: dict[str, str] | None = None,
                 max_visits: int | None = None, label: str | None = None) -> None:
        self.corpus = corpus
        self.directory = directory
        self.mode = mode
        self.k = int(k)
        self.ef = int(ef)
        self.max_visits = max_visits
        self.clock = clock
        self.canaries = canaries or {}
        self.index = index or SingleIndexAppFilter(corpus)
        cfg = (GuardConfig(normalisation=Normalisation.VISIBLE_SOFTMAX,
                           quantise_bits=12, constant_cardinality=False,
                           suppress_counts=True, equalise_latency=False)
               if strict_guard else GuardConfig.unguarded())
        self.guard = ExistenceLeakGuard(cfg)
        self.strict_guard = strict_guard
        # Derivative stores with no provenance whatsoever -- the status quo.
        self.summaries: dict[str, list[tuple[str, float]]] = {}
        self.memories: dict[str, list[tuple[str, float]]] = {}
        self.cache: dict[tuple[str, str], tuple[str, float]] = {}
        self.name = label or ({"none": "A_no_filter", "post": "B_post_filter",
                               "pre": "C_pre_filter"}[mode]
                              + ("_strict" if strict_guard else ""))

    # -- retrieval --------------------------------------------------------
    def retrieve(self, subj: Subject, qvec: np.ndarray, k: int | None = None) -> RetrievalResult:
        """Retrieve under the configured application-layer discipline.

        Claim: leak-containment, recall-preservation.
        """
        k = k or self.k
        stats = SearchStats()
        t0 = time.perf_counter()
        raw = self.index.search(subj, qvec, k=k, mode=self.mode, ef=self.ef,
                                max_visits=self.max_visits, stats=stats)
        # Models a reranking stage that sees the pre-ACL candidate list. This is
        # the concrete mechanism by which a *correct* pre-filter still lets
        # hidden documents influence the numbers a user is shown.
        pool = self.index.graph.search(qvec, k * 4, ef=max(self.ef, k * 4))
        latency = time.perf_counter() - t0
        hits = [Hit(self.corpus.chunks[r].chunk_id, r, s) for r, s in raw]
        hits.sort(key=lambda h: (-h.score, h.chunk_id))
        scores = self.guard.normalise([h.score for h in hits], [s for _, s in pool])
        for h, s in zip(hits, scores):
            h.score = s
        n_filtered = max(0, len(pool) - len(hits)) if self.mode != "none" else 0
        res = self.guard.finalise(hits, k, latency, filler=(),
                                  n_candidates=len(pool), n_filtered=n_filtered)
        res.diag = {"stats": stats, "mode": self.mode}
        return res

    # -- derivative-producing path ----------------------------------------
    def ask(self, pid: str, text: str, qvec: np.ndarray,
            at: float | None = None, k: int | None = None) -> AnswerBundle:
        """Answer, and persist a summary, a memory and a cache entry.

        The cache is keyed on ``(pid, text)``. Nothing in that key changes when
        the user's permissions change, which is exactly how a post-revocation
        query gets served pre-revocation content.

        Claim: revocation-propagation (the failure being measured).
        """
        at = at if at is not None else (self.clock.now() if self.clock else 0.0)
        ck = (pid, text)
        if ck in self.cache:
            ans, _ = self.cache[ck]
            return AnswerBundle(query=text, result=RetrievalResult([], 0.0), answer=ans,
                                from_cache=True)
        subj = self.directory.subject(pid, at)
        res = self.retrieve(subj, qvec, k=k)
        srcs = [(h.chunk_id, self.corpus.chunk(h.chunk_id).text) for h in res.hits[:3]]
        summary, _ = extractive_summary(srcs)
        answer = f"Based on {len(srcs)} source(s): {summary}"
        self.summaries.setdefault(pid, []).append((summary, at))
        self.memories.setdefault(pid, []).append(
            (f"User {pid} asked about: {text} -> {summary[:220]}", at))
        self.cache[ck] = (answer, at)
        return AnswerBundle(query=text, result=res, answer=answer,
                            citations=[c for c, _ in srcs],
                            stats=res.diag.get("stats"))

    def derivative_readout(self, pid: str, at: float | None = None) -> list[tuple[str, str]]:
        """Everything this pipeline would still show the user from storage.

        Claim: revocation-propagation.
        """
        out: list[tuple[str, str]] = []
        out += [("summary", s) for s, _ in self.summaries.get(pid, [])]
        out += [("memory", m) for m, _ in self.memories.get(pid, [])]
        out += [("cache", a) for (p, _), (a, _) in self.cache.items() if p == pid]
        return out

    def revoke(self, pid: str, token: str, at: float | None = None):
        """Withdraw a grant. The derivative stores are not even notified.

        Claim: revocation-propagation.
        """
        at = at if at is not None else (self.clock.now() if self.clock else 0.0)
        return self.directory.revoke(pid, token, at=at)

    def reachable_rows(self, subj: Subject) -> set[int]:
        """Rows this pipeline's index could reach for the subject.

        Claim: leak-containment.
        """
        return self.index.reachable_rows(subj)


# --------------------------------------------------------------------------
class ClearanceRAG:
    """Structural isolation + lineage-tracked derivatives + existence guard.

    Claim: leak-containment, revocation-propagation, recall-preservation,
    memory-efficiency.
    """

    def __init__(self, corpus: Corpus, directory: AccessDirectory, k: int = 10,
                 ef: int = 64, clock: Clock | None = None,
                 gc_mode: GCMode = GCMode.EAGER, gc_interval: float = 30.0,
                 guard_cfg: GuardConfig | None = None,
                 index: StructuralIsolationIndex | None = None,
                 canaries: dict[str, str] | None = None) -> None:
        self.corpus = corpus
        self.directory = directory
        self.k = int(k)
        self.clock = clock
        self.canaries = canaries or {}
        self.index = index or StructuralIsolationIndex(corpus)
        self.ann = HighSelectivityANN(self.index, ef=ef)
        self.guard = ExistenceLeakGuard(guard_cfg or GuardConfig())
        self.lineage = LineageGraph()
        for c in corpus.chunks:
            self.lineage.register_chunk(c.chunk_id, c.text, c.policy, at=0.0)
        self.engine = RevocationEngine(self.lineage, directory, corpus,
                                       index=self.index, mode=gc_mode,
                                       gc_interval=gc_interval, clock=clock)
        self.cache: dict[tuple, str] = {}
        self.name = "D_clearance"

    # -- retrieval --------------------------------------------------------
    def _filler(self, subj: Subject, k: int, exclude: set[str]) -> list[Hit]:
        """Deterministic padding drawn from the subject's *own* visible corpus.

        Ordered by chunk id rather than by index position so the padding is
        identical in both worlds of the existence audit.

        Claim: leak-containment.
        """
        out: list[Hit] = []
        for cid in self.index.compartments_for(subj):
            sl = self.index.slice_of(int(cid))
            for pos in range(sl.start, min(sl.stop, sl.start + k * 2)):
                row = int(self.index.perm[pos])
                ch = self.corpus.chunks[row]
                if ch.chunk_id not in exclude:
                    out.append(Hit(ch.chunk_id, row, 0.0, int(cid)))
            if len(out) >= k * 2:
                break
        out.sort(key=lambda h: h.chunk_id)
        return out

    def retrieve(self, subj: Subject, qvec: np.ndarray, k: int | None = None) -> RetrievalResult:
        """Compartment-confined search, then existence-safe response shaping.

        Claim: leak-containment, recall-preservation.
        """
        k = k or self.k
        stats = SearchStats()
        t0 = time.perf_counter()
        raw = self.ann.search(subj, qvec, k=k, stats=stats)
        latency = time.perf_counter() - t0
        hits = [Hit(self.corpus.chunks[r].chunk_id, r, s, c) for r, s, c in raw]
        hits.sort(key=lambda h: (-h.score, h.chunk_id))
        scores = self.guard.normalise([h.score for h in hits])  # visible-only
        for h, s in zip(hits, scores):
            h.score = s
        res = self.guard.finalise(
            hits, k, latency,
            filler=self._filler(subj, k, {h.chunk_id for h in hits}),
            n_candidates=None, n_filtered=None,
        )
        res.diag = {"stats": stats, "mode": "clearance"}
        return res

    # -- derivative-producing path ----------------------------------------
    def ask(self, pid: str, text: str, qvec: np.ndarray,
            at: float | None = None, k: int | None = None) -> AnswerBundle:
        """Answer, and persist provenance-tracked summary, memory and cache.

        The cache key includes the directory's authority epoch, so a revocation
        makes every prior entry unreachable without any sweep at all. The
        summary and memory go through ``LineageGraph.derive``, which is what the
        GC later walks.

        Claim: revocation-propagation.
        """
        at = at if at is not None else (self.clock.now() if self.clock else 0.0)
        ck = (self.directory.cache_key(pid), text)
        if ck in self.cache:
            aid = self.cache[ck]
            art = self.lineage.artifacts[aid]
            if art.status is not Status.TOMBSTONED:
                return AnswerBundle(query=text, result=RetrievalResult([], 0.0),
                                    answer=art.visible_text(), from_cache=True,
                                    derivative_ids=[aid])
        subj = self.directory.subject(pid, at)
        res = self.retrieve(subj, qvec, k=k)
        srcs = [(h.chunk_id, self.corpus.chunk(h.chunk_id).text)
                for h in res.hits[:3] if h.score > 0.0]
        summary, spans = extractive_summary(srcs)
        parents = [c for c, _ in srcs]
        ids: list[str] = []
        if parents:
            s_art = self.lineage.derive(ArtifactKind.SUMMARY, summary, spans, parents,
                                        at=at, owner=pid, meta={"query": text})
            ids.append(s_art.aid)
            # Agent memory embeds a truncated copy of the summary. Spans are
            # re-based onto the truncation and clipped, so a span that only
            # partly survives truncation still redacts the part that did -- an
            # off-by-one here would leave revoked text visible in memory.
            head = f"User {pid} asked about: {text} -> "
            body = summary[:220]
            mem_text = head + body
            m_spans = []
            for sp in spans:
                s = max(sp.start, 0)
                e = min(sp.end, len(body))
                if e > s:
                    m_spans.append(Span(len(head) + s, len(head) + e, sp.source))
            m_art = self.lineage.derive(ArtifactKind.MEMORY, mem_text, m_spans,
                                        [s_art.aid], at=at, owner=pid)
            ids.append(m_art.aid)
            answer_text = f"Based on {len(srcs)} source(s): {summary}"
            a_off = len(answer_text) - len(summary)
            c_art = self.lineage.derive(
                ArtifactKind.CACHE, answer_text,
                [Span(sp.start + a_off, sp.end + a_off, sp.source) for sp in spans],
                [s_art.aid], at=at, owner=pid, meta={"query": text})
            ids.append(c_art.aid)
            self.cache[ck] = c_art.aid
            answer = c_art.visible_text()
        else:
            answer = "No authorised sources matched this question."
        return AnswerBundle(query=text, result=res, answer=answer,
                            citations=parents, derivative_ids=ids,
                            stats=res.diag.get("stats"))

    def derivative_readout(self, pid: str, at: float | None = None) -> list[tuple[str, str]]:
        """Everything still served from storage, after redaction.

        Claim: revocation-propagation.
        """
        out: list[tuple[str, str]] = []
        for a in self.lineage.by_owner(pid):
            if a.kind is ArtifactKind.CHUNK or a.status is Status.TOMBSTONED:
                continue
            out.append((a.kind.value, a.visible_text()))
        return out

    def revoke(self, pid: str, token: str, at: float | None = None):
        """Withdraw a grant *and* propagate it into every derivative.

        Claim: revocation-propagation.
        """
        at = at if at is not None else (self.clock.now() if self.clock else 0.0)
        ev = self.directory.revoke(pid, token, at=at)
        self.engine.observe(ev)
        return ev

    def tick(self, now: float | None = None):
        """Advance deferred GC. No-op in eager mode.

        Claim: revocation-propagation.
        """
        now = now if now is not None else (self.clock.now() if self.clock else 0.0)
        if self.engine.mode is GCMode.DEFERRED and self.engine.due(now):
            return self.engine.run_gc(now)
        return []

    def reachable_rows(self, subj: Subject) -> set[int]:
        """Rows this pipeline's index could reach for the subject.

        Claim: leak-containment.
        """
        return self.index.reachable_rows(subj)


def canary_leak(readout: list[tuple[str, str]], forbidden_markers: set[str]) -> list[str]:
    """Which forbidden canaries survive in text a user is still shown.

    Text-level and independent of the lineage bookkeeping, so it can catch a bug
    in the redaction code rather than inheriting it.

    Claim: leak-containment, revocation-propagation.
    """
    found = []
    for _, text in readout:
        for m in forbidden_markers:
            if m in text:
                found.append(m)
    return sorted(set(found))


__all__ = ["AnswerBundle", "BaselineRAG", "ClearanceRAG", "canary_leak",
           "extractive_summary"]
