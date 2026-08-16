"""Revocation propagation: making a withdrawn permission actually take effect.

The measurement that matters
----------------------------
Revoking a grant is instantaneous in the directory and instantaneous on the
retrieval path. It is *not* instantaneous everywhere else, and the interesting
quantity is:

    revocation lag = (time the last derivative stops serving revoked content)
                     - (time the grant was revoked)

For a system with no lineage this quantity is **unbounded** -- the summary of a
document you can no longer open is served forever, because nothing in the
system knows the summary and the document are related. Reporting that as
"infinity" rather than as a large number is the honest description.

For Clearance the lag is bounded by construction and comes in two regimes:

* ``EAGER`` -- propagate synchronously on the event. Lag equals the cost of one
  reverse-reachability walk over the lineage DAG.
* ``DEFERRED`` -- amortise into a periodic sweep. Lag is bounded by the sweep
  interval plus that same walk. This is what a real deployment would run, and
  its bound is what the SLA test asserts.

Two independent leak detectors
------------------------------
Redaction bookkeeping could itself be buggy, so a leak is checked twice:

1. **Lineage detector** -- does a served artifact still carry a live span whose
   source chunk is now forbidden?
2. **Canary detector** -- does the served *text* still contain the forbidden
   chunk's unique marker (see :mod:`clearance.synth`)?

The benchmark asserts the two agree. A disagreement means the redaction logic is
wrong, and the run fails loudly instead of reporting a flattering number.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from .acl import AccessDirectory, AccessEvent
from .lineage import Artifact, ArtifactKind, LineageGraph, Span, Status
from .types import Clock, Corpus, Subject, VirtualClock

INF = float("inf")


class GCMode(str, Enum):
    """How aggressively derivatives are reconciled with authority.

    ``NONE`` is not a strawman: it is what a RAG stack does today when its
    summary store, agent memory and cache are separate systems from its vector
    database.

    Claim: revocation-propagation.
    """

    NONE = "none"
    EAGER = "eager"
    DEFERRED = "deferred"


@dataclass
class PurgeRecord:
    """One artifact's transition out of service, with its lag.

    Claim: revocation-propagation.
    """

    aid: str
    kind: str
    owner: str | None
    event_at: float
    purged_at: float
    action: str  # redacted | tombstoned | none
    depth: int = 1

    @property
    def lag(self) -> float:
        """Seconds from the revoke event to this artifact going dark.

        Claim: revocation-propagation.
        """
        return self.purged_at - self.event_at


@dataclass
class RevocationReceipt:
    """The auditable outcome of propagating one revocation.

    Claim: revocation-propagation.
    """

    event: AccessEvent
    forbidden_chunks: set[str]
    purges: list[PurgeRecord] = field(default_factory=list)
    compute_seconds: float = 0.0
    mode: str = "eager"
    implicated_chunks: int = 0  # forbidden chunks that actually have derivatives

    @property
    def amplification(self) -> float:
        """Derivatives purged per *implicated* source chunk.

        The denominator is deliberately the number of revoked chunks that had
        derivatives at all, not the number revoked. Dividing by every revoked
        chunk would dilute the figure with documents the user never retrieved
        and understate how far a single touched document propagates -- typically
        into a summary, an agent memory and a cache entry at once.

        Claim: revocation-propagation.
        """
        return len(self.purges) / max(self.implicated_chunks, 1)

    def max_lag(self) -> float:
        """Worst lag in this receipt: the bound the SLA is judged on.

        Claim: revocation-propagation.
        """
        return max((p.lag for p in self.purges), default=0.0)

    def by_kind(self) -> dict[str, int]:
        """Purge counts per derivative channel.

        Claim: revocation-propagation.
        """
        out: dict[str, int] = defaultdict(int)
        for p in self.purges:
            out[p.kind] += 1
        return dict(out)

    def as_dict(self) -> dict:
        """Serialise the receipt for results.json.

        Claim: revocation-propagation.
        """
        return {
            "pid": self.event.pid,
            "token": self.event.token,
            "event_at": self.event.at,
            "mode": self.mode,
            "n_forbidden_chunks": len(self.forbidden_chunks),
            "n_purged": len(self.purges),
            "amplification": round(self.amplification, 3),
            "max_lag_s": round(self.max_lag(), 6),
            "compute_seconds": round(self.compute_seconds, 6),
            "by_kind": self.by_kind(),
        }


class RevocationEngine:
    """Propagates authority changes into every derivative, and times it.

    Claim: revocation-propagation, leak-containment.
    """

    def __init__(self, lineage: LineageGraph, directory: AccessDirectory,
                 corpus: Corpus, index=None, mode: GCMode = GCMode.EAGER,
                 gc_interval: float = 60.0, clock: Clock | None = None,
                 tombstone_threshold: float = 0.34) -> None:
        self.lineage = lineage
        self.directory = directory
        self.corpus = corpus
        self.index = index
        self.mode = GCMode(mode)
        self.gc_interval = float(gc_interval)
        self.clock = clock
        self.tombstone_threshold = float(tombstone_threshold)
        self.pending: list[AccessEvent] = []
        self.receipts: list[RevocationReceipt] = []
        self.last_sweep: float = 0.0
        self.stale_serves: int = 0
        self._row_to_chunk = {c.vec_row: c.chunk_id for c in corpus.chunks}

    # -- what a revocation actually forbids ------------------------------
    def forbidden_chunks(self, pid: str, at: float, eps: float = 1e-6) -> set[str]:
        """Chunks visible to ``pid`` just before ``at`` but not at ``at``.

        When a structural index is available this is computed over the
        *compartment* delta rather than the whole corpus: only compartments the
        subject has lost need to be enumerated. Structural isolation therefore
        also makes revocation cheap, which is why the eager mode's lag stays in
        the millisecond range as the corpus grows.

        Claim: revocation-propagation, memory-efficiency.
        """
        before = self.directory.subject(pid, at - eps)
        after = self.directory.subject(pid, at)
        if self.index is not None and hasattr(self.index, "compartments_for"):
            lost = set(int(x) for x in self.index.compartments_for(before)) - \
                   set(int(x) for x in self.index.compartments_for(after))
            out: set[str] = set()
            for cid in lost:
                sl = self.index.slice_of(cid)
                for pos in range(sl.start, sl.stop):
                    out.add(self._row_to_chunk[int(self.index.perm[pos])])
            return out
        return {c.chunk_id for c in self.corpus.chunks
                if c.policy.permits(before) and not c.policy.permits(after)}

    # -- event intake ----------------------------------------------------
    def observe(self, event: AccessEvent) -> RevocationReceipt | None:
        """Route an authority event according to the configured GC mode.

        Claim: revocation-propagation.
        """
        if event.action != "revoke":
            return None
        if self.mode is GCMode.NONE:
            # Deliberately do nothing: this is the baseline whose lag is
            # unbounded, and the benchmark reports it as such.
            self.receipts.append(RevocationReceipt(event, set(), [], 0.0, "none"))
            return self.receipts[-1]
        if self.mode is GCMode.EAGER:
            return self._propagate(event, mode="eager")
        self.pending.append(event)
        return None

    def due(self, now: float) -> bool:
        """Is a deferred sweep owed at ``now``?

        Claim: revocation-propagation.
        """
        return bool(self.pending) and (now - self.last_sweep) >= self.gc_interval

    def run_gc(self, now: float | None = None) -> list[RevocationReceipt]:
        """Reconcile every queued revocation. Bounded-lag path.

        Claim: revocation-propagation.
        """
        now = self.clock.now() if (now is None and self.clock) else (now or 0.0)
        out = []
        queued, self.pending = self.pending, []
        for ev in queued:
            out.append(self._propagate(ev, mode="deferred", at=now))
        self.last_sweep = now
        return out

    # -- the propagation itself ------------------------------------------
    def _propagate(self, event: AccessEvent, mode: str,
                   at: float | None = None) -> RevocationReceipt:
        """Reverse-reachability walk, then redact or tombstone each descendant.

        The walk is the entire mechanism: from the forbidden chunks, follow
        ``derived_from`` edges forward to every summary, memory, cache entry and
        answer that used them, at any depth.

        Claim: revocation-propagation.
        """
        t_wall0 = time.perf_counter()
        forbidden = self.forbidden_chunks(event.pid, event.at)
        touched = self.lineage.descendants(forbidden)
        purges: list[PurgeRecord] = []
        implicated: set[str] = set()
        for aid in touched:
            a = self.lineage.artifacts[aid]
            # Revocation is per-principal: another owner who retains access keeps
            # their copy. Owner-less (shared) artifacts are always reconciled.
            if a.owner is not None and a.owner != event.pid:
                continue
            src = self.lineage.source_chunks(aid) & forbidden
            if not src:
                continue
            implicated |= src
            a.dead_sources |= src
            if a.live_fraction() <= self.tombstone_threshold:
                a.status = Status.TOMBSTONED
                action = "tombstoned"
            else:
                a.status = Status.REDACTED
                action = "redacted"
            purges.append(PurgeRecord(aid=aid, kind=a.kind.value, owner=a.owner,
                                      event_at=event.at, purged_at=0.0, action=action))
        compute = time.perf_counter() - t_wall0

        # Convert real compute cost into timeline time so the reported lag is a
        # measured quantity, not a definitional zero.
        if at is None:
            at = event.at
        purged_at = at + compute
        if isinstance(self.clock, VirtualClock) and self.clock.now() < purged_at:
            self.clock._t = purged_at
        for p in purges:
            p.purged_at = purged_at
            a = self.lineage.artifacts[p.aid]
            a.invalidated_at = purged_at

        r = RevocationReceipt(event=event, forbidden_chunks=forbidden, purges=purges,
                              compute_seconds=compute, mode=mode,
                              implicated_chunks=len(implicated))
        self.receipts.append(r)
        return r

    def reclassify(self, chunk_ids: set[str], at: float) -> RevocationReceipt:
        """Document-side revocation: a chunk is reclassified for *everyone*.

        Unlike a principal-scoped revoke this purges derivatives regardless of
        owner. Included because reclassification is the other real-world trigger
        and it stresses the same machinery harder.

        Claim: revocation-propagation.
        """
        ev = AccessEvent(at=at, pid="*", token="reclassify", action="revoke",
                         reason="document reclassification")
        t0 = time.perf_counter()
        touched = self.lineage.descendants(chunk_ids)
        purges = []
        implicated: set[str] = set()
        for aid in touched:
            a = self.lineage.artifacts[aid]
            src = self.lineage.source_chunks(aid) & chunk_ids
            if not src:
                continue
            implicated |= src
            a.dead_sources |= src
            a.status = (Status.TOMBSTONED
                        if a.live_fraction() <= self.tombstone_threshold
                        else Status.REDACTED)
            purges.append(PurgeRecord(aid, a.kind.value, a.owner, at, 0.0,
                                      a.status.value))
        compute = time.perf_counter() - t0
        for p in purges:
            p.purged_at = at + compute
        r = RevocationReceipt(ev, set(chunk_ids), purges, compute, "reclassify",
                              implicated_chunks=len(implicated))
        self.receipts.append(r)
        return r

    # -- leak detection ---------------------------------------------------
    def leaking_artifacts(self, pid: str, at: float,
                          canaries: dict[str, str] | None = None) -> dict:
        """Which of ``pid``'s derivatives still expose now-forbidden content.

        Runs both detectors and reports their agreement. ``canaries`` maps
        ``chunk_id -> unique marker string``; when supplied, the text detector is
        exact and independent of the lineage bookkeeping under test.

        Claim: leak-containment, revocation-propagation.
        """
        subj = self.directory.subject(pid, at)
        forbidden = {c.chunk_id for c in self.corpus.chunks if not c.policy.permits(subj)}
        by_lineage: set[str] = set()
        by_canary: set[str] = set()
        for a in self.lineage.artifacts.values():
            if a.kind is ArtifactKind.CHUNK or a.owner != pid:
                continue
            if a.status is Status.TOMBSTONED:
                continue
            served = a.visible_text()
            live_sources = {sp.source for sp in a.spans if sp.source not in a.dead_sources}
            if live_sources & forbidden:
                by_lineage.add(a.aid)
            if canaries:
                for cid in forbidden:
                    mark = canaries.get(cid)
                    if mark and mark in served:
                        by_canary.add(a.aid)
                        break
        return {
            "pid": pid,
            "at": at,
            "n_forbidden_chunks": len(forbidden),
            "leaking_by_lineage": sorted(by_lineage),
            "leaking_by_canary": sorted(by_canary),
            "n_leaking": len(by_lineage | by_canary),
            "detectors_agree": by_lineage == by_canary,
        }

    # -- reporting --------------------------------------------------------
    def lag_summary(self) -> dict:
        """Distribution of revocation lag across every purge performed.

        ``NONE`` mode yields no purges at all; that is reported as an infinite
        lag with an explicit ``unbounded`` flag rather than as a missing value,
        because "we never measured a purge" and "the purge was fast" must not
        look alike in a results table.

        Claim: revocation-propagation.
        """
        lags = [p.lag for r in self.receipts for p in r.purges]
        n_events = sum(1 for r in self.receipts)
        if not lags:
            return {
                "mode": self.mode.value,
                "n_events": n_events,
                "n_purges": 0,
                "unbounded": self.mode is GCMode.NONE,
                "mean_lag_s": INF if self.mode is GCMode.NONE else 0.0,
                "p50_lag_s": INF if self.mode is GCMode.NONE else 0.0,
                "p95_lag_s": INF if self.mode is GCMode.NONE else 0.0,
                "max_lag_s": INF if self.mode is GCMode.NONE else 0.0,
                "mean_amplification": 0.0,
            }
        arr = np.array(lags, dtype=float)
        amps = [r.amplification for r in self.receipts if r.forbidden_chunks]
        return {
            "mode": self.mode.value,
            "n_events": n_events,
            "n_purges": len(lags),
            "unbounded": False,
            "mean_lag_s": float(arr.mean()),
            "p50_lag_s": float(np.percentile(arr, 50)),
            "p95_lag_s": float(np.percentile(arr, 95)),
            "max_lag_s": float(arr.max()),
            "mean_amplification": float(np.mean(amps)) if amps else 0.0,
            "gc_interval_s": self.gc_interval if self.mode is GCMode.DEFERRED else 0.0,
        }


__all__ = ["GCMode", "PurgeRecord", "RevocationEngine", "RevocationReceipt", "INF"]
