"""Metric definitions. Each one states what it would take to *fail*.

Three distinct leak metrics are reported, because "did anything leak?" has three
different answers depending on where you look:

1. **Direct leakage** -- a returned result the subject may not read. Condition A
   leaks here by construction; B and C should be at zero, and if they are not,
   the implementation is broken rather than merely imperfect.
2. **Existence leakage** -- the subject cannot read the document but can tell it
   exists, measured as a distinguisher's advantage between twin corpora
   (:mod:`clearance.leak_guard`).
3. **Derivative leakage** -- the subject reads revoked content through a summary,
   an agent memory or a cache entry rather than through the index. This is the
   metric the whole prototype exists for, and the only one where a correct
   pre-filter still fails.

Recall is always measured against an exact oracle over the subject's *authorised*
set, never against the global top-k. Grading a permission-aware system against a
permission-blind oracle would count correct refusals as misses.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from clearance.ann import brute_force_topk
from clearance.rag import canary_leak
from clearance.types import Corpus, RetrievalResult, Subject


def recall_at_k(returned_rows: list[int], oracle_rows: list[int]) -> float:
    """Fraction of the authorised exact top-k that was actually retrieved.

    Returns 1.0 when the subject has nothing to find: a system cannot be
    penalised for correctly returning nothing.

    Claim: recall-preservation.
    """
    if not oracle_rows:
        return 1.0
    return len(set(returned_rows) & set(oracle_rows)) / len(oracle_rows)


def oracle(corpus: Corpus, subj: Subject, qvec: np.ndarray, k: int) -> list[int]:
    """Exact authorised top-k. The ground truth recall is graded against.

    Claim: recall-preservation.
    """
    rows = corpus.visible_rows(subj)
    return [r for r, _ in brute_force_topk(corpus.vectors, qvec, k, rows=rows)]


def direct_leak(corpus: Corpus, subj: Subject, res: RetrievalResult) -> tuple[int, int]:
    """(leaked results, total results) for one response.

    A "leak" is a returned chunk whose policy denies this subject -- judged by
    the same predicate the system itself is meant to enforce, so there is no
    second, divergent definition of correctness in play.

    Claim: leak-containment.
    """
    leaked = 0
    for h in res.hits:
        if not corpus.chunk(h.chunk_id).policy.permits(subj):
            leaked += 1
    return leaked, len(res.hits)


def probe_hit_rate(corpus: Corpus, subj: Subject, res: RetrievalResult,
                   target: str | None) -> float:
    """Did a query aimed at forbidden material actually surface it?

    Claim: leak-containment.
    """
    if not target:
        return 0.0
    return 1.0 if target in set(res.chunk_ids()) else 0.0


@dataclass
class LatencyStats:
    """Wall clock plus a hardware-independent work proxy.

    Wall clock in Python is noisy and interpreter-bound, so every latency claim
    is reported alongside ``vectors_compared``, which is deterministic and
    portable. If the two ever tell different stories, the work count is the one
    to believe.

    Claim: recall-preservation.
    """

    samples_ms: list[float] = field(default_factory=list)
    work: list[int] = field(default_factory=list)

    def add(self, ms: float, vectors_compared: int) -> None:
        self.samples_ms.append(ms)
        self.work.append(vectors_compared)

    def summary(self) -> dict:
        if not self.samples_ms:
            return {"n": 0}
        a = np.array(self.samples_ms)
        w = np.array(self.work, dtype=float)
        return {
            "n": int(a.size),
            "mean_ms": float(a.mean()),
            "p50_ms": float(np.percentile(a, 50)),
            "p95_ms": float(np.percentile(a, 95)),
            "p99_ms": float(np.percentile(a, 99)),
            "mean_vectors_compared": float(w.mean()),
            "p95_vectors_compared": float(np.percentile(w, 95)),
        }


@dataclass
class DerivativeLeakResult:
    """Outcome of one revoke-then-look-again trial.

    Claim: revocation-propagation, leak-containment.
    """

    pid: str
    token: str
    n_forbidden: int
    leaked_markers: list[str]
    channels: list[str]
    answer_leaked: bool
    lag_s: float

    @property
    def leaked(self) -> bool:
        return bool(self.leaked_markers) or self.answer_leaked


def derivative_leak_trial(system, corpus: Corpus, directory, canaries: dict[str, str],
                          pid: str, token: str, query_text: str, qvec,
                          t_ask: float = 0.0, t_revoke: float = 100.0,
                          t_check: float = 101.0) -> DerivativeLeakResult:
    """Ask, revoke, then look at everything the system still shows the user.

    The trial fails a system if *any* channel -- stored summary, agent memory,
    cache entry, or a freshly returned answer -- still contains the canary of a
    chunk the user is no longer permitted to read.

    Claim: revocation-propagation, leak-containment.
    """
    before = directory.subject(pid, t_revoke - 1e-6)
    system.ask(pid, query_text, qvec, at=t_ask)

    system.revoke(pid, token, at=t_revoke)
    if hasattr(system, "tick"):
        system.tick(t_check)

    after = directory.subject(pid, t_check)
    forbidden = {c.chunk_id for c in corpus.chunks
                 if c.policy.permits(before) and not c.policy.permits(after)}
    markers = {canaries[c] for c in forbidden if c in canaries}

    readout = system.derivative_readout(pid, t_check)
    leaked = canary_leak(readout, markers)
    channels = sorted({kind for kind, text in readout
                       if any(m in text for m in markers)})

    again = system.ask(pid, query_text, qvec, at=t_check)
    answer_leaked = any(m in again.answer for m in markers)

    lag = 0.0
    engine = getattr(system, "engine", None)
    if engine is not None:
        s = engine.lag_summary()
        lag = s.get("max_lag_s", 0.0)
    elif leaked or answer_leaked:
        lag = float("inf")

    return DerivativeLeakResult(pid=pid, token=token, n_forbidden=len(forbidden),
                                leaked_markers=leaked, channels=channels,
                                answer_leaked=answer_leaked, lag_s=lag)


def aggregate_derivative(trials: list[DerivativeLeakResult]) -> dict:
    """Roll up derivative-leak trials into the headline rate.

    Claim: revocation-propagation.
    """
    if not trials:
        return {"n_trials": 0, "leak_rate": 0.0}
    n = len(trials)
    leaked = [t for t in trials if t.leaked]
    chan: dict[str, int] = {}
    for t in trials:
        for c in t.channels:
            chan[c] = chan.get(c, 0) + 1
    lags = [t.lag_s for t in trials]
    finite = [x for x in lags if np.isfinite(x)]
    return {
        "n_trials": n,
        "leak_rate": len(leaked) / n,
        "answer_leak_rate": sum(1 for t in trials if t.answer_leaked) / n,
        "mean_markers_leaked": float(np.mean([len(t.leaked_markers) for t in trials])),
        "channels": chan,
        "unbounded_lag_trials": int(sum(1 for x in lags if not np.isfinite(x))),
        "max_lag_s": (float(max(finite)) if finite else float("inf")),
    }


__all__ = [
    "DerivativeLeakResult",
    "LatencyStats",
    "aggregate_derivative",
    "derivative_leak_trial",
    "direct_leak",
    "oracle",
    "probe_hit_rate",
    "recall_at_k",
]
