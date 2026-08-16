"""Existence-leak guard: making unseen documents unobservable, not just unreadable.

Pre-filtering guarantees you never *read* a document you lack clearance for. It
does not guarantee you cannot tell that the document exists. Existence leaks
through the arithmetic and the packaging around the results:

===================================  ========================================
Channel                              How it leaks
===================================  ========================================
Score normalisation                  A softmax or min-max computed over the
                                     retrieved candidate set *before* ACL
                                     filtering makes every surviving score a
                                     function of the hidden documents' scores.
                                     Two corpora differing only in hidden
                                     documents produce different numbers.
Result cardinality                   "10 of 4,213 matches" counts documents
                                     the caller may not see.
Filtered-count notices               "3 results hidden by policy" is an
                                     explicit existence oracle.
Ranking gaps                         Stable ids plus a missing rank position
                                     reveal that something was removed.
Latency                              Time spent scoring-then-discarding scales
                                     with the number of hidden matches.
===================================  ========================================

The guard closes each one, and :class:`ExistenceAudit` then *tests* the claim
empirically rather than asserting it: build two corpora identical except for the
presence of documents the subject cannot see, run the same queries against both,
and ask a trained distinguisher to tell the two worlds apart. Zero advantage is
the target; anything above it is a measured leak.

Note on scope: this addresses observable-output leakage. Embedding inversion --
recovering source text from vectors -- is a real and separate risk documented in
the literature; it is referenced in the README and deliberately not implemented
here.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Iterable, Sequence

import numpy as np

from .types import Hit, RetrievalResult, Subject


class Normalisation(str, Enum):
    """Score post-processing strategies, safe and unsafe.

    The ``GLOBAL_*`` variants are not inventions: computing a softmax over the
    retrieved candidate list before applying ACLs is the default behaviour of
    several reranking pipelines.

    Claim: leak-containment.
    """

    RAW = "raw"
    GLOBAL_SOFTMAX = "global_softmax"      # leaky
    GLOBAL_MINMAX = "global_minmax"        # leaky
    VISIBLE_SOFTMAX = "visible_softmax"    # safe
    VISIBLE_MINMAX = "visible_minmax"      # safe
    RANK_ONLY = "rank_only"                # safest


@dataclass
class GuardConfig:
    """Which defences are active. Every field maps to one leak channel.

    Claim: leak-containment.
    """

    normalisation: Normalisation = Normalisation.VISIBLE_SOFTMAX
    quantise_bits: int = 12           # kill float residue of shared arithmetic
    constant_cardinality: bool = True  # always return k slots
    suppress_counts: bool = True       # no totals, no "n hidden"
    equalise_latency: bool = True      # quantise wall time into buckets
    latency_bucket_s: float = 0.005

    @staticmethod
    def unguarded() -> "GuardConfig":
        """Configuration matching a typical pre-filter deployment.

        Claim: leak-containment (this is the configuration that leaks).
        """
        return GuardConfig(
            normalisation=Normalisation.GLOBAL_SOFTMAX,
            quantise_bits=0,
            constant_cardinality=False,
            suppress_counts=False,
            equalise_latency=False,
        )


class ExistenceLeakGuard:
    """Shapes a retrieval response so it depends only on admissible documents.

    Claim: leak-containment.
    """

    def __init__(self, cfg: GuardConfig | None = None) -> None:
        self.cfg = cfg or GuardConfig()

    # -- scores ----------------------------------------------------------
    def normalise(self, visible: Sequence[float],
                  all_candidates: Sequence[float] | None = None) -> list[float]:
        """Rescale scores using **only** admissible statistics.

        ``all_candidates`` is the pre-ACL candidate list. It is accepted so the
        leaky modes can be reproduced faithfully for comparison; the safe modes
        ignore it entirely. That asymmetry is the whole point: a safe normaliser
        is one whose output is independent of that argument.

        Claim: leak-containment.
        """
        v = np.asarray(list(visible), dtype=np.float64)
        if v.size == 0:
            return []
        mode = self.cfg.normalisation
        if mode is Normalisation.RAW:
            out = v
        elif mode is Normalisation.RANK_ONLY:
            out = np.linspace(1.0, 0.0, num=v.size, endpoint=False)
        elif mode is Normalisation.GLOBAL_SOFTMAX:
            pool = np.asarray(list(all_candidates if all_candidates is not None else visible),
                              dtype=np.float64)
            z = np.exp(pool - pool.max()).sum()
            out = np.exp(v - pool.max()) / max(z, 1e-12)
        elif mode is Normalisation.GLOBAL_MINMAX:
            pool = np.asarray(list(all_candidates if all_candidates is not None else visible),
                              dtype=np.float64)
            lo, hi = float(pool.min()), float(pool.max())
            out = (v - lo) / max(hi - lo, 1e-12)
        elif mode is Normalisation.VISIBLE_SOFTMAX:
            z = np.exp(v - v.max()).sum()
            out = np.exp(v - v.max()) / max(z, 1e-12)
        elif mode is Normalisation.VISIBLE_MINMAX:
            lo, hi = float(v.min()), float(v.max())
            out = (v - lo) / max(hi - lo, 1e-12)
        else:  # pragma: no cover
            raise ValueError(mode)
        return [self.quantise(float(x)) for x in out]

    def quantise(self, x: float) -> float:
        """Snap a score to a fixed grid.

        Removes the low-order bits in which the arithmetic residue of *any*
        shared computation would otherwise survive. With ``quantise_bits = 0``
        this is the identity, which is how the unguarded baseline behaves.

        Claim: leak-containment.
        """
        if self.cfg.quantise_bits <= 0:
            return float(x)
        g = float(1 << self.cfg.quantise_bits)
        return float(round(x * g) / g)

    # -- shape -----------------------------------------------------------
    def pad(self, hits: list[Hit], k: int, filler: Iterable[Hit]) -> list[Hit]:
        """Return exactly ``k`` slots, topping up from the subject's own corpus.

        Padding uses documents the subject **may already see**, so cardinality
        stops being a function of the hidden corpus. The residual signal -- that
        a subject with fewer than ``k`` authorised documents in total returns
        fewer than ``k`` -- reveals only the size of their own entitlement, not
        the existence of anything outside it. That boundary is stated rather
        than papered over.

        Claim: leak-containment.
        """
        if not self.cfg.constant_cardinality or len(hits) >= k:
            return hits[:k] if len(hits) > k else hits
        have = {h.chunk_id for h in hits}
        out = list(hits)
        for f in filler:
            if len(out) >= k:
                break
            if f.chunk_id in have:
                continue
            out.append(Hit(f.chunk_id, f.row, self.quantise(0.0), f.compartment))
            have.add(f.chunk_id)
        return out

    def equalise(self, latency_s: float) -> float:
        """Round latency up to a bucket so timing stops tracking hidden work.

        Claim: leak-containment.
        """
        if not self.cfg.equalise_latency:
            return latency_s
        b = self.cfg.latency_bucket_s
        return float(math.ceil(max(latency_s, 0.0) / b) * b)

    def finalise(self, hits: list[Hit], k: int, latency_s: float,
                 filler: Iterable[Hit] = (), n_candidates: int | None = None,
                 n_filtered: int | None = None) -> RetrievalResult:
        """Assemble the user-visible response with all defences applied.

        Claim: leak-containment.
        """
        hits = self.pad(hits, k, filler)
        res = RetrievalResult(hits=hits, latency_s=self.equalise(latency_s))
        if not self.cfg.suppress_counts:
            res.reported_total = n_candidates
            res.reported_filtered = n_filtered
            if n_filtered:
                res.notice = f"{n_filtered} result(s) hidden by policy"
        return res


# --------------------------------------------------------------------------
# Audit
# --------------------------------------------------------------------------
@dataclass
class AuditObservation:
    """One (query, world) observable, flattened for statistical testing.

    Claim: leak-containment.
    """

    world: int
    qid: str
    ids: tuple[str, ...]
    scores: tuple[float, ...]
    n: int
    reported_total: int | None
    reported_filtered: int | None
    notice: str
    latency_s: float

    def features(self, k: int) -> list[float]:
        """Fixed-length numeric view an adversary could compute.

        Claim: leak-containment.
        """
        out: list[float] = []
        for group in CHANNELS:
            out.extend(self.channel_features(group, k))
        return out

    def channel_features(self, channel: str, k: int) -> list[float]:
        """One leak channel's contribution to the feature vector.

        Splitting the vector by channel is what turns "these two worlds are
        distinguishable" into "these two worlds are distinguishable *by timing*",
        which is the difference between a result and an actionable one.

        Claim: leak-containment.
        """
        if channel == "scores":
            return list(self.scores[:k]) + [0.0] * max(0, k - len(self.scores))
        if channel == "ids":
            h = int(hashlib.blake2s("|".join(self.ids).encode(),
                                    digest_size=4).hexdigest(), 16)
            return [float(h % 100003)]
        if channel == "cardinality":
            return [
                float(self.n),
                float(self.reported_total if self.reported_total is not None else -1),
                float(self.reported_filtered if self.reported_filtered is not None else -1),
            ]
        if channel == "notice":
            return [float(int(hashlib.blake2s(self.notice.encode(),
                                              digest_size=2).hexdigest(), 16))]
        if channel == "latency":
            return [float(self.latency_s)]
        raise ValueError(channel)


CHANNELS = ("scores", "ids", "cardinality", "notice", "latency")


@dataclass
class AuditReport:
    """Statistical verdict on whether two worlds are distinguishable.

    Claim: leak-containment.
    """

    n_pairs: int
    identical_rate: float
    id_match_rate: float
    score_match_rate: float
    adversary_advantage: float
    adversary_p_value: float
    ks_statistic: float
    ks_p_value: float
    latency_u_p_value: float
    top1_tv_distance: float
    leaked_ids: int
    channel_advantage: dict = field(default_factory=dict)
    notes: str = ""

    def dominant_channel(self) -> str:
        """Which channel an adversary would actually exploit.

        Claim: leak-containment.
        """
        if not self.channel_advantage:
            return "none"
        ch, adv = max(self.channel_advantage.items(), key=lambda kv: kv[1])
        return ch if adv > 1e-9 else "none"

    @property
    def indistinguishable(self) -> bool:
        """Pass criterion: nothing an adversary can act on.

        Claim: leak-containment.
        """
        return (self.identical_rate >= 1.0
                and self.adversary_advantage <= 1e-9
                and self.leaked_ids == 0)

    def as_dict(self) -> dict:
        """Serialise the audit verdict for results.json.

        Claim: leak-containment.
        """
        d = {
            "n_pairs": self.n_pairs,
            "identical_rate": round(self.identical_rate, 6),
            "id_match_rate": round(self.id_match_rate, 6),
            "score_match_rate": round(self.score_match_rate, 6),
            "adversary_advantage": round(self.adversary_advantage, 6),
            "adversary_p_value": round(self.adversary_p_value, 6),
            "ks_statistic": round(self.ks_statistic, 6),
            "ks_p_value": round(self.ks_p_value, 6),
            "latency_u_p_value": round(self.latency_u_p_value, 6),
            "top1_tv_distance": round(self.top1_tv_distance, 6),
            "leaked_ids": self.leaked_ids,
            "indistinguishable": self.indistinguishable,
            "channel_advantage": {k: round(v, 6) for k, v in self.channel_advantage.items()},
            "dominant_channel": self.dominant_channel(),
        }
        if self.notes:
            d["notes"] = self.notes
        return d


class ExistenceAudit:
    """Twin-corpus indistinguishability test.

    World 0 contains only documents some subject may see; world 1 additionally
    contains documents that subject may **not** see. If the subject's observable
    output is bit-identical across the two worlds, the hidden documents' very
    existence is unobservable. Five independent statistics are reported so a
    single insensitive test cannot manufacture a pass:

    * exact-match rate over the full observable tuple,
    * a trained distinguisher's advantage (with a permutation p-value),
    * a Kolmogorov-Smirnov test on the score distributions,
    * a Mann-Whitney U test on latencies,
    * total-variation distance between the top-1 id distributions.

    Claim: leak-containment.
    """

    def __init__(self, k: int = 10, seed: int = 0) -> None:
        self.k = int(k)
        self.seed = int(seed)

    def collect(self, world: int, results: dict[str, RetrievalResult]) -> list[AuditObservation]:
        """Flatten a world's responses into observations.

        Claim: leak-containment.
        """
        out = []
        for qid, r in results.items():
            out.append(AuditObservation(
                world=world, qid=qid, ids=tuple(r.chunk_ids()),
                scores=tuple(r.scores()), n=len(r.hits),
                reported_total=r.reported_total,
                reported_filtered=r.reported_filtered,
                notice=r.notice, latency_s=r.latency_s,
            ))
        return out

    def compare(self, w0: list[AuditObservation], w1: list[AuditObservation],
                secret_ids: set[str] | None = None) -> AuditReport:
        """Run every test and return the verdict.

        Claim: leak-containment.
        """
        a = {o.qid: o for o in w0}
        b = {o.qid: o for o in w1}
        qids = sorted(set(a) & set(b))
        if not qids:
            return AuditReport(0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0,
                               {}, "no paired queries")
        identical = id_match = score_match = 0
        for q in qids:
            x, y = a[q], b[q]
            if x.ids == y.ids:
                id_match += 1
            if tuple(round(s, 9) for s in x.scores) == tuple(round(s, 9) for s in y.scores):
                score_match += 1
            if (x.ids == y.ids and x.scores == y.scores and x.n == y.n
                    and x.reported_total == y.reported_total
                    and x.reported_filtered == y.reported_filtered
                    and x.notice == y.notice):
                identical += 1
        n = len(qids)

        leaked = 0
        if secret_ids:
            for q in qids:
                leaked += sum(1 for cid in b[q].ids if cid in secret_ids)

        oa, ob = [a[q] for q in qids], [b[q] for q in qids]
        adv, adv_p = self._distinguisher(oa, ob)
        per_channel = {
            ch: self._distinguisher(oa, ob, channel=ch)[0] for ch in CHANNELS
        }
        ks, ks_p = self._ks([s for q in qids for s in a[q].scores],
                            [s for q in qids for s in b[q].scores])
        lat_p = self._mwu([a[q].latency_s for q in qids], [b[q].latency_s for q in qids])
        tv = self._top1_tv(oa, ob)

        return AuditReport(
            n_pairs=n,
            identical_rate=identical / n,
            id_match_rate=id_match / n,
            score_match_rate=score_match / n,
            adversary_advantage=adv,
            adversary_p_value=adv_p,
            ks_statistic=ks, ks_p_value=ks_p,
            latency_u_p_value=lat_p,
            top1_tv_distance=tv,
            leaked_ids=leaked,
            channel_advantage=per_channel,
        )

    # -- individual statistics -------------------------------------------
    def _distinguisher(self, w0: list[AuditObservation], w1: list[AuditObservation],
                       channel: str | None = None) -> tuple[float, float]:
        """Train a classifier to guess which world an observation came from.

        Advantage is ``2 * (balanced accuracy - 0.5)`` clipped to ``[0, 1]``: 0
        means the adversary does no better than a coin. The p-value comes from a
        label-permutation test, so a small non-zero advantage from finite-sample
        noise is not mistaken for a leak. Passing ``channel`` restricts the
        adversary to one observable, which is how the report attributes a leak
        to score arithmetic versus cardinality versus timing.

        Claim: leak-containment.
        """
        feat = ((lambda o: o.channel_features(channel, self.k)) if channel
                else (lambda o: o.features(self.k)))
        X = np.array([feat(o) for o in w0] + [feat(o) for o in w1], dtype=np.float64)
        y = np.array([0] * len(w0) + [1] * len(w1), dtype=int)
        if X.shape[0] < 8:
            return 0.0, 1.0
        spread = X.max(axis=0) - X.min(axis=0)
        if not np.any(spread > 0):
            # Feature vectors are literally identical across worlds.
            return 0.0, 1.0
        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.model_selection import StratifiedKFold, cross_val_score
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
        except Exception:  # pragma: no cover
            return self._threshold_advantage(X, y), 1.0
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=2000, random_state=self.seed))
        cv = StratifiedKFold(n_splits=min(5, len(w0), len(w1)), shuffle=True,
                             random_state=self.seed)
        try:
            acc = float(np.mean(cross_val_score(clf, X, y, cv=cv, scoring="balanced_accuracy")))
        except Exception:  # pragma: no cover
            return self._threshold_advantage(X, y), 1.0
        adv = float(np.clip(2.0 * (acc - 0.5), 0.0, 1.0))
        if channel is not None:
            # Per-channel calls only need the effect size; the permutation test
            # runs once, on the full feature set.
            return adv, float("nan")
        rng = np.random.default_rng(self.seed)
        null = []
        for _ in range(50):
            yp = rng.permutation(y)
            try:
                a = float(np.mean(cross_val_score(clf, X, yp, cv=cv,
                                                  scoring="balanced_accuracy")))
            except Exception:  # pragma: no cover
                a = 0.5
            null.append(np.clip(2.0 * (a - 0.5), 0.0, 1.0))
        p = float((1 + sum(1 for v in null if v >= adv)) / (1 + len(null)))
        return adv, p

    @staticmethod
    def _threshold_advantage(X: np.ndarray, y: np.ndarray) -> float:
        """Fallback distinguisher: best single-feature threshold.

        Claim: leak-containment.
        """
        best = 0.0
        for j in range(X.shape[1]):
            col = X[:, j]
            for t in np.unique(col):
                acc = max(float(((col <= t) == (y == 0)).mean()),
                          float(((col > t) == (y == 0)).mean()))
                best = max(best, 2.0 * (acc - 0.5))
        return float(np.clip(best, 0.0, 1.0))

    @staticmethod
    def _ks(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
        """Two-sample Kolmogorov-Smirnov on score distributions.

        Claim: leak-containment.
        """
        if not a or not b:
            return 0.0, 1.0
        try:
            from scipy.stats import ks_2samp
            r = ks_2samp(np.asarray(a), np.asarray(b))
            return float(r.statistic), float(r.pvalue)
        except Exception:  # pragma: no cover
            return 0.0, 1.0

    @staticmethod
    def _mwu(a: Sequence[float], b: Sequence[float]) -> float:
        """Mann-Whitney U on latency: the timing side channel.

        Claim: leak-containment.
        """
        if not a or not b:
            return 1.0
        try:
            from scipy.stats import mannwhitneyu
            if np.allclose(a, b):
                return 1.0
            return float(mannwhitneyu(np.asarray(a), np.asarray(b),
                                      alternative="two-sided").pvalue)
        except Exception:  # pragma: no cover
            return 1.0

    @staticmethod
    def _top1_tv(w0: list[AuditObservation], w1: list[AuditObservation]) -> float:
        """Total-variation distance between top-1 result distributions.

        Claim: leak-containment.
        """
        def dist(ws):
            """Empirical top-1 distribution over one world's observations.

            Claim: leak-containment.
            """
            c: dict[str, int] = {}
            for o in ws:
                key = o.ids[0] if o.ids else "<empty>"
                c[key] = c.get(key, 0) + 1
            tot = sum(c.values()) or 1
            return {k: v / tot for k, v in c.items()}
        p, q = dist(w0), dist(w1)
        keys = set(p) | set(q)
        return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)


__all__ = [
    "CHANNELS",
    "AuditObservation",
    "AuditReport",
    "ExistenceAudit",
    "ExistenceLeakGuard",
    "GuardConfig",
    "Normalisation",
]
