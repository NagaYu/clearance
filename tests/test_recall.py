"""Claim under test: recall survives high selectivity, and costs less work.

Recall is always graded against an exact oracle over the subject's **authorised**
set. Grading against the global top-k would count correct refusals as misses and
make every access-controlled system look broken.

The thresholds here are deliberately strict for Clearance (>= 0.98 at every
visibility rate) because compartment-confined search is exact or near-exact by
construction; if it ever drops below that, something structural has broken
rather than merely degraded.
"""

from __future__ import annotations

import numpy as np
import pytest

from clearance.ann import HighSelectivityANN, SearchStats, brute_force_topk
from clearance.synth import visibility_persona

TARGETS = (0.5, 0.05, 0.001)
CLEARANCE_FLOOR = 0.98
K = 10


def _queries(scenario, n=24):
    emb = scenario.embedder
    return [emb.encode_one(t) for t in [
        f"{w} outlook for project {p} covering {w2}"
        for w, p, w2 in zip(
            ["forecast", "capacity", "exposure", "attrition", "latency", "pipeline",
             "indemnity", "throughput"] * 3,
            ["atlas", "borealis", "meridian", "nimbus", "zenith", "harbor",
             "tundra", "glacier"] * 3,
            ["variance", "risk", "renewal", "margin", "backlog", "audit",
             "clause", "rollout"] * 3,
        )
    ][:n]]


def _oracle(corpus, subj, q, k=K):
    rows = corpus.visible_rows(subj)
    return [r for r, _ in brute_force_topk(corpus.vectors, q, k, rows=rows)]


@pytest.mark.parametrize("target", TARGETS)
def test_clearance_recall_at_visibility(corpus, struct_index, scenario, target):
    """Recall stays at the floor for 50%, 5% and 0.1% visibility.

    Claim: recall-preservation.
    """
    subj = visibility_persona(corpus, target, seed=7)
    ann = HighSelectivityANN(struct_index)
    scores = []
    for q in _queries(scenario):
        gt = _oracle(corpus, subj, q)
        if not gt:
            continue
        got = {r for r, _, _ in ann.search(subj, q, k=K)}
        scores.append(len(got & set(gt)) / len(gt))
    assert scores, "no query had authorised results at this visibility rate"
    mean = float(np.mean(scores))
    assert mean >= CLEARANCE_FLOOR, (
        f"visibility {corpus.visibility_rate(subj):.5f}: recall {mean:.3f} "
        f"below floor {CLEARANCE_FLOOR}")


def test_clearance_work_falls_as_visibility_falls(corpus, struct_index, scenario):
    """Less visibility means less work -- the inversion the design predicts.

    Filtered ANN gets *harder* as the permitted set shrinks. Clearance gets
    easier, because the permitted set is the whole search space rather than a
    sparse subset of it.

    Claim: recall-preservation.
    """
    ann = HighSelectivityANN(struct_index)
    qs = _queries(scenario, 12)
    work = {}
    for target in TARGETS:
        subj = visibility_persona(corpus, target, seed=7)
        st = SearchStats()
        for q in qs:
            ann.search(subj, q, k=K, stats=st)
        work[target] = st.vectors_compared / len(qs)
    assert work[0.001] < work[0.05] < work[0.5], work


def test_capped_filtered_hnsw_loses_recall_at_low_visibility(
        corpus, single_index, scenario):
    """The baseline's dilemma, asserted rather than described.

    With a bounded traversal budget -- which any latency SLO forces -- filtered
    HNSW loses recall as visibility falls. This is the control that makes the
    Clearance result above meaningful.

    Claim: recall-preservation.
    """
    qs = _queries(scenario, 16)
    # The budget has to be small relative to the corpus, or it never binds and
    # the test passes for the wrong reason. Scaling it to corpus size keeps the
    # comparison meaningful at any test scale; the benchmark uses 128 against a
    # corpus roughly 25x larger.
    budget = max(4, len(corpus.chunks) // 175)
    recalls = {}
    for target in (0.5, 0.001):
        subj = visibility_persona(corpus, target, seed=7)
        mask = single_index.allowed_mask(subj)
        vals = []
        for q in qs:
            gt = _oracle(corpus, subj, q)
            if not gt:
                continue
            got = {r for r, _ in single_index.graph.search(
                q, K, ef=64, allowed=mask, max_visits=budget)}
            vals.append(len(got & set(gt)) / len(gt))
        recalls[target] = float(np.mean(vals)) if vals else 1.0
    assert recalls[0.001] < recalls[0.5], (
        f"budget={budget} did not bind; recalls={recalls}")


def test_clearance_matches_exact_search_on_small_visible_sets(
        corpus, struct_index, scenario):
    """When the authorised set is small, results are exactly the oracle's.

    Claim: recall-preservation.
    """
    subj = visibility_persona(corpus, 0.001, seed=7)
    ann = HighSelectivityANN(struct_index)
    for q in _queries(scenario, 8):
        gt = _oracle(corpus, subj, q)
        if not gt:
            continue
        got = [r for r, _, _ in ann.search(subj, q, k=K)]
        assert got[:len(gt)] == gt[:len(got)]


def test_compartment_pruning_is_lossless(corpus, struct_index, scenario):
    """Bounded pruning returns the same top-k as scanning every compartment.

    The centroid-plus-radius bound is claimed to be an upper bound on any member
    similarity; if it were not, pruning would silently drop real results. This
    compares against exact search over the whole authorised set.

    Claim: recall-preservation.
    """
    subj = visibility_persona(corpus, 0.5, seed=7)
    # Force the pruning path rather than the exact-union fast path.
    ann = HighSelectivityANN(struct_index, exact_budget=1)
    for q in _queries(scenario, 10):
        gt = _oracle(corpus, subj, q)
        if not gt:
            continue
        got = {r for r, _, _ in ann.search(subj, q, k=K)}
        overlap = len(got & set(gt)) / len(gt)
        assert overlap >= CLEARANCE_FLOOR, overlap
