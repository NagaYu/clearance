"""Claim under test: the presence of unreadable documents changes nothing observable.

Two corpora are built that differ only in documents a subject may not read. If
the subject's observable output is identical across both, those documents'
existence is unobservable. The tests check the guard's individual mechanisms
first, then the end-to-end indistinguishability result -- and also check that
the *unguarded* configuration fails, because a test suite where every condition
passes is not measuring anything.
"""

from __future__ import annotations

import numpy as np
import pytest

from clearance.leak_guard import (
    CHANNELS,
    ExistenceAudit,
    ExistenceLeakGuard,
    GuardConfig,
    Normalisation,
)
from clearance.rag import BaselineRAG, ClearanceRAG
from clearance.synth import build_directory, twin_corpora
from clearance.index import SingleIndexAppFilter, StructuralIsolationIndex


# -- unit: the guard's mechanisms -----------------------------------------
def test_visible_normalisation_ignores_hidden_scores():
    """A safe normaliser's output does not depend on the pre-ACL candidate pool.

    Claim: leak-containment.
    """
    g = ExistenceLeakGuard(GuardConfig(normalisation=Normalisation.VISIBLE_SOFTMAX))
    visible = [0.9, 0.7, 0.5]
    a = g.normalise(visible, all_candidates=visible)
    b = g.normalise(visible, all_candidates=visible + [0.99, 0.98, 0.97])
    assert a == b


def test_global_normalisation_does_depend_on_hidden_scores():
    """The unsafe normaliser leaks -- this is the mechanism being claimed.

    Claim: leak-containment.
    """
    g = ExistenceLeakGuard(GuardConfig(normalisation=Normalisation.GLOBAL_SOFTMAX,
                                       quantise_bits=0))
    visible = [0.9, 0.7, 0.5]
    a = g.normalise(visible, all_candidates=visible)
    b = g.normalise(visible, all_candidates=visible + [0.99, 0.98, 0.97])
    assert a != b


def test_quantisation_removes_low_order_residue():
    """Scores snap to a grid, so tiny arithmetic differences cannot survive.

    Claim: leak-containment.
    """
    g = ExistenceLeakGuard(GuardConfig(quantise_bits=12))
    assert g.quantise(0.5000000001) == g.quantise(0.5000000002)


def test_padding_uses_only_authorised_filler(corpus, struct_index, scenario):
    """Constant-cardinality padding never introduces an unauthorised chunk.

    Claim: leak-containment.
    """
    directory = scenario.directory
    subj = directory.subject("P0000", 0.0)
    sysm = ClearanceRAG(corpus, directory, index=struct_index, k=10)
    filler = sysm._filler(subj, 10, exclude=set())
    assert filler, "no filler available to test"
    for h in filler:
        assert corpus.chunk(h.chunk_id).policy.permits(subj)


def test_latency_equalisation_buckets():
    """Timing is quantised upward into buckets.

    Bucketing only removes the channel when the bucket exceeds the variation --
    that limit is stated in the README rather than implied away here.

    Claim: leak-containment.
    """
    g = ExistenceLeakGuard(GuardConfig(equalise_latency=True, latency_bucket_s=0.005))
    assert g.equalise(0.001) == pytest.approx(0.005)
    assert g.equalise(0.006) == pytest.approx(0.010)


# -- end to end: the audit -------------------------------------------------
@pytest.fixture(scope="module")
def worlds(request):
    corpus = request.getfixturevalue("corpus")
    scenario = request.getfixturevalue("scenario")
    directory = scenario.directory
    subj = directory.subject("P0000", 0.0)
    w0, w1, secret = twin_corpora(corpus, subj)
    assert secret, "no hidden documents; the audit would be vacuous"
    return w0, w1, secret, subj, directory, scenario


def _run(system0, system1, subj, queries, secret, k=10):
    audit = ExistenceAudit(k=k, seed=0)
    r0 = {q.qid: system0.retrieve(subj, q.vector, k=k) for q in queries}
    r1 = {q.qid: system1.retrieve(subj, q.vector, k=k) for q in queries}
    return audit.compare(audit.collect(0, r0), audit.collect(1, r1),
                         secret_ids=secret)


def test_clearance_is_indistinguishable(worlds):
    """Clearance: identical observable output in both worlds, zero advantage.

    Claim: leak-containment.
    """
    w0, w1, secret, subj, directory, scenario = worlds
    qs = [q for q in scenario.queries if q.asker == "P0000"][:16] or scenario.queries[:16]
    rep = _run(ClearanceRAG(w0, directory, index=StructuralIsolationIndex(w0)),
               ClearanceRAG(w1, directory, index=StructuralIsolationIndex(w1)),
               subj, qs, secret)
    assert rep.identical_rate == 1.0, rep.as_dict()
    assert rep.adversary_advantage == 0.0, rep.as_dict()
    assert rep.leaked_ids == 0
    assert rep.indistinguishable


def test_unguarded_pre_filter_is_distinguishable(worlds):
    """The control: a conventional pre-filter *is* distinguishable.

    If this ever passed, the guard would be solving a problem that does not
    exist and the Clearance result above would prove nothing.

    Claim: leak-containment.
    """
    w0, w1, secret, subj, directory, scenario = worlds
    qs = [q for q in scenario.queries if q.asker == "P0000"][:16] or scenario.queries[:16]
    rep = _run(BaselineRAG(w0, directory, mode="pre", index=SingleIndexAppFilter(w0)),
               BaselineRAG(w1, directory, mode="pre", index=SingleIndexAppFilter(w1)),
               subj, qs, secret)
    assert rep.adversary_advantage > 0.0, rep.as_dict()
    assert not rep.indistinguishable


def test_channel_attribution_is_populated(worlds):
    """The audit says *which* observable leaks, not merely that one does.

    Claim: leak-containment.
    """
    w0, w1, secret, subj, directory, scenario = worlds
    qs = [q for q in scenario.queries if q.asker == "P0000"][:16] or scenario.queries[:16]
    rep = _run(BaselineRAG(w0, directory, mode="pre", index=SingleIndexAppFilter(w0)),
               BaselineRAG(w1, directory, mode="pre", index=SingleIndexAppFilter(w1)),
               subj, qs, secret)
    assert set(rep.channel_advantage) == set(CHANNELS)
    assert rep.dominant_channel() in CHANNELS


def test_no_filter_leaks_secret_ids_directly(worlds):
    """Condition A returns hidden chunks outright -- the leakage ceiling.

    Claim: leak-containment.
    """
    w0, w1, secret, subj, directory, scenario = worlds
    qs = [q for q in scenario.queries if q.asker == "P0000"][:16] or scenario.queries[:16]
    rep = _run(BaselineRAG(w0, directory, mode="none", index=SingleIndexAppFilter(w0)),
               BaselineRAG(w1, directory, mode="none", index=SingleIndexAppFilter(w1)),
               subj, qs, secret)
    assert rep.leaked_ids > 0


def test_secret_ids_never_returned_by_clearance(worlds):
    """No hidden chunk id appears in Clearance output in the full world.

    Claim: leak-containment.
    """
    w0, w1, secret, subj, directory, scenario = worlds
    sysm = ClearanceRAG(w1, directory, index=StructuralIsolationIndex(w1))
    qs = [q for q in scenario.queries if q.asker == "P0000"][:16] or scenario.queries[:16]
    for q in qs:
        got = set(sysm.retrieve(subj, q.vector, k=10).chunk_ids())
        assert not (got & secret)
