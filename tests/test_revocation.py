"""Claim under test: derivatives stop serving revoked content within a bound.

The tests assert three separate things, because passing only the first would be
easy and meaningless:

1. Clearance purges every derivative within the stated lag.
2. The *baseline* still leaks -- if it did not, the experiment would be
   measuring nothing.
3. Both leak detectors (lineage-based and canary-text-based) agree, so a pass
   cannot come from redaction bookkeeping that quietly lost track of a span.
"""

from __future__ import annotations

import pytest

from clearance.lineage import ArtifactKind, Status
from clearance.rag import BaselineRAG, ClearanceRAG, canary_leak
from clearance.revocation import GCMode
from clearance.synth import build_directory, find_revocation_case
from clearance.types import VirtualClock

T_ASK, T_REVOKE = 0.0, 100.0
EAGER_SLA_S = 0.5
DEFERRED_INTERVAL = 30.0


def _case(corpus, directory):
    c = find_revocation_case(corpus, directory, 0.0, min_lost=3)
    assert c is not None, "no revocation case in this corpus"
    return c


def _forbidden_markers(corpus, directory, canaries, pid, t_before, t_after):
    before = directory.subject(pid, t_before)
    after = directory.subject(pid, t_after)
    forbidden = {c.chunk_id for c in corpus.chunks
                 if c.policy.permits(before) and not c.policy.permits(after)}
    return {canaries[c] for c in forbidden if c in canaries}


def test_baseline_leaks_through_derivatives(scenario, single_index, cfg):
    """The control: a correct pre-filter still serves revoked content.

    Claim: revocation-propagation.
    """
    corpus, canaries = scenario.corpus, scenario.canaries
    directory = build_directory(cfg)
    case = _case(corpus, directory)
    qv = scenario.embedder.encode_one(case.query_text)

    sysm = BaselineRAG(corpus, directory, mode="pre", clock=VirtualClock(0.0),
                       index=single_index, canaries=canaries)
    sysm.ask(case.pid, case.query_text, qv, at=T_ASK)
    sysm.revoke(case.pid, case.token, at=T_REVOKE)

    markers = _forbidden_markers(corpus, directory, canaries, case.pid,
                                 T_REVOKE - 1e-6, T_REVOKE + 1.0)
    leaked = canary_leak(sysm.derivative_readout(case.pid), markers)
    assert leaked, ("baseline did not leak; the comparison would be vacuous. "
                    "Check that the query actually retrieved the revoked chunk.")


# Deferred lag is bounded by (time to the next sweep) + (sweep compute). The
# harness checks one tick after the interval elapses, so the bound is
# interval + 1 plus a small allowance for the reverse-reachability walk itself.
DEFERRED_SLA_S = DEFERRED_INTERVAL + 2.0


@pytest.mark.parametrize("gc_mode,sla", [
    (GCMode.EAGER, EAGER_SLA_S),
    (GCMode.DEFERRED, DEFERRED_SLA_S),
])
def test_clearance_purges_within_sla(scenario, struct_index, cfg, gc_mode, sla):
    """Every derivative goes dark within the mode's stated bound.

    Claim: revocation-propagation.
    """
    corpus, canaries = scenario.corpus, scenario.canaries
    directory = build_directory(cfg)
    case = _case(corpus, directory)
    qv = scenario.embedder.encode_one(case.query_text)
    t_check = T_REVOKE + (1.0 if gc_mode is GCMode.EAGER else DEFERRED_INTERVAL + 1.0)

    sysm = ClearanceRAG(corpus, directory, clock=VirtualClock(0.0),
                        gc_mode=gc_mode, gc_interval=DEFERRED_INTERVAL,
                        index=struct_index, canaries=canaries)
    sysm.ask(case.pid, case.query_text, qv, at=T_ASK)
    sysm.revoke(case.pid, case.token, at=T_REVOKE)
    sysm.tick(t_check)

    markers = _forbidden_markers(corpus, directory, canaries, case.pid,
                                 T_REVOKE - 1e-6, t_check)
    leaked = canary_leak(sysm.derivative_readout(case.pid, t_check), markers)
    assert leaked == [], f"{gc_mode.value}: revoked markers still served: {leaked}"

    lag = sysm.engine.lag_summary()
    assert lag["n_purges"] > 0, "nothing was purged, so nothing was demonstrated"
    assert lag["max_lag_s"] <= sla, f"lag {lag['max_lag_s']}s exceeds SLA {sla}s"
    assert lag["unbounded"] is False


def test_both_leak_detectors_agree(scenario, struct_index, cfg):
    """Lineage-based and text-based leak detection must not disagree.

    A disagreement means the redaction logic and its own bookkeeping have
    diverged -- exactly the bug a single detector would hide.

    Claim: leak-containment, revocation-propagation.
    """
    corpus, canaries = scenario.corpus, scenario.canaries
    directory = build_directory(cfg)
    case = _case(corpus, directory)
    qv = scenario.embedder.encode_one(case.query_text)
    sysm = ClearanceRAG(corpus, directory, clock=VirtualClock(0.0),
                        gc_mode=GCMode.EAGER, index=struct_index, canaries=canaries)
    sysm.ask(case.pid, case.query_text, qv, at=T_ASK)
    sysm.revoke(case.pid, case.token, at=T_REVOKE)

    report = sysm.engine.leaking_artifacts(case.pid, T_REVOKE + 1.0, canaries)
    assert report["detectors_agree"], report
    assert report["n_leaking"] == 0


def test_revocation_reaches_every_channel(scenario, struct_index, cfg):
    """Summary, agent memory and cache are all purged, not just the cache.

    The cache alone is closed by the epoch-keyed lookup; only lineage reaches
    the other two. This asserts the harder half actually works.

    Claim: revocation-propagation.
    """
    corpus, canaries = scenario.corpus, scenario.canaries
    directory = build_directory(cfg)
    case = _case(corpus, directory)
    qv = scenario.embedder.encode_one(case.query_text)
    sysm = ClearanceRAG(corpus, directory, clock=VirtualClock(0.0),
                        gc_mode=GCMode.EAGER, index=struct_index, canaries=canaries)
    sysm.ask(case.pid, case.query_text, qv, at=T_ASK)
    sysm.revoke(case.pid, case.token, at=T_REVOKE)

    touched = {a.kind for a in sysm.lineage.by_owner(case.pid)
               if a.status is not Status.LIVE}
    assert ArtifactKind.SUMMARY in touched
    assert ArtifactKind.MEMORY in touched
    assert ArtifactKind.CACHE in touched


def test_partial_redaction_keeps_authorised_text(scenario, struct_index, cfg):
    """Revocation is proportionate: unaffected sentences survive.

    A system that destroyed whole summaries would pass every leak test and be
    useless, so the span-level behaviour is asserted explicitly.

    Claim: revocation-propagation.
    """
    corpus, canaries = scenario.corpus, scenario.canaries
    directory = build_directory(cfg)
    case = _case(corpus, directory)
    qv = scenario.embedder.encode_one(case.query_text)
    sysm = ClearanceRAG(corpus, directory, clock=VirtualClock(0.0),
                        gc_mode=GCMode.EAGER, index=struct_index, canaries=canaries)
    bundle = sysm.ask(case.pid, case.query_text, qv, at=T_ASK)
    if len(bundle.citations) < 2:
        pytest.skip("query retrieved a single source; nothing to preserve")

    sysm.revoke(case.pid, case.token, at=T_REVOKE)
    summaries = [a for a in sysm.lineage.by_owner(case.pid, ArtifactKind.SUMMARY)]
    assert summaries
    survivors = [a for a in summaries if a.status is Status.REDACTED]
    if not survivors:
        pytest.skip("every source was revoked; full tombstone is correct here")
    a = survivors[0]
    assert 0.0 < a.live_fraction() < 1.0
    kept = {sp.source for sp in a.spans if sp.source not in a.dead_sources}
    subj_after = directory.subject(case.pid, T_REVOKE + 1.0)
    for cid in kept:
        assert corpus.chunk(cid).policy.permits(subj_after)


def test_no_gc_mode_is_unbounded(scenario, struct_index, cfg):
    """The ablation: lineage without GC does not purge, and says so.

    Claim: revocation-propagation.
    """
    corpus, canaries = scenario.corpus, scenario.canaries
    directory = build_directory(cfg)
    case = _case(corpus, directory)
    qv = scenario.embedder.encode_one(case.query_text)
    sysm = ClearanceRAG(corpus, directory, clock=VirtualClock(0.0),
                        gc_mode=GCMode.NONE, index=struct_index, canaries=canaries)
    sysm.ask(case.pid, case.query_text, qv, at=T_ASK)
    sysm.revoke(case.pid, case.token, at=T_REVOKE)

    lag = sysm.engine.lag_summary()
    assert lag["unbounded"] is True
    assert lag["n_purges"] == 0


def test_reclassification_purges_across_owners(scenario, struct_index, cfg):
    """A document-side reclassification purges every owner's derivatives.

    Claim: revocation-propagation.
    """
    corpus, canaries = scenario.corpus, scenario.canaries
    directory = build_directory(cfg)
    case = _case(corpus, directory)
    qv = scenario.embedder.encode_one(case.query_text)
    sysm = ClearanceRAG(corpus, directory, clock=VirtualClock(0.0),
                        gc_mode=GCMode.EAGER, index=struct_index, canaries=canaries)
    bundle = sysm.ask(case.pid, case.query_text, qv, at=T_ASK)
    assert bundle.citations

    receipt = sysm.engine.reclassify({bundle.citations[0]}, at=T_REVOKE)
    assert receipt.purges, "reclassification purged nothing"
    assert all(p.lag >= 0 for p in receipt.purges)
    marker = canaries[bundle.citations[0]]
    served = " ".join(t for _, t in sysm.derivative_readout(case.pid, T_REVOKE + 1))
    assert marker not in served
