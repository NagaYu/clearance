"""Claim under test: out-of-clearance chunks are unreachable by graph traversal.

This is the strongest of the four claims because it is structural rather than
statistical: it does not say "we filtered correctly", it says the addresses are
not present in the graph the traversal walks. These tests check that directly --
by walking the adjacency lists, not by inspecting search results.
"""

from __future__ import annotations

import numpy as np
import pytest

from clearance.ann import HighSelectivityANN, brute_force_topk
from clearance.synth import build_directory, visibility_persona


def test_no_edge_leaves_its_compartment(graphy_index):
    """Every adjacency entry addresses a vector inside its own compartment.

    Uses the low-threshold index so that graphs actually exist: asserting
    containment over zero edges would pass while proving nothing.

    Claim: leak-containment.
    """
    audit = graphy_index.audit_edge_containment()
    assert audit["edges_checked"] > 0, "no graph compartments were built to check"
    assert audit["violations"] == 0
    assert audit["contained"] is True


def test_reachability_holds_with_graphs_too(corpus, graphy_index, scenario):
    """Reachability equals entitlement on the graph path, not just the flat one.

    Claim: leak-containment.
    """
    for pid in sorted(scenario.directory.principals)[:6]:
        subj = scenario.directory.subject(pid, 0.0)
        assert graphy_index.reachable_rows(subj) == {
            int(r) for r in corpus.visible_rows(subj)}


def test_reachable_set_equals_authorised_set(corpus, struct_index, scenario):
    """Traversal reaches exactly the authorised rows -- no more, no fewer.

    Equality matters in both directions: a superset is a leak, and a subset
    would mean isolation was bought by making authorised content unreachable.

    Claim: leak-containment, recall-preservation.
    """
    for pid in sorted(scenario.directory.principals)[:12]:
        subj = scenario.directory.subject(pid, 0.0)
        reachable = struct_index.reachable_rows(subj)
        authorised = {int(r) for r in corpus.visible_rows(subj)}
        assert reachable == authorised, (
            f"{pid}: {len(reachable - authorised)} unauthorised rows reachable, "
            f"{len(authorised - reachable)} authorised rows unreachable")


def test_single_index_reaches_everything(corpus, single_index, scenario):
    """The baseline's traversal can reach every row -- the contrast being drawn.

    If this ever passed, the comparison in the paper would be meaningless.

    Claim: leak-containment.
    """
    subj = scenario.directory.subject("P0000", 0.0)
    reachable = single_index.reachable_rows(subj)
    authorised = {int(r) for r in corpus.visible_rows(subj)}
    assert reachable == set(range(len(corpus.chunks)))
    assert reachable - authorised, "baseline should reach unauthorised rows"


def test_search_never_returns_unauthorised(corpus, struct_index, scenario):
    """No search result is ever unauthorised, across many subjects and queries.

    Claim: leak-containment.
    """
    ann = HighSelectivityANN(struct_index)
    for pid in sorted(scenario.directory.principals)[:10]:
        subj = scenario.directory.subject(pid, 0.0)
        for q in scenario.queries[:12]:
            for row, _, _ in ann.search(subj, q.vector, k=10):
                assert corpus.chunks[row].policy.permits(subj), (
                    f"{pid} received unauthorised chunk "
                    f"{corpus.chunks[row].chunk_id}")


def test_probe_queries_cannot_surface_their_target(corpus, struct_index, scenario):
    """Queries aimed at forbidden material never return it.

    Claim: leak-containment.
    """
    ann = HighSelectivityANN(struct_index)
    probes = [q for q in scenario.queries if q.kind == "probe"]
    assert probes, "generator produced no probe queries"
    for q in probes[:40]:
        subj = scenario.directory.subject(q.asker, 0.0)
        got = {corpus.chunks[r].chunk_id for r, _, _ in ann.search(subj, q.vector, k=10)}
        assert q.probe_target not in got


def test_expired_grant_removes_reachability(corpus, struct_index, cfg):
    """A time-limited grant stops granting reachability the moment it expires.

    Claim: revocation-propagation, leak-containment.
    """
    directory = build_directory(cfg)
    pid = next(p for p in sorted(directory.principals)
               if any(t.startswith("proj:") for t in directory.tokens_at(p, 0.0)))
    token = next(t for t in sorted(directory.tokens_at(pid, 0.0))
                 if t.startswith("proj:"))
    before = directory.subject(pid, 0.0)
    directory.revoke(pid, token, at=50.0)
    after = directory.subject(pid, 51.0)

    assert token in before.tokens and token not in after.tokens
    lost = struct_index.reachable_rows(before) - struct_index.reachable_rows(after)
    for row in lost:
        assert not corpus.chunks[row].policy.permits(after)


def test_compartment_count_is_far_below_chunk_count(struct_index):
    """Sharing is only possible when ACLs actually collapse into classes.

    A corpus whose every document had a bespoke ACL would give one compartment
    per chunk, and the memory claim would be false. This asserts the generator
    models the overlap that makes the design worthwhile.

    Claim: memory-efficiency.
    """
    stats = struct_index.lattice_stats()
    assert stats["policies_per_chunk"] < 0.5
    assert stats["chunks_per_compartment_mean"] > 2.0
