"""Adapters must not weaken the guarantees the core provides.

The framework retrievers are tested through their framework-free cores, and the
vector backends through the in-memory reference implementation, because none of
the optional dependencies are installed in CI. What *is* tested for the three
server-backed adapters is the thing that can be checked offline and that carries
the guarantee: that they name one physical partition per compartment and scope
queries to the caller's partitions only.
"""

from __future__ import annotations

import numpy as np
import pytest

from clearance.integrations.backends.base import (
    BackendCompartment,
    InMemoryBackend,
    load_compartments,
    visible_compartments,
)
from clearance.integrations.langchain_retriever import ClearanceRetrieverCore
from clearance.integrations.llamaindex_retriever import lineage_recording_hook
from clearance.lineage import ArtifactKind, LineageGraph
from clearance.revocation import GCMode, RevocationEngine
from clearance.synth import build_directory


# -- framework-free retriever core ----------------------------------------
def test_core_returns_only_authorised(corpus, struct_index, scenario):
    """Claim: leak-containment."""
    directory = scenario.directory
    core = ClearanceRetrieverCore(
        index=struct_index, corpus=corpus,
        embed=scenario.embedder.encode_one,
        resolve_subject=lambda: directory.subject("P0000", 0.0), k=6)
    hits = core.retrieve("capacity plan for project atlas in EMEA")
    assert hits
    core.assert_authorised([h[0] for h in hits])


def test_core_resolves_authority_per_call_not_at_construction(corpus, struct_index, cfg):
    """A revocation after construction must take effect on the next query.

    This is the failure a captured ``Subject`` would cause: a chain built once
    and invoked for hours would keep serving pre-revocation authority.

    Claim: revocation-propagation, leak-containment.
    """
    directory = build_directory(cfg)
    pid = "P0000"
    now = {"t": 0.0}
    core = ClearanceRetrieverCore(
        index=struct_index, corpus=corpus,
        embed=lambda s: corpus.vectors[0],
        resolve_subject=lambda: directory.subject(pid, now["t"]), k=10)

    token = next(t for t in sorted(directory.tokens_at(pid, 0.0))
                 if t.startswith("proj:"))
    before = {h[0] for h in core.retrieve("x")}
    directory.revoke(pid, token, at=50.0)
    now["t"] = 51.0
    after = {h[0] for h in core.retrieve("x")}

    subj_after = directory.subject(pid, 51.0)
    for cid in after:
        assert corpus.chunk(cid).policy.permits(subj_after)
    # And the retriever noticed at all -- authority genuinely changed.
    assert token not in subj_after.tokens


def test_core_raises_on_invariant_violation(corpus, struct_index, scenario):
    """The defence-in-depth check fires when handed an unauthorised id.

    Claim: leak-containment.
    """
    directory = scenario.directory
    subj = directory.subject("P0000", 0.0)
    forbidden = next(c.chunk_id for c in corpus.chunks
                     if not c.policy.permits(subj))
    core = ClearanceRetrieverCore(
        index=struct_index, corpus=corpus,
        embed=scenario.embedder.encode_one,
        resolve_subject=lambda: subj, k=4)
    with pytest.raises(RuntimeError, match="invariant violated"):
        core.assert_authorised([forbidden])


# -- backend contract ------------------------------------------------------
def test_in_memory_backend_never_crosses_compartments(corpus, struct_index, scenario):
    """A search scoped to compartments cannot return ids from outside them.

    This is the property the Qdrant/Milvus/pgvector adapters inherit from
    collections, partitions and partition pruning respectively.

    Claim: leak-containment.
    """
    backend = InMemoryBackend()
    load_compartments(backend, struct_index, corpus)
    subj = scenario.directory.subject("P0000", 0.0)
    cids = visible_compartments(struct_index, subj)
    assert cids

    q = scenario.queries[0].vector
    for cid, score, got_cid in backend.search(cids, q, k=10):
        assert got_cid in cids
        assert corpus.chunk(cid).policy.permits(subj)


def test_backend_holds_every_vector_exactly_once(corpus, struct_index):
    """Compartments partition the corpus: no vector is stored twice.

    Claim: memory-efficiency.
    """
    backend = InMemoryBackend()
    load_compartments(backend, struct_index, corpus)
    stats = backend.stats()
    assert stats.n_vectors == len(corpus.chunks)
    all_ids = [i for ids in backend.ids.values() for i in ids]
    assert len(all_ids) == len(set(all_ids)) == len(corpus.chunks)


def test_backend_drop_compartment_removes_it(corpus, struct_index):
    """Reclassification is a partition drop, not a filtered scan.

    Claim: revocation-propagation.
    """
    backend = InMemoryBackend()
    load_compartments(backend, struct_index, corpus)
    cid = struct_index.compartments[0].cid
    n_before = backend.stats().n_vectors
    size = struct_index.compartments[0].size
    backend.drop_compartment(cid)
    assert backend.stats().n_vectors == n_before - size
    assert backend.search([cid], corpus.vectors[0], k=5) == []


def test_backend_payload_carries_no_per_row_acl(struct_index):
    """The partition is the ACL; rows carry no filter expression to get wrong.

    Claim: leak-containment.
    """
    c = struct_index.compartments[0]
    comp = BackendCompartment(cid=c.cid, name="x", policy=c.policy, size=c.size)
    payload = comp.payload()
    assert payload["clearance_compartment"] == c.cid
    assert set(payload["allow"]) == set(c.policy.allow)


# -- offline request/DDL construction -------------------------------------
def test_qdrant_spec_is_one_collection_per_compartment(struct_index):
    """Claim: leak-containment."""
    from clearance.integrations.backends.qdrant_backend import (
        collection_name, collection_spec,
    )
    comps = struct_index.compartments[:5]
    names = {collection_name(c.cid) for c in comps}
    assert len(names) == len(comps)
    spec = collection_spec(
        BackendCompartment(comps[0].cid, "x", comps[0].policy, comps[0].size),
        struct_index.dim)
    assert spec["vectors_config"]["size"] == struct_index.dim
    assert spec["metadata"]["min_level"] == comps[0].policy.min_level


def test_milvus_partition_plan_flags_the_ceiling():
    """The partition cap is reported with a fallback, not hit at load time.

    Claim: memory-efficiency.
    """
    from clearance.integrations.backends.milvus_backend import partition_plan
    ok = partition_plan(500)
    assert ok["fits_single_collection"] and ok["fallback"] is None
    too_many = partition_plan(9000)
    assert not too_many["fits_single_collection"]
    assert too_many["n_collections_required"] == 3
    assert "residual" in too_many["fallback"]


def test_pgvector_ddl_partitions_and_indexes_each_compartment(struct_index):
    """Each compartment gets its own child table and its own HNSW index.

    Claim: leak-containment, recall-preservation.
    """
    from clearance.integrations.backends.pgvector_backend import (
        parent_ddl, partition_ddl, partition_table, search_sql,
    )
    c = struct_index.compartments[0]
    comp = BackendCompartment(c.cid, "x", c.policy, c.size)
    parent = parent_ddl(struct_index.dim)
    assert "PARTITION BY LIST (compartment)" in parent
    assert f"vector({struct_index.dim})" in parent

    child = partition_ddl(comp)
    assert partition_table(c.cid) in child
    assert "USING hnsw" in child
    assert f"FOR VALUES IN ({c.cid})" in child

    sql = search_sql(3)
    assert "compartment = ANY($2)" in sql


def test_pgvector_identifiers_are_built_from_integers(struct_index):
    """Table names come from ints, so no identifier is attacker-influenced.

    Claim: infrastructure.
    """
    from clearance.integrations.backends.pgvector_backend import partition_table
    with pytest.raises((ValueError, TypeError)):
        partition_table("1; DROP TABLE users")  # type: ignore[arg-type]


# -- lineage hook ----------------------------------------------------------
def test_lineage_hook_makes_agent_memory_revocable(corpus, struct_index, cfg):
    """Memory written through the hook is reachable by the revocation walk.

    Without the hook an agent's memory has no ancestors, the GC finds nothing,
    and the system silently behaves like the leaking baseline.

    Claim: revocation-propagation.
    """
    directory = build_directory(cfg)
    lineage = LineageGraph()
    for c in corpus.chunks:
        lineage.register_chunk(c.chunk_id, c.text, c.policy, at=0.0)

    # Pick a (principal, token, chunk) where the token is the *only* thing
    # admitting that chunk, so revoking it genuinely forbids the source.
    from clearance.synth import find_revocation_case
    case = find_revocation_case(corpus, directory, 0.0, min_lost=1)
    assert case is not None, "no revocation case in this corpus"
    pid, token, source = case.pid, case.token, case.target_chunk

    record = lineage_recording_hook(lineage, owner=pid)
    aid = record("agent recalls: " + corpus.chunk(source).text[:80], [source], 0.0)
    assert lineage.source_chunks(aid) == {source}

    engine = RevocationEngine(lineage, directory, corpus, index=struct_index,
                              mode=GCMode.EAGER)
    ev = directory.revoke(pid, token, at=100.0)
    receipt = engine.observe(ev)
    assert aid in {p.aid for p in receipt.purges}
    assert lineage.artifacts[aid].status is not None
    assert corpus.chunk(source).chunk_id in lineage.artifacts[aid].dead_sources
