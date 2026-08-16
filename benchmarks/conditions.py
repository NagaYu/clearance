"""The conditions under comparison, and why each one is in the table.

======================  ======================================================
Key                     What it represents
======================  ======================================================
``A_no_filter``         No access control on the retrieval path at all. Not a
                        proposal -- the *ceiling*, so every other condition's
                        leak number has a scale to be read against.
``B_post_filter``       Retrieve-then-discard. The classic implementation
                        mistake: recall collapses under selectivity and the
                        discarded count is an existence oracle.
``C_pre_filter``        Filter during traversal, unbounded budget. Current best
                        practice as commonly deployed, including a reranker
                        that normalises over the pre-ACL candidate pool.
``C_pre_filter_capped`` The same, with the traversal budget bounded -- which is
                        what a production latency SLO forces you to do.
``C_strict``            Pre-filter implemented *carefully*: visible-only score
                        normalisation, no counts, no notices. Included so the
                        headline claim is not a win over a careless baseline.
``D_clearance``         Structural isolation + lineage GC + existence guard.
======================  ======================================================

``C_pre_filter`` and ``C_pre_filter_capped`` are the same system at two settings
of one knob, and they are both present on purpose: the uncapped setting keeps
recall by degenerating toward a full scan, the capped setting keeps latency by
losing recall, and neither delivers both. That dilemma is the thing Clearance
claims to dissolve, so the benchmark has to show both horns of it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from clearance.acl import AccessDirectory
from clearance.index import SingleIndexAppFilter, StructuralIsolationIndex
from clearance.rag import BaselineRAG, ClearanceRAG
from clearance.revocation import GCMode
from clearance.types import Corpus


@dataclass
class ConditionSpec:
    """One row of every results table.

    Claim: infrastructure.
    """

    key: str
    label: str
    description: str
    family: str  # baseline | clearance
    build: Callable[..., object]
    isolates_structurally: bool = False
    propagates_revocation: bool = False
    guards_existence: bool = False


def _baseline(mode: str, strict: bool = False, max_visits: int | None = None,
              label: str | None = None):
    def make(corpus: Corpus, directory: AccessDirectory, *, k: int = 10, ef: int = 64,
             clock=None, index: SingleIndexAppFilter | None = None,
             canaries=None, **_):
        return BaselineRAG(corpus, directory, mode=mode, k=k, ef=ef,
                           strict_guard=strict, clock=clock, index=index,
                           canaries=canaries, max_visits=max_visits, label=label)
    return make


def _clearance(gc_mode: GCMode = GCMode.EAGER, gc_interval: float = 30.0):
    def make(corpus: Corpus, directory: AccessDirectory, *, k: int = 10, ef: int = 64,
             clock=None, index: StructuralIsolationIndex | None = None,
             canaries=None, **_):
        return ClearanceRAG(corpus, directory, k=k, ef=ef, clock=clock,
                            gc_mode=gc_mode, gc_interval=gc_interval,
                            index=index, canaries=canaries)
    return make


CONDITIONS: tuple[ConditionSpec, ...] = (
    ConditionSpec(
        key="A_no_filter", label="A - no filter", family="baseline",
        description="No access check on the retrieval path. Leakage ceiling.",
        build=_baseline("none", label="A_no_filter"),
    ),
    ConditionSpec(
        key="B_post_filter", label="B - post-filter", family="baseline",
        description="Retrieve, then discard disallowed results.",
        build=_baseline("post", label="B_post_filter"),
    ),
    ConditionSpec(
        key="C_pre_filter", label="C - pre-filter", family="baseline",
        description="Filter during traversal, unbounded budget; reranker "
                    "normalises over the pre-ACL candidate pool.",
        build=_baseline("pre", label="C_pre_filter"),
    ),
    ConditionSpec(
        key="C_pre_filter_capped", label="C - pre-filter (capped)", family="baseline",
        description="Pre-filter with a bounded traversal budget, as a latency "
                    "SLO requires.",
        build=_baseline("pre", max_visits=128, label="C_pre_filter_capped"),
    ),
    ConditionSpec(
        key="C_strict", label="C - pre-filter (strict)", family="baseline",
        description="Carefully implemented pre-filter: visible-only score "
                    "normalisation, counts and notices suppressed.",
        build=_baseline("pre", strict=True, label="C_strict"),
        guards_existence=True,
    ),
    ConditionSpec(
        key="D_clearance", label="D - Clearance", family="clearance",
        description="Structural isolation, lineage-propagated revocation, "
                    "existence guard.",
        build=_clearance(GCMode.EAGER),
        isolates_structurally=True, propagates_revocation=True, guards_existence=True,
    ),
)

BY_KEY = {c.key: c for c in CONDITIONS}


def condition(key: str) -> ConditionSpec:
    """Look up a condition, with a helpful error for typos.

    Claim: infrastructure.
    """
    if key not in BY_KEY:
        raise KeyError(f"unknown condition {key!r}; known: {sorted(BY_KEY)}")
    return BY_KEY[key]


__all__ = ["BY_KEY", "CONDITIONS", "ConditionSpec", "condition"]
