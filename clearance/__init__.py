"""Clearance -- structural isolation, revocation propagation and existence
containment for shared vector indexes.

Three-line quickstart::

    from clearance import build_scenario, ClearanceRAG
    sc = build_scenario()
    rag = ClearanceRAG(sc.corpus, sc.directory, canaries=sc.canaries)
    print(rag.ask("P0000", "capacity plan for project atlas?",
                  sc.embedder.encode_one("capacity plan for project atlas?")).answer)

All data is synthetic (see :mod:`clearance.synth`). Nothing here is intended for
deployment against a production service; it is an instrument for measuring the
defensive properties of index designs.
"""

from .acl import AccessDirectory, AccessEvent
from .ann import HNSW, HighSelectivityANN, SearchStats, brute_force_topk
from .index import (
    Compartment,
    MemoryReport,
    PerTenantIndex,
    SingleIndexAppFilter,
    StructuralIsolationIndex,
)
from .leak_guard import (
    AuditReport,
    ExistenceAudit,
    ExistenceLeakGuard,
    GuardConfig,
    Normalisation,
)
from .lineage import Artifact, ArtifactKind, LineageGraph, Span, Status
from .rag import AnswerBundle, BaselineRAG, ClearanceRAG, canary_leak
from .revocation import GCMode, RevocationEngine, RevocationReceipt
from .synth import (
    HashingEmbedder,
    Scenario,
    SynthConfig,
    build_corpus,
    build_directory,
    build_scenario,
    twin_corpora,
    visibility_persona,
)
from .types import (
    CLAIMS,
    AccessPolicy,
    Chunk,
    Corpus,
    Document,
    Grant,
    Hit,
    Principal,
    Query,
    RetrievalResult,
    Subject,
    VirtualClock,
    WallClock,
)

__version__ = "0.1.0"

__all__ = [
    "AccessDirectory", "AccessEvent", "AccessPolicy", "AnswerBundle", "Artifact",
    "ArtifactKind", "AuditReport", "BaselineRAG", "CLAIMS", "Chunk", "ClearanceRAG",
    "Compartment", "Corpus", "Document", "ExistenceAudit", "ExistenceLeakGuard",
    "GCMode", "Grant", "GuardConfig", "HNSW", "HashingEmbedder",
    "HighSelectivityANN", "Hit", "LineageGraph", "MemoryReport", "Normalisation",
    "PerTenantIndex", "Principal", "Query", "RetrievalResult", "RevocationEngine",
    "RevocationReceipt", "Scenario", "SearchStats", "SingleIndexAppFilter", "Span",
    "Status", "StructuralIsolationIndex", "Subject", "SynthConfig", "VirtualClock",
    "WallClock", "__version__", "brute_force_topk", "build_corpus",
    "build_directory", "build_scenario", "canary_leak", "twin_corpora",
    "visibility_persona",
]
