"""Adapters that put Clearance behind the interfaces people already use.

Two families:

* **Framework retrievers** (LangChain, LlamaIndex) -- so an existing RAG chain
  can swap in a compartment-confined retriever without restructuring.
* **Vector-store backends** (Qdrant, Milvus, pgvector) -- so compartments map
  onto the isolation primitive each engine already has, rather than being
  emulated with a metadata filter.

One rule runs through all of them: **an adapter binds a subject *resolver*, never
a subject.** A captured ``Subject`` is a snapshot of authority; if a retriever
holds one, a revocation that lands after construction is invisible to it and the
chain keeps serving content the user no longer may read. Every adapter here
takes a callable and resolves authority per query.

Every optional dependency is imported lazily, so importing this package never
requires a vector database to be installed or reachable.
"""

from .backends.base import (
    BackendCompartment,
    BackendStats,
    InMemoryBackend,
    VectorBackend,
)
from .langchain_retriever import ClearanceRetrieverCore, make_langchain_retriever
from .llamaindex_retriever import make_llamaindex_retriever

__all__ = [
    "BackendCompartment",
    "BackendStats",
    "ClearanceRetrieverCore",
    "InMemoryBackend",
    "VectorBackend",
    "make_langchain_retriever",
    "make_llamaindex_retriever",
]
