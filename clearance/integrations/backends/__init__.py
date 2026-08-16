"""Vector-store backends that map compartments onto native isolation primitives.

Only :class:`~clearance.integrations.backends.base.InMemoryBackend` is imported
eagerly. The three server-backed adapters import their clients lazily, so this
package is safe to import with none of them installed.
"""

from .base import (
    BackendCompartment,
    BackendStats,
    InMemoryBackend,
    VectorBackend,
    load_compartments,
    visible_compartments,
)

__all__ = [
    "BackendCompartment",
    "BackendStats",
    "InMemoryBackend",
    "VectorBackend",
    "load_compartments",
    "visible_compartments",
]


def get_backend(name: str, **kwargs):
    """Construct a backend by name, importing its client only when asked.

    Claim: infrastructure.
    """
    name = name.lower()
    if name in ("memory", "in_memory", "inmemory"):
        return InMemoryBackend()
    if name == "qdrant":
        from .qdrant_backend import QdrantBackend
        return QdrantBackend(**kwargs)
    if name == "milvus":
        from .milvus_backend import MilvusBackend
        return MilvusBackend(**kwargs)
    if name in ("pgvector", "postgres", "postgresql"):
        from .pgvector_backend import PgVectorBackend
        return PgVectorBackend(**kwargs)
    raise ValueError(f"unknown backend {name!r}; "
                     "known: memory, qdrant, milvus, pgvector")
