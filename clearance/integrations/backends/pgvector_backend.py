"""pgvector backend: one LIST partition per access-equivalence class.

PostgreSQL declarative partitioning gives each compartment its own child table
and its own HNSW index. A query that names its compartments lets the planner
prune every other partition before scanning, so unauthorised rows are never
read -- the guarantee comes from partition pruning rather than from a ``WHERE``
clause being correct.

There is a second, independent reason to prefer this shape here. pgvector's
HNSW index, like every graph index, degrades when a selective filter is applied
over one large index: the scan either walks far past the requested rows or gives
up early (pgvector's ``hnsw.iterative_scan`` and ``hnsw.max_scan_tuples`` exist
precisely to bound that). Partition pruning sidesteps it, because within a
compartment there is no filter left to apply.

The DDL is generated as text so it can be reviewed and asserted on without a
database. Identifiers are built from integers, never from user input.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from .base import BackendCompartment, BackendStats


def table_name(base: str = "clearance_chunks") -> str:
    """Claim: infrastructure."""
    return base


def partition_table(cid: int, base: str = "clearance_chunks") -> str:
    """Child-table name for a compartment. Built from an int, never user text.

    Claim: infrastructure.
    """
    return f"{base}_c{int(cid):05d}"


def parent_ddl(dim: int, base: str = "clearance_chunks") -> str:
    """DDL for the partitioned parent table.

    Claim: leak-containment.
    """
    return (
        f"CREATE EXTENSION IF NOT EXISTS vector;\n"
        f"CREATE TABLE IF NOT EXISTS {table_name(base)} (\n"
        f"    chunk_id    text        NOT NULL,\n"
        f"    doc_id      text        NOT NULL,\n"
        f"    compartment integer     NOT NULL,\n"
        f"    embedding   vector({int(dim)}) NOT NULL,\n"
        f"    PRIMARY KEY (compartment, chunk_id)\n"
        f") PARTITION BY LIST (compartment);"
    )


def partition_ddl(comp: BackendCompartment, base: str = "clearance_chunks",
                  m: int = 16, ef_construction: int = 64) -> str:
    """DDL for one compartment: a child table plus its own HNSW index.

    The per-partition index is the point. One shared index over all compartments
    would put us back in filtered-ANN territory, where a highly selective
    predicate is exactly the case the graph handles worst.

    Claim: leak-containment, recall-preservation.
    """
    child = partition_table(comp.cid, base)
    return (
        f"CREATE TABLE IF NOT EXISTS {child} PARTITION OF {table_name(base)}\n"
        f"    FOR VALUES IN ({int(comp.cid)});\n"
        f"CREATE INDEX IF NOT EXISTS {child}_hnsw ON {child}\n"
        f"    USING hnsw (embedding vector_ip_ops)\n"
        f"    WITH (m = {int(m)}, ef_construction = {int(ef_construction)});\n"
        f"COMMENT ON TABLE {child} IS "
        f"'clearance policy: allow={sorted(comp.policy.allow)} "
        f"min_level={comp.policy.min_level}';"
    )


def search_sql(n_compartments: int, base: str = "clearance_chunks") -> str:
    """Parameterised search over an explicit compartment list.

    ``compartment = ANY($2)`` is a *pruning* predicate, not an access check: the
    planner uses it to choose partitions before any row is read. The access
    decision happened when the compartment list was computed from the subject.

    Claim: leak-containment.
    """
    return (
        f"SELECT chunk_id, doc_id, compartment,\n"
        f"       (embedding <#> $1) * -1 AS score\n"
        f"  FROM {table_name(base)}\n"
        f" WHERE compartment = ANY($2)\n"
        f" ORDER BY embedding <#> $1\n"
        f" LIMIT $3;"
    )


class PgVectorBackend:
    """pgvector adapter over a LIST-partitioned table.

    Claim: leak-containment.
    """

    name = "pgvector"

    def __init__(self, conn: Any = None, dsn: str | None = None,
                 base: str = "clearance_chunks") -> None:
        self.base = base
        self.compartments: dict[int, BackendCompartment] = {}
        self._stats = BackendStats()
        self._parent_done = False
        if conn is not None:
            self.conn = conn
        else:
            try:
                import psycopg
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    "psycopg is not installed. `pip install 'psycopg[binary]' "
                    "pgvector`, or pass an existing connection via "
                    "PgVectorBackend(conn=...)."
                ) from exc
            if not dsn:
                raise ValueError("PgVectorBackend needs a dsn or an existing conn")
            self.conn = psycopg.connect(dsn)

    def _exec(self, sql: str, params: Iterable | None = None) -> None:
        with self.conn.cursor() as cur:
            cur.execute(sql, params)
        self.conn.commit()

    def create_compartment(self, comp: BackendCompartment, dim: int) -> None:
        """Claim: leak-containment."""
        if not self._parent_done:
            for stmt in parent_ddl(dim, self.base).split(";"):
                if stmt.strip():
                    self._exec(stmt + ";")
            self._parent_done = True
        for stmt in partition_ddl(comp, self.base).split(";"):
            if stmt.strip():
                self._exec(stmt + ";")
        self.compartments[comp.cid] = comp
        self._stats.n_compartments = len(self.compartments)

    def upsert(self, cid: int, ids: list[str], vectors: np.ndarray,
               payloads: list[dict]) -> None:
        """Claim: infrastructure."""
        sql = (f"INSERT INTO {table_name(self.base)} "
               f"(chunk_id, doc_id, compartment, embedding) VALUES (%s,%s,%s,%s) "
               f"ON CONFLICT (compartment, chunk_id) DO UPDATE "
               f"SET embedding = EXCLUDED.embedding;")
        with self.conn.cursor() as cur:
            for i, v, p in zip(ids, np.asarray(vectors), payloads):
                cur.execute(sql, (i, p.get("doc_id", ""), int(cid),
                                  "[" + ",".join(f"{x:.7f}" for x in v) + "]"))
        self.conn.commit()
        self._stats.n_vectors += len(ids)

    def search(self, cids: list[int], query: np.ndarray,
               k: int) -> list[tuple[str, float, int]]:
        """Claim: leak-containment."""
        self._stats.n_searches += 1
        self._stats.compartments_touched += len(cids)
        if not cids:
            return []
        vec = "[" + ",".join(f"{x:.7f}" for x in np.asarray(query)) + "]"
        with self.conn.cursor() as cur:
            cur.execute(search_sql(len(cids), self.base),
                        (vec, [int(c) for c in cids], int(k)))
            return [(r[0], float(r[3]), int(r[2])) for r in cur.fetchall()]

    def drop_compartment(self, cid: int) -> None:
        """Reclassification detaches and drops a partition -- O(1), not a scan.

        Claim: revocation-propagation.
        """
        self._exec(f"DROP TABLE IF EXISTS {partition_table(cid, self.base)};")
        self.compartments.pop(cid, None)
        self._stats.n_compartments = len(self.compartments)

    def stats(self) -> BackendStats:
        """Counters for the memory comparison.

        Claim: memory-efficiency.
        """
        return self._stats


__all__ = ["PgVectorBackend", "parent_ddl", "partition_ddl", "partition_table",
           "search_sql", "table_name"]
