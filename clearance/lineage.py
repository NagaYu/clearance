"""Lineage: the record of what every derived artifact was made from.

The failure this exists to prevent
----------------------------------
Query-time filtering protects the *index*. It does not protect the things a RAG
system quietly manufactures from the index and then stores somewhere else:

* a **summary** written into a document store,
* an **agent long-term memory** entry,
* a **retrieval cache** entry,
* an **answer** persisted into conversation history.

Each of those is a lawful copy of restricted content at the moment it is made,
and none of them is re-checked against the index's ACL afterwards. Revoke a
permission and the index stops serving the chunk -- while the summary of that
chunk keeps being served, indefinitely, through a different code path. That is
the *derivative channel*, and it is the leak condition (C) does not close.

Closing it requires knowing, for every byte of every derived artifact, which
source chunk it came from. That is what this module records:

* an artifact-level DAG (``parents`` / ``children``) for transitive invalidation,
* **span-level** attribution inside each artifact, so revocation can redact the
  three sentences that came from the revoked chunk instead of destroying an
  otherwise-legitimate summary,
* an inherited policy per artifact, so a derivative is never *more* readable
  than the union of what produced it.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Sequence

from .types import NEG_INF, POS_INF, AccessPolicy, Subject

REDACTION_MARK = "[REDACTED - source permission revoked]"


class ArtifactKind(str, Enum):
    """The derivative channels the benchmark tracks.

    Claim: revocation-propagation.
    """

    CHUNK = "chunk"
    SUMMARY = "summary"
    MEMORY = "memory"
    CACHE = "cache"
    ANSWER = "answer"


class Status(str, Enum):
    LIVE = "live"
    REDACTED = "redacted"
    TOMBSTONED = "tombstoned"


@dataclass
class Span:
    """A byte range of an artifact attributable to exactly one source.

    Span-level attribution is what makes revocation *proportionate*: a summary
    built from five chunks, one of which is revoked, loses one fifth of its text
    rather than all of it.

    Claim: revocation-propagation.
    """

    start: int
    end: int
    source: str

    def as_dict(self) -> dict:
        """Serialise one span's source attribution.

        Claim: revocation-propagation.
        """
        return {"start": self.start, "end": self.end, "source": self.source}


def conjoin_policies(policies: Sequence[AccessPolicy]) -> AccessPolicy:
    """The policy a derivative inherits from its sources.

    A derivative must not be readable by anyone who could not read *every*
    source, so tokens are intersected, ``min_level`` is maximised and embargo
    windows are intersected. Intersection is **sound but conservative**: a
    subject holding ``{B, C}`` who can legitimately read a ``{A,B}`` source and a
    ``{A,C}`` source is denied by the inherited ``{A}``. The prototype errs
    toward denial, and the benchmark reports the resulting recall cost rather
    than hiding it.

    Claim: leak-containment.
    """
    if not policies:
        return AccessPolicy(frozenset(), 0)
    allow = set(policies[0].allow)
    lvl = policies[0].min_level
    nb, na = policies[0].not_before, policies[0].not_after
    for p in policies[1:]:
        allow &= p.allow
        lvl = max(lvl, p.min_level)
        nb = max(nb, p.not_before)
        na = min(na, p.not_after)
    return AccessPolicy(frozenset(allow), lvl, nb, na)


@dataclass
class Artifact:
    """A node in the lineage DAG. Chunks are roots; everything else derives.

    Claim: revocation-propagation.
    """

    aid: str
    kind: ArtifactKind
    text: str
    created_at: float
    parents: tuple[str, ...] = ()
    spans: list[Span] = field(default_factory=list)
    owner: str | None = None  # principal the artifact was produced for
    policy: AccessPolicy | None = None
    status: Status = Status.LIVE
    dead_sources: set[str] = field(default_factory=set)
    invalidated_at: float | None = None
    meta: dict = field(default_factory=dict)

    def visible_text(self) -> str:
        """The text a reader is served *now*, with dead spans masked.

        Claim: revocation-propagation.
        """
        if self.status is Status.TOMBSTONED:
            return REDACTION_MARK
        if not self.dead_sources:
            return self.text
        out = []
        cursor = 0
        for sp in sorted(self.spans, key=lambda s: s.start):
            if sp.source not in self.dead_sources:
                continue
            out.append(self.text[cursor:sp.start])
            out.append(REDACTION_MARK)
            cursor = max(cursor, sp.end)
        out.append(self.text[cursor:])
        return "".join(out)

    def live_fraction(self) -> float:
        """Share of attributed text still backed by a live source.

        Claim: revocation-propagation.
        """
        if self.status is Status.TOMBSTONED:
            return 0.0
        if not self.spans:
            return 0.0 if self.dead_sources else 1.0
        total = sum(s.end - s.start for s in self.spans) or 1
        dead = sum(s.end - s.start for s in self.spans if s.source in self.dead_sources)
        return max(0.0, 1.0 - dead / total)

    def as_record(self) -> dict:
        """Flatten an artifact for dataset export.

        Claim: revocation-propagation.
        """
        return {
            "aid": self.aid,
            "kind": self.kind.value,
            "created_at": self.created_at,
            "parents": list(self.parents),
            "spans": [s.as_dict() for s in self.spans],
            "owner": self.owner,
            "status": self.status.value,
            "n_dead_sources": len(self.dead_sources),
            "live_fraction": round(self.live_fraction(), 4),
        }


class LineageGraph:
    """Artifact DAG with transitive descendant queries.

    Claim: revocation-propagation.
    """

    def __init__(self) -> None:
        self.artifacts: dict[str, Artifact] = {}
        self.children: dict[str, set[str]] = defaultdict(set)
        self._counter = 0

    # -- construction ----------------------------------------------------
    def register_chunk(self, chunk_id: str, text: str, policy: AccessPolicy,
                       at: float = 0.0) -> Artifact:
        """Install a corpus chunk as a lineage root.

        Claim: revocation-propagation.
        """
        a = Artifact(aid=chunk_id, kind=ArtifactKind.CHUNK, text=text,
                     created_at=at, policy=policy)
        self.artifacts[chunk_id] = a
        return a

    def derive(self, kind: ArtifactKind, text: str, spans: Sequence[Span],
               parents: Sequence[str], at: float, owner: str | None = None,
               aid: str | None = None, meta: dict | None = None) -> Artifact:
        """Record a new derived artifact together with its provenance.

        Calling this is the *only* supported way to persist RAG output in
        Clearance. A store that writes without calling ``derive`` is exactly the
        naive baseline, and leaks accordingly.

        Claim: revocation-propagation, leak-containment.
        """
        self._counter += 1
        aid = aid or f"{kind.value}:{self._counter:06d}"
        pol = conjoin_policies([self.artifacts[p].policy for p in parents
                               if p in self.artifacts and self.artifacts[p].policy])
        a = Artifact(aid=aid, kind=kind, text=text, created_at=at,
                     parents=tuple(parents), spans=list(spans), owner=owner,
                     policy=pol, meta=meta or {})
        self.artifacts[aid] = a
        for p in parents:
            self.children[p].add(aid)
        # A derivative of an already-dead source is born dead.
        inherited = set()
        for p in parents:
            par = self.artifacts.get(p)
            if par is None:
                continue
            if par.status is not Status.LIVE:
                inherited.add(p)
            inherited |= par.dead_sources
        if inherited:
            a.dead_sources |= inherited
            a.status = Status.REDACTED
        return a

    # -- traversal -------------------------------------------------------
    def descendants(self, roots: Iterable[str]) -> set[str]:
        """Transitive closure of "was derived from".

        This is the set a revocation must reach. Its size versus the number of
        directly revoked chunks is the *amplification factor* reported in the
        revocation results -- one revoked chunk typically implicates several
        summaries, memories and cache entries.

        Claim: revocation-propagation.
        """
        out: set[str] = set()
        dq = deque(roots)
        while dq:
            cur = dq.popleft()
            for ch in self.children.get(cur, ()):
                if ch not in out:
                    out.add(ch)
                    dq.append(ch)
        return out

    def ancestors(self, aid: str) -> set[str]:
        """All artifacts this one was (transitively) made from.

        Claim: revocation-propagation.
        """
        out: set[str] = set()
        dq = deque([aid])
        while dq:
            cur = dq.popleft()
            for p in self.artifacts.get(cur, Artifact("", ArtifactKind.CHUNK, "", 0)).parents:
                if p not in out:
                    out.add(p)
                    dq.append(p)
        return out

    def source_chunks(self, aid: str) -> set[str]:
        """The chunk-kind roots underpinning an artifact.

        Claim: revocation-propagation.
        """
        return {p for p in self.ancestors(aid)
                if self.artifacts.get(p) and self.artifacts[p].kind is ArtifactKind.CHUNK}

    # -- queries ---------------------------------------------------------
    def live(self, kind: ArtifactKind | None = None) -> list[Artifact]:
        """Artifacts still being served, optionally of one kind.

        Claim: revocation-propagation.
        """
        return [a for a in self.artifacts.values()
                if a.status is not Status.TOMBSTONED
                and (kind is None or a.kind is kind)]

    def by_owner(self, pid: str, kind: ArtifactKind | None = None) -> list[Artifact]:
        """Artifacts produced for one principal.

        Claim: revocation-propagation.
        """
        return [a for a in self.artifacts.values()
                if a.owner == pid and (kind is None or a.kind is kind)]

    def stats(self) -> dict:
        """Lineage inventory, including the storage overhead it costs.

        Reported because "add provenance to everything" is not free, and the
        paper-style claim is that the overhead is small relative to vectors --
        roughly one span record per attributed sentence.

        Claim: revocation-propagation, memory-efficiency.
        """
        by_kind: dict[str, int] = defaultdict(int)
        spans = 0
        for a in self.artifacts.values():
            by_kind[a.kind.value] += 1
            spans += len(a.spans)
        edges = sum(len(v) for v in self.children.values())
        # 3 ints + a string ref per span; 2 refs per edge.
        overhead = spans * 40 + edges * 16 + len(self.artifacts) * 96
        return {
            "n_artifacts": len(self.artifacts),
            "by_kind": dict(by_kind),
            "n_edges": edges,
            "n_spans": spans,
            "lineage_overhead_bytes": overhead,
            "n_tombstoned": sum(1 for a in self.artifacts.values()
                                if a.status is Status.TOMBSTONED),
            "n_redacted": sum(1 for a in self.artifacts.values()
                              if a.status is Status.REDACTED),
        }

    def to_records(self) -> list[dict]:
        """Flatten for export to a Hugging Face dataset split.

        Claim: infrastructure.
        """
        return [a.as_record() for a in self.artifacts.values()]


__all__ = [
    "Artifact",
    "ArtifactKind",
    "LineageGraph",
    "REDACTION_MARK",
    "Span",
    "Status",
    "conjoin_policies",
]
