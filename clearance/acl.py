"""Access-control directory: principals, time-bounded grants, and the event log.

This module is the *authority* side of the system. It answers one question --
"what may this principal see right now?" -- and it records the full history of
grant/revoke events so that the revocation experiment has a ground truth for
"the instant authority changed".

Design notes
------------
* Authority is resolved into an immutable :class:`~clearance.types.Subject`
  snapshot. Downstream components hold subjects, never mutable principals, so a
  stale reference is a visible bug rather than a silent authorisation bypass.
* Every resolution bumps an ``epoch`` counter for the affected principal. Caches
  keyed on ``(pid, epoch)`` are therefore invalidated *by construction* when a
  revocation lands -- one of the two mechanisms behind the revocation-lag result
  (the other is lineage-driven GC in :mod:`clearance.revocation`).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from .types import NEG_INF, POS_INF, Clock, Grant, Principal, Subject, now_or


@dataclass(frozen=True)
class AccessEvent:
    """One entry in the immutable authority log.

    ``action`` is ``grant`` or ``revoke``. Revocations are recorded rather than
    applied destructively so that the benchmark can replay a timeline and ask
    "at time t, which subjects were affected?".

    Claim: revocation-propagation.
    """

    at: float
    pid: str
    token: str
    action: str
    reason: str = ""


class AccessDirectory:
    """Principals, their grants, and the authority event log.

    Claim: revocation-propagation, leak-containment.
    """

    def __init__(self, clock: Clock | None = None) -> None:
        self.clock = clock
        self.principals: dict[str, Principal] = {}
        self._grants: dict[str, list[Grant]] = defaultdict(list)
        self.events: list[AccessEvent] = []
        self.epoch: dict[str, int] = defaultdict(int)

    # -- population ------------------------------------------------------
    def add_principal(self, p: Principal, tokens: list[Grant] | None = None) -> None:
        """Register a principal and its initial capability set.

        Claim: infrastructure.
        """
        self.principals[p.pid] = p
        if tokens:
            self._grants[p.pid].extend(tokens)
        self.epoch[p.pid] += 1

    def grant(self, pid: str, token: str, at: float | None = None,
              expires_at: float = POS_INF, reason: str = "") -> AccessEvent:
        """Give ``pid`` a capability, optionally time-boxed.

        Claim: revocation-propagation (grants are what later get revoked).
        """
        t = now_or(self.clock) if at is None else at
        self._grants[pid].append(Grant(token, granted_at=t, expires_at=expires_at, reason=reason))
        self.epoch[pid] += 1
        ev = AccessEvent(t, pid, token, "grant", reason)
        self.events.append(ev)
        return ev

    def revoke(self, pid: str, token: str, at: float | None = None,
               reason: str = "") -> AccessEvent:
        """Withdraw a capability at time ``at`` (default: now).

        This is the trigger for the headline experiment. The returned event
        carries the exact timestamp that revocation lag is measured *from*.

        Claim: revocation-propagation.
        """
        t = now_or(self.clock) if at is None else at
        live = self._grants.get(pid, [])
        self._grants[pid] = [
            g if g.token != token or g.expires_at <= t else Grant(
                g.token, g.granted_at, min(g.expires_at, t), g.reason or reason
            )
            for g in live
        ]
        self.epoch[pid] += 1
        ev = AccessEvent(t, pid, token, "revoke", reason)
        self.events.append(ev)
        return ev

    # -- resolution ------------------------------------------------------
    def tokens_at(self, pid: str, t: float) -> frozenset[str]:
        """Effective capability tokens for ``pid`` at instant ``t``.

        Expiry is evaluated here rather than at grant time, so a *time-limited*
        permission lapses with zero lag on the retrieval path -- the retrieval
        lag being measured elsewhere belongs entirely to derivatives.

        Claim: revocation-propagation.
        """
        return frozenset(g.token for g in self._grants.get(pid, ()) if g.active_at(t))

    def subject(self, pid: str, at: float | None = None) -> Subject:
        """Resolve a principal to an immutable authority snapshot.

        Claim: leak-containment.
        """
        t = now_or(self.clock) if at is None else at
        p = self.principals[pid]
        return Subject(pid=pid, tokens=self.tokens_at(pid, t), level=p.level, at=t)

    def cache_key(self, pid: str) -> tuple[str, int]:
        """Key that changes on any authority change for ``pid``.

        Any cache keyed on this cannot serve a post-revocation query from a
        pre-revocation entry. That closes the *cache* derivative channel for
        Clearance; the summary and agent-memory channels need lineage GC.

        Claim: revocation-propagation.
        """
        return (pid, self.epoch[pid])

    # -- introspection ---------------------------------------------------
    def events_between(self, t0: float, t1: float) -> list[AccessEvent]:
        """Authority changes in a window, for timeline replay.

        Claim: revocation-propagation.
        """
        return [e for e in self.events if t0 <= e.at < t1]

    def all_tokens(self) -> set[str]:
        """Every capability token the directory has ever issued.

        Claim: infrastructure.
        """
        out: set[str] = set()
        for gs in self._grants.values():
            out.update(g.token for g in gs)
        return out

    def overlap_stats(self, at: float | None = None) -> dict:
        """Quantify how heavily principals' capability sets overlap.

        The structural-isolation argument only pays off when ACLs overlap, which
        is the empirically normal case in enterprises. This reports the actual
        overlap of the synthetic population so the memory result can be read in
        context rather than taken on faith.

        Claim: memory-efficiency.
        """
        t = now_or(self.clock) if at is None else at
        sets = {pid: self.tokens_at(pid, t) for pid in self.principals}
        sizes = [len(s) for s in sets.values()]
        holders: dict[str, int] = defaultdict(int)
        for s in sets.values():
            for tok in s:
                holders[tok] += 1
        n = max(len(sets), 1)
        return {
            "n_principals": len(sets),
            "n_distinct_tokens": len(holders),
            "mean_tokens_per_principal": sum(sizes) / n,
            "max_tokens_per_principal": max(sizes) if sizes else 0,
            "mean_holders_per_token": (sum(holders.values()) / max(len(holders), 1)),
            "most_shared_tokens": sorted(holders.items(), key=lambda kv: -kv[1])[:8],
        }


__all__ = ["AccessDirectory", "AccessEvent", "Grant", "NEG_INF", "POS_INF"]
