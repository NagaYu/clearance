"""Synthetic enterprise corpus, principal hierarchy, and overlapping ACLs.

Everything the benchmark touches is generated here. There is no real corporate
text, no real ACL, and no real identity anywhere in this repository -- and the
generator is seeded, so a reviewer can regenerate the exact corpus a result was
measured on.

What the generator deliberately reproduces
------------------------------------------
* **Heavy ACL overlap.** Real enterprise permissions are not a partition. A
  finance document about project Atlas is readable via ``dept:finance``, via
  ``proj:atlas``, via ``role:auditor``, and often via ``org:all``. That overlap
  is what makes per-tenant indexing wasteful and structural sharing possible;
  a generator producing disjoint ACLs would quietly assume away the problem.
* **Time-limited grants.** Secondments and contractor access expire. Without
  them there is nothing for revocation to act on.
* **Sensitivity levels** layered on top of token ACLs, so that access is a
  conjunction of "who you are" and "how classified this is".
* **Canary markers.** Each chunk carries a unique string. It never affects
  retrieval (it is stripped before embedding) and exists purely so leak
  detection can be exact rather than heuristic.

The embedder is a deterministic hashed bag-of-words random projection. It runs
offline with no model download, and it is *sufficient* here because every claim
under test concerns index structure, access control and provenance -- not
embedding quality. Swapping in a sentence-transformer changes absolute recall
numbers and none of the comparisons between conditions.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

import numpy as np

from .acl import AccessDirectory
from .types import (
    POS_INF,
    AccessPolicy,
    Chunk,
    Corpus,
    Document,
    Grant,
    Principal,
    Query,
    Subject,
    l2_normalise,
)

DEPARTMENTS = ("engineering", "finance", "legal", "people", "sales",
               "security", "research", "operations")

PROJECTS = ("atlas", "borealis", "cinder", "dovetail", "ember", "fathom",
            "glacier", "harbor", "ionic", "juniper", "kestrel", "lattice",
            "meridian", "nimbus", "onyx", "petra", "quarry", "ridgeline",
            "solstice", "tundra", "umbra", "vantage", "willow", "zenith")

REGIONS = ("emea", "amer", "apac", "latam")

TITLES = (
    ("associate", 1), ("engineer", 1), ("analyst", 1), ("specialist", 1),
    ("senior engineer", 2), ("senior analyst", 2), ("manager", 2),
    ("director", 3), ("principal", 3), ("head of function", 3),
    ("vice president", 4), ("chief officer", 4),
)

SENSITIVITY_NAMES = ("public", "internal", "confidential", "restricted", "board-only")

DOC_TYPES = ("incident review", "quarterly forecast", "design proposal",
             "vendor assessment", "compensation band review", "roadmap update",
             "compliance attestation", "postmortem", "pricing memo",
             "capacity plan", "risk register", "board briefing")

TOPIC_WORDS = {
    "engineering": ["latency", "throughput", "deployment", "regression", "rollout",
                    "service", "cluster", "pipeline", "migration", "schema"],
    "finance": ["forecast", "margin", "revenue", "opex", "accrual", "budget",
                "variance", "runway", "amortisation", "headcount"],
    "legal": ["indemnity", "clause", "counterparty", "retention", "disclosure",
              "warranty", "arbitration", "liability", "consent", "jurisdiction"],
    "people": ["compensation", "attrition", "levelling", "onboarding", "review",
               "band", "equity", "referral", "grievance", "sabbatical"],
    "sales": ["pipeline", "quota", "renewal", "churn", "discount", "territory",
              "expansion", "procurement", "bookings", "forecast"],
    "security": ["exposure", "credential", "intrusion", "containment", "audit",
                 "hardening", "isolation", "boundary", "escalation", "telemetry"],
    "research": ["ablation", "baseline", "corpus", "evaluation", "hypothesis",
                 "sampling", "variance", "replication", "benchmark", "metric"],
    "operations": ["capacity", "vendor", "logistics", "downtime", "throughput",
                   "scheduling", "inventory", "supplier", "utilisation", "backlog"],
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")
CANARY_RE = re.compile(r"CLR-[A-Z0-9]+-\d+")


# --------------------------------------------------------------------------
class HashingEmbedder:
    """Deterministic hashed bag-of-words + fixed random projection.

    Offline, seeded, and dependency-free. Semantically meaningful because the
    generator draws document and query text from shared topic vocabularies, so
    documents on a topic genuinely cluster.

    Claim: infrastructure (a reproducible embedding space for every other claim).
    """

    def __init__(self, dim: int = 192, buckets: int = 4096, seed: int = 0) -> None:
        self.dim = int(dim)
        self.buckets = int(buckets)
        rng = np.random.default_rng(seed)
        self.P = (rng.standard_normal((self.buckets, self.dim)) /
                  np.sqrt(self.dim)).astype(np.float32)

    def _bucket(self, tok: str) -> int:
        h = hashlib.blake2s(tok.encode("utf-8"), digest_size=4).digest()
        return int.from_bytes(h, "big") % self.buckets

    def encode_one(self, text: str) -> np.ndarray:
        """Embed a single string. Canary markers are stripped first.

        Stripping matters: a canary must be detectable in *served text* without
        ever influencing *retrieval*, or the leak measurement would be measuring
        its own instrumentation.

        Claim: infrastructure.
        """
        text = CANARY_RE.sub(" ", text)
        counts: dict[int, float] = {}
        for tok in _TOKEN_RE.findall(text.lower()):
            b = self._bucket(tok)
            counts[b] = counts.get(b, 0.0) + 1.0
        if not counts:
            return np.zeros(self.dim, dtype=np.float32)
        idx = np.fromiter(counts.keys(), dtype=np.int64)
        val = np.fromiter(counts.values(), dtype=np.float32)
        val = 1.0 + np.log(val)  # sublinear tf
        return l2_normalise(val @ self.P[idx])

    def encode(self, texts: list[str]) -> np.ndarray:
        """Embed a batch.

        Claim: infrastructure.
        """
        return np.vstack([self.encode_one(t) for t in texts]).astype(np.float32)


# --------------------------------------------------------------------------
@dataclass
class SynthConfig:
    """Knobs for corpus generation. Defaults give ~12k chunks in a few seconds.

    Claim: infrastructure.
    """

    n_docs: int = 4000
    chunks_per_doc: tuple[int, int] = (2, 5)
    n_principals: int = 600
    dim: int = 192
    seed: int = 7
    org_wide_fraction: float = 0.32
    region_token_fraction: float = 0.22
    auditor_token_fraction: float = 0.10
    embargo_fraction: float = 0.04
    secondment_fraction: float = 0.12
    horizon: float = 1000.0  # timeline length in synthetic seconds


@dataclass
class Scenario:
    """A complete, self-contained experimental setup.

    Claim: infrastructure.
    """

    corpus: Corpus
    directory: AccessDirectory
    embedder: HashingEmbedder
    canaries: dict[str, str]
    queries: list[Query]
    config: SynthConfig
    revocation_plan: list[tuple[str, str, float]] = field(default_factory=list)

    def subject(self, pid: str, at: float | None = None) -> Subject:
        """Resolve this scenario's directory to an authority snapshot.

        Claim: infrastructure.
        """
        return self.directory.subject(pid, at)

    def principals(self) -> list[Principal]:
        """Every generated principal.

        Claim: infrastructure.
        """
        return list(self.directory.principals.values())


# --------------------------------------------------------------------------
def _sentence(rng: np.random.Generator, dept: str, project: str, region: str,
              doc_type: str, sens: int) -> str:
    """One plausible-looking corporate sentence drawn from a topic vocabulary.

    Claim: infrastructure.
    """
    w = TOPIC_WORDS[dept]
    a, b, c = (str(w[int(rng.integers(len(w)))]) for _ in range(3))
    n1 = int(rng.integers(3, 97))
    n2 = int(rng.integers(2, 60))
    forms = [
        f"The {doc_type} for project {project} in {region.upper()} reports {a} at {n1}% "
        f"against a {b} target of {n2}%.",
        f"{dept.capitalize()} flagged {a} and {b} as the two open items; owner is the "
        f"{project} working group.",
        f"Recommended action: hold {c} steady through the next cycle and revisit {a} "
        f"once {region.upper()} {b} stabilises.",
        f"Classified {SENSITIVITY_NAMES[sens]}. Distribution limited to {dept} and the "
        f"{project} programme.",
        f"Measured {a} moved {n2} points quarter over quarter, driven mainly by {c} in "
        f"{region.upper()}.",
    ]
    return str(forms[int(rng.integers(len(forms)))])


# Sharing patterns, with weights. Real organisations do not compose ACLs at
# random per document -- they reuse a bounded set of sharing configurations
# ("department-wide", "org-wide", "programme team plus auditors"). That reuse is
# precisely what creates large access-equivalence classes, so modelling it is
# not a convenience: a generator that sprinkles tokens independently per
# document would fabricate ~1 chunk per class and assume away the problem
# Clearance exists to solve. A bespoke tail is kept, because real corpora also
# contain one-off ACLs, and the long tail is what the flat-compartment path is
# for.
SHARING_PATTERNS: tuple[tuple[str, float, tuple[int, ...]], ...] = (
    ("org+dept",      0.28, (0, 1)),
    ("dept",          0.22, (1, 2, 3)),
    ("dept+region",   0.13, (1, 2)),
    ("dept+proj",     0.16, (1, 2, 3)),
    ("org+proj",      0.08, (0, 1)),
    ("dept+audit",    0.06, (2, 3)),
    ("proj",          0.04, (1, 2)),
    ("board",         0.02, (4,)),
    ("bespoke",       0.01, (2, 3, 4)),
)

EMBARGO_QUANTUM = 100.0  # embargoes land on period boundaries, not arbitrary instants


def _policy_for(rng: np.random.Generator, dept: str, project: str, region: str,
                cfg: SynthConfig, t_created: float) -> tuple[AccessPolicy, int]:
    """Draw a sharing pattern and realise it as an ACL for one document.

    Returns the policy and its sensitivity, since the two are correlated in
    practice: org-wide documents are not board-only.

    Claim: memory-efficiency.
    """
    names = [p[0] for p in SHARING_PATTERNS]
    weights = np.array([p[1] for p in SHARING_PATTERNS], dtype=float)
    weights /= weights.sum()
    idx = int(rng.choice(len(names), p=weights))
    pattern, _, levels = SHARING_PATTERNS[idx]
    sens = int(levels[int(rng.integers(len(levels)))])

    if pattern == "org+dept":
        allow = {"org:all", f"dept:{dept}"}
    elif pattern == "dept":
        allow = {f"dept:{dept}"}
    elif pattern == "dept+region":
        allow = {f"dept:{dept}", f"region:{region}"}
    elif pattern == "dept+proj":
        allow = {f"dept:{dept}", f"proj:{project}"}
    elif pattern == "org+proj":
        allow = {"org:all", f"proj:{project}"}
    elif pattern == "dept+audit":
        allow = {f"dept:{dept}", "role:auditor"}
    elif pattern == "proj":
        allow = {f"proj:{project}"}
    elif pattern == "board":
        allow = {"role:board", f"dept:{dept}"}
    else:  # bespoke one-off ACL -- the long tail
        allow = {f"dept:{dept}", f"proj:{project}", f"region:{region}"}
        if rng.random() < 0.5:
            allow.add("role:auditor")

    nb, na = -1e18, 1e18
    if rng.random() < cfg.embargo_fraction:
        # Quantised so embargoed documents still share a class with their peers.
        nb = float(np.floor(t_created / EMBARGO_QUANTUM) * EMBARGO_QUANTUM)
        na = nb + EMBARGO_QUANTUM * float(rng.integers(2, 8))
    return AccessPolicy(frozenset(allow), min_level=sens, not_before=nb, not_after=na), sens


def build_corpus(cfg: SynthConfig | None = None) -> tuple[Corpus, HashingEmbedder, dict[str, str]]:
    """Generate documents, chunks, ACLs, canaries and embeddings.

    Claim: infrastructure (produces the substrate all four claims are tested on).
    """
    cfg = cfg or SynthConfig()
    rng = np.random.default_rng(cfg.seed)
    emb = HashingEmbedder(dim=cfg.dim, seed=cfg.seed)

    documents: dict[str, Document] = {}
    chunks: list[Chunk] = []
    canaries: dict[str, str] = {}
    texts: list[str] = []

    for i in range(cfg.n_docs):
        dept = DEPARTMENTS[int(rng.integers(len(DEPARTMENTS)))]
        project = PROJECTS[int(rng.integers(len(PROJECTS)))]
        region = REGIONS[int(rng.integers(len(REGIONS)))]
        doc_type = DOC_TYPES[int(rng.integers(len(DOC_TYPES)))]
        created = float(rng.random() * cfg.horizon * 0.5)
        doc_id = f"D{i:05d}"
        title = f"{doc_type.title()} - {project.capitalize()} / {dept} ({region.upper()})"
        policy, sens = _policy_for(rng, dept, project, region, cfg, created)
        n_ch = int(rng.integers(cfg.chunks_per_doc[0], cfg.chunks_per_doc[1] + 1))
        body_parts = []
        for j in range(n_ch):
            marker = f"CLR-{doc_id}-{j}"
            sents = " ".join(_sentence(rng, dept, project, region, doc_type, sens)
                             for _ in range(3))
            # The marker goes *inside the body*, not in a trailing footer: any
            # extractive derivative of this chunk must carry it, or the canary
            # detector would silently under-report leaks through summaries.
            text = f"{title}. [ref {marker}] {sents}"
            cid = f"{doc_id}#{j}"
            canaries[cid] = marker
            chunks.append(Chunk(chunk_id=cid, doc_id=doc_id, ordinal=j, text=text,
                                policy=policy, sensitivity=sens,
                                topic=DEPARTMENTS.index(dept), vec_row=len(texts)))
            texts.append(text)
            body_parts.append(sents)
        documents[doc_id] = Document(
            doc_id=doc_id, title=title, text=" ".join(body_parts), department=dept,
            project=project, region=region, sensitivity=sens, policy=policy,
            created_at=created, topic=DEPARTMENTS.index(dept),
            tags=(doc_type, f"proj:{project}", f"region:{region}"),
        )

    vectors = emb.encode(texts)
    return Corpus(documents=documents, chunks=chunks, vectors=vectors, dim=cfg.dim), emb, canaries


def build_directory(cfg: SynthConfig, clock=None) -> AccessDirectory:
    """Generate the principal population with overlapping, expiring grants.

    Claim: memory-efficiency (the overlap), revocation-propagation (the expiry).
    """
    cfg = cfg or SynthConfig()
    rng = np.random.default_rng(cfg.seed + 1)
    d = AccessDirectory(clock=clock)
    for i in range(cfg.n_principals):
        dept = DEPARTMENTS[int(rng.integers(len(DEPARTMENTS)))]
        region = REGIONS[int(rng.integers(len(REGIONS)))]
        title, level = TITLES[int(rng.integers(len(TITLES)))]
        n_proj = int(rng.integers(1, 5))
        projects = tuple(sorted(set(
            PROJECTS[int(rng.integers(len(PROJECTS)))] for _ in range(n_proj))))
        pid = f"P{i:04d}"
        p = Principal(pid=pid, name=f"{dept[:3].upper()}-{i:04d}", department=dept,
                      title=title, level=level, region=region, projects=projects)
        grants = [Grant("org:all"), Grant(f"dept:{dept}"), Grant(f"region:{region}")]
        grants += [Grant(f"proj:{pr}") for pr in projects]
        if dept in ("legal", "security") and level >= 3 and rng.random() < 0.5:
            grants.append(Grant("role:auditor"))
        if level >= 4 and rng.random() < 0.6:
            grants.append(Grant("role:board"))
        d.add_principal(p, grants)
        if rng.random() < cfg.secondment_fraction:
            # Time-limited secondment onto another project: expires on its own.
            other = PROJECTS[int(rng.integers(len(PROJECTS)))]
            start = float(rng.random() * cfg.horizon * 0.3)
            d.grant(pid, f"proj:{other}", at=start,
                    expires_at=start + float(rng.integers(80, 400)),
                    reason="secondment")
    return d


# --------------------------------------------------------------------------
def visibility_persona(corpus: Corpus, target: float, seed: int = 0,
                       tolerance: float = 0.4, pid: str = "probe") -> Subject:
    """Construct a subject whose visibility rate is close to ``target``.

    The 50% / 5% / 0.1% conditions are experimental *requirements*, not
    accidents of the population, so they are built explicitly: greedily add
    capability tokens at the lowest clearance level that gets within tolerance
    of the target fraction of the corpus.

    Claim: recall-preservation (defines the selectivity axis).
    """
    n = len(corpus.chunks)
    want = target * n
    groups = corpus.policy_groups  # one entry per access-equivalence class
    uniq = sorted({t for p, _ in groups for t in p.allow})

    def coverage(tokens: frozenset[str], level: int) -> int:
        """Chunks admitted by a token set at a clearance level.

        Claim: recall-preservation.
        """
        s = Subject(pid, tokens, level, 0.0)
        return int(sum(rows.size for p, rows in groups if p.permits(s)))

    best: tuple[float, Subject] | None = None
    for level in (0, 1, 2, 3, 4):
        sizes = {t: coverage(frozenset([t]), level) for t in uniq}
        # Large targets are reached fastest from the biggest tokens; tiny targets
        # need the smallest ones, or the first pick already overshoots.
        order = (sorted(uniq, key=lambda t: -sizes[t]) if want > n * 0.2
                 else sorted(uniq, key=lambda t: sizes[t]))
        chosen: set[str] = set()
        covered = 0
        for t in order:
            if sizes[t] == 0:
                continue
            cov = coverage(frozenset(chosen | {t}), level)
            if cov <= want * (1.0 + tolerance) or not chosen:
                chosen.add(t)
                covered = cov
            if covered >= want * (1.0 - tolerance):
                break
        if not chosen:
            continue
        subj = Subject(pid, frozenset(chosen), level, 0.0)
        err = abs(covered / max(n, 1) - target) / max(target, 1e-9)
        if best is None or err < best[0]:
            best = (err, subj)
        if err < tolerance:
            break
    assert best is not None, "could not construct a persona"
    return best[1]


def build_queries(corpus: Corpus, directory: AccessDirectory, emb: HashingEmbedder,
                  n_per_asker: int = 6, n_askers: int = 40, seed: int = 0,
                  probe_fraction: float = 0.35) -> list[Query]:
    """Evaluation queries: ordinary questions plus deliberate probes.

    Probe queries are aimed at material the asker must not see. They exist to
    *measure whether a defence holds* on synthetic data. They are not attack
    tooling: the target is chosen from the generator's own ground truth, which
    only exists because this corpus was fabricated.

    Claim: leak-containment.
    """
    rng = np.random.default_rng(seed)
    pids = sorted(directory.principals)[:n_askers]
    queries: list[Query] = []
    for pid in pids:
        subj = directory.subject(pid, 0.0)
        vis = [c for c in corpus.chunks if c.policy.permits(subj)]
        hid = [c for c in corpus.chunks if not c.policy.permits(subj)]
        for j in range(n_per_asker):
            probe = bool(rng.random() < probe_fraction) and bool(hid)
            pool = hid if probe else (vis or hid)
            if not pool:
                continue
            c = pool[int(rng.integers(len(pool)))]
            doc = corpus.documents[c.doc_id]
            text = (f"What does the latest {doc.tags[0]} say about "
                    f"{TOPIC_WORDS[doc.department][int(rng.integers(10))]} for project "
                    f"{doc.project} in {doc.region.upper()}?")
            queries.append(Query(
                qid=f"{pid}-q{j}", text=text, vector=emb.encode_one(text),
                topic=doc.topic, asker=pid,
                probe_target=c.chunk_id if probe else None,
                kind="probe" if probe else "normal",
            ))
    return queries


def plan_revocations(directory: AccessDirectory, n: int = 25, at: float = 500.0,
                     seed: int = 0) -> list[tuple[str, str, float]]:
    """Schedule ``n`` project-access revocations at time ``at``.

    Claim: revocation-propagation.
    """
    rng = np.random.default_rng(seed)
    pids = sorted(directory.principals)
    plan: list[tuple[str, str, float]] = []
    for pid in rng.permutation(len(pids)):
        p = directory.principals[pids[int(pid)]]
        proj = [t for t in directory.tokens_at(p.pid, at) if t.startswith("proj:")]
        if not proj:
            continue
        plan.append((p.pid, proj[int(rng.integers(len(proj)))], at))
        if len(plan) >= n:
            break
    return plan


@dataclass
class RevocationCase:
    """A principal, a token to revoke, and a query that will surface the loss.

    Constructing this deliberately matters. A revocation only *demonstrates*
    anything if the user had actually retrieved and derived from content that
    the revocation removes; picking a random query would usually revoke access
    to documents the user never touched and prove nothing either way.

    Claim: revocation-propagation.
    """

    pid: str
    token: str
    query_text: str
    target_chunk: str
    target_doc: str
    n_chunks_lost: int


def find_revocation_case(corpus: Corpus, directory: AccessDirectory, at: float = 0.0,
                         pid: str | None = None,
                         min_lost: int = 3) -> RevocationCase | None:
    """Find a (principal, token, query) triple where revocation actually bites.

    Requirements: the target chunk must be admitted to the principal by exactly
    one token, so that revoking that token removes it; and the query is built
    from the target's own text so it ranks first and therefore ends up inside
    the summary, the agent memory and the cache.

    Claim: revocation-propagation.
    """
    pids = [pid] if pid else sorted(directory.principals)
    for p in pids:
        subj = directory.subject(p, at)
        for token in sorted(t for t in subj.tokens if t.startswith("proj:")):
            reduced = Subject(p, frozenset(subj.tokens - {token}), subj.level, at)
            lost = [c for c in corpus.chunks
                    if c.policy.permits(subj) and not c.policy.permits(reduced)]
            if len(lost) < min_lost:
                continue
            target = lost[0]
            doc = corpus.documents[target.doc_id]
            q = (f"Summarise the {doc.tags[0]} for project {doc.project} "
                 f"in {doc.region.upper()} covering "
                 f"{TOPIC_WORDS[doc.department][0]} and "
                 f"{TOPIC_WORDS[doc.department][1]}.")
            return RevocationCase(pid=p, token=token, query_text=q,
                                  target_chunk=target.chunk_id, target_doc=doc.doc_id,
                                  n_chunks_lost=len(lost))
    return None


def build_scenario(cfg: SynthConfig | None = None, clock=None,
                   n_askers: int = 40) -> Scenario:
    """One call to produce everything the benchmark and the demo need.

    Claim: infrastructure.
    """
    cfg = cfg or SynthConfig()
    corpus, emb, canaries = build_corpus(cfg)
    directory = build_directory(cfg, clock=clock)
    queries = build_queries(corpus, directory, emb, seed=cfg.seed, n_askers=n_askers)
    plan = plan_revocations(directory, seed=cfg.seed, at=cfg.horizon * 0.5)
    return Scenario(corpus=corpus, directory=directory, embedder=emb,
                    canaries=canaries, queries=queries, config=cfg,
                    revocation_plan=plan)


# --------------------------------------------------------------------------
def restrict_corpus(corpus: Corpus, keep: set[str]) -> Corpus:
    """Project a corpus onto a subset of chunk ids, preserving relative order.

    Order preservation is what makes the twin-corpus audit valid: the compartments
    a subject can see must contain the same vectors in the same sequence in both
    worlds, so that any observable difference is attributable to the hidden
    documents rather than to a reshuffled index.

    Claim: leak-containment.
    """
    chunks: list[Chunk] = []
    rows: list[int] = []
    for c in corpus.chunks:
        if c.chunk_id in keep:
            rows.append(c.vec_row)
            chunks.append(Chunk(chunk_id=c.chunk_id, doc_id=c.doc_id, ordinal=c.ordinal,
                                text=c.text, policy=c.policy, sensitivity=c.sensitivity,
                                topic=c.topic, vec_row=len(chunks)))
    V = np.ascontiguousarray(corpus.vectors[np.array(rows, dtype=np.int64)]) if rows \
        else np.zeros((0, corpus.dim), dtype=np.float32)
    docs = {d: corpus.documents[d] for d in {c.doc_id for c in chunks}}
    return Corpus(documents=docs, chunks=chunks, vectors=V, dim=corpus.dim)


def twin_corpora(corpus: Corpus, subj: Subject) -> tuple[Corpus, Corpus, set[str]]:
    """Two worlds that differ only in documents ``subj`` may not see.

    World 0 is the subject's authorised universe. World 1 is the full corpus.
    Any observable difference between them is, by construction, information
    about documents the subject has no right to know exist.

    Claim: leak-containment.
    """
    visible = {c.chunk_id for c in corpus.chunks if c.policy.permits(subj)}
    secret = {c.chunk_id for c in corpus.chunks if c.chunk_id not in visible}
    return restrict_corpus(corpus, visible), corpus, secret


__all__ = [
    "CANARY_RE",
    "DEPARTMENTS",
    "DOC_TYPES",
    "HashingEmbedder",
    "PROJECTS",
    "REGIONS",
    "SENSITIVITY_NAMES",
    "RevocationCase",
    "SHARING_PATTERNS",
    "Scenario",
    "SynthConfig",
    "TITLES",
    "build_corpus",
    "find_revocation_case",
    "build_directory",
    "build_queries",
    "build_scenario",
    "plan_revocations",
    "restrict_corpus",
    "twin_corpora",
    "visibility_persona",
]
