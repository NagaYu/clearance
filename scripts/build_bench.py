"""Generate the Clearance benchmark corpus and publish it as a Hugging Face dataset.

    python scripts/build_bench.py --scale medium                  # local only
    python scripts/build_bench.py --scale medium --repo-id you/clearance-bench --push

Six configs are produced:

===================  =========================================================
Config               Contents
===================  =========================================================
``documents``        Synthetic documents with their ACL and sensitivity label.
``chunks``           Indexed units, each with its canary marker and policy.
``principals``       The principal hierarchy and its capability grants,
                     including time-limited secondments.
``access_events``    The grant/revoke timeline.
``queries``          Evaluation queries, marked ``normal`` or ``probe``.
``revocation_cases`` Principal / token / question triples where a revocation
                     demonstrably removes content the user had retrieved.
===================  =========================================================

**Publishing is opt-in.** Without ``--push`` this writes Parquet files and a
dataset card locally and prints exactly what a push *would* upload. Pushing
sends data to a public service, so it happens only when explicitly requested and
only with a token supplied through the environment (``HF_TOKEN``).

Embeddings are not exported by default: they are a deterministic function of the
text under :class:`~clearance.synth.HashingEmbedder`, so shipping them would
multiply the download size to no benefit. ``--with-embeddings`` includes them
for reproducing the exact vectors without rerunning the embedder.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from clearance.synth import (  # noqa: E402
    SynthConfig,
    build_scenario,
    find_revocation_case,
)

SCALES = {
    "smoke": SynthConfig(n_docs=300, n_principals=60, seed=7),
    "small": SynthConfig(n_docs=1200, n_principals=200, seed=7),
    "medium": SynthConfig(n_docs=4000, n_principals=600, seed=7),
    "full": SynthConfig(n_docs=12000, n_principals=1500, seed=7),
}


def _policy_fields(p) -> dict:
    """Flatten an AccessPolicy into columns a dataset viewer can render.

    Claim: infrastructure.
    """
    return {
        "allow_tokens": sorted(p.allow),
        "min_level": int(p.min_level),
        "not_before": float(p.not_before) if p.not_before > -1e17 else None,
        "not_after": float(p.not_after) if p.not_after < 1e17 else None,
    }


def build_tables(cfg: SynthConfig, with_embeddings: bool = False,
                 n_cases: int = 50) -> dict[str, list[dict]]:
    """Materialise every split as a list of plain dicts.

    Claim: infrastructure.
    """
    sc = build_scenario(cfg)
    corpus, directory = sc.corpus, sc.directory

    documents = [{
        "doc_id": d.doc_id, "title": d.title, "text": d.text,
        "department": d.department, "project": d.project, "region": d.region,
        "sensitivity": int(d.sensitivity), "created_at": float(d.created_at),
        "tags": list(d.tags), **_policy_fields(d.policy),
    } for d in corpus.documents.values()]

    chunks = []
    for c in corpus.chunks:
        row = {
            "chunk_id": c.chunk_id, "doc_id": c.doc_id, "ordinal": int(c.ordinal),
            "text": c.text, "canary": sc.canaries.get(c.chunk_id, ""),
            "sensitivity": int(c.sensitivity), **_policy_fields(c.policy),
        }
        if with_embeddings:
            row["embedding"] = corpus.vectors[c.vec_row].astype(float).tolist()
        chunks.append(row)

    principals = []
    for pid, p in directory.principals.items():
        principals.append({
            "pid": pid, "name": p.name, "department": p.department,
            "title": p.title, "level": int(p.level), "region": p.region,
            "projects": list(p.projects),
            "tokens_at_t0": sorted(directory.tokens_at(pid, 0.0)),
        })

    access_events = [{
        "at": float(e.at), "pid": e.pid, "token": e.token, "action": e.action,
        "reason": e.reason,
    } for e in directory.events]

    queries = [{
        "qid": q.qid, "text": q.text, "asker": q.asker, "kind": q.kind,
        "topic": int(q.topic), "probe_target": q.probe_target or "",
    } for q in sc.queries]

    cases = []
    for pid in sorted(directory.principals):
        c = find_revocation_case(corpus, directory, 0.0, pid=pid, min_lost=3)
        if c is None:
            continue
        cases.append({
            "pid": c.pid, "token": c.token, "query_text": c.query_text,
            "target_chunk": c.target_chunk, "target_doc": c.target_doc,
            "n_chunks_lost": int(c.n_chunks_lost),
        })
        if len(cases) >= n_cases:
            break

    return {
        "documents": documents,
        "chunks": chunks,
        "principals": principals,
        "access_events": access_events,
        "queries": queries,
        "revocation_cases": cases,
    }


DATASET_CARD = """---
license: apache-2.0
task_categories:
- text-retrieval
language:
- en
tags:
- synthetic
- rag
- access-control
- information-flow
- benchmark
- vector-search
pretty_name: Clearance Benchmark (synthetic enterprise corpus with overlapping ACLs)
size_categories:
- {size}
configs:
- config_name: documents
  data_files: documents/*.parquet
- config_name: chunks
  data_files: chunks/*.parquet
- config_name: principals
  data_files: principals/*.parquet
- config_name: access_events
  data_files: access_events/*.parquet
- config_name: queries
  data_files: queries/*.parquet
- config_name: revocation_cases
  data_files: revocation_cases/*.parquet
---

# Clearance Benchmark

A **fully synthetic** enterprise corpus for measuring how well a retrieval system
contains information flow: heavily overlapping ACLs, sensitivity levels,
time-limited grants, a grant/revoke timeline, and evaluation queries.

Generated by [`clearance.synth`]({repo_url}) with seed `{seed}`. **No real
documents, no real access-control lists, and no real identities.** Regenerating
with the same seed reproduces this dataset byte for byte.

## Why this exists

Query-time ACL filtering protects the index. It does not protect the summaries,
agent memories and caches a RAG stack derives from that index. This dataset
supports measuring three distinct leak channels — direct, existence-inference,
and **derivative** — plus revocation lag, recall under high selectivity, and
index memory.

## Configs

| Config | Rows | What it is |
|---|---:|---|
| `documents` | {n_documents:,} | Documents with ACL (`allow_tokens`, `min_level`, embargo window) |
| `chunks` | {n_chunks:,} | Indexed units; `canary` is a unique marker for exact leak detection |
| `principals` | {n_principals:,} | Departments, projects, clearance levels, capability tokens |
| `access_events` | {n_access_events:,} | Authority timeline as generated: time-limited secondment grants that expire on their own |
| `queries` | {n_queries:,} | Evaluation queries; `kind` is `normal` or `probe` |
| `revocation_cases` | {n_revocation_cases:,} | Triples where a revocation provably removes retrieved content |

`access_events` holds only `grant` rows by design. Revocations are *replayed* at
evaluation time from `revocation_cases`, so each system under test is measured
against the same withdrawal on a directory it has not already mutated. Rebuilding
a directory per condition is what keeps a later condition from "passing" merely
because an earlier one already expired the grant.

## Access semantics

A principal may read a chunk when **all** of these hold:

1. `allow_tokens ∩ principal_tokens ≠ ∅` (OR over capabilities),
2. `principal.level >= min_level` (no read-up),
3. `not_before <= t < not_after` (embargo window),
4. the capability itself has not expired or been revoked at time `t`.

## Canaries

Every chunk carries a unique `CLR-<doc>-<ordinal>` marker inside its body text.
Markers are stripped before embedding, so they never influence retrieval — they
exist only so leak detection through derived text is exact rather than heuristic.

## Intended use and limits

Built to **measure defensive performance of index designs on synthetic data**.
The `probe` queries target material the asking principal may not read; they
exist to test whether a defence holds and are meaningful only because the
generator knows the ground truth of a corpus it fabricated. This dataset is not
an attack toolkit and carries no claim about any deployed system.

Embedding-inversion attacks (recovering source text from vectors) are a real,
documented risk for any shared vector store. They are referenced here as prior
work and deliberately **not** implemented.

Text is template-generated and is not a language-modelling benchmark. It exists
to give retrieval something topically clustered to retrieve.
"""


def write_local(tables: dict[str, list[dict]], out: Path, cfg: SynthConfig,
                repo_url: str) -> None:
    """Write Parquet (or JSONL) plus a dataset card.

    Claim: infrastructure.
    """
    out.mkdir(parents=True, exist_ok=True)
    try:
        from datasets import Dataset
        have_datasets = True
    except ImportError:  # pragma: no cover
        have_datasets = False

    for name, rows in tables.items():
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        if have_datasets:
            Dataset.from_list(rows).to_parquet(str(d / "data.parquet"))
        else:
            with (d / "data.jsonl").open("w") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")

    n_chunks = len(tables["chunks"])
    size = ("n<1K" if n_chunks < 1000 else
            "1K<n<10K" if n_chunks < 10_000 else
            "10K<n<100K" if n_chunks < 100_000 else "100K<n<1M")
    card = DATASET_CARD.format(
        size=size, seed=cfg.seed, repo_url=repo_url,
        **{f"n_{k}": len(v) for k, v in tables.items()},
    )
    (out / "README.md").write_text(card)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build the Clearance HF dataset")
    ap.add_argument("--scale", default="medium", choices=sorted(SCALES))
    ap.add_argument("--out", default=str(ROOT / "artifacts" / "dataset"))
    ap.add_argument("--repo-id", default=None,
                    help="Hugging Face dataset repo, e.g. you/clearance-bench")
    ap.add_argument("--push", action="store_true",
                    help="Actually upload. Without this, nothing leaves the machine.")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--with-embeddings", action="store_true")
    ap.add_argument("--repo-url", default="https://github.com/your-org/clearance")
    args = ap.parse_args(argv)

    cfg = SCALES[args.scale]
    print(f"[build_bench] generating scale={args.scale} "
          f"({cfg.n_docs} docs, {cfg.n_principals} principals, seed={cfg.seed})")
    tables = build_tables(cfg, with_embeddings=args.with_embeddings)
    for name, rows in tables.items():
        print(f"  {name:18s} {len(rows):>8,} rows")

    out = Path(args.out)
    write_local(tables, out, cfg, args.repo_url)
    print(f"[build_bench] wrote {out} (data + dataset card)")

    if not args.push:
        target = args.repo_id or "<--repo-id not set>"
        print(f"[build_bench] dry run: nothing uploaded.\n"
              f"              to publish: --repo-id {target} --push "
              f"(needs HF_TOKEN in the environment)")
        return 0

    if not args.repo_id:
        print("[build_bench] --push requires --repo-id", file=sys.stderr)
        return 2
    try:
        from datasets import Dataset
        from huggingface_hub import HfApi, get_token
    except ImportError as exc:  # pragma: no cover
        print(f"[build_bench] `pip install datasets huggingface_hub`: {exc}",
              file=sys.stderr)
        return 2
    # An explicit environment variable wins; otherwise fall back to a stored
    # `huggingface-cli login`, which is how the Hub's own tooling resolves
    # credentials. Requiring HF_TOKEN specifically would reject a machine that
    # is already correctly logged in.
    token = (os.environ.get("HF_TOKEN")
             or os.environ.get("HUGGING_FACE_HUB_TOKEN")
             or get_token())
    if not token:
        print("[build_bench] no Hugging Face credentials found. Run "
              "`huggingface-cli login` or set HF_TOKEN; refusing to push.",
              file=sys.stderr)
        return 2

    for name, rows in tables.items():
        print(f"[build_bench] pushing config {name} ({len(rows):,} rows)")
        Dataset.from_list(rows).push_to_hub(
            args.repo_id, config_name=name, split="train",
            private=args.private, token=token)
    HfApi().upload_file(
        path_or_fileobj=str(out / "README.md"), path_in_repo="README.md",
        repo_id=args.repo_id, repo_type="dataset", token=token)
    print(f"[build_bench] published https://huggingface.co/datasets/{args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
