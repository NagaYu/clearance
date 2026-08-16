"""Command line interface.

    clearance build    --scale small --out artifacts/
    clearance query    --pid P0000 --text "capacity plan for atlas"
    clearance revoke   --pid P0000 --token proj:atlas
    clearance audit    --pid P0000
    clearance inspect  --lineage
    clearance bench    --scale medium

``query``, ``revoke`` and ``audit`` operate on one in-process scenario, so the
interesting sequence is a single invocation of ``demo``, which asks, revokes,
and asks again -- showing the baseline still serving revoked content while
Clearance has redacted it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .index import SingleIndexAppFilter, StructuralIsolationIndex
from .leak_guard import ExistenceAudit
from .rag import BaselineRAG, ClearanceRAG, canary_leak
from .revocation import GCMode
from .synth import (
    SynthConfig,
    build_scenario,
    find_revocation_case,
    twin_corpora,
    visibility_persona,
)
from .types import VirtualClock

SCALES = {
    "smoke": SynthConfig(n_docs=300, n_principals=60, seed=7),
    "small": SynthConfig(n_docs=1200, n_principals=200, seed=7),
    "medium": SynthConfig(n_docs=4000, n_principals=600, seed=7),
    "full": SynthConfig(n_docs=12000, n_principals=1500, seed=7),
}


def _scenario(scale: str, clock=None):
    """Build a scenario at the named scale.

    Claim: infrastructure.
    """
    return build_scenario(SCALES[scale], clock=clock)


def cmd_build(args) -> int:
    """Generate a corpus and report its access structure.

    Claim: memory-efficiency.
    """
    sc = _scenario(args.scale)
    idx = StructuralIsolationIndex(sc.corpus)
    report = {
        "scale": args.scale,
        "n_docs": len(sc.corpus.documents),
        "n_chunks": len(sc.corpus.chunks),
        "n_principals": len(sc.directory.principals),
        "lattice": idx.lattice_stats(),
        "memory": idx.memory_report().as_dict(),
        "edge_containment": idx.audit_edge_containment(),
        "acl_overlap": sc.directory.overlap_stats(0.0),
    }
    print(json.dumps(report, indent=2))
    if args.out:
        p = Path(args.out)
        p.mkdir(parents=True, exist_ok=True)
        (p / "build_report.json").write_text(json.dumps(report, indent=2))
        print(f"wrote {p / 'build_report.json'}", file=sys.stderr)
    return 0


def cmd_query(args) -> int:
    """Run one query through both pipelines and print both answers.

    Claim: leak-containment.
    """
    sc = _scenario(args.scale)
    qv = sc.embedder.encode_one(args.text)
    single = SingleIndexAppFilter(sc.corpus)
    struct = StructuralIsolationIndex(sc.corpus)
    base = BaselineRAG(sc.corpus, sc.directory, mode="pre", index=single,
                       canaries=sc.canaries)
    cl = ClearanceRAG(sc.corpus, sc.directory, index=struct, canaries=sc.canaries)
    subj = sc.directory.subject(args.pid, 0.0)
    print(f"principal {args.pid}: level={subj.level} tokens={sorted(subj.tokens)}")
    print(f"visibility rate: {sc.corpus.visibility_rate(subj):.4%}\n")
    for name, sysm in (("C pre-filter", base), ("D Clearance", cl)):
        res = sysm.retrieve(subj, qv, k=args.k)
        print(f"--- {name} ---")
        for h in res.hits:
            ch = sc.corpus.chunk(h.chunk_id)
            ok = "ok " if ch.policy.permits(subj) else "LEAK"
            print(f"  [{ok}] {h.chunk_id:12s} {h.score:.4f}  {ch.text[:70]}")
        print()
    return 0


def cmd_demo(args) -> int:
    """Ask, revoke, ask again -- the core demonstration, on the terminal.

    Claim: revocation-propagation.
    """
    clock = VirtualClock(0.0)
    sc = _scenario(args.scale, clock=clock)
    case = find_revocation_case(sc.corpus, sc.directory, 0.0, pid=args.pid)
    if case is None:
        print("no suitable revocation case found at this scale", file=sys.stderr)
        return 1
    print(f"principal : {case.pid}")
    print(f"question  : {case.query_text}")
    print(f"revoking  : {case.token}  ({case.n_chunks_lost} chunks become forbidden)\n")

    qv = sc.embedder.encode_one(case.query_text)
    single = SingleIndexAppFilter(sc.corpus)
    struct = StructuralIsolationIndex(sc.corpus)
    base = BaselineRAG(sc.corpus, sc.directory, mode="pre", clock=VirtualClock(0.0),
                       index=single, canaries=sc.canaries)
    cl = ClearanceRAG(sc.corpus, sc.directory, clock=VirtualClock(0.0), index=struct,
                      gc_mode=GCMode.EAGER, canaries=sc.canaries)

    base.ask(case.pid, case.query_text, qv, at=0.0)
    cl.ask(case.pid, case.query_text, qv, at=0.0)

    before = sc.directory.subject(case.pid, 99.0)
    base.revoke(case.pid, case.token, at=100.0)
    cl.engine.observe(sc.directory.events[-1])
    after = sc.directory.subject(case.pid, 101.0)
    forbidden = {c.chunk_id for c in sc.corpus.chunks
                 if c.policy.permits(before) and not c.policy.permits(after)}
    markers = {sc.canaries[c] for c in forbidden if c in sc.canaries}

    for name, sysm in (("C pre-filter (baseline RAG)", base), ("D Clearance", cl)):
        readout = sysm.derivative_readout(case.pid, 101.0)
        leaked = canary_leak(readout, markers)
        print(f"--- {name}: stored derivatives after revocation ---")
        for kind, text in readout:
            print(f"  [{kind:8s}] {text[:110]}")
        print(f"  >> leaked markers: {leaked or 'none'}\n")
    print(f"revocation lag (Clearance): {cl.engine.lag_summary()}")
    return 0


def cmd_audit(args) -> int:
    """Twin-corpus existence audit for one principal.

    Claim: leak-containment.
    """
    sc = _scenario(args.scale)
    subj = sc.directory.subject(args.pid, 0.0)
    w0, w1, secret = twin_corpora(sc.corpus, subj)
    qs = [q for q in sc.queries if q.asker == args.pid][:args.n] or sc.queries[:args.n]
    audit = ExistenceAudit(k=args.k, seed=0)
    single0, single1 = SingleIndexAppFilter(w0), SingleIndexAppFilter(w1)
    struct0, struct1 = StructuralIsolationIndex(w0), StructuralIsolationIndex(w1)
    out = {}
    for label, s0, s1 in (
        ("C_pre_filter",
         BaselineRAG(w0, sc.directory, mode="pre", index=single0),
         BaselineRAG(w1, sc.directory, mode="pre", index=single1)),
        ("D_clearance",
         ClearanceRAG(w0, sc.directory, index=struct0),
         ClearanceRAG(w1, sc.directory, index=struct1)),
    ):
        r0 = {q.qid: s0.retrieve(subj, q.vector, k=args.k) for q in qs}
        r1 = {q.qid: s1.retrieve(subj, q.vector, k=args.k) for q in qs}
        out[label] = audit.compare(audit.collect(0, r0), audit.collect(1, r1),
                                   secret_ids=secret).as_dict()
    print(json.dumps({"principal": args.pid, "n_secret_chunks": len(secret),
                      "results": out}, indent=2))
    return 0


def cmd_visibility(args) -> int:
    """Report the constructed personas for each visibility target.

    Claim: recall-preservation.
    """
    sc = _scenario(args.scale)
    for t in (0.5, 0.05, 0.001):
        p = visibility_persona(sc.corpus, t, seed=sc.config.seed)
        print(f"target={t:<8} actual={sc.corpus.visibility_rate(p):.5%} "
              f"level={p.level} tokens={sorted(p.tokens)[:5]}")
    return 0


def cmd_bench(args) -> int:
    """Delegate to the benchmark harness.

    Claim: infrastructure.
    """
    root = Path(__file__).resolve().parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from benchmarks.run import main as bench_main
    argv = ["--scale", args.scale]
    if args.no_figures:
        argv.append("--no-figures")
    return bench_main(argv)


def main(argv=None) -> int:
    """Parse arguments and dispatch to a subcommand.

    Claim: infrastructure.
    """
    ap = argparse.ArgumentParser(
        prog="clearance",
        description="Clearance: structural isolation and revocation propagation "
                    "for shared vector indexes (synthetic data only).")
    ap.add_argument("--scale", default="small", choices=sorted(SCALES))
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("build", help="generate a corpus and report its structure")
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_build)

    p = sub.add_parser("query", help="run one query through both pipelines")
    p.add_argument("--pid", default="P0000")
    p.add_argument("--text", required=True)
    p.add_argument("--k", type=int, default=5)
    p.set_defaults(fn=cmd_query)

    p = sub.add_parser("demo", help="ask, revoke, ask again")
    p.add_argument("--pid", default=None)
    p.set_defaults(fn=cmd_demo)

    p = sub.add_parser("audit", help="twin-corpus existence audit")
    p.add_argument("--pid", default="P0000")
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--k", type=int, default=10)
    p.set_defaults(fn=cmd_audit)

    p = sub.add_parser("visibility", help="show the 50%/5%/0.1% personas")
    p.set_defaults(fn=cmd_visibility)

    p = sub.add_parser("bench", help="run the full benchmark")
    p.add_argument("--no-figures", action="store_true")
    p.set_defaults(fn=cmd_bench)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
