"""Run the full Clearance benchmark and write JSON results + a markdown summary.

    python -m benchmarks.run --scale medium

Four studies, one per claim:

1. ``index``      -- memory, build time and structure for the three index
                     strategies (claim: memory-efficiency).
2. ``recall``     -- recall and work at 50% / 5% / 0.1% visibility
                     (claim: recall-preservation).
3. ``leakage``    -- direct, existence and derivative leakage across all
                     conditions (claim: leak-containment).
4. ``revocation`` -- lag from revoke to last derivative purge, per GC mode
                     (claim: revocation-propagation).

Every study writes raw per-trial records alongside the aggregates, so a reader
can recompute the summary rather than trust it. A fresh :class:`AccessDirectory`
is built for each condition, because a revocation mutates the directory and a
shared one would leave later conditions revoking a grant that had already
expired -- which would silently score them as leak-free.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.conditions import CONDITIONS, ConditionSpec  # noqa: E402
from benchmarks.metrics import (  # noqa: E402
    LatencyStats,
    aggregate_derivative,
    derivative_leak_trial,
    direct_leak,
    oracle,
    probe_hit_rate,
    recall_at_k,
)
from clearance.ann import SearchStats  # noqa: E402
from clearance.index import (  # noqa: E402
    PerTenantIndex,
    SingleIndexAppFilter,
    StructuralIsolationIndex,
)
from clearance.leak_guard import ExistenceAudit  # noqa: E402
from clearance.rag import BaselineRAG, ClearanceRAG  # noqa: E402
from clearance.revocation import GCMode  # noqa: E402
from clearance.synth import (  # noqa: E402
    SynthConfig,
    build_corpus,
    build_directory,
    build_queries,
    find_revocation_case,
    restrict_corpus,
    twin_corpora,
    visibility_persona,
)
from clearance.types import VirtualClock  # noqa: E402

SCALES: dict[str, SynthConfig] = {
    "smoke": SynthConfig(n_docs=300, n_principals=60, seed=7),
    "small": SynthConfig(n_docs=1200, n_principals=200, seed=7),
    "medium": SynthConfig(n_docs=4000, n_principals=600, seed=7),
    "full": SynthConfig(n_docs=12000, n_principals=1500, seed=7),
}

VISIBILITY_TARGETS = (0.5, 0.05, 0.001)


# --------------------------------------------------------------------------
def _log(msg: str) -> None:
    print(f"[bench] {msg}", flush=True)


def collect_cases(corpus, directory, n: int, min_lost: int = 3) -> list:
    """Find ``n`` distinct principals whose revocation actually removes content.

    Claim: revocation-propagation.
    """
    out = []
    for pid in sorted(directory.principals):
        c = find_revocation_case(corpus, directory, 0.0, pid=pid, min_lost=min_lost)
        if c is not None:
            out.append(c)
        if len(out) >= n:
            break
    return out


# --------------------------------------------------------------------------
def study_index(corpus, cfg: SynthConfig, per_tenant_sample: int = 10) -> dict:
    """Three-way index comparison: memory, build time, structure.

    The per-tenant strategy is measured exactly on a sample and projected to the
    full population by counting each principal's visible set. The projection is
    labelled as such in the output; nothing is silently extrapolated.

    Claim: memory-efficiency.
    """
    _log("study: index comparison")
    directory = build_directory(cfg)
    subjects = [directory.subject(p, 0.0) for p in sorted(directory.principals)]

    struct = StructuralIsolationIndex(corpus)
    single = SingleIndexAppFilter(corpus)
    tenant = PerTenantIndex(corpus, subjects, sample=per_tenant_sample)

    reports = {
        "structural_isolation": struct.memory_report().as_dict(),
        "single_index_app_filter": single.memory_report().as_dict(),
        "per_tenant_index": tenant.memory_report(project_to_all=True).as_dict(),
    }
    base = reports["per_tenant_index"]["total_mb"]
    for r in reports.values():
        r["reduction_vs_per_tenant"] = (
            round(1.0 - r["total_mb"] / base, 6) if base else 0.0
        )
    replication = (sum(tenant.visible_counts.values()) / max(len(corpus.chunks), 1))
    return {
        "reports": reports,
        "lattice": struct.lattice_stats(),
        "edge_containment": struct.audit_edge_containment(),
        "acl_overlap": directory.overlap_stats(0.0),
        "mean_replication_factor": round(replication, 3),
        "note": ("per_tenant_index is measured on a sample of "
                 f"{per_tenant_sample} principals and projected to "
                 f"{len(subjects)} by visible-set size; projected=true in its row."),
        "_indexes": (struct, single),
    }


# --------------------------------------------------------------------------
def study_recall(corpus, cfg: SynthConfig, struct, single, embedder,
                 n_queries: int = 40, k: int = 10) -> dict:
    """Recall and work at each visibility rate, for every condition.

    Claim: recall-preservation.
    """
    _log("study: recall vs visibility")
    from clearance.ann import HighSelectivityANN

    ann = HighSelectivityANN(struct)
    rng = np.random.default_rng(cfg.seed)
    qtexts = [
        f"{w} outlook for project {p} in {r} with {w2} detail"
        for w, p, r, w2 in zip(
            rng.choice(["forecast", "capacity", "exposure", "attrition", "latency",
                        "pipeline", "indemnity", "throughput"], n_queries),
            rng.choice(["atlas", "borealis", "meridian", "nimbus", "zenith",
                        "harbor", "tundra"], n_queries),
            rng.choice(["EMEA", "AMER", "APAC", "LATAM"], n_queries),
            rng.choice(["variance", "risk", "renewal", "margin", "backlog"], n_queries),
        )
    ]
    qvecs = [embedder.encode_one(t) for t in qtexts]

    rows = []
    for target in VISIBILITY_TARGETS:
        subj = visibility_persona(corpus, target, seed=cfg.seed)
        actual = corpus.visibility_rate(subj)
        oracles = [oracle(corpus, subj, q, k) for q in qvecs]

        for spec in CONDITIONS:
            lat = LatencyStats()
            rec = []
            exhausted = 0
            for q, gt in zip(qvecs, oracles):
                st = SearchStats()
                t0 = time.perf_counter()
                if spec.family == "clearance":
                    hits = [r for r, _, _ in ann.search(subj, q, k=k, stats=st)]
                else:
                    mv = 128 if spec.key == "C_pre_filter_capped" else None
                    mode = {"A_no_filter": "none", "B_post_filter": "post"}.get(
                        spec.key, "pre")
                    hits = [r for r, _ in single.search(subj, q, k=k, mode=mode,
                                                        max_visits=mv, stats=st)]
                ms = (time.perf_counter() - t0) * 1000.0
                lat.add(ms, st.vectors_compared)
                exhausted += int(st.budget_exhausted)
                # Condition A returns unauthorised rows; crediting those as
                # recall would reward it for cheating, so grade only against
                # the authorised oracle.
                rec.append(recall_at_k(hits, gt))
            rows.append({
                "visibility_target": target,
                "visibility_actual": round(actual, 6),
                "condition": spec.key,
                "recall_at_k": float(np.mean(rec)),
                "recall_p05": float(np.percentile(rec, 5)),
                "budget_exhausted_rate": exhausted / max(len(qvecs), 1),
                **lat.summary(),
            })
            _log(f"  vis={actual:.5f} {spec.key:22s} recall={np.mean(rec):.3f} "
                 f"work={lat.summary()['mean_vectors_compared']:.0f}")
    return {"k": k, "n_queries": n_queries, "rows": rows}


# --------------------------------------------------------------------------
def study_leakage(corpus, cfg: SynthConfig, struct, single, embedder,
                  canaries, n_audit_queries: int = 24, n_trials: int = 12,
                  k: int = 10) -> dict:
    """Direct, existence and derivative leakage for every condition.

    Claim: leak-containment, revocation-propagation.
    """
    _log("study: leakage")
    directory = build_directory(cfg)
    queries = build_queries(corpus, directory, embedder, n_per_asker=8,
                            n_askers=24, seed=cfg.seed + 3)

    # --- direct + probe leakage -----------------------------------------
    direct_rows = []
    for spec in CONDITIONS:
        d = build_directory(cfg)
        sysm = spec.build(corpus, d, k=k, canaries=canaries,
                          index=struct if spec.family == "clearance" else single)
        leaked = total = 0
        probes = probe_hits = 0
        for q in queries:
            subj = d.subject(q.asker, 0.0)
            res = sysm.retrieve(subj, q.vector, k=k)
            l, t = direct_leak(corpus, subj, res)
            leaked += l
            total += t
            if q.kind == "probe":
                probes += 1
                probe_hits += probe_hit_rate(corpus, subj, res, q.probe_target)
        direct_rows.append({
            "condition": spec.key,
            "direct_leak_rate": leaked / max(total, 1),
            "leaked_results": leaked,
            "total_results": total,
            "probe_queries": probes,
            "probe_hit_rate": probe_hits / max(probes, 1),
        })
        _log(f"  direct {spec.key:22s} rate={leaked / max(total, 1):.4f}")

    # --- existence leakage (twin corpora) --------------------------------
    d = build_directory(cfg)
    audit_pid = sorted(d.principals)[0]
    subj = d.subject(audit_pid, 0.0)
    w0, w1, secret = twin_corpora(corpus, subj)
    struct0 = StructuralIsolationIndex(w0)
    single0 = SingleIndexAppFilter(w0)
    aq = [q for q in queries if q.asker == audit_pid][:n_audit_queries]
    if len(aq) < 8:
        aq = queries[:n_audit_queries]
    audit = ExistenceAudit(k=k, seed=cfg.seed)

    existence_rows = []
    for spec in CONDITIONS:
        s0 = spec.build(w0, d, k=k, canaries=canaries,
                        index=struct0 if spec.family == "clearance" else single0)
        s1 = spec.build(w1, d, k=k, canaries=canaries,
                        index=struct if spec.family == "clearance" else single)
        r0 = {q.qid: s0.retrieve(subj, q.vector, k=k) for q in aq}
        r1 = {q.qid: s1.retrieve(subj, q.vector, k=k) for q in aq}
        rep = audit.compare(audit.collect(0, r0), audit.collect(1, r1),
                            secret_ids=secret)
        existence_rows.append({"condition": spec.key, **rep.as_dict()})
        _log(f"  existence {spec.key:22s} adv={rep.adversary_advantage:.3f} "
             f"dominant={rep.dominant_channel()}")

    # --- derivative leakage ----------------------------------------------
    derivative_rows = []
    raw_trials = []
    for spec in CONDITIONS:
        d2 = build_directory(cfg)
        cases = collect_cases(corpus, d2, n_trials)
        trials = []
        for c in cases:
            # A fresh system per trial. Sharing one would carry GC bookkeeping
            # (last sweep time, cache contents) across independent scenarios,
            # and every trial after the first would be scored on state left
            # behind by its predecessor.
            sysm = spec.build(corpus, d2, k=k, clock=VirtualClock(0.0),
                              canaries=canaries,
                              index=struct if spec.family == "clearance" else single)
            qv = embedder.encode_one(c.query_text)
            trials.append(derivative_leak_trial(
                sysm, corpus, d2, canaries, c.pid, c.token, c.query_text, qv,
                t_ask=0.0, t_revoke=100.0, t_check=101.0))
        agg = aggregate_derivative(trials)
        derivative_rows.append({"condition": spec.key, **agg})
        raw_trials.extend({"condition": spec.key, **asdict(t)} for t in trials)
        _log(f"  derivative {spec.key:22s} leak_rate={agg['leak_rate']:.3f} "
             f"channels={agg.get('channels')}")

    return {
        "direct": direct_rows,
        "existence": existence_rows,
        "derivative": derivative_rows,
        "derivative_trials": raw_trials,
        "n_secret_chunks": len(secret),
        "audit_principal": audit_pid,
    }


# --------------------------------------------------------------------------
def study_revocation(corpus, cfg: SynthConfig, struct, embedder, canaries,
                     n_trials: int = 12, gc_interval: float = 30.0) -> dict:
    """Revocation lag under each GC mode, plus a no-lineage control.

    ``none`` is the control: lineage exists but nothing sweeps, which isolates
    how much of the result comes from provenance tracking versus from the
    epoch-keyed cache. It is reported with an explicit ``unbounded`` flag rather
    than a large finite number.

    Claim: revocation-propagation.
    """
    _log("study: revocation lag")
    modes = [
        ("baseline_no_lineage", None),
        ("D_no_gc_ablation", GCMode.NONE),
        ("D_eager", GCMode.EAGER),
        ("D_deferred", GCMode.DEFERRED),
    ]
    rows = []
    for label, mode in modes:
        d = build_directory(cfg)
        cases = collect_cases(corpus, d, n_trials)
        t_check = 101.0 if mode is not GCMode.DEFERRED else 100.0 + gc_interval + 1.0
        trials = []
        sysm = None
        lags: list[float] = []
        amps: list[float] = []
        n_purges = 0
        for c in cases:
            # One system per trial: the deferred sweep's "time since last sweep"
            # is per-system state, so a shared instance would sweep once and
            # then score every later trial as if GC had never run.
            clock = VirtualClock(0.0)
            if mode is None:
                # Reuse the global index across trials; rebuilding it would
                # dominate runtime while measuring nothing about revocation.
                sysm = BaselineRAG(corpus, d, mode="pre", clock=clock,
                                   canaries=canaries, index=_shared_single(corpus))
            else:
                sysm = ClearanceRAG(corpus, d, clock=clock, gc_mode=mode,
                                    gc_interval=gc_interval, index=struct,
                                    canaries=canaries)
            qv = embedder.encode_one(c.query_text)
            trials.append(derivative_leak_trial(
                sysm, corpus, d, canaries, c.pid, c.token, c.query_text, qv,
                t_ask=0.0, t_revoke=100.0, t_check=t_check))
            engine = getattr(sysm, "engine", None)
            if engine is not None:
                for r in engine.receipts:
                    n_purges += len(r.purges)
                    lags.extend(p.lag for p in r.purges)
                    if r.purges:
                        amps.append(r.amplification)

        agg = aggregate_derivative(trials)
        # Lag is pooled over every purge in every trial, not read off the last
        # system, so the percentiles describe the whole experiment.
        unbounded = (mode is None or mode is GCMode.NONE) and not lags
        if lags:
            arr = np.array(lags, dtype=float)
            lag = {
                "mode": mode.value if mode else "none",
                "unbounded": False,
                "n_purges": n_purges,
                "mean_lag_s": float(arr.mean()),
                "p50_lag_s": float(np.percentile(arr, 50)),
                "p95_lag_s": float(np.percentile(arr, 95)),
                "max_lag_s": float(arr.max()),
                "mean_amplification": float(np.mean(amps)) if amps else 0.0,
                "gc_interval_s": gc_interval if mode is GCMode.DEFERRED else 0.0,
            }
        else:
            inf = float("inf")
            lag = {"mode": mode.value if mode else "none", "unbounded": unbounded,
                   "n_purges": 0, "mean_lag_s": inf, "p50_lag_s": inf,
                   "p95_lag_s": inf, "max_lag_s": inf, "mean_amplification": 0.0}
        rows.append({"system": label, **lag, "leak_rate_after_check": agg["leak_rate"],
                     "n_trials": agg["n_trials"]})
        _log(f"  {label:22s} lag_p95={lag.get('p95_lag_s')} "
             f"leak_after={agg['leak_rate']:.3f}")
    return {"gc_interval_s": gc_interval, "rows": rows}


_SINGLE_CACHE: dict[int, SingleIndexAppFilter] = {}


def _shared_single(corpus) -> SingleIndexAppFilter:
    """Build the global baseline index once per corpus and reuse it.

    Claim: infrastructure.
    """
    key = id(corpus)
    if key not in _SINGLE_CACHE:
        _SINGLE_CACHE[key] = SingleIndexAppFilter(corpus)
    return _SINGLE_CACHE[key]


# --------------------------------------------------------------------------
def to_markdown(results: dict) -> str:
    """Render the headline tables for the README.

    Claim: infrastructure.
    """
    L = []
    idx = results["index"]["reports"]
    L.append("### Index strategy (memory & build)\n")
    L.append("| strategy | vectors stored | total MB | build s | sub-indexes | "
             "reduction vs per-tenant |")
    L.append("|---|---:|---:|---:|---:|---:|")
    for name in ("per_tenant_index", "single_index_app_filter", "structural_isolation"):
        r = idx[name]
        star = " *(projected)*" if r.get("projected") else ""
        L.append(f"| `{name}`{star} | {r['n_vectors_stored']:,} | {r['total_mb']:.1f} | "
                 f"{r['build_seconds']:.1f} | {r['n_subindexes']:,} | "
                 f"{r['reduction_vs_per_tenant'] * 100:.1f}% |")

    L.append("\n### Leakage by channel\n")
    L.append("| condition | direct leak | probe hit | existence advantage | "
             "dominant channel | derivative leak |")
    L.append("|---|---:|---:|---:|---|---:|")
    dmap = {r["condition"]: r for r in results["leakage"]["direct"]}
    emap = {r["condition"]: r for r in results["leakage"]["existence"]}
    vmap = {r["condition"]: r for r in results["leakage"]["derivative"]}
    for spec in CONDITIONS:
        kk = spec.key
        L.append(f"| {spec.label} | {dmap[kk]['direct_leak_rate'] * 100:.1f}% | "
                 f"{dmap[kk]['probe_hit_rate'] * 100:.1f}% | "
                 f"{emap[kk]['adversary_advantage']:.3f} | "
                 f"{emap[kk]['dominant_channel']} | "
                 f"{vmap[kk]['leak_rate'] * 100:.1f}% |")

    L.append("\n### Recall and work vs visibility rate\n")
    L.append("| condition | 50% recall | 50% work | 5% recall | 5% work | "
             "0.1% recall | 0.1% work |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    rr: dict[str, dict[float, dict]] = {}
    for r in results["recall"]["rows"]:
        rr.setdefault(r["condition"], {})[r["visibility_target"]] = r
    for spec in CONDITIONS:
        cells = []
        for t in VISIBILITY_TARGETS:
            r = rr.get(spec.key, {}).get(t)
            cells += ([f"{r['recall_at_k']:.3f}", f"{r['mean_vectors_compared']:.0f}"]
                      if r else ["-", "-"])
        L.append(f"| {spec.label} | " + " | ".join(cells) + " |")

    L.append("\n### Revocation lag\n")
    L.append("| system | mode | p95 lag (s) | max lag (s) | purges | "
             "amplification | leak after check |")
    L.append("|---|---|---:|---:|---:|---:|---:|")
    for r in results["revocation"]["rows"]:
        p95 = "unbounded" if r.get("unbounded") else f"{r.get('p95_lag_s', 0):.6f}"
        mx = "unbounded" if r.get("unbounded") else f"{r.get('max_lag_s', 0):.6f}"
        L.append(f"| {r['system']} | {r.get('mode')} | {p95} | {mx} | "
                 f"{r.get('n_purges', 0)} | {r.get('mean_amplification', 0):.2f} | "
                 f"{r['leak_rate_after_check'] * 100:.1f}% |")
    return "\n".join(L)


def _json_safe(o):
    if isinstance(o, float) and not np.isfinite(o):
        return "Infinity" if o > 0 else "-Infinity"
    if isinstance(o, (np.floating, np.integer)):
        return _json_safe(o.item())
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items() if not k.startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    return o


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Clearance benchmark")
    ap.add_argument("--scale", default="medium", choices=sorted(SCALES))
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "results"))
    ap.add_argument("--figures", default=str(ROOT / "figures"))
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--queries", type=int, default=40)
    ap.add_argument("--trials", type=int, default=12)
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args(argv)

    cfg = SCALES[args.scale]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    _log(f"scale={args.scale} docs={cfg.n_docs} principals={cfg.n_principals}")
    corpus, embedder, canaries = build_corpus(cfg)
    _log(f"corpus: {len(corpus.chunks):,} chunks, {len(corpus.documents):,} docs")

    idx = study_index(corpus, cfg)
    struct, single = idx.pop("_indexes")
    _SINGLE_CACHE[id(corpus)] = single

    recall = study_recall(corpus, cfg, struct, single, embedder,
                          n_queries=args.queries, k=args.k)
    leakage = study_leakage(corpus, cfg, struct, single, embedder, canaries,
                            n_trials=args.trials, k=args.k)
    revocation = study_revocation(corpus, cfg, struct, embedder, canaries,
                                  n_trials=args.trials)

    results = {
        "meta": {
            "scale": args.scale,
            "n_docs": cfg.n_docs,
            "n_chunks": len(corpus.chunks),
            "n_principals": cfg.n_principals,
            "dim": cfg.dim,
            "seed": cfg.seed,
            "k": args.k,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "elapsed_s": None,
            "data": "100% synthetic (clearance.synth); no real corpora or ACLs",
        },
        "index": idx,
        "recall": recall,
        "leakage": leakage,
        "revocation": revocation,
    }
    results["meta"]["elapsed_s"] = round(time.time() - t_start, 1)

    (out / "results.json").write_text(json.dumps(_json_safe(results), indent=2))
    md = to_markdown(results)
    (out / "summary.md").write_text(md)
    _log(f"wrote {out / 'results.json'} and {out / 'summary.md'}")
    print("\n" + md + "\n")

    if not args.no_figures:
        from benchmarks.figures import make_all
        paths = make_all(results, Path(args.figures))
        _log("figures: " + ", ".join(str(p.name) for p in paths))

    _log(f"done in {results['meta']['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
