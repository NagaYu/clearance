---
title: Clearance
emoji: 🔒
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.22.0
app_file: app.py
pinned: false
license: apache-2.0
tags:
- rag
- retrieval
- access-control
- information-flow
- vector-search
- ann
- hnsw
- security
- synthetic-data
---

# Clearance — a leak checker for RAG access control

### Your ACL filter protects the index. It does not protect the summary you wrote from it yesterday.

Revoke a permission in a RAG system and the vector store stops serving the document immediately. The **summary** of that document keeps being served. So does the **agent's long-term memory** of it, and the **cached answer** built from it — because nothing in the system records that they were made from that document at all.

Clearance checks a RAG stack for exactly this leak, and prototypes the fix. It partitions a shared vector index *structurally* (one graph per access-equivalence class, so out-of-clearance chunks are unreachable by traversal, not filtered after the fact), records span-level lineage for every derivative, and walks that lineage on revocation so a summary built from five chunks loses the revoked fifth instead of leaking all of it. An existence-leak audit (twin corpora + distinguisher) checks that hidden documents are not inferable from scores, counts or latency either.

Measured on the synthetic medium benchmark (4,000 documents / 14,067 chunks / 600 principals): every filtered baseline — post-filter, pre-filter, even a careful strict pre-filter — leaked **91.7%** of revoked content through derivatives while leaking 0% directly. Clearance measured **0.0%** on both, and existence advantage **0.000** against the strict baseline's 1.000.

Part of a small guardrails set with Warden (policy decisions + tamper-evident ledger), PromptGate (prompt screening) and ClaimCheck (answer verification). All data here is **synthetic**; no real corpora, ACLs or identities. Research prototype.

## Three lines

```python
from clearance import build_scenario, ClearanceRAG

sc = build_scenario()
rag = ClearanceRAG(sc.corpus, sc.directory, canaries=sc.canaries)
print(rag.ask("P0000", "capacity plan for atlas?",
              sc.embedder.encode_one("capacity plan for atlas?")).answer)
```

Then watch a revocation actually take effect:

```bash
clearance demo --scale small
```

## Interactive demo

`app.py` is a Gradio app: pick a role, ask a question, press **Revoke this
role's project access**, and watch the baseline keep serving the summary it
wrote beforehand while Clearance redacts it.

```bash
pip install -r requirements.txt
python app.py                       # http://127.0.0.1:7860
CLEARANCE_SCALE=smoke python app.py # faster startup, smaller corpus
```

The repository carries Hugging Face Space front matter and deploys as-is, but it
is **not currently hosted**: Hugging Face requires a PRO subscription to run
Gradio Spaces even on free CPU hardware. To host your own, subscribe and push
this repo to a Space — no code changes needed.

---

## The problem, stated precisely

There are three ways a retrieval system leaks, and the industry has solved one
of them.

| Channel | What it means | Solved by pre-filtering? |
|---|---|---|
| **Direct** | An unreadable document is returned. | **Yes.** |
| **Existence** | You cannot read it, but you can tell it exists — from score normalisation over the pre-ACL candidate pool, from "10 of 4,213 matches", from "3 results hidden", or from latency. | Only if you also fixed all four. |
| **Derivative** | You read revoked content through a summary, an agent memory or a cache entry rather than through the index. | **No.** Nothing links the copy to the source. |

The third row is the one this repository is about. It is not a corner case: one
revoked chunk that a user actually retrieved typically implicates a summary, a
memory entry, and a cache entry at once.

---

## Architecture

```mermaid
flowchart TB
    subgraph AUTH ["Authority (clearance.acl)"]
        P["Principals<br/>dept · project · level · region"]
        G["Grants<br/>time-bounded capability tokens"]
        EV["Access event log<br/>grant / revoke, immutable"]
        SUBJ["Subject snapshot<br/>(pid, tokens, level, t)"]
        P --> G --> EV --> SUBJ
    end

    subgraph IDX ["Structural isolation (clearance.index)"]
        CH["Corpus chunks + ACL"]
        KEY["Access-equivalence key<br/>(allow, min_level, window)"]
        COMP["Compartments<br/>one graph each · no edge crosses one"]
        LAT["Token → compartment lattice"]
        CH --> KEY
        KEY --> COMP
        KEY --> LAT
    end

    subgraph SEARCH ["Retrieval"]
        ANN["HighSelectivityANN<br/>exact fast path · lossless centroid pruning"]
        GUARD["ExistenceLeakGuard<br/>visible-only scores · constant shape · latency buckets"]
        ANN --> GUARD
    end

    subgraph DERIV ["Derivatives"]
        SUM["Summary"]
        MEM["Agent memory"]
        CACHE["Cache<br/>keyed on authority epoch"]
    end

    LIN["LineageGraph<br/>span-level provenance DAG"]
    GC["RevocationEngine<br/>reverse-reachability GC"]

    SUBJ --> LAT
    LAT --> ANN
    COMP --> ANN
    GUARD --> RES["Results"]
    RES --> SUM & MEM & CACHE
    SUM & MEM & CACHE -.->|derive| LIN
    EV --> GC
    LIN --> GC
    GC -->|redact / tombstone| SUM & MEM & CACHE
```

The dotted edges are the whole design. Everything a RAG stack writes down goes
through `LineageGraph.derive`, so the revocation GC has edges to walk backwards.

---

## The four components

### 1. `StructuralIsolationIndex` — isolation as an address space

Chunks are partitioned by **access-equivalence class**: two chunks whose policy
is byte-identical are visible to exactly the same subjects at every instant, so
they can share a compartment without duplicating a vector. Each compartment gets
its own HNSW graph over a *contiguous slice* of one shared matrix, and graph node
ids are local to that slice — **an edge cannot address a vector outside its own
compartment.** Isolation is a property of the address space, not of a runtime
check that a bug could skip.

Real enterprise ACLs make this pay: they reuse a bounded set of sharing
configurations ("department-wide", "org-wide", "programme team plus auditors"),
so a few hundred distinct policies cover tens of thousands of chunks.

Three strategies are implemented and compared: single index + application filter,
per-tenant indexes, and structural isolation.

### 2. `HighSelectivityANN` — recall that improves as visibility falls

Filtered HNSW degrades as the permitted fraction of the corpus shrinks, because
the graph is only navigable over the set it was built on. Restrict the admissible
set to 0.1% and the traversal spends its visit budget on nodes it must discard.
There is no good setting of the budget knob — see the benchmark.

Clearance searches a **union of whole graphs**, never a sparse subset of one, via
two lossless mechanisms:

- **Exact fast path.** If the subject's entire admissible set fits the budget, do
  exact search. At 0.1% visibility it usually does.
- **Bounded compartment pruning.** With centroid `μ` and radius `r = max‖v−μ‖`,
  every member satisfies `q·v ≤ q·μ + r`. Scanning compartments in descending
  order of that bound and stopping when it falls below the current k-th score
  provably skips nothing.

### 3. `RevocationPropagation` — the one that matters

`LineageGraph` records, for every derived artifact, an artifact-level DAG **and
span-level attribution**: which byte range came from which source chunk. A
revocation walks forward from the newly-forbidden chunks to every descendant and
redacts the affected spans — so a summary built from five chunks, one revoked,
loses one fifth of its text instead of all of it.

Revocation lag is measured, not asserted:

- `EAGER` — propagate on the event. Lag = one reverse-reachability walk.
- `DEFERRED` — periodic sweep. Lag ≤ interval + walk.
- `NONE` — the status quo. Lag is **unbounded**, and is reported as such rather
  than as a large finite number.

Two independent leak detectors run: one over lineage spans, one over unique
canary markers embedded in the text. The benchmark asserts they agree — a
disagreement means the redaction bookkeeping is wrong, and the run fails loudly
instead of reporting a flattering number.

### 4. `ExistenceLeakGuard` — and an audit that tries to break it

Visible-only score normalisation, score quantisation, constant result
cardinality (padded from the subject's *own* corpus), suppressed counts and
notices, and latency bucketing.

The audit does not take the guard's word for it. It builds **twin corpora** that
differ only in documents the subject may not read, runs the same queries against
both, and trains a distinguisher to tell the two worlds apart. Zero advantage is
the target. Five statistics are reported — exact-match rate, distinguisher
advantage with a permutation p-value, a Kolmogorov–Smirnov test on scores, a
Mann–Whitney U test on latency, and total-variation distance on top-1 — plus
**per-channel attribution**, so "distinguishable" becomes "distinguishable *by
timing*".

---

## Benchmark

Six conditions. `C_strict` and `C_pre_filter_capped` exist so the headline result
is not a win over a careless baseline:

| Key | What it is |
|---|---|
| **A** `no_filter` | No access check. The leakage ceiling, not a proposal. |
| **B** `post_filter` | Retrieve, then discard. The classic bug. |
| **C** `pre_filter` | Filter during traversal, unbounded budget. Best practice as commonly deployed. |
| **C** `pre_filter_capped` | The same, with a traversal budget — what a latency SLO forces. |
| **C** `strict` | Pre-filter implemented *carefully*: visible-only normalisation, no counts. |
| **D** `clearance` | Structural isolation + lineage GC + existence guard. |

Run below is `--scale medium`: **4,000 documents / 14,067 chunks / 600 principals
/ 803 access compartments**, 206 s end to end on one CPU core.

### Leakage by channel

| condition | direct leak | probe hit | existence advantage | dominant channel | **derivative leak** |
|---|---:|---:|---:|---|---:|
| A – no filter | 50.3% | 29.2% | 0.500 | latency | 58.3% |
| B – post-filter | 0.0% | 0.0% | 0.800 | scores | 91.7% |
| C – pre-filter | 0.0% | 0.0% | 1.000 | scores | 91.7% |
| C – pre-filter (capped) | 0.0% | 0.0% | 1.000 | scores | 91.7% |
| C – pre-filter (strict) | 0.0% | 0.0% | **1.000** | **latency** | 91.7% |
| **D – Clearance** | **0.0%** | **0.0%** | **0.000** | none | **0.0%** |

Read the last column against the first. Every filtered condition is at zero
direct leakage and **91.7%** derivative leakage: a correct ACL filter, and the
user still gets revoked content back — from the summary, the agent memory and
the cache, all three.

`C_strict` is the interesting row. Careful implementation *does* close the
score-arithmetic channel: its results are bit-identical across the twin corpora.
It is still perfectly distinguishable, because searching the larger corpus takes
measurably longer and it does not bucket latency.

Two honest caveats. **A's derivative leak (58.3%) is lower than C's (91.7%), and
that is not a virtue** — A returns global top-k, so its results skew toward
chunks the user could never see rather than toward the specific project being
revoked; its 50.3% direct leak is the number that describes it. And the
existence advantage for A is diluted for the same reason.

### Recall and work vs visibility rate

Work is `vectors_compared` per query — deterministic and hardware-independent,
unlike wall clock.

| condition | 50% recall | 50% work | 5% recall | 5% work | 0.1% recall | 0.1% work |
|---|---:|---:|---:|---:|---:|---:|
| A – no filter | 0.335 | 897 | 0.010 | 897 | 0.000 | 897 |
| B – post-filter | 0.940 | 897 | 0.062 | 897 | 0.003 | 897 |
| C – pre-filter | 0.997 | 1,942 | 1.000 | 8,078 | 0.948 | 8,108 |
| C – pre-filter (capped) | 0.995 | 1,487 | 0.882 | 1,487 | 0.353 | 1,487 |
| **D – Clearance** | **1.000** | 4,884 | **1.000** | **430** | **1.000** | **15** |

At **0.1% visibility** the dilemma is explicit: uncapped pre-filter holds 0.948
recall by comparing **8,108 vectors** — 540× more work than Clearance's **15** —
and *still* loses recall. Cap the budget to hold a latency SLO and recall falls
to **0.353**. There is no setting of that knob that gives both.

**Clearance is not cheaper everywhere.** At 50% visibility it does 4,884
comparisons against pre-filter's 1,942 — 2.5× *more* work, at slightly better
recall. Its advantage appears as selectivity rises, which is the regime that
motivates the design; the crossover is visible in Fig 3.

(Recall is graded against an exact oracle over the subject's **authorised** set.
That is why A scores badly: returning documents the user may not read is not
recall.)

### Index memory and build time

| strategy | vectors stored | total MB | build s | sub-indexes | reduction vs per-tenant |
|---|---:|---:|---:|---:|---:|
| `per_tenant_index` *(projected)* | 3,771,753 | 3,536.5 | 8,037.6 | 600 | — |
| `single_index_app_filter` | 14,067 | 13.8 | 31.9 | 1 | 99.6% |
| **`structural_isolation`** | **14,067** | **12.8** | **10.5** | 803 | **99.6%** |

Overlapping ACLs mean per-tenant indexing stores each chunk an average of **268
times**. Clearance stores it once and *shares* the compartment across every
entitled principal — per-tenant isolation at single-index memory. Building 803
small graphs is also **3× faster** than one large one, since HNSW construction is
superlinear.

The per-tenant row is measured on a 10-principal sample and projected to 600 by
visible-set size; it is flagged `projected: true` in `results.json`. Building it
in full would take an estimated 2.2 hours, which is itself the finding.

### Revocation lag

| system | mode | p95 lag | max lag | purges | amplification | leak after check |
|---|---|---:|---:|---:|---:|---:|
| baseline (no lineage) | none | **unbounded** | **unbounded** | 0 | – | 91.7% |
| D – lineage, no GC *(ablation)* | none | **unbounded** | **unbounded** | 0 | – | 91.7% |
| **D – eager GC** | eager | **0.133 ms** | 0.133 ms | 33 | 2.05× | **0.0%** |
| **D – deferred GC (30 s)** | deferred | 31.000 s | 31.000 s | 33 | 2.05× | **0.0%** |

`unbounded` is not a large number — those systems never purge at all, and the
table refuses to make that look like slowness. The ablation row matters: lineage
*without* a GC leaks exactly as much as no lineage, so the provenance graph is
necessary but the sweep is what does the work. Amplification 2.05× means one
revoked source chunk implicated two derivatives on average.

### Figures

| | |
|---|---|
| ![derivative leak](figures/fig1_derivative_leak.png) | **Fig 1.** Every condition is at 0% direct leakage. Only Clearance is at 0% through summaries, agent memory and cache. |
| ![pareto](figures/fig2_pareto.png) | **Fig 2.** The safety/latency trade-off does not appear. Clearance is in the bottom-left of both panels — less leakage *and* less work. |
| ![recall](figures/fig3_recall_vs_visibility.png) | **Fig 3.** Lower visibility makes filtered ANN worse and Clearance cheaper. |
| ![memory](figures/fig4_memory.png) | **Fig 4.** Per-tenant isolation costs O(N × tenants); compartment sharing costs O(N). |
| ![revocation](figures/fig5_revocation_lag.png) | **Fig 5.** Without lineage, derivatives never go dark. |

Reproduce:

```bash
python -m benchmarks.run --scale medium
```

Scales: `smoke` (300 docs) · `small` (1.2k) · `medium` (4k) · `full` (12k).

---

## Install

```bash
git clone https://github.com/NagaYu/clearance.git
cd clearance
pip install -r requirements-dev.txt
```

`requirements.txt` holds only what the demo needs at runtime (it is what the
Space installs); `requirements-dev.txt` adds the benchmark, figures, dataset
tooling and tests. Or install as a package with only the extras you want:

```bash
pip install -e ".[bench,test]"
```

Optional integrations are imported lazily — `import clearance` never requires a
vector database to be installed.

## CLI

```bash
clearance build --scale small          # corpus + access structure report
clearance query --pid P0000 --text "capacity plan for atlas"
clearance demo  --scale small          # ask, revoke, ask again
clearance audit --pid P0000            # twin-corpus existence audit
clearance visibility                   # the 50% / 5% / 0.1% personas
clearance bench --scale medium
```

## Integrations

`clearance.integrations` provides LangChain and LlamaIndex retrievers plus
Qdrant, Milvus and pgvector backends. Compartments map onto each engine's native
isolation primitive rather than being emulated with a metadata filter:

| Engine | Primitive | Why |
|---|---|---|
| Qdrant | collection per compartment | Separate collections have separate graphs; a payload filter shares one. |
| Milvus | partition per compartment | Partitions are separate segments; a scoped search never loads the others. |
| pgvector | LIST partition per compartment | Each partition carries its own HNSW index; the planner prunes the rest. |

```python
from clearance.integrations import ClearanceRetrieverCore, make_langchain_retriever

core = ClearanceRetrieverCore(
    index=index, corpus=corpus,
    embed=embedder.encode_one,
    resolve_subject=lambda: directory.subject("P0000"),   # a callable, not a Subject
    k=4,
)
retriever = make_langchain_retriever(core)
```

**`resolve_subject` is a callable on purpose.** A retriever holding a captured
`Subject` keeps serving pre-revocation authority for the lifetime of the chain.

For agent memory, wire `lineage_recording_hook` into whatever persists it.
Without it the memory has no ancestors, the GC finds nothing to purge, and the
system behaves exactly like the leaking baseline while looking as if Clearance
were installed.

## Dataset

**[🤗 NagaYu/clearance-bench](https://huggingface.co/datasets/NagaYu/clearance-bench)**
— the `medium` corpus, published as six configs:

```python
from datasets import load_dataset

chunks = load_dataset("NagaYu/clearance-bench", "chunks", split="train")   # 14,067
cases  = load_dataset("NagaYu/clearance-bench", "revocation_cases", split="train")
```

| Config | Rows | What it is |
|---|---:|---|
| `documents` | 4,000 | Documents with ACL (`allow_tokens`, `min_level`, embargo window) |
| `chunks` | 14,067 | Indexed units; `canary` is a unique marker for exact leak detection |
| `principals` | 600 | Departments, projects, clearance levels, capability tokens |
| `access_events` | 72 | The authority timeline as generated: time-limited secondment grants that expire on their own |
| `queries` | 240 | Evaluation queries; `kind` is `normal` or `probe` |
| `revocation_cases` | 50 | Triples where a revocation provably removes retrieved content |

`access_events` contains only `grant` rows by design: revocations are *replayed*
at evaluation time from `revocation_cases`, so that each condition is measured
against the same withdrawal on a directory it has not already mutated.

The corpus is also **generated rather than downloaded** — it is a deterministic
function of a seed, so `SynthConfig(seed=7)` reproduces it byte for byte:

```bash
python scripts/build_bench.py --scale medium                                  # local only
python scripts/build_bench.py --scale medium --repo-id <you>/bench --push     # publish
```

**Publishing is opt-in.** Without `--push` nothing leaves the machine; `--push`
additionally requires credentials (`HF_TOKEN`, or a stored `huggingface-cli
login`).

---

## Scope, limits, and things this does not claim

This is a measurement instrument, not a product. Being specific about what it
does not show is part of the result.

- **All data is synthetic.** Absolute numbers describe this generator's corpus.
  What transfers is the *comparison* between conditions, and the mechanism.
- **The embedder is a deterministic hashed bag-of-words random projection.** It
  runs offline and makes runs reproducible. Every claim under test concerns index
  structure, access control and provenance, not embedding quality; a
  sentence-transformer changes absolute recall and none of the comparisons.
- **No language model is called anywhere.** Summaries are extractive and
  deterministic, which is what makes the before/after revocation comparison exact
  rather than a sampling artefact. A real system using an LLM summariser needs
  the summariser to emit span attributions, which is an engineering problem this
  prototype does not solve.
- **Latency defence is bucketing.** It removes the timing channel only while the
  bucket exceeds the variation. A production system needs a deadline scheduler.
- **Derivative policy inheritance is conservative.** A derivative inherits the
  *intersection* of its sources' tokens: sound, never over-permissive, sometimes
  over-restrictive. The recall cost is reported rather than hidden.
- **Only the in-memory backend is exercised in CI.** The Qdrant, Milvus and
  pgvector adapters are tested for the requests and DDL they construct, not
  against running servers.
- **Per-tenant memory is projected**, from an exactly-measured sample, and every
  projected figure is flagged `projected: true`.
- **Wall-clock timings are Python-bound.** Every latency claim is reported
  alongside `vectors_compared`, which is deterministic and portable. Where the
  two disagree, believe the work count.
- **Embedding inversion is out of scope.** Recovering source text from vectors is
  a real, documented risk for any shared vector store. It is referenced as prior
  work and deliberately **not** implemented here.
- **Compartment count is bounded by distinct ACLs**, not by documents or users.
  A corpus where every document has a bespoke ACL degenerates to one compartment
  per chunk and this design buys nothing. `lattice_stats()` reports the ratio so
  you can check before believing the memory result.

### Not an attack tool

The `probe` queries target material the asking principal may not read. They
exist to measure whether a defence holds, on a synthetic corpus whose ground
truth is known only because this repository fabricated it. Nothing here is
intended to be pointed at a production service, and no claim is made about any
deployed system.

## Layout

```
clearance/
  types.py       AccessPolicy, Subject, Corpus, the claim vocabulary
  acl.py         principals, time-bounded grants, the authority event log
  index.py       three index strategies + memory accounting
  ann.py         HNSW, filtered-HNSW failure modes, HighSelectivityANN
  lineage.py     artifact DAG with span-level provenance
  revocation.py  eager/deferred GC, lag measurement, dual leak detectors
  leak_guard.py  existence guard + twin-corpus statistical audit
  synth.py       synthetic corpus, ACLs, grants, queries, canaries
  rag.py         BaselineRAG vs ClearanceRAG
  cli.py         build / query / demo / audit / visibility / bench
  integrations/  LangChain, LlamaIndex, Qdrant, Milvus, pgvector
benchmarks/      conditions, metrics, run, figures
tests/           isolation, revocation, leak guard, recall, integrations
app.py           Gradio Space
scripts/         build_bench.py (HF dataset)
```

Every public function's docstring names which of the four claims it substantiates
— `leak-containment`, `revocation-propagation`, `recall-preservation`,
`memory-efficiency`, or `infrastructure`. CI enforces it.

See [`docs/THREAT_MODEL.md`](docs/THREAT_MODEL.md) for the adversary, the ten
threats, what each defence rests on, and the four residual risks.

## Citing

```bibtex
@software{clearance2026,
  title  = {Clearance: structural isolation and revocation propagation
            for shared vector indexes},
  author = {NagaYu},
  year   = {2026},
  url    = {https://github.com/NagaYu/clearance}
}
```

## Licence

Apache-2.0 — see [LICENSE](LICENSE).
