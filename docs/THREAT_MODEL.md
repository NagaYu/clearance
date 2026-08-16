# Threat model

What Clearance defends against, what it does not, and what each defence rests on.
Written so a reader can decide which claims to believe without rerunning anything.

## Setting

A shared vector index over a corpus with heavily overlapping ACLs, serving many
principals whose permissions change over time. A RAG pipeline sits on top and
persists what it produces: summaries, agent long-term memory, retrieval caches,
answers.

## Adversary

A **legitimate user** with valid credentials, issuing ordinary queries through
the ordinary interface. They observe exactly what the interface returns: result
ids, scores, counts, notices, response time, and any stored artifact the product
shows them (their own summaries, their agent's memory, cached answers).

They are not assumed to be malicious. Most of the leaks measured here are
reachable by a curious user asking a reasonable question — which is why they
matter.

Explicitly **out of scope**: an adversary with database-level access, with the
raw embedding matrix, with the ability to run arbitrary code in the serving
process, or who can observe another user's session.

## Assets

1. The **contents** of documents outside the user's clearance.
2. The **existence** of those documents — that they exist, roughly how many,
   whether one matching a topic exists.
3. The **continued confidentiality** of documents whose permission was withdrawn
   after the user had already retrieved them.

## Threats and defences

| # | Threat | Defence | Rests on |
|---|---|---|---|
| T1 | Unauthorised document returned in results | Compartment-confined traversal; no edge crosses a compartment | Partition correctness at build time, not on a runtime check. Tested by walking adjacency lists (`audit_edge_containment`) and by asserting reachability *equals* entitlement. |
| T2 | Application-layer filter has a bug on one code path | The unauthorised vectors are not addressable from the caller's graphs at all | Same as T1. This is the reason to prefer structure over filtering: a missing `if` cannot expose what is not in the address space. |
| T3 | Existence inferred from score normalisation | Normalisation statistics computed from visible results only; scores quantised | Every normaliser on the response path using the visible-only pool. A reranker added later that normalises over pre-ACL candidates reopens this. |
| T4 | Existence inferred from result counts or "n hidden" notices | Constant cardinality padded from the subject's *own* corpus; counts and notices suppressed | Padding pool being non-empty. A subject with fewer than *k* authorised documents in total still returns fewer than *k* — that reveals the size of their own entitlement, not the existence of anything outside it. |
| T5 | Existence inferred from latency | Latency bucketing | **The weakest defence here.** It works only while the bucket exceeds the variation being hidden. A production system needs a deadline scheduler, not rounding. The audit reports latency as its own channel precisely so this cannot be quietly claimed as solved. |
| T6 | Revoked content served from a summary | Lineage DAG + reverse-reachability GC, span-level redaction | *Every* write going through `LineageGraph.derive`. A store that writes without it is invisible to the GC. |
| T7 | Revoked content served from agent memory | Same | Same. `lineage_recording_hook` exists for this; an agent that bypasses it degrades silently to the baseline. |
| T8 | Revoked content served from cache | Cache keyed on `(pid, authority epoch, query)` | The directory bumping its epoch on every authority change. This one is a one-line change and closes the channel without any GC. |
| T9 | Document reclassified for everyone | `RevocationEngine.reclassify` purges across owners; backends drop the partition | Reclassification being routed through the engine. |
| T10 | Time-limited grant expires | Authority resolved per query from the grant's own window; the retrieval path has zero lag | `Subject` never being cached across an epoch change. |

## What is deliberately not defended

- **Embedding inversion.** Recovering source text from stored vectors is a real
  and documented risk for any shared vector store. Clearance does not address it
  and does not implement it; a compartment protects *reachability*, not the
  information content of a vector an attacker has already obtained by other
  means. If your threat model includes an adversary who reads the index, this
  prototype is not the relevant control.
- **Traffic analysis across sessions.** Only single-session observables are
  audited.
- **Collusion between principals.** Two users pooling their authorised results
  see the union of what they are each entitled to; that is by definition, not a
  leak.
- **Inference from authorised content.** If a document a user *may* read implies
  the existence of one they may not, no index design can prevent that.

## Residual risks

1. **Latency (T5)** is mitigated, not eliminated. Treat the reported zero
   advantage as "below detection at this sample size and bucket width".
2. **Compartment count** grows with distinct ACLs. A corpus of bespoke ACLs
   degenerates to one compartment per chunk: isolation still holds, the memory
   and build-time advantages vanish. `lattice_stats()["policies_per_chunk"]`
   tells you which regime you are in.
3. **Conservative inheritance.** A derivative inherits the intersection of its
   sources' allow-tokens. Sound, but it can deny a user who was genuinely
   entitled to every source. The cost is real and is reported rather than hidden.
4. **The GC is only as complete as the lineage.** Every claim in T6–T8 is
   conditional on writes being recorded. That condition is the main thing a real
   integration would get wrong, which is why the integration docs lead with it.
