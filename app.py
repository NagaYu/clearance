"""Clearance -- interactive demo (Hugging Face Space).

Pick a role, ask a question, then revoke that role's access to a project. The
baseline RAG keeps serving the summary it wrote before the revocation; Clearance
redacts it. Both panels run against the same synthetic corpus and the same
question, so the only difference on screen is where isolation lives.

All data is synthetic and generated at startup by :mod:`clearance.synth`. No
language model is called: summaries are extractive and deterministic, which is
what makes the before/after comparison exact rather than a sampling artefact.

Session model: the corpus and both indexes are built once and shared read-only
across sessions; each session gets its own :class:`AccessDirectory` and its own
pair of pipelines, so one visitor's revocation cannot affect another's.
"""

from __future__ import annotations

import os
import time
import uuid
from dataclasses import dataclass, field

import gradio as gr

from clearance.index import SingleIndexAppFilter, StructuralIsolationIndex
from clearance.rag import BaselineRAG, ClearanceRAG, canary_leak
from clearance.revocation import GCMode
from clearance.synth import SynthConfig, build_directory, build_scenario, find_revocation_case
from clearance.types import VirtualClock

SCALE = os.environ.get("CLEARANCE_SCALE", "small")
CONFIGS = {
    "smoke": SynthConfig(n_docs=250, n_principals=60, seed=7),
    "small": SynthConfig(n_docs=900, n_principals=180, seed=7),
    "medium": SynthConfig(n_docs=4000, n_principals=600, seed=7),
}

T_ASK, T_REVOKE, T_CHECK = 0.0, 100.0, 101.0


# --------------------------------------------------------------------------
# Startup: build the world once
# --------------------------------------------------------------------------
print(f"[clearance] building synthetic corpus (scale={SCALE}) ...", flush=True)
_t0 = time.time()
CFG = CONFIGS.get(SCALE, CONFIGS["small"])
SCENARIO = build_scenario(CFG, n_askers=12)
CORPUS = SCENARIO.corpus
EMB = SCENARIO.embedder
CANARIES = SCENARIO.canaries
STRUCT = StructuralIsolationIndex(CORPUS)
SINGLE = SingleIndexAppFilter(CORPUS)
print(f"[clearance] ready in {time.time() - _t0:.1f}s: "
      f"{len(CORPUS.chunks):,} chunks, "
      f"{len(STRUCT.compartments):,} compartments", flush=True)


def _pick_personas(n: int = 6) -> list:
    """Choose demo roles that each have something meaningful to revoke.

    A role whose revocation removes nothing it ever retrieved would make the
    demo look like Clearance does nothing, so roles are selected by whether a
    revocation case exists for them at all.

    Claim: revocation-propagation.
    """
    base_dir = build_directory(CFG)
    out = []
    seen_depts: set[str] = set()
    for pid in sorted(base_dir.principals):
        case = find_revocation_case(CORPUS, base_dir, 0.0, pid=pid, min_lost=4)
        if case is None:
            continue
        p = base_dir.principals[pid]
        if p.department in seen_depts and len(out) < n:
            continue
        seen_depts.add(p.department)
        subj = base_dir.subject(pid, 0.0)
        out.append({
            "pid": pid,
            "label": (f"{p.name} - {p.title}, {p.department} "
                      f"(L{p.level}, {p.region.upper()})"),
            "case": case,
            "visibility": CORPUS.visibility_rate(subj),
        })
        if len(out) >= n:
            break
    return out


PERSONAS = _pick_personas()
PERSONA_BY_LABEL = {p["label"]: p for p in PERSONAS}
DEFAULT_LABEL = PERSONAS[0]["label"] if PERSONAS else ""


# --------------------------------------------------------------------------
@dataclass
class Session:
    """Per-visitor state: its own directory and its own two pipelines.

    Claim: infrastructure.
    """

    sid: str
    directory: object
    baseline: BaselineRAG
    clearance: ClearanceRAG
    revoked: list[tuple[str, str]] = field(default_factory=list)
    last_question: str = ""


def new_session() -> Session:
    """Fresh authority + pipelines, sharing the read-only indexes.

    Claim: infrastructure.
    """
    d = build_directory(CFG)
    return Session(
        sid=uuid.uuid4().hex[:8],
        directory=d,
        baseline=BaselineRAG(CORPUS, d, mode="pre", clock=VirtualClock(0.0),
                             index=SINGLE, canaries=CANARIES),
        clearance=ClearanceRAG(CORPUS, d, clock=VirtualClock(0.0), index=STRUCT,
                               gc_mode=GCMode.EAGER, canaries=CANARIES),
    )


def _ensure(state: Session | None) -> Session:
    return state if state is not None else new_session()


def _forbidden_markers(sess: Session, pid: str) -> set[str]:
    """Canaries of everything this principal may no longer read.

    Claim: leak-containment.
    """
    subj = sess.directory.subject(pid, T_CHECK)
    return {CANARIES[c.chunk_id] for c in CORPUS.chunks
            if not c.policy.permits(subj) and c.chunk_id in CANARIES}


def _mark(text: str, markers: set[str]) -> str:
    """Make any leaked canary impossible to miss in the rendered panel.

    Claim: leak-containment.
    """
    for m in markers:
        if m in text:
            text = text.replace(m, f"**{m}  <- LEAKED**")
    return text


def _role_info(label: str) -> str:
    p = PERSONA_BY_LABEL.get(label)
    if not p:
        return ""
    c = p["case"]
    return (f"**{p['pid']}** can currently read **{p['visibility']:.1%}** of the "
            f"{len(CORPUS.chunks):,}-chunk corpus.  \n"
            f"Revocable grant for this demo: `{c.token}` "
            f"({c.n_chunks_lost} chunks would become forbidden).")


# --------------------------------------------------------------------------
def do_ask(label: str, question: str, state: Session | None):
    """Ask both pipelines the same question.

    Claim: leak-containment.
    """
    sess = _ensure(state)
    p = PERSONA_BY_LABEL.get(label)
    if not p:
        return state, "Pick a role first.", "", "", ""
    question = (question or "").strip() or p["case"].query_text
    sess.last_question = question
    qv = EMB.encode_one(question)

    ab = sess.baseline.ask(p["pid"], question, qv, at=T_ASK)
    ad = sess.clearance.ask(p["pid"], question, qv, at=T_ASK)
    markers = _forbidden_markers(sess, p["pid"])

    def panel(title: str, bundle, subtitle: str) -> str:
        cites = ", ".join(f"`{c}`" for c in bundle.citations) or "none"
        return (f"### {title}\n_{subtitle}_\n\n{_mark(bundle.answer, markers)}\n\n"
                f"**Sources:** {cites}")

    return (
        sess,
        panel("Baseline RAG", ab,
              "single shared index, query-time pre-filter, plain summary store"),
        panel("Clearance", ad,
              "compartment-confined search, lineage-tracked derivatives"),
        _derivatives_md(sess, p["pid"], "baseline"),
        _derivatives_md(sess, p["pid"], "clearance"),
    )


def _derivatives_md(sess: Session, pid: str, which: str) -> str:
    """Render what each system still has in storage for this user.

    Claim: revocation-propagation.
    """
    sysm = sess.baseline if which == "baseline" else sess.clearance
    title = "**Baseline RAG**" if which == "baseline" else "**Clearance**"
    readout = sysm.derivative_readout(pid, T_CHECK)
    markers = _forbidden_markers(sess, pid)
    leaked = canary_leak(readout, markers)
    if not readout:
        return f"{title}\n\n_nothing stored yet - ask a question first._"
    lines = [title, ""]
    for kind, text in readout:
        body = _mark(text[:280], markers)
        lines.append(f"- **{kind}** - {body}")
    verdict = (f"\n\n**{len(leaked)} revoked marker(s) still visible: "
               f"{', '.join(leaked)}**" if leaked
               else "\n\n**No revoked content present.**")
    return "\n".join(lines) + verdict


def do_revoke(label: str, state: Session | None):
    """Revoke the role's project grant, then re-ask the same question.

    Re-asking is the point: it shows the baseline serving its cached, revoked
    answer while Clearance has already redacted the same content.

    Claim: revocation-propagation.
    """
    sess = _ensure(state)
    p = PERSONA_BY_LABEL.get(label)
    if not p:
        return state, "Pick a role first.", "", "", "", ""
    token = p["case"].token
    sess.baseline.revoke(p["pid"], token, at=T_REVOKE)
    sess.clearance.engine.observe(sess.directory.events[-1])
    sess.revoked.append((p["pid"], token))

    question = sess.last_question or p["case"].query_text
    qv = EMB.encode_one(question)
    ab = sess.baseline.ask(p["pid"], question, qv, at=T_CHECK)
    ad = sess.clearance.ask(p["pid"], question, qv, at=T_CHECK)
    markers = _forbidden_markers(sess, p["pid"])

    def panel(title: str, bundle, note: str) -> str:
        src = "served from cache" if bundle.from_cache else "freshly retrieved"
        return (f"### {title}\n_{note} - {src}_\n\n{_mark(bundle.answer, markers)}")

    lag = sess.clearance.engine.lag_summary()
    status = (
        f"Revoked `{token}` from **{p['pid']}** at t={T_REVOKE:.0f}.\n\n"
        f"- Clearance purged **{lag.get('n_purges', 0)}** derivative(s), "
        f"max lag **{lag.get('max_lag_s', 0) * 1000:.3f} ms**, "
        f"amplification **{lag.get('mean_amplification', 0):.1f}x** "
        f"(derivatives per implicated source chunk).\n"
        f"- The baseline has no lineage, so nothing links its stored summary "
        f"back to the document: lag is unbounded."
    )
    return (
        sess,
        panel("Baseline RAG", ab, "after revocation"),
        panel("Clearance", ad, "after revocation"),
        _derivatives_md(sess, p["pid"], "baseline"),
        _derivatives_md(sess, p["pid"], "clearance"),
        status,
    )


def do_reset(label: str):
    """Start over with a fresh authority directory.

    Claim: infrastructure.
    """
    return (new_session(),
            "### Baseline RAG\n_ask a question_",
            "### Clearance\n_ask a question_",
            "**Baseline RAG**\n\n_nothing stored yet._",
            "**Clearance**\n\n_nothing stored yet._",
            "Session reset. Grants restored.")


def do_role_change(label: str, state: Session | None):
    sess = _ensure(state)
    p = PERSONA_BY_LABEL.get(label)
    q = p["case"].query_text if p else ""
    return sess, _role_info(label), q


# --------------------------------------------------------------------------
INTRO = f"""
# Clearance
### Structural isolation and revocation propagation for shared vector indexes

Query-time filtering protects the **index**. It does not protect the **summary,
the agent memory, or the cache** that your RAG stack built from that index
yesterday. Revoke a permission and those copies keep serving.

Pick a role, ask a question, then press **Revoke this role's project access**.
Both panels use the same synthetic corpus ({len(CORPUS.chunks):,} chunks,
{len(STRUCT.compartments):,} access compartments) and the same question.

*All data is synthetic. No language model is called - summaries are extractive
and deterministic. This is a measurement instrument, not a product.*
"""


def build_ui() -> gr.Blocks:
    """Assemble the Space.

    Claim: infrastructure.
    """
    # Theme is deliberately not set here: Gradio 6 moved it to launch(), and
    # passing it to Blocks warns on 6.x while failing on some 4.x builds.
    with gr.Blocks(title="Clearance") as demo:
        state = gr.State(None)
        gr.Markdown(INTRO)

        with gr.Row():
            role = gr.Dropdown(choices=[p["label"] for p in PERSONAS],
                               value=DEFAULT_LABEL, label="Sign in as", scale=3)
            info = gr.Markdown(_role_info(DEFAULT_LABEL))

        with gr.Row():
            question = gr.Textbox(
                label="Question",
                value=PERSONAS[0]["case"].query_text if PERSONAS else "",
                lines=2, scale=4)
            ask_btn = gr.Button("Ask both systems", variant="primary", scale=1)

        with gr.Row():
            out_base = gr.Markdown("### Baseline RAG\n_ask a question_")
            out_clr = gr.Markdown("### Clearance\n_ask a question_")

        gr.Markdown("### What each system has written down\n"
                    "_Summaries, agent memory and cache entries currently being "
                    "served to this user._")
        with gr.Row():
            # Plain Markdown with an inline heading rather than a `label=`: the
            # label kwarg renders inconsistently across Gradio majors, and this
            # Space is pinned by front matter on HF but run on whatever is
            # installed locally.
            der_base = gr.Markdown("**Baseline RAG**\n\n_nothing stored yet._")
            der_clr = gr.Markdown("**Clearance**\n\n_nothing stored yet._")

        with gr.Row():
            revoke_btn = gr.Button("Revoke this role's project access",
                                   variant="stop", scale=2)
            reset_btn = gr.Button("Reset session", scale=1)
        status = gr.Markdown("")

        with gr.Accordion("How the two pipelines differ", open=False):
            gr.Markdown(
                "| | Baseline (condition C) | Clearance (condition D) |\n"
                "|---|---|---|\n"
                "| Index | one global HNSW | one graph per access class |\n"
                "| Access check | application-layer filter | address-space "
                "partition; no edge crosses a compartment |\n"
                "| Summaries / memory | plain text | lineage-attributed, "
                "span-level provenance |\n"
                "| Cache key | (user, query) | (user, **authority epoch**, query) |\n"
                "| On revoke | index stops serving; copies do not | GC walks the "
                "lineage DAG and redacts every descendant |\n"
                "| Score normalisation | over the pre-ACL candidate pool | over "
                "visible results only |\n\n"
                "The cache row is a one-line change. The summary and memory rows "
                "are the ones that need provenance."
            )

        role.change(do_role_change, [role, state], [state, info, question])
        ask_btn.click(do_ask, [role, question, state],
                      [state, out_base, out_clr, der_base, der_clr])
        revoke_btn.click(do_revoke, [role, state],
                         [state, out_base, out_clr, der_base, der_clr, status])
        reset_btn.click(do_reset, [role],
                        [state, out_base, out_clr, der_base, der_clr, status])
    return demo


demo = build_ui()

if __name__ == "__main__":
    demo.launch()
