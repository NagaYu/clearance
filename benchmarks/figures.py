"""Figures for the Clearance benchmark.

Two of these are the point of the whole exercise:

* ``fig1_derivative_leak`` -- pre-filtering is at zero direct leakage and still
  hands the user revoked content through summaries, agent memory and cache.
* ``fig2_pareto`` -- the assumed safety/latency trade-off does not exist here.
  Clearance sits at the bottom-left: lower leakage *and* less work.

Design notes
------------
Colours come from the validated categorical palette (adjacent-pair CVD ΔE >= 8,
normal-vision ΔE >= 15, checked with the palette validator rather than by eye).
Three light-mode slots sit below 3:1 contrast on the surface, so every bar
carries a visible value label and the same numbers are written to
``benchmarks/results/summary.md`` as a table view -- identity and magnitude are
never carried by colour alone.

Two constraints are load-bearing rather than stylistic:

* **The scatter panels use a legend, not per-point labels.** Five of the six
  conditions land on nearly the same coordinates, so direct labels collide into
  unreadable overlap; marker shape plus a legend carries identity instead, and
  only Clearance keeps a direct label.
* **No stacked bars on a log axis.** Stacked segments encode magnitude by
  length, and lengths do not add on a log scale, so the memory chart groups its
  components side by side instead.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from benchmarks.conditions import CONDITIONS  # noqa: E402

# -- palette ---------------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
CRITICAL = "#d03b3b"

SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
BLUE_RAMP = ["#86b6ef", "#2a78d6", "#104281"]  # ordinal: no lighter than step 250

# Canonical entity order -> fixed slot. Never cycled, never reassigned by rank.
ENTITY_ORDER = ["D_clearance", "C_pre_filter", "C_pre_filter_capped", "C_strict",
                "B_post_filter", "A_no_filter"]
COLOR = {k: SLOTS[i] for i, k in enumerate(ENTITY_ORDER)}
MARKER = {"D_clearance": "o", "C_pre_filter": "s", "C_pre_filter_capped": "^",
          "C_strict": "D", "B_post_filter": "v", "A_no_filter": "P"}
LABEL = {c.key: c.label for c in CONDITIONS}
SHORT = {
    "A_no_filter": "A\nno filter",
    "B_post_filter": "B\npost-filter",
    "C_pre_filter": "C\npre-filter",
    "C_pre_filter_capped": "C\ncapped",
    "C_strict": "C\nstrict",
    "D_clearance": "D\nClearance",
}


def _style(ax, ylabel: str = "", xlabel: str = "", title: str = "") -> None:
    """Recessive chrome: no top/right spines, hairline grid on the value axis.

    Claim: infrastructure.
    """
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
        ax.spines[side].set_linewidth(1.0)
    ax.tick_params(colors=MUTED, labelsize=9, length=3)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=10)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=10)
    if title:
        ax.set_title(title, color=INK, fontsize=12, loc="left", pad=10)


def _legend(ax, **kw):
    leg = ax.legend(frameon=False, fontsize=9, **kw)
    for t in leg.get_texts():
        t.set_color(INK2)
    return leg


def _fig(w: float, h: float):
    f, ax = plt.subplots(figsize=(w, h), dpi=160)
    f.patch.set_facecolor(SURFACE)
    return f, ax


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
def fig_derivative_leak(results: dict, out: Path) -> Path:
    """Headline: zero direct leakage, non-zero leakage through derivatives.

    Left panel is the leak rate on the retrieval path. Right panel is the leak
    rate through stored derivatives after a revocation. B, C and both C variants
    are identical on the left and identical to A on the right, which is the
    argument in one picture.

    Claim: leak-containment, revocation-propagation.
    """
    direct = {r["condition"]: r for r in results["leakage"]["direct"]}
    deriv = {r["condition"]: r for r in results["leakage"]["derivative"]}
    keys = [c.key for c in CONDITIONS]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4), dpi=160,
                             gridspec_kw={"width_ratios": [1, 1.3]})
    fig.patch.set_facecolor(SURFACE)

    ax = axes[0]
    vals = [direct[k]["direct_leak_rate"] * 100 for k in keys]
    x = np.arange(len(keys))
    top = max(max(vals), 1.0)
    ax.bar(x, vals, width=0.6, color=[COLOR[k] for k in keys],
           edgecolor=SURFACE, linewidth=2)
    for xi, v in zip(x, vals):
        ax.text(xi, v + top * 0.035, f"{v:.1f}%", ha="center", fontsize=9.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[k] for k in keys], fontsize=9, color=INK2)
    ax.set_ylim(0, top * 1.2)
    _style(ax, ylabel="results returned that the user may not read (%)",
           title="On the retrieval path, pre-filtering works")

    ax = axes[1]
    channels = ["summary", "memory", "cache"]
    width = 0.25
    x = np.arange(len(keys))
    for i, ch in enumerate(channels):
        vals = []
        for k in keys:
            n = max(deriv[k]["n_trials"], 1)
            vals.append(deriv[k].get("channels", {}).get(ch, 0) / n * 100)
        ax.bar(x + (i - 1) * width, vals, width=width - 0.03,
               color=SLOTS[i], edgecolor=SURFACE, linewidth=2, label=ch)
        for xi, v in zip(x, vals):
            # A zero is a finding here, not missing data: label it explicitly so
            # Clearance's empty slot cannot be misread as a failed measurement.
            ax.text(xi + (i - 1) * width, v + 2.5, f"{v:.0f}", ha="center",
                    fontsize=8.5, color=INK if v > 0 else MUTED)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[k] for k in keys], fontsize=9, color=INK2)
    ax.set_ylim(0, 122)
    _style(ax, ylabel="trials leaking revoked content (%)",
           title="Through stored derivatives, only Clearance does")
    _legend(ax, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0))

    fig.suptitle("Revoking a permission stops the index, not the copies",
                 color=INK, fontsize=14, x=0.005, ha="left", y=1.03)
    fig.tight_layout()
    return _save(fig, out / "fig1_derivative_leak.png")


# --------------------------------------------------------------------------
def fig_pareto(results: dict, out: Path) -> Path:
    """The trade-off that is supposed to exist, and does not.

    Both panels put retrieval work on x (log) and a leak measure on y. The
    conventional expectation is a frontier -- pay latency, buy safety. Clearance
    lands at the bottom-left of both panels, the quadrant that expectation says
    is empty.

    Claim: leak-containment, recall-preservation.
    """
    deriv = {r["condition"]: r for r in results["leakage"]["derivative"]}
    exist = {r["condition"]: r for r in results["leakage"]["existence"]}
    work: dict[str, float] = {}
    target = min(r["visibility_target"] for r in results["recall"]["rows"])
    for r in results["recall"]["rows"]:
        if r["visibility_target"] == target:
            work[r["condition"]] = max(r["mean_vectors_compared"], 1.0)

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    panels = [
        (deriv, "leak_rate", "derivative leak rate (%)  -  lower is better", 100.0,
         "Derivative leakage vs retrieval work"),
        (exist, "adversary_advantage",
         "existence adversary advantage  -  lower is better", 1.0,
         "Existence leakage vs retrieval work"),
    ]
    for ax, (src, field, ylab, scale, title) in zip(axes, panels):
        for k in [c.key for c in CONDITIONS]:
            if k not in work or k not in src:
                continue
            is_d = k == "D_clearance"
            ax.scatter(work[k], src[k][field] * scale,
                       s=210 if is_d else 110,
                       color=COLOR["D_clearance"] if is_d else MUTED,
                       marker=MARKER[k], zorder=4 if is_d else 3,
                       edgecolor=SURFACE, linewidth=2, label=LABEL[k])
            if is_d:
                ax.annotate("Clearance", (work[k], src[k][field] * scale),
                            textcoords="offset points", xytext=(14, 2),
                            fontsize=10, color=INK, fontweight="bold")
        ax.set_xscale("log")
        ax.set_ylim(-0.08 * scale, 1.18 * scale)
        _style(ax,
               xlabel=f"vectors compared per query at {target:.1%} visibility "
                      f"(log)  -  lower is better",
               ylabel=ylab, title=title)
    _legend(axes[0], loc="center left", bbox_to_anchor=(0.02, 0.55))
    fig.suptitle("Safety did not cost latency: Clearance occupies the "
                 "supposedly-empty quadrant",
                 color=INK, fontsize=14, x=0.005, ha="left", y=1.03)
    fig.tight_layout()
    return _save(fig, out / "fig2_pareto.png")


# --------------------------------------------------------------------------
def fig_recall(results: dict, out: Path) -> Path:
    """Recall and work as the visible fraction of the corpus shrinks.

    Recall alone understates the result, because uncapped pre-filtering can hold
    recall by degenerating toward a full scan. Plotting work beside it shows what
    that costs, and shows that the capped variant buys its work back with recall.

    Restricted to the four conditions whose behaviour differs; the omitted two
    are identical in recall to ones shown.

    Claim: recall-preservation.
    """
    show = ["D_clearance", "C_pre_filter", "C_pre_filter_capped", "B_post_filter"]
    rec: dict[str, list[tuple[float, float, float]]] = {k: [] for k in show}
    for r in results["recall"]["rows"]:
        if r["condition"] in rec:
            rec[r["condition"]].append((r["visibility_actual"], r["recall_at_k"],
                                        max(r["mean_vectors_compared"], 1.0)))

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=160)
    fig.patch.set_facecolor(SURFACE)
    for idx, (ax, col, ylab, title) in enumerate([
        (axes[0], 1, "recall@k vs exact authorised top-k",
         "Recall holds where filtered ANN gives it up"),
        (axes[1], 2, "vectors compared per query (log)",
         "And it does so while doing less work"),
    ]):
        for k in show:
            pts = sorted(rec[k])
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[col] for p in pts]
            ax.plot(xs, ys, color=COLOR[k], linewidth=2.4 if k == "D_clearance" else 2.0,
                    marker=MARKER[k], markersize=9 if k == "D_clearance" else 7,
                    markeredgecolor=SURFACE, markeredgewidth=1.6,
                    label=LABEL[k], zorder=4 if k == "D_clearance" else 3)
        ax.set_xscale("log")
        if col == 2:
            ax.set_yscale("log")
        else:
            ax.set_ylim(-0.05, 1.08)
        _style(ax, xlabel="visibility rate: share of the corpus the user may read (log)",
               ylabel=ylab, title=title)
    _legend(axes[0], loc="lower right")
    fig.suptitle("Lower visibility makes Clearance cheaper, and filtered ANN worse",
                 color=INK, fontsize=14, x=0.005, ha="left", y=1.03)
    fig.tight_layout()
    return _save(fig, out / "fig3_recall_vs_visibility.png")


# --------------------------------------------------------------------------
def fig_memory(results: dict, out: Path) -> Path:
    """Memory by index strategy, component by component.

    Components are grouped rather than stacked: the axis is logarithmic, and
    stacked lengths do not add on a log scale.

    Per-tenant is projected from a measured sample and labelled as such on the
    axis, because presenting a projection as a measurement would be the easiest
    way to overstate this particular claim.

    Claim: memory-efficiency.
    """
    reports = results["index"]["reports"]
    order = ["per_tenant_index", "single_index_app_filter", "structural_isolation"]
    names = ["per-tenant index\n(projected)", "single index\n+ app filter",
             "Clearance\nstructural isolation"]
    parts = [("vector_mb", "vectors"), ("graph_mb", "graph"), ("metadata_mb", "metadata")]

    fig, ax = _fig(9.2, 5.2)
    x = np.arange(len(order))
    width = 0.25
    floor = 1e-3
    for i, ((field, lab), colour) in enumerate(zip(parts, BLUE_RAMP)):
        vals = [max(reports[o][field], floor) for o in order]
        ax.bar(x + (i - 1) * width, vals, width=width - 0.03, color=colour,
               edgecolor=SURFACE, linewidth=2, label=lab)
        for xi, v in zip(x, vals):
            ax.text(xi + (i - 1) * width, v * 1.25, f"{v:,.1f}", ha="center",
                    fontsize=8, color=INK2)
    tops = []
    for xi, o in zip(x, order):
        tot = reports[o]["total_mb"]
        red = reports[o]["reduction_vs_per_tenant"]
        txt = (f"total {tot:,.1f} MB" if o == "per_tenant_index"
               else f"total {tot:,.1f} MB   -{red * 100:.1f}%")
        tops.append(tot)
        ax.text(xi, max(reports[o]["vector_mb"], floor) * 4.0, txt, ha="center",
                fontsize=10, color=INK, fontweight="bold")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9.5, color=INK2)
    ax.set_ylim(floor * 0.5, max(tops) * 30)
    _style(ax, ylabel="index memory, MB (log)",
           title="Isolation without duplication: shared compartments cost "
                 "single-index memory")
    _legend(ax, ncol=3, loc="upper right")
    fig.tight_layout()
    return _save(fig, out / "fig4_memory.png")


# --------------------------------------------------------------------------
def fig_revocation(results: dict, out: Path) -> Path:
    """Time from revoke to the last derivative going dark.

    Systems with no lineage never purge at all. That is drawn as a full-height
    bar in the critical colour with an explicit "never" label rather than as a
    very tall finite bar, because an unbounded lag and a slow one are different
    facts and must not look alike.

    Claim: revocation-propagation.
    """
    rows = results["revocation"]["rows"]
    pretty = {
        "baseline_no_lineage": "baseline\n(no lineage)",
        "D_no_gc_ablation": "D: lineage,\nno GC (ablation)",
        "D_eager": "D: eager GC",
        "D_deferred": f"D: deferred GC\n({results['revocation']['gc_interval_s']:.0f}s)",
    }
    fig, ax = _fig(9.2, 5.2)
    x = np.arange(len(rows))
    finite = [r.get("p95_lag_s", 0.0) * 1000 for r in rows
              if not r.get("unbounded") and math.isfinite(r.get("p95_lag_s", 0.0))
              and r.get("p95_lag_s", 0.0) > 0]
    ceiling = (max(finite) if finite else 1.0) * 60
    heights, colours, labels = [], [], []
    for r in rows:
        if r.get("unbounded") or not math.isfinite(r.get("p95_lag_s", 0.0)):
            heights.append(ceiling)
            colours.append(CRITICAL)
            labels.append("never")
        else:
            ms = max(r.get("p95_lag_s", 0.0) * 1000.0, 1e-3)
            heights.append(ms)
            colours.append(COLOR["D_clearance"])
            labels.append(f"{ms:,.2f} ms" if ms < 1000 else f"{ms / 1000:,.1f} s")
    ax.bar(x, heights, width=0.55, color=colours, edgecolor=SURFACE, linewidth=2)
    for xi, h, lab in zip(x, heights, labels):
        ax.text(xi, h * 1.5, lab, ha="center", fontsize=10, color=INK)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([pretty.get(r["system"], r["system"]) for r in rows],
                       fontsize=9.5, color=INK2)
    ax.set_ylim(top=ceiling * 12)
    _style(ax, ylabel="p95 revocation lag, ms (log)",
           title="Revocation lag: grant withdrawn to last derivative dark")
    ax.text(0.0, -0.20,
            "Red bars never purge: with no lineage, nothing links a summary back "
            "to the document it came from.",
            transform=ax.transAxes, fontsize=9, color=INK2)
    fig.tight_layout()
    return _save(fig, out / "fig5_revocation_lag.png")


# --------------------------------------------------------------------------
def make_all(results: dict, out: Path) -> list[Path]:
    """Render every figure. Individual failures are reported, not swallowed.

    Claim: infrastructure.
    """
    out.mkdir(parents=True, exist_ok=True)
    made: list[Path] = []
    for fn in (fig_derivative_leak, fig_pareto, fig_recall, fig_memory,
               fig_revocation):
        try:
            made.append(fn(results, out))
        except Exception as exc:  # pragma: no cover
            print(f"[figures] {fn.__name__} failed: {type(exc).__name__}: {exc}")
    return made


if __name__ == "__main__":  # pragma: no cover
    import json

    root = Path(__file__).resolve().parent.parent
    data = json.loads((root / "benchmarks" / "results" / "results.json").read_text())
    for p in make_all(data, root / "figures"):
        print(p)
