"""Reproduce the full-range results of Section 3 (L_init = 0..14, L_max = 14).

For both blocks (MLP, attention) and every L_init, solve the compact SciPy ILP
(the Orbit-style ILP returns the same optimum), then report latency, #B1/#B2,
depth, budget and utilisation, and draw compact placed-block figures for two
input levels.

Run:
    python full_range.py            # tables to stdout, figures to PNG
    python full_range.py --no-figures

The placement figures use a serpentine layered layout (the long chain is
folded into a few columns) so they stay compact enough for the report's page
limit; each shows every node, inserted operator, edge level and summary
number.  Figure 1 is the latency curve; Figure 2 is a level profile that stays
legible at half-page width.
"""

import argparse
import glob
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import dag_builder as db
from scipy_ilp import solve_scipy

BLOCKS = (("MLP", db.get_mlp_empty, db.get_mlp_baseline_inserted),
          ("Attention", db.get_attn_empty, db.get_attn_baseline_inserted))

# Palette kept in sync with dag_builder so inserted operators stand out.
_FILL = {
    "Bootstrap1": "#FDE2B6", "Bootstrap2": "#F6C98B",
    "Modswitch": "#DCE9F7", "Input": "#E8F2E2", "Output": "#E8F2E2",
}
_EDGE = {
    "Bootstrap1": "#B9741A", "Bootstrap2": "#95550A",
    "Modswitch": "#3E6FA8", "Input": "#4F7A45", "Output": "#4F7A45",
}


def metrics(nodes, edges, l_init, l_max=14):
    """Solve the ILP and return the Section 4.4 numbers for its placement.

    Returns a dict with the latency, the per-ciphertext bootstrap counts, the
    level-cost depth, the level budget, their ratio (utilisation), and the
    rebuilt inserted DAG for plotting.
    """
    res, placed_nodes, placed_edges = solve_scipy(nodes, edges, l_init, l_max)
    depth = db.depth_of(placed_nodes, placed_edges)
    b1, b2, budget = db.budget_of(placed_nodes, placed_edges, l_init, l_max)
    return {
        "latency": res["latency"], "b1": b1, "b2": b2,
        "depth": depth, "budget": budget,
        "util": depth / budget if budget else 0.0,
        "placed_nodes": placed_nodes, "placed_edges": placed_edges,
    }


def baseline_latency(get_baseline, l_init, l_max=14):
    """Estimated latency of the handout's level-agnostic reference placement."""
    bn, be = get_baseline()
    res = db.evaluate_dag(bn, be, l_init, l_max, db.LATENCY)
    return res["latency"] if res else None


def visualize_compact(nodes, edges, levels, title, subtitle, filename,
                      per_col=10, fig_w=13.0):
    """Draw a placed block as a compact, serpentine-layered DAG.

    The chain is folded into columns of ``per_col`` layers; alternate columns
    run in opposite vertical directions so consecutive layers stay adjacent.
    Every node (including inserted Bootstrap/Modswitch nodes), every edge
    level and the summary numbers are labelled.  Unlike
    :func:`dag_builder.visualize_empty_dag` this keeps the figure close to
    square so two of them fit on a report page.
    """
    topo, succ, pred = db._topological_order(nodes, edges)
    layer = {}
    for u in topo:
        layer[u] = max((layer[p] for p in pred[u]), default=-1) + 1
    n_layer = max(layer.values()) + 1
    n_col = math.ceil(n_layer / per_col)

    # Index of each node inside its layer (most layers hold one node).
    seen, idx = {}, {}
    for u in topo:
        L = layer[u]
        idx[u] = seen.get(L, 0)
        seen[L] = seen.get(L, 0) + 1
    max_per = max(seen.values())

    col_w, sub_x, row_h = 7.0, 3.2, 2.4
    pos = {}
    for u in topo:
        c, r = divmod(layer[u], per_col)
        if c % 2:
            r = per_col - 1 - r
        pos[u] = (c * col_w + idx[u] * sub_x, -r * row_h)

    span_x = (n_col - 1) * col_w + (max_per - 1) * sub_x + 6
    span_y = (per_col - 1) * row_h + 4
    fig_h = fig_w * span_y / span_x
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_title(title, fontsize=11, color="#1E2A36", pad=14)
    ax.text(0.5, 1.01, subtitle, transform=ax.transAxes, ha="center",
            va="bottom", fontsize=8, color="#4A5866")
    ax.axis("off")

    for u, v, ct in edges:
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        ax.add_patch(FancyArrowPatch(
            (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9,
            lw=0.9, color="#7A8794", zorder=1,
            shrinkA=22, shrinkB=22, connectionstyle="arc3,rad=0.06"))
        lbl = f"{levels.get((u, v), '?')}"
        ax.text((x0 + x1) / 2 + 0.18, (y0 + y1) / 2, f"L={lbl}",
                fontsize=5.0, color="#9A5B10", zorder=2,
                bbox=dict(boxstyle="round,pad=0.06", facecolor="white",
                          edgecolor="none", alpha=0.9))

    bw, bh = 3.0, 1.45
    for name, op, d, desc in nodes:
        x, y = pos[name]
        fill = _FILL.get(op, "#EDEFF1")
        ec = _EDGE.get(op, "#5A6672")
        ax.add_patch(FancyBboxPatch(
            (x - bw / 2, y - bh / 2), bw, bh,
            boxstyle="round,pad=0.03,rounding_size=0.08",
            lw=0.9, facecolor=fill, edgecolor=ec, zorder=3))
        ax.text(x, y + 0.28, name, ha="center", va="center",
                fontsize=5.8, fontweight="bold", color="#1E2A36", zorder=4)
        ax.text(x, y - 0.30, f"{op} d={d}", ha="center", va="center",
                fontsize=5.0, color="#3E4B58", zorder=4)

    ax.set_xlim(-3, span_x - 3)
    ax.set_ylim(-span_y + 2, 2)
    ax.set_aspect("equal", adjustable="box")
    plt.tight_layout()
    plt.savefig(filename, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"[ok] wrote {filename}")


def figure(name, get_empty, l_init, l_max, filename, per_col):
    """Solve one instance and draw its compact placed-block figure."""
    nodes, edges = get_empty()
    m = metrics(nodes, edges, l_init, l_max)
    levels = db.evaluate_dag(m["placed_nodes"], m["placed_edges"],
                             l_init, l_max, db.LATENCY)["edge_lvl"]
    title = f"{name} block: optimal placement at L_init = {l_init} (L_max = {l_max})"
    subtitle = (f"f = {m['latency']:.2f} ms   |   #B1 = {m['b1']}   "
                f"#B2 = {m['b2']}   |   depth = {m['depth']}   "
                f"budget = {m['budget']}   |   utilisation = {m['util']:.4f}")
    visualize_compact(m["placed_nodes"], m["placed_edges"], levels,
                      title, subtitle, filename, per_col=per_col)


def plot_level_profiles(filename="attn_placement_panels.png"):
    """Draw the level profile of the optimal attention placements (Figure 2).

    For two input levels, every operator is one point in topological order.
    The vertical segment at an operator shows the level it consumes; orange
    jumps are Bootstrap1/2, blue ticks are Modswitches.  Unlike a full DAG
    drawing, 51 operators still fit in a half-page-width panel at a legible
    font size.
    """
    plt.rcParams.update({"font.family": _serif_font(), "font.size": 8,
                         "mathtext.fontset": "stix"})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for ax, l_init, tag in zip(axes, (1, 9), ("a", "b")):
        nodes, edges = db.get_attn_empty()
        m = metrics(nodes, edges, l_init)
        pn, pe = m["placed_nodes"], m["placed_edges"]
        ev = db.evaluate_dag(pn, pe, l_init, 14, db.LATENCY)
        topo, _, _ = db._topological_order(pn, pe)
        idx = {u: i for i, u in enumerate(topo)}
        op_of = {n: op for n, op, *_ in pn}
        lin, lout = ev["l_in"], ev["l_out"]

        # Faint edges show the DAG; the vertical segments show the level use.
        for u, v, _ in pe:
            ax.plot([idx[u], idx[v]], [lout[u], lin[v]],
                    color="#D5DCE3", lw=0.6, zorder=1)

        for u in topo:
            op, x = op_of[u], idx[u]
            if op in ("Bootstrap1", "Bootstrap2"):
                c = "#C46A12" if op == "Bootstrap1" else "#8C4A0A"
                ax.plot([x, x], [lin[u], lout[u]], color=c, lw=1.5, zorder=3)
                ax.plot(x, lout[u], marker="^", ms=3.2, color=c, zorder=4)
            elif op == "Modswitch":
                ax.plot([x, x], [lout[u], lin[u]], color="#2F6DB0", lw=0.8,
                        ls=(0, (1, 1)), zorder=2)
                ax.plot(x, lout[u], marker="_", ms=3.6, mew=1.2,
                        color="#2F6DB0", zorder=4)
            else:
                ax.plot([x, x], [lout[u], lin[u]], color="#9AA6B2", lw=0.8,
                        zorder=2)
                ax.plot(x, lin[u], marker="o", ms=1.6, color="#5A6672",
                        zorder=3)

        ax.set_title(f"({tag}) $L_{{\\mathrm{{init}}}}={l_init}$: "
                     f"{m['b1']} B1 + {m['b2']} B2", fontsize=9.2)
        ax.set_xlabel("operator index (topological order)", fontsize=8.8)
        ax.tick_params(labelsize=8.2)
        ax.set_xlim(-1, len(topo))
        ax.set_ylim(-0.6, 15.2)
        ax.set_xticks([0, 10, 20, 30, 40, 50])
        ax.set_yticks(range(0, 15, 2))
        ax.grid(axis="y", color="#DDE3E8", lw=0.5, alpha=0.7)
        ax.axhline(14, color="#B03A2E", lw=0.6, ls=(0, (4, 3)), zorder=0)
        ax.axhline(0, color="#B03A2E", lw=0.6, ls=(0, (4, 3)), zorder=0)

    axes[0].set_ylabel("level", fontsize=8.8)
    handles = [
        Line2D([], [], color="#C46A12", lw=1.5, marker="^", ms=3.2, label="B1"),
        Line2D([], [], color="#8C4A0A", lw=1.5, marker="^", ms=3.2, label="B2"),
        Line2D([], [], color="#2F6DB0", lw=0.8, ls=(0, (1, 1)), marker="_",
               ms=3.6, label="Modswitch"),
        Line2D([], [], color="#9AA6B2", lw=0.8, marker="o", ms=1.6,
               label="operator"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
               fontsize=8.2, bbox_to_anchor=(0.5, 1.02), handlelength=1.2,
               columnspacing=1.4)
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 0.93))
    fig.savefig(filename, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[ok] wrote {filename}")


def _serif_font():
    """Return the best available Times-compatible serif font.

    Matplotlib does not always scan the user font directory, so register the
    Microsoft core fonts if they are installed before choosing a family.
    """
    for path in glob.glob(os.path.expanduser(
            "~/.local/share/fonts/mscorefonts/*.[Tt][Tt][Ff]")):
        fm.fontManager.addfont(path)
    available = {f.name for f in fm.fontManager.ttflist}
    for name in ("Times New Roman", "Nimbus Roman", "Liberation Serif"):
        if name in available:
            return name
    return "serif"


def plot_curves(filename="latency_vs_linit.png"):
    """Plot f(L_init) for both blocks and both placements (report Figure 1)."""
    plt.rcParams.update({"font.family": _serif_font(), "font.size": 9.5,
                         "mathtext.fontset": "stix"})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=False)
    for ax, (name, get_empty, get_baseline) in zip(axes, BLOCKS):
        nodes, edges = get_empty()
        xs = list(range(15))
        opt = [metrics(nodes, edges, li)["latency"] for li in xs]
        base = [baseline_latency(get_baseline, li) for li in xs]
        ax.step(xs, opt, where="post", color="#1F4E79", lw=1.8,
                label="exact placement")
        ax.plot(xs, base, "--", color="#A6611A", lw=1.3, label="baseline")
        ax.set_title(f"{name} block", fontsize=9.5)
        ax.set_xlabel(r"$L_{\mathrm{init}}$", fontsize=9.5)
        ax.set_ylabel("estimated latency (ms)", fontsize=9.5)
        ax.set_xticks([0, 3, 6, 9, 12, 14])
        ax.tick_params(labelsize=8.5)
        ax.grid(alpha=0.25, lw=0.5)
        ax.legend(frameon=False, fontsize=8.5, loc="best")
    fig.tight_layout(pad=0.5)
    fig.savefig(filename, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] wrote {filename}")


def main():
    """Print the full-range tables and optionally write the figures."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()

    for name, get_empty, get_baseline in BLOCKS:
        nodes, edges = get_empty()
        print(f"\n=== {name} block (L_max = 14) ===")
        print(f"{'L_init':>6} {'ILP f(ms)':>14} {'#B1':>4} {'#B2':>4} "
              f"{'#B':>4} {'depth':>6} {'budget':>7} {'util':>7} "
              f"{'baseline':>14} {'gain':>8}")
        for li in range(15):
            m = metrics(nodes, edges, li)
            base = baseline_latency(get_baseline, li)
            gain = (base - m["latency"]) / base * 100 if base else float("nan")
            print(f"{li:>6} {m['latency']:>14.4f} {m['b1']:>4} {m['b2']:>4} "
                  f"{m['b1'] + m['b2']:>4} {m['depth']:>6} {m['budget']:>7} "
                  f"{m['util']:>7.4f} {base:>14.4f} {gain:>7.2f}%")

    if not args.no_figures:
        plot_curves()
        figure("Attention", db.get_attn_empty, 1, 14, "attn_ilp_placement_l1.png", 10)
        figure("Attention", db.get_attn_empty, 9, 14, "attn_ilp_placement_l9.png", 10)
        figure("MLP", db.get_mlp_empty, 6, 14, "mlp_ilp_placement_l6.png", 7)
        figure("MLP", db.get_mlp_empty, 14, 14, "mlp_ilp_placement_l14.png", 7)
        plot_level_profiles("attn_placement_panels.png")


if __name__ == "__main__":
    main()
