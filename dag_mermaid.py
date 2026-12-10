"""Generate the Mermaid source for the README placement diagrams.

The README embeds pre-rendered SVG because GitHub does not render Mermaid
inside a collapsed ``<details>`` block.  This script is the source of truth:
it solves the shown instances (L_init = 1) and writes one ``.mmd`` file per
diagram under ``docs/dags/``.

Run:
    python dag_mermaid.py

To refresh the SVGs after changing the solver or the DAGs:
    npx @mermaid-js/mermaid-cli -i docs/dags/mlp_placement.mmd -o docs/dags/mlp_placement.svg
    npx @mermaid-js/mermaid-cli -i docs/dags/attention_placement.mmd -o docs/dags/attention_placement.svg
    npx @mermaid-js/mermaid-cli -i docs/dags/transformer_k2.mmd -o docs/dags/transformer_k2.svg
"""

from collections import Counter
from pathlib import Path

import dag_builder as db
from solver import build_transformer, solve_placement

L_INIT = 1
OUT = Path(__file__).with_name("docs") / "dags"


def placed_mermaid(nodes, edges, suffix):
    """Overlay the exact placement on the empty DAG.

    B1/B2 producers are filled orange/brown and tagged in the node label;
    a Modswitch is shown as a blue edge labelled ``M<level>``.  The original
    node/edge layout is unchanged, so the drawing stays compact.
    """
    summary, placed_nodes, _ = solve_placement(nodes, edges, L_INIT)
    topo, _, pred = db._topological_order(nodes, edges)
    layer = {}
    for u in topo:
        layer[u] = max((layer[p] for p in pred[u]), default=-1) + 1

    b1, b2 = set(summary["boot1"]), set(summary["boot2"])
    level = summary["l_in"]
    placed_names = {n for n, *_ in placed_nodes}

    lines = ["flowchart TB"]
    for name, op, _d, _desc in nodes:
        label = f"{name.removesuffix(suffix)} · {op}"
        if name in b1:
            label += " [B1]"
        elif name in b2:
            label += " [B2]"
        lines.append(f'  {name}["{label}"]')

    lines += [
        "  classDef b1 fill:#FDE2B6,stroke:#B9741A,stroke-width:2px",
        "  classDef b2 fill:#F6C98B,stroke:#95550A,stroke-width:2px",
    ]
    if b1:
        lines.append("  class " + ",".join(sorted(b1)) + " b1")
    if b2:
        lines.append("  class " + ",".join(sorted(b2)) + " b2")

    colors = []
    for u, v, _ct in edges:
        refresh = "B1" if u in b1 else ("B2" if u in b2 else "")
        src = f"{u}_B1" if u in b1 else (f"{u}_B2" if u in b2 else u)
        target = level[v]
        mod = f"{src}_M{target}" in placed_names
        chain = "+".join(x for x in (refresh, f"M{target}" if mod else "") if x)
        arrow = "-.->" if layer[v] - layer[u] > 1 else "-->"
        label = f"|{chain}| " if chain else ""
        lines.append(f"  {u} {arrow} {label}{v}")
        colors.append("#B9741A" if refresh == "B1" else
                      "#95550A" if refresh == "B2" else
                      "#2F6DB0" if mod else "#7A8794")
    for i, color in enumerate(colors):
        if color != "#7A8794":
            lines.append(f"  linkStyle {i} stroke:{color},stroke-width:2.5px")
    return "\n".join(lines) + "\n"


def transformer_summary(blocks=2):
    """One box per attention/MLP sub-block, with placement counts."""
    nodes, edges = build_transformer(blocks)
    summary, placed_nodes, placed_edges = solve_placement(nodes, edges, L_INIT)
    levels = db.evaluate_dag(placed_nodes, placed_edges, L_INIT, 14)["edge_lvl"]

    lines = ["flowchart LR"]
    for b in range(blocks):
        for kind, tag in (("attn", "Attention"), ("mlp", "MLP")):
            ops = Counter(op for n, op, *_ in placed_nodes
                          if n.startswith(f"b{b}_") and f"_{kind}" in n)
            label = (f"{tag} block {b}<br/>{ops['Bootstrap1']} B1 · "
                     f"{ops['Bootstrap2']} B2 · {ops['Modswitch']} M")
            lines.append(f'  {kind}{b}["{label}"]')
    lines += [
        "  classDef attn fill:#E8F0FA,stroke:#2F6DB0,stroke-width:2px",
        "  classDef mlp fill:#EAF3E6,stroke:#4F7A45,stroke-width:2px",
        "  class " + ",".join(f"attn{b}" for b in range(blocks)) + " attn",
        "  class " + ",".join(f"mlp{b}" for b in range(blocks)) + " mlp",
    ]
    for b in range(blocks):
        lines.append(f'  attn{b} -->|"L={levels[(f"b{b}_X_out_attn", f"b{b}_X_in_mlp")]}"| mlp{b}')
        if b + 1 < blocks:
            lines.append(
                f'  mlp{b} -->|"L={levels[(f"b{b}_X_out_mlp", f"b{b + 1}_X_in_attn")]}, '
                f'no refresh"| attn{b + 1}')
    return "\n".join(lines) + "\n", summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    specs = [
        ("mlp_placement", db.get_mlp_empty(), "_mlp"),
        ("attention_placement", db.get_attn_empty(), "_attn"),
    ]
    for filename, (nodes, edges), suffix in specs:
        text = placed_mermaid(nodes, edges, suffix)
        (OUT / f"{filename}.mmd").write_text(text)
        print(f"[ok] wrote {OUT / (filename + '.mmd')}")
    text, summary = transformer_summary()
    (OUT / "transformer_k2.mmd").write_text(text)
    print(f"[ok] wrote {OUT / 'transformer_k2.mmd'}")
    print(f"K=2 L_init={L_INIT} latency={summary['latency']:.4f} ms")


if __name__ == "__main__":
    main()
