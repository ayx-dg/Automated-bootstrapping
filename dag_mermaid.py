"""Print the Mermaid diagrams embedded in README.md.

The diagrams are generated from the DAGs in ``dag_builder.py`` so the README
cannot drift from the code.  Long edges (spanning more than one layer) are
drawn dotted; they are the residual/skip connections.

Run:
    python dag_mermaid.py            # both diagrams
    python dag_mermaid.py mlp        # MLP block only
    python dag_mermaid.py attention  # attention block only
"""

import sys

import dag_builder as db


def to_mermaid(nodes, edges, suffix):
    """Return a top-to-bottom Mermaid flowchart for one DAG."""
    topo, _, pred = db._topological_order(nodes, edges)
    layer = {}
    for u in topo:
        layer[u] = max((layer[p] for p in pred[u]), default=-1) + 1

    lines = ['%%{init: {"flowchart": {"nodeSpacing": 12, '
             '"rankSpacing": 18}, "themeVariables": {"fontSize": '
             '"12px"}}}%%', "flowchart TB"]
    for name, op, _d, _desc in nodes:
        label = name.removesuffix(suffix)
        lines.append(f'  {name}["{label} · {op}"]')
    for u, v, _ct in edges:
        arrow = "-.->" if layer[v] - layer[u] > 1 else "-->"
        lines.append(f"  {u} {arrow} {v}")
    return "\n".join(lines)


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "mlp"):
        print("### MLP block (21 operators)\n")
        print("```mermaid")
        print(to_mermaid(*db.get_mlp_empty(), "_mlp"))
        print("```\n")
    if which in ("all", "attention"):
        print("### Attention block (51 operators)\n")
        print("```mermaid")
        print(to_mermaid(*db.get_attn_empty(), "_attn"))
        print("```")


if __name__ == "__main__":
    main()
