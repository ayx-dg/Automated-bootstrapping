"""Correctness checks for the model, the reference scorer and the exact solver.

This script is evidence, not part of the solver: it independently enumerates
the handout's six chains on small DAGs, reproduces every published baseline,
and checks that each exact placement is accepted by ``evaluate_dag`` with the
same cost.  It exits non-zero if any check fails.

Run:
    python validate_model.py            # fast checks (~15 s)
    python validate_model.py --ilps     # also cross-check both MILPs (~20 s)
"""

import argparse
import contextlib
import io
import itertools
import math
import sys
from collections import defaultdict, deque

import dag_builder as db
import solver as S

T1, T2 = S.T1, S.T2
FAILURES = []


def check(label, ok, detail=""):
    """Record and print one check."""
    print(f"[{'ok' if ok else 'FAIL'}] {label}" + (f"  {detail}" if detail else ""))
    if not ok:
        FAILURES.append(label)


# --------------------------------------------------------------------------- #
#  Independent implementation of the handout's edge-chain semantics
# --------------------------------------------------------------------------- #
def _topo(nodes, edges):
    names = [n for n, *_ in nodes]
    pred = {n: [] for n in names}
    succ = {n: [] for n in names}
    for u, v, _ in edges:
        pred[v].append(u)
        succ[u].append(v)
    indeg = {n: len(pred[n]) for n in names}
    q = deque(n for n in names if indeg[n] == 0)
    order = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in succ[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    assert len(order) == len(names), "cycle"
    return order, succ


def independent_eval(nodes, edges, chains, l_init, l_max, table):
    """Evaluate one chain assignment directly from the handout definition."""
    op = {n: o for n, o, *_ in nodes}
    d = {n: dd for n, _, dd, *_ in nodes}
    nct = {n: 0 for n in names_of(nodes)}
    for u, v, ct in edges:
        assert nct[u] in (0, ct)
        nct[u] = ct
    order, succ = _topo(nodes, edges)
    out_edges, in_edges = defaultdict(list), defaultdict(list)
    for e in edges:
        out_edges[e[0]].append(e)
        in_edges[e[1]].append(e)

    l_in, delivered = {}, {}
    for u in order:
        x = l_init if not in_edges[u] else min(delivered[e] for e in in_edges[u])
        l_in[u] = x
        y = x - d[u]
        if y < 0 or y > l_max:
            return None
        for e in out_edges[u]:
            chain = chains[e]
            base = y
            if chain[0] in ("B1", "B1M"):
                base = l_max
            elif chain[0] in ("B2", "B2M"):
                base = l_max - 1
            if chain[0] in ("M", "B1M", "B2M"):
                if chain[1] > base:
                    return None
                delivered[e] = chain[1]
            else:
                delivered[e] = base

    total = sum(table[op[n]](l_in[n]) for n in l_in)
    for u in succ:
        if not succ[u]:
            continue
        kinds = {chains[e][0] for e in out_edges[u]}
        if "B1" in kinds or "B1M" in kinds:
            total += nct[u] * T1
        if "B2" in kinds or "B2M" in kinds:
            if nct[u] not in (8, 16):
                return None
            total += (nct[u] // 2) * T2
    return total


def names_of(nodes):
    return [n for n, *_ in nodes]


def chain_options(ct, l_max):
    """The six chains, instantiated for every possible target level."""
    options = [("N",), ("B1",)]
    if ct in (8, 16):
        options.append(("B2",))
    for l in range(l_max + 1):
        options += [("M", l), ("B1M", l)]
        if ct in (8, 16):
            options.append(("B2M", l))
    return options


def brute_force(nodes, edges, l_init, l_max=14):
    best = math.inf
    for combo in itertools.product(*(chain_options(ct, l_max) for _, _, ct in edges)):
        value = independent_eval(nodes, edges, dict(zip(edges, combo)),
                                 l_init, l_max, db.LATENCY)
        if value is not None and value < best:
            best = value
    return None if math.isinf(best) else best


def compare_small(label, nodes, edges):
    """Compare independent enumeration with the DP on a small DAG."""
    bad = []
    for li in (0, 3, 6, 9, 14):
        bf = brute_force(nodes, edges, li)
        summary, _, _ = S.solve_placement(nodes, edges, li)
        dp = summary["latency"] if summary else None
        if (bf is None) != (dp is None) or (bf is not None and abs(bf - dp) > 1e-4):
            bad.append((li, bf, dp))
    check(f"{label} ({len(edges)} edges, L_init=0,3,6,9,14)", not bad, str(bad[:2]))


# --------------------------------------------------------------------------- #
#  Checks
# --------------------------------------------------------------------------- #
def check_latency_table():
    expected = {
        "PCMM1": (366.20, 1797.71), "PCMM2": (104.64, 2262.12),
        "PCMM3": (443.12, 1581.48), "PCMM4": (377.74, 2095.11),
        "CCMM1": (529.58, -159.50), "CCMM2": (98.67, 1566.84),
        "PolyEval1": (142.64, -455.72), "PolyEval2": (145.59, -409.08),
        "PolyEval3": (562.27, 819.37), "PolyEval4": (460.34, 1311.36),
        "Mul": (0.0663, 0.4192), "Add": (0.0034, 0.0379),
        "Conjugate": (0.16, 1.67), "Conjugate back": (0.60, 2.02),
        "Sum": (0.0, 4.06), "Identity": (0.0, 0.0), "Rotate": (0.0, 0.0),
        "Bootstrap1": (0.0, T1), "Bootstrap2": (0.0, T2),
        "Modswitch": (0.0, 0.0),
    }
    bad = []
    for op, (a, b) in expected.items():
        f = db.LATENCY[op]
        if abs((f(1) - f(0)) - a) > 1e-6 or abs(f(0) - b) > 1e-6:
            bad.append(op)
    check(f"handout latency table ({len(expected)} operators)", not bad, str(bad))


def check_scorer_rules():
    ns = [("src", "Identity", 0, ""), ("a", "Identity", 0, ""),
          ("b", "Identity", 0, ""), ("m", "Add", 0, ""),
          ("ms", "Modswitch", 8, "")]
    es = [("src", "ms", 8), ("ms", "a", 8), ("src", "b", 8),
          ("a", "m", 8), ("b", "m", 8)]
    r = db.evaluate_dag(ns, es, 14, 14)
    check("fan-in takes the minimum incoming level", r["l_in"]["m"] == 6,
          f"l_in[m]={r['l_in']['m']}")

    ns = [("u", "Identity", 0, ""), ("v1", "Identity", 0, ""),
          ("v2", "Identity", 0, ""), ("b1", "Bootstrap1", 0, "")]
    es = [("u", "b1", 8), ("b1", "v1", 8), ("b1", "v2", 8)]
    r = db.evaluate_dag(ns, es, 3, 14)
    check("one shared B1 after a fan-out is paid once",
          abs(r["latency"] - 8 * T1) < 1e-6, f"f={r['latency']:.4f}")

    ns = [("u", "Identity", 0, ""), ("b2", "Bootstrap2", 0, ""),
          ("v", "Identity", 0, "")]
    es = [("u", "b2", 8), ("b2", "v", 8)]
    r = db.evaluate_dag(ns, es, 0, 14)
    check("B2 costs #ct/2 pairs and outputs level 13",
          abs(r["latency"] - 4 * T2) < 1e-6
          and r["edge_lvl"][("b2", "v")] == 13,
          f"f={r['latency']:.4f} level={r['edge_lvl'][('b2', 'v')]}")

    ns = [("u", "Identity", 0, ""), ("b2", "Bootstrap2", 0, ""),
          ("v", "Identity", 0, "")]
    es = [("u", "b2", 4), ("b2", "v", 4)]
    try:
        db.evaluate_dag(ns, es, 0, 14)
    except ValueError:
        rejected = True
    else:
        rejected = False
    check("Bootstrap2 on a non-8/16-ciphertext edge is rejected", rejected)

    ns = [("u", "PCMM3", 2, ""), ("v", "Identity", 0, "")]
    check("level underflow is infeasible",
          db.evaluate_dag(ns, [("u", "v", 16)], 0, 14) is None)


def check_handout_baselines():
    cases = [
        ("MLP baseline", db.get_mlp_baseline_inserted, 6, 28130.6497,
         5, 4, 26, 128),
        ("Attention baseline", db.get_attn_baseline_inserted, 9, 53558.1718,
         9, 8, 62, 239),
        ("Attention+MLP baseline", db.get_baseline, 9, 81688.8215,
         14, 12, 88, 361),
    ]
    for label, fn, li, latency, b1, b2, depth, budget in cases:
        nodes, edges = fn()
        r = db.evaluate_dag(nodes, edges, li, 14)
        got = db.budget_of(nodes, edges, li, 14)
        ok = (abs(r["latency"] - latency) < 1e-3
              and got == (b1, b2, budget)
              and db.depth_of(nodes, edges) == depth)
        check(f"{label} reproduces the handout", ok,
              f"f={r['latency']:.4f} (#B1={got[0]}, #B2={got[1]}, "
              f"depth={depth}, budget={got[2]})")


def check_cnn_example():
    from dag_solver_example import solve
    for li, expected_latency, expected_b in ((10, 79.1979, 3), (14, 49.4955, 1)):
        with contextlib.redirect_stdout(io.StringIO()):
            best, ties = solve(li, li)
        latency, boots = best
        check(f"handout CNN example, L_init=L_max={li}",
              abs(latency - expected_latency) < 1e-3 and len(boots) == expected_b,
              f"f={latency:.4f}, #B={len(boots)}, optimal ties={len(ties)}")


def check_small_dags():
    compare_small("single edge, 8 ct, all six chains",
                  [("u", "Identity", 0, ""), ("v", "Mul", 1, "")],
                  [("u", "v", 8)])
    compare_small("single edge, 16 ct, B2 allowed",
                  [("u", "Identity", 0, ""), ("v", "PCMM4", 2, "")],
                  [("u", "v", 16)])
    compare_small("fan-out with shared B1/B2 prefix",
                  [("u", "Identity", 0, ""), ("v1", "Mul", 1, ""),
                   ("v2", "PolyEval2", 5, "")],
                  [("u", "v1", 8), ("u", "v2", 8)])
    compare_small("fan-in minimum with a level drop",
                  [("u1", "Identity", 0, ""), ("u2", "Identity", 0, ""),
                   ("m1", "Mul", 1, ""), ("v", "Add", 0, "")],
                  [("u1", "m1", 8), ("m1", "v", 8), ("u2", "v", 8)])


def check_full_blocks():
    for name, fn in (("MLP", db.get_mlp_empty), ("Attention", db.get_attn_empty)):
        nodes, edges = fn()
        bad = []
        for li in range(15):
            summary, pn, pe = S.solve_placement(nodes, edges, li)
            r = db.evaluate_dag(pn, pe, li, 14)
            if r is None or abs(r["latency"] - summary["latency"]) > 1e-6:
                bad.append(li)
        check(f"{name}, L_init=0..14: model cost equals scorer cost", not bad, str(bad))


def check_transformer_interface():
    """Independently enumerate the chains on the real 2-block handoff path."""
    nodes, edges = S.build_transformer(2)
    keep = {"b0_X_out_mlp", "b1_X_in_attn",
            "b1_Conj_back_X_attn", "b1_X_div2_attn"}
    ns = [n for n in nodes if n[0] in keep]
    es = [e for e in edges if e[0] in keep and e[1] in keep]
    compare_small("transformer K=2 interface chain (8-ct handoff)", ns, es)


def check_union(with_ilps=False):
    """Section 4.6 union: rebuild, re-score, and compare with the MILP."""
    nodes, edges = db.get_union_empty()
    bad = []
    for li in (0, 5, 6, 9, 14):
        summary, pn, pe = S.solve_placement(nodes, edges, li)
        r = db.evaluate_dag(pn, pe, li, 14)
        if (r is None or abs(r["latency"] - summary["latency"]) > 1e-6
                or summary["width"] != 4):
            bad.append(li)
    check(f"union ({len(nodes)} nodes, {len(edges)} edges): DP accepted, width 4",
          not bad, f"L_init={bad}" if bad else "")
    if with_ilps:
        import scipy_ilp as IL
        for li in (0, 9, 14):
            r, _, _ = IL.solve_scipy(nodes, edges, li, 14, time_limit=60)
            s, _, _ = S.solve_placement(nodes, edges, li, 14)
            check(f"SciPy MILP equals DP, union L_init={li}",
                  abs(r["latency"] - s["latency"]) < 1e-4,
                  f"{r['latency']:.4f} vs {s['latency']:.4f}, gap={r['gap']:.5f}")


def check_transformers(with_ilps=False):
    """Rebuild and re-score full chained Transformer DAGs with the scorer."""
    for k in (1, 2, 4, 8):
        nodes, edges = S.build_transformer(k)
        summary, pn, pe = S.solve_placement(nodes, edges, 9, 14)
        r = db.evaluate_dag(pn, pe, 9, 14)
        ok = (r is not None
              and abs(r["latency"] - summary["latency"]) < 1e-6
              and summary["width"] == 4)
        check(f"transformer K={k}: DP placement accepted, width 4", ok,
              f"f={summary['latency']:.4f}, width={summary['width']}")
    if with_ilps:
        import scipy_ilp as IL
        for k in (1, 2):
            nodes, edges = S.build_transformer(k)
            r, _, _ = IL.solve_scipy(nodes, edges, 9, 14, time_limit=60)
            s, _, _ = S.solve_placement(nodes, edges, 9, 14)
            check(f"SciPy MILP equals DP, transformer K={k}",
                  abs(r["latency"] - s["latency"]) < 1e-4,
                  f"{r['latency']:.4f} vs {s['latency']:.4f}")


def check_ilps():
    import orbit_ilp as ORB
    import scipy_ilp as IL
    for name, fn in (("MLP", db.get_mlp_empty), ("Attention", db.get_attn_empty)):
        nodes, edges = fn()
        for li in (1, 6, 14):
            r, _, _ = IL.solve_scipy(nodes, edges, li, 14, time_limit=60)
            s, _, _ = S.solve_placement(nodes, edges, li, 14)
            check(f"SciPy MILP equals DP, {name} L_init={li}",
                  abs(r["latency"] - s["latency"]) < 1e-4,
                  f"{r['latency']:.4f} vs {s['latency']:.4f}")
    nodes, edges = db.get_attn_empty()
    for li in (1, 2):
        r, _, _ = ORB.solve_orbit(nodes, edges, li, 14)
        s, _, _ = S.solve_placement(nodes, edges, li, 14)
        check(f"Orbit MILP equals DP, Attention L_init={li}",
              abs(r["latency"] - s["latency"]) < 1e-4,
              f"{r['latency']:.4f} vs {s['latency']:.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ilps", action="store_true",
                    help="also cross-check both MILP formulations")
    args = ap.parse_args()
    check_latency_table()
    check_scorer_rules()
    check_handout_baselines()
    check_cnn_example()
    check_small_dags()
    check_full_blocks()
    check_transformer_interface()
    check_union(with_ilps=args.ilps)
    check_transformers(with_ilps=args.ilps)
    if args.ilps:
        check_ilps()
    if FAILURES:
        print(f"\n{len(FAILURES)} check(s) failed")
        sys.exit(1)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
