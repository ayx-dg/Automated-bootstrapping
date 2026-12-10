"""Exact bootstrapping-placement solver for FHE Transformer DAGs.

The handout's free Modswitch means a placement is fully described by

* ``R_v`` -- the input level of every node v (R_v >= d_v, sources fixed at
  L_init), and
* ``y_u`` -- the bootstrap chosen at producer u: 0 = none, 1 = Bootstrap1
  (output 14), 2 = Bootstrap2 (output 13, only for #cipher 8 or 16).

For an edge (u, v) the level v receives is capped by ``R_u - d_u`` when
``y_u = 0``, by 14 when ``y_u = 1`` and by 13 when ``y_u = 2``; any surplus is
switched down for free.  Hence the only coupling constraint is

    R_v <= cap(u, y_u, R_u).

All latency functions are affine and increasing, so this is a discrete
min-sum problem over 15-valued level variables and 3-valued bootstrap
variables, with one ternary factor per edge.  Its factor graph has small
treewidth (3 for the MLP block, 4 for the attention block and for chained
Transformer DAGs), so min-sum variable elimination (bucket elimination)
solves it *exactly* in time linear in the number of nodes.  MILP is not
needed for the final results.

The result is rebuilt as an inserted DAG and checked with the handout's
``evaluate_dag`` before it is reported.  ``solve_greedy`` is kept only as
the weak baseline used by ``comparison.py``.

Run:
    python solver.py                  # L_init = 0..14, MLP and attention
    python solver.py --chain 8        # 8 attention+MLP blocks, exact
"""

import argparse
import heapq
import time

import numpy as np

import dag_builder as db
from dag_builder import (
    LATENCY, evaluate_dag, depth_of, budget_of,
    get_attn_empty, get_mlp_empty, get_union_empty,
    get_mlp_baseline_inserted, get_attn_baseline_inserted, get_baseline,
)

INF = 1e18
T1, T2 = 1040.15, 1293.13           # per-ciphertext Bootstrap1 / per-pair Bootstrap2


# --------------------------------------------------------------------------- #
#  Exact solver: min-sum variable elimination
# --------------------------------------------------------------------------- #
def _affine(f):
    """Coefficients (a, b) of a latency function f(l) = a*l + b."""
    b = float(f(0))
    a = float(f(1)) - b
    if abs(float(f(2)) - (2 * a + b)) > 1e-6:
        raise ValueError("latency function is not affine")
    return a, b


def _elimination_order(dom, factors):
    """Greedy min-fill elimination order on the primal factor graph.

    A static order is computed once instead of rescanning every remaining
    variable and every factor after each elimination.  The heap is lazy:
    entries are recomputed on pop, so fill edges added by earlier eliminations
    are always taken into account.  For the Transformer DAGs the induced width
    stays at 4, so the order itself is a small fraction of the runtime.
    """
    adj = {v: set() for v in dom}
    for vs, _ in factors:
        for a in vs:
            adj[a].update(x for x in vs if x != a)

    def fill_count(v):
        """Number of missing edges among the current neighbours of v."""
        nb = list(adj[v])
        missing = 0
        for i, a in enumerate(nb):
            na = adj[a]
            for b in nb[i + 1:]:
                if b not in na:
                    missing += 1
        return missing

    seq, heap = 0, []
    for v in dom:
        heapq.heappush(heap, (fill_count(v), len(adj[v]),
                              len(dom[v]), seq, v))
        seq += 1

    alive, order = set(dom), []
    while alive:
        fill, deg, dsize, _, v = heapq.heappop(heap)
        if v not in alive:
            continue
        # The graph only gains edges, but both fill and degree can change in
        # either direction when a neighbour is contracted.  Recompute and
        # re-queue if the stored key is stale.
        f2, d2 = fill_count(v), len(adj[v])
        if f2 != fill or d2 != deg:
            heapq.heappush(heap, (f2, d2, dsize, seq, v))
            seq += 1
            continue

        order.append(v)
        alive.remove(v)
        nb = list(adj[v])
        for i, a in enumerate(nb):
            aa = adj[a]
            for b in nb[i + 1:]:
                if b not in aa:
                    aa.add(b)
                    adj[b].add(a)
        for a in nb:
            adj[a].discard(v)
        del adj[v]
        for a in nb:
            if a in alive:
                heapq.heappush(heap, (fill_count(a), len(adj[a]),
                                      len(dom[a]), seq, a))
                seq += 1
    return order


def _combine_bucket(bucket, v, dom):
    """Sum the factors in one bucket and minimise over ``v``.

    Returns the remaining scope, the argmin table (indexed by that scope,
    in order) and the reduced factor value.
    """
    scope = [v]
    for vs, _ in bucket:
        for x in vs:
            if x != v and x not in scope:
                scope.append(x)
    sc_pos = {x: j for j, x in enumerate(scope)}
    shape = [len(dom[x]) for x in scope]
    prod = np.zeros(shape, float)
    for vs, arr in bucket:
        # Move v to axis 0, then put every remaining axis where it belongs.
        axes, full = [0] * len(scope), []
        for j, x in enumerate(vs):
            axes[sc_pos[x]] = j
            full.append(shape[sc_pos[x]])
        k = 0
        for p, x in enumerate(scope):
            if x not in vs:
                axes[p] = len(vs) + k
                full.append(1)
                k += 1
        prod += arr.reshape(full).transpose(axes)

    return scope[1:], np.argmin(prod, axis=0), np.min(prod, axis=0)


def _eliminate_static(dom, factors):
    """Bucket elimination with one static min-fill order (fast path)."""
    t0 = time.perf_counter()
    order = _elimination_order(dom, factors)
    t1 = time.perf_counter()
    pos = {v: i for i, v in enumerate(order)}
    buckets = [[] for _ in order]
    for vs, arr in factors:
        i = min(pos[v] for v in vs)
        buckets[i].append((vs, arr))

    back, width, total = {}, 0, 0.0
    for i, v in enumerate(order):
        bucket = buckets[i]
        if not bucket:
            back[v] = ((), np.array(0))
            continue
        new_scope, arg, value = _combine_bucket(bucket, v, dom)
        back[v] = (new_scope, arg)
        width = max(width, len(new_scope))
        if new_scope:
            j = min(pos[x] for x in new_scope)
            buckets[j].append((new_scope, value))
        else:
            total += float(value)
    return total, back, width, order, t1 - t0


def _eliminate_dynamic(dom, factors):
    """Reference order: rescan every factor for the min-degree variable.

    Kept as a reproducible baseline for the speed comparison.  It is exact but
    costs O(V^2) scope scans, which dominates on long chains.
    """
    remaining, back, width, order = set(dom), {}, 0, []
    while remaining:
        deg = {v: 0 for v in remaining}
        for vs, _ in factors:
            for v in vs:
                deg[v] += len(vs) - 1
        v = min(remaining, key=lambda x: (deg[x], len(dom[x]), str(x)))
        bucket = [f for f in factors if v in f[0]]
        factors = [f for f in factors if v not in f[0]]
        remaining.remove(v)
        order.append(v)
        if not bucket:
            back[v] = ((), np.array(0))
            continue
        new_scope, arg, value = _combine_bucket(bucket, v, dom)
        back[v] = (new_scope, arg)
        width = max(width, len(new_scope))
        factors.append((new_scope, value))
    total = sum(float(f[1]) for f in factors if not f[0])
    return total, back, width, order, 0.0


def solve_placement(nodes, edges, l_init, l_max=14, latency=None,
                    t1=T1, t2=T2, order="minfill"):
    """Find the exact minimum-latency placement.

    Returns ``(summary, placed_nodes, placed_edges)``.  ``summary`` has
    ``latency``, ``l_in``, ``boot1``/``boot2`` (producers), ``width`` (largest
    factor scope during elimination), ``checked`` (model cost == scorer) and
    phase timings.  The handout scorer's ``None`` (level underflow) means
    infeasible.

    The solver is min-sum variable elimination: a static min-fill order is
    computed once on the primal factor graph, then each variable is eliminated
    in a bucket.  This is linear in the number of nodes for a fixed treewidth;
    chained Transformer blocks keep width 4.  ``order="dynamic"`` selects the
    slower reference min-degree rescanning used only for the speed comparison.
    """
    t_start = time.perf_counter()
    table = LATENCY if latency is None else latency
    names = [n for n, *_ in nodes]
    op = {n: o for n, o, *_ in nodes}
    d = {n: dd for n, _, dd, *_ in nodes}
    nct = {n: 0 for n in names}
    for u, v, ct in edges:
        if nct[u] not in (0, ct):
            raise ValueError(f"Producer {u} has inconsistent ciphertext counts")
        nct[u] = ct

    preds, succ = {n: [] for n in names}, {n: [] for n in names}
    for u, v, _ in edges:
        preds[v].append(u)
        succ[u].append(v)

    # Variables and factors.  ('R', v) = input level, ('Y', u) = bootstrap.
    dom, factors = {}, []
    for n in names:
        a, b = _affine(table[op[n]])
        var = ("R", n)
        xs = np.arange(d[n], l_max + 1)
        dom[var] = xs.tolist()
        cost = a * xs + b
        if not preds[n]:                      # block input is fixed
            cost = np.where(xs == l_init, cost, INF)
        factors.append(([var], cost.astype(float)))
    for u in names:
        if succ[u] and nct[u]:
            var = ("Y", u)
            dom[var] = [0, 1, 2] if nct[u] in (8, 16) else [0, 1]
            costs = [0.0, nct[u] * t1, (nct[u] // 2) * t2]
            factors.append(([var], np.array(costs[:len(dom[var])], float)))
    for u, v, _ in edges:
        ru = np.asarray(dom[("R", u)])
        rv = np.asarray(dom[("R", v)])
        ys = np.asarray(dom.get(("Y", u), [0]))
        # cap[r, y] = output cap of producer u at input level r and choice y.
        cap = np.where(ys[None, :] == 1, l_max,
                       np.where(ys[None, :] == 2, l_max - 1, ru[:, None] - d[u]))
        arr = np.where(rv[None, None, :] <= cap[:, :, None], 0.0, INF)
        vs = [("R", u)] + ([("Y", u)] if ("Y", u) in dom else []) + [("R", v)]
        factors.append((vs, arr))

    t_built = time.perf_counter()
    if order == "dynamic":
        total, back, width, elimination_order, order_s = _eliminate_dynamic(dom, factors)
    else:
        total, back, width, elimination_order, order_s = _eliminate_static(dom, factors)
    t_eliminated = time.perf_counter()
    if total >= INF / 2:
        return None, [], []

    # Backtrack in reverse elimination order.
    assign = {}
    for v in reversed(elimination_order):
        scope, am = back[v]
        assign[v] = int(am) if not scope else int(am[tuple(assign[x] for x in scope)])
    levels = {n: dom[("R", n)][assign[("R", n)]] for n in names}
    boots = {u: dom[("Y", u)][assign[("Y", u)]] for u in names if ("Y", u) in dom}

    # Rebuild the inserted DAG and verify with the handout's reference scorer.
    placed_nodes, placed_edges = list(nodes), []
    made_boots, made_mods = {}, {}
    for u in names:
        if boots.get(u) == 1:
            name = f"{u}_B1"
            made_boots[u] = name
            placed_nodes.append((name, "Bootstrap1", 0, "B1"))
            placed_edges.append((u, name, nct[u]))
        elif boots.get(u) == 2:
            name = f"{u}_B2"
            made_boots[u] = name
            placed_nodes.append((name, "Bootstrap2", 0, "B2"))
            placed_edges.append((u, name, nct[u]))
    for u, v, ct in edges:
        y = boots.get(u, 0)
        cap = l_max if y == 1 else (l_max - 1 if y == 2 else levels[u] - d[u])
        target = levels[v]
        if cap < target:
            raise AssertionError((u, v, cap, target))
        src = made_boots[u] if y else u
        if cap > target:
            key = (src, target)
            if key not in made_mods:
                name = f"{src}_M{target}"
                made_mods[key] = name
                placed_nodes.append((name, "Modswitch", cap - target, "M"))
                placed_edges.append((src, name, ct))
            src = made_mods[key]
        placed_edges.append((src, v, ct))

    res = evaluate_dag(placed_nodes, placed_edges, l_init, l_max, table)
    if res is None or abs(res["latency"] - total) > 1e-4:
        raise AssertionError(("scorer mismatch", total, res and res["latency"]))
    summary = {
        "latency": res["latency"], "l_in": levels,
        "boot1": [u for u in names if boots.get(u) == 1],
        "boot2": [u for u in names if boots.get(u) == 2],
        "width": width, "checked": True, "order": order,
        "build_s": t_built - t_start,
        "order_s": order_s,
        "elim_s": t_eliminated - t_built - order_s,
        "total_s": time.perf_counter() - t_start,
    }
    return summary, placed_nodes, placed_edges


# --------------------------------------------------------------------------- #
#  Legacy greedy baseline (kept for comparison.py)
# --------------------------------------------------------------------------- #
def get_inserted(nodes, edges, booted, share_prefixes=True):
    """Rebuild the inserted DAG for a set of bootstrapped edges."""
    result_nodes, result_edges = list(nodes), []
    shared = {}
    for u, v, ct in edges:
        if (u, v) not in booted:
            result_edges.append((u, v, ct))
            continue
        key = u if share_prefixes else (u, v)
        if key not in shared:
            name = f"greedy_boot_{len(shared):03}"
            shared[key] = (name, ct)
            result_nodes.append((name, "Bootstrap1", 0, "B1 after producer"))
            result_edges.append((u, name, ct))
        name, original_ct = shared[key]
        if original_ct != ct:
            raise ValueError("Inconsistent ciphertext counts at fan-out")
        result_edges.append((name, v, ct))
    return result_nodes, result_edges


def solve_greedy(nodes, edges, l_init, l_max, latency, share_prefixes=True):
    """Steepest-descent B1-only greedy search (weak baseline)."""
    booted = {(u, v) for u, v, _ in edges}
    table = dict(latency)

    def evaluate(chosen):
        n2, e2 = get_inserted(nodes, edges, chosen, share_prefixes)
        return evaluate_dag(n2, e2, l_init, l_max, table)

    res = evaluate(booted)
    if res is None:
        return None, []
    best = res["latency"]
    while True:
        cand = None
        for edge in sorted(booted):
            r = evaluate(booted - {edge})
            if r is not None and r["latency"] < best - 1e-9:
                if cand is None or r["latency"] < cand[0]:
                    cand = (r["latency"], booted - {edge})
        if cand is None:
            break
        best, booted = cand
    return (best, sorted(booted)), [(best, sorted(booted))]


def report_baseline_mlp():
    """Print the handout MLP baseline latency at L_init = 1."""
    nodes, edges = get_mlp_baseline_inserted()
    print("baseline of mlp is:", evaluate_dag(nodes, edges, 1, 14, LATENCY)["latency"])


def report_baseline_attn():
    """Print the handout attention baseline latency at L_init = 1."""
    nodes, edges = get_attn_baseline_inserted()
    print("baseline of attention is:", evaluate_dag(nodes, edges, 1, 14, LATENCY)["latency"])


# --------------------------------------------------------------------------- #
#  Experiments / CLI
# --------------------------------------------------------------------------- #
def full_range():
    """Print the Section 4.4 table for both blocks, L_init = 0..14."""
    for name, get_empty, get_baseline in (
        ("MLP", get_mlp_empty, get_mlp_baseline_inserted),
        ("Attention", get_attn_empty, get_attn_baseline_inserted),
    ):
        nodes, edges = get_empty()
        print(f"\n=== {name} block (L_max = 14) ===")
        print(f"{'L_init':>6} {'latency':>14} {'#B1':>4} {'#B2':>4} {'#B':>4} "
              f"{'depth':>6} {'budget':>7} {'util':>7} {'baseline':>14} {'gain':>8}")
        for li in range(15):
            s, pn, pe = solve_placement(nodes, edges, li)
            b1, b2, budget = budget_of(pn, pe, li, 14)
            depth = depth_of(pn, pe)
            bn, be = get_baseline()
            base = evaluate_dag(bn, be, li, 14, LATENCY)["latency"]
            gain = (base - s["latency"]) / base * 100
            print(f"{li:>6} {s['latency']:>14.4f} {b1:>4} {b2:>4} {b1+b2:>4} "
                  f"{depth:>6} {budget:>7} {depth/budget:>7.4f} "
                  f"{base:>14.4f} {gain:>7.2f}%")


def union_range():
    """Print the 71-node attention+MLP union table, L_init = 0..14."""
    nodes, edges = get_union_empty()
    bn, be = get_baseline()
    print(f"\n=== Attention + MLP union, {len(nodes)} nodes / {len(edges)} edges "
          f"(L_max = 14) ===")
    print(f"{'L_init':>6} {'latency':>14} {'#B1':>4} {'#B2':>4} {'#B':>4} "
          f"{'depth':>6} {'budget':>7} {'util':>7} {'baseline':>14} {'gain':>8} "
          f"{'time':>8}")
    for li in range(15):
        s, pn, pe = solve_placement(nodes, edges, li)
        b1, b2, budget = budget_of(pn, pe, li, 14)
        depth = depth_of(pn, pe)
        base = evaluate_dag(bn, be, li, 14, LATENCY)["latency"]
        gain = (base - s["latency"]) / base * 100
        print(f"{li:>6} {s['latency']:>14.4f} {b1:>4} {b2:>4} {b1+b2:>4} "
              f"{depth:>6} {budget:>7} {depth/budget:>7.4f} "
              f"{base:>14.4f} {gain:>7.2f}% {s['total_s']:>7.3f}s")


def build_transformer(blocks):
    """Chain K attention+MLP blocks, each handing its output to the next."""
    nodes, edges = [], []
    for b in range(blocks):
        an, ae = get_attn_empty()
        mn, me = get_mlp_empty()
        p = f"b{b}_"
        nodes += [(p + n, o, d, s) for n, o, d, s in an]
        nodes += [(p + n, o, d, s) for n, o, d, s in mn]
        edges += [(p + u, p + v, c) for u, v, c in ae]
        edges += [(p + u, p + v, c) for u, v, c in me]
        edges.append((p + "X_out_attn", p + "X_in_mlp", 8))
        if b + 1 < blocks:
            edges.append((p + "X_out_mlp", f"b{b+1}_X_in_attn", 8))
    return nodes, edges


def chain(blocks, l_init):
    """Solve a chained Transformer exactly and print its summary."""
    nodes, edges = build_transformer(blocks)
    s, pn, pe = solve_placement(nodes, edges, l_init)
    b1, b2, budget = budget_of(pn, pe, l_init, 14)
    print(f"K={blocks} nodes={len(nodes)} edges={len(edges)} "
          f"latency={s['latency']:.4f} ms #B1={b1} #B2={b2} "
          f"depth={depth_of(pn, pe)} budget={budget} "
          f"width={s['width']} time={s['total_s']:.3f}s "
          f"(build {s['build_s']:.3f}s / order {s['order_s']:.3f}s / "
          f"elim {s['elim_s']:.3f}s) scorer={s['checked']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--chain", type=int, metavar="K",
                    help="solve K chained attention+MLP blocks exactly")
    ap.add_argument("--l-init", type=int, default=9,
                    help="input level for --chain/--union (default 9)")
    ap.add_argument("--union", action="store_true",
                    help="print the 71-node attention+MLP union table")
    args = ap.parse_args()
    if args.chain:
        chain(args.chain, args.l_init)
    elif args.union:
        union_range()
    else:
        full_range()


if __name__ == "__main__":
    main()
