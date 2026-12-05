"""Experiments reported in the final report (scaling, ablation, joint solving).

Each sub-command is self-contained and prints the exact numbers used in the
report.  All placements are produced by the exact min-sum solver in
``solver.py`` and re-scored with the handout's ``dag_builder.evaluate_dag``.

Run:
    python experiments.py speed              # solver speed: min-fill vs rescan
    python experiments.py scaling            # DP vs SciPy MILP on K blocks
    python experiments.py ablation           # Bootstrap2 on/off
    python experiments.py joint              # joint vs independent blocks
    python experiments.py all                # all of the above

The MILP runs use a wall-clock limit (default 30 s); when the limit is hit the
best incumbent and its MIP gap are printed.  The DP is always run to
completion, so the optimal latency is known even when the MILP stops early.
"""

import argparse
import time

import dag_builder as db
import solver as S
import scipy_ilp as IL

T1, T2 = S.T1, S.T2


def _best_time(fn, repeats=3):
    """Minimum wall-clock time of ``fn`` over a few runs (reduces noise)."""
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t)
    return min(times), out


def speed():
    """Compare the static min-fill bucket DP with the dynamic min-degree DP.

    The dynamic variant is the exact reference implementation that rescans
    every remaining variable and every factor after each elimination; the fast
    variant computes one min-fill order and then processes factor buckets.
    """
    print("instance        nodes  edges  width  minfill_s  dynamic_s  speedup")
    cases = [("union", db.get_union_empty())]
    cases += [(f"K={k}", S.build_transformer(k)) for k in (1, 2, 4, 8, 16, 24, 32)]
    for name, (nodes, edges) in cases:
        tf, sf = _best_time(lambda: S.solve_placement(nodes, edges, 9)[0])
        td, sd = _best_time(lambda: S.solve_placement(nodes, edges, 9,
                                                      order="dynamic")[0], 1)
        assert abs(sf["latency"] - sd["latency"]) < 1e-6
        print(f"{name:12s} {len(nodes):6d} {len(edges):6d} {sf['width']:6d} "
              f"{tf:10.4f} {td:10.4f} {td/tf:7.1f}x")

    print("\nlarge chains (fast solver only)")
    print("instance        nodes  edges  width  minfill_s  latency")
    for k in (64, 128, 192):
        nodes, edges = S.build_transformer(k)
        tf, sf = _best_time(lambda: S.solve_placement(nodes, edges, 9)[0])
        print(f"K={k:<11d} {len(nodes):6d} {len(edges):6d} {sf['width']:6d} "
              f"{tf:10.3f} {sf['latency']:11.2f}")


def scaling(time_limit=30):
    """Compare exact DP and compact MILP on K chained attention+MLP blocks."""
    print("K  nodes  edges  DP_latency  DP_time  MILP_latency  MILP_gap  "
          "MILP_nodes  MILP_time  same")
    for k in (1, 2, 4, 6, 8, 12, 24, 32, 64):
        nodes, edges = S.build_transformer(k)
        t = time.time()
        s, _, _ = S.solve_placement(nodes, edges, 9, 14)
        dp_time = time.time() - t
        if k <= 8:
            t = time.time()
            r, _, _ = IL.solve_scipy(nodes, edges, 9, 14,
                                     time_limit=time_limit)
            milp_time = time.time() - t
            same = abs(r["latency"] - s["latency"]) < 1e-4
            print(f"{k:2d} {len(nodes):5d} {len(edges):6d} "
                  f"{s['latency']:11.4f} {dp_time:8.2f}s "
                  f"{r['latency']:12.4f} {r['gap']:8.5f} "
                  f"{r['nodes']:10d} {milp_time:9.2f}s  {same}")
        else:
            print(f"{k:2d} {len(nodes):5d} {len(edges):6d} "
                  f"{s['latency']:11.4f} {dp_time:8.2f}s "
                  f"{'--':>12} {'--':>8} {'--':>10} {'--':>9}  --")


def ablation():
    """Disable Bootstrap2 (t2 = 1e7) and measure the latency penalty."""
    print("block  L_init  full_f  #B1  #B2  noB2_f  #B1  #B2  penalty")
    for name, get_empty, levels in (
        ("MLP", db.get_mlp_empty, (0, 14)),
        ("Attention", db.get_attn_empty, (0, 6)),
    ):
        nodes, edges = get_empty()
        for li in levels:
            full, pn, pe = S.solve_placement(nodes, edges, li, 14)
            fb1, fb2, _ = db.budget_of(pn, pe, li, 14)
            nob2, pn2, pe2 = S.solve_placement(nodes, edges, li, 14, t2=1e7)
            nb1, nb2, _ = db.budget_of(pn2, pe2, li, 14)
            penalty = (nob2["latency"] - full["latency"]) / full["latency"] * 100
            print(f"{name:9s} {li:2d} {full['latency']:11.4f} {fb1:4d} {fb2:4d} "
                  f"{nob2['latency']:11.4f} {nb1:4d} {nb2:4d} "
                  f"{penalty:7.2f}%")


def joint():
    """Compare joint optimisation of a K=2 chain with independent blocks."""
    nodes1, edges1 = S.build_transformer(1)
    s1, _, _ = S.solve_placement(nodes1, edges1, 9, 14)
    s2, _, _ = S.solve_placement(nodes1, edges1, 0, 14)
    independent = s1["latency"] + s2["latency"]

    nodes2, edges2 = S.build_transformer(2)
    sj, _, _ = S.solve_placement(nodes2, edges2, 9, 14)
    gain = (independent - sj["latency"]) / independent * 100

    print(f"independent: block0@9={s1['latency']:.4f} + "
          f"block1@0={s2['latency']:.4f} = {independent:.4f}")
    print(f"joint K=2:  {sj['latency']:.4f}  gain={gain:.3f}%")
    print(f"interface levels: b0_X_out_mlp={sj['l_in']['b0_X_out_mlp']}, "
          f"b1_X_in_attn={sj['l_in']['b1_X_in_attn']}")
    print(f"bootstrap at b0_X_out_mlp={sj['boot1'].count('b0_X_out_mlp') + sj['boot2'].count('b0_X_out_mlp')}, "
          f"at b1_X_in_attn={sj['boot1'].count('b1_X_in_attn') + sj['boot2'].count('b1_X_in_attn')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command",
                    choices=("speed", "scaling", "ablation", "joint", "all"),
                    nargs="?", default="all")
    ap.add_argument("--time-limit", type=float, default=30.0,
                    help="MILP wall-clock limit in seconds (default 30)")
    args = ap.parse_args()

    if args.command in ("speed", "all"):
        print("=== Speed: static min-fill buckets vs dynamic min-degree rescan ===")
        speed()
    if args.command in ("scaling", "all"):
        print("\n=== Scaling: exact DP vs compact MILP (L_init=9, L_max=14) ===")
        scaling(args.time_limit)
    if args.command in ("ablation", "all"):
        print("\n=== Ablation: Bootstrap2 disabled (t2=1e7) ===")
        ablation()
    if args.command in ("joint", "all"):
        print("\n=== Joint vs independent optimisation (K=2 chain) ===")
        joint()


if __name__ == "__main__":
    main()
