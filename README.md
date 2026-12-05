# Automated Bootstrapping Placement

## What this code is about

This repository studies **where to insert FHE Bootstrap operations in an
encrypted MLP / attention / Transformer block** so that every operator receives
enough levels while the estimated latency is minimized.  A ciphertext enters a
block at level `L_init <= L_max = 14`; multiplications and polynomial
evaluations consume levels, and a Bootstrap restores them at a cost roughly
four orders of magnitude above an addition.  For every edge we choose one of
the six chains `{}`, `B1`, `B2`, `M(l)`, `B1M(l)`, `B2M(l)` so that the block
is feasible for every `L_init = 0..14` at minimum latency.

The DAGs, the affine latency table and the *reference scorer*
(`evaluate_dag`, `depth_of`, `budget_of`) are the ones supplied in the handout
and live unchanged in `dag_builder.py`.  The final report is
[`final_report.pdf`](final_report.pdf).

## Method in one paragraph

`solver.py` solves the problem **exactly** by min-sum variable elimination
(bucket elimination).  A placement is described by a level variable `R_v` per
node and a bootstrap choice `y_u ∈ {none, B1, B2}` per producer; the free
Modswitch means the only coupling is `R_v <= cap(u, y_u, R_u)`, where `cap` is
`R_u - d_u`, `14` or `13`.  Latencies are affine and increasing, so every
factor is a small table over at most four variables.  The factor graph of the
handout blocks has treewidth 3 (MLP) or 4 (attention, chained Transformer),
which makes elimination exact and linear in the number of blocks.  Every
solution is rebuilt as an inserted DAG and re-scored with
`dag_builder.evaluate_dag()` before it is reported.  The two MILPs in
`scipy_ilp.py` and `orbit_ilp.py` are kept as independent cross-checks and as
the scaling experiment, not as the production solver.

## Setup

Requires **Python 3.12 or newer** and [`uv`](https://docs.astral.sh/uv/)
(the lock file was generated with uv 0.11.4):

```sh
git clone https://github.com/ayx-dg/Automated-bootstrapping.git
cd Automated-bootstrapping
git checkout final
uv sync                 # scipy 1.18.1, matplotlib 3.11.2, numpy, ...
```

Prefix every command below with `uv run`, or activate the environment once
with `. .venv/bin/activate`.  `requirements.txt` lists the same two direct
dependencies for plain `pip`; `uv.lock` is the pinned environment used for the
submitted results.  The system Python (`/usr/bin/python`) with SciPy and
Matplotlib installed also works.

## Reproducing the results in the report

Runtimes are wall-clock times on the machine used for the report (a laptop
CPU); they are indicative, not part of the result.

### 1. Correctness checks (Section 3.5, about 4 s; 8 s with `--ilps`)

```sh
uv run python validate_model.py
uv run python validate_model.py --ilps
```

Checks the 20-entry latency table against the handout, the scorer rules
(fan-in minimum, shared prefix paid once, B2 cost/output level, underflow), the
three published baselines, the handout CNN example, independent enumeration of
the six chains against the DP on small DAGs, and the DP-to-scorer cost
invariant for all 30 full-block instances.  `--ilps` additionally compares both
MILPs with the DP.  Expected final line: `all checks passed`.

### 2. Tables 1–2 — full range `L_init = 0..14` (about 1 s)

```sh
uv run python solver.py
```

One 15-row table per block: latency `f`, per-ciphertext counts `#B1`/`#B2`
(`#B = #B1 + #B2`), level-cost `depth`, budget, `utilisation = depth/budget`,
level-agnostic baseline and gain.  Expected excerpt:

```
=== MLP block (L_max = 14) ===
L_init        latency  #B1  #B2   #B  depth  budget    util       baseline     gain
     0     26069.9524    4    4    8     26     108  0.2407     28129.6897    7.32%
     1     26069.9524    4    4    8     26     109  0.2385     28129.8497    7.32%
    ...   (rows 2..13 have the same latency 26069.9524)                       ...
    14     21911.5924    0    4    4     26      66  0.3939     28131.9297   22.11%

=== Attention block (L_max = 14) ===
L_init        latency  #B1  #B2   #B  depth  budget    util       baseline     gain
     0     45698.2664   10    8   18     62     244  0.2541     53558.1718   14.68%
     1     45698.2664   10    8   18     62     245  0.2531     53558.1718   14.68%
    ...   (rows 2..5 have the same latency 45698.2664)                        ...
     6     41537.6664    6    8   14     62     194  0.3196     53558.1718   22.44%
    ...   (rows 7..14 have the same latency 41537.6664)                       ...
    14     41537.6664    6    8   14     62     202  0.3069     53558.1718   22.44%
```

### 3. Figure 1 and placed-block figures (about 6 s)

```sh
uv run python full_range.py                  # tables + all figures
uv run python full_range.py --no-figures     # tables only (about 4 s)
```

Writes `latency_vs_linit.png` (Figure 1: exact latency versus `L_init`, both
blocks, compared with the baseline) and four compact placed-block figures:
`attn_ilp_placement_l1.png`, `attn_ilp_placement_l9.png`,
`mlp_ilp_placement_l6.png`, `mlp_ilp_placement_l14.png`.  Every figure shows
every node, every inserted operator (orange = B1/B2, blue = Modswitch), the
delivered level of every edge, and the summary numbers, as required by the
handout.  The tables printed by this command are the same optimal values as
`solver.py` (the ILP is an independent cross-check).

### 4. Four-way comparison on the attention block (about 3 s)

```sh
uv run python scipy_ilp.py --compare
```

```
L_init  L_max          Orbit          SciPy         Greedy       Baseline
     1     14     45698.2664     45698.2664     82342.5385     53558.1718
     2     14     45698.2664     45698.2664     79784.7229     53558.1718
```

The two exact formulations agree; greedy is B1-only and never uses B2 or
Modswitch.

### 5. Greedy versus baseline, six cases (about 3 s)

```sh
uv run python comparison.py
```

Prints the baseline, the B1-only greedy latency and its *negative* improvement
for `L_init = 1, 2` and `L_max = 14, 15, 16`.  At `L_max = 14`, greedy is
`82,342.5385` / `79,784.7229` ms against a `53,558.1718` ms baseline
(`-53.74%` / `-48.97%`).  `L_max = 15, 16` are extrapolations kept only for
this comparison; the report uses `L_max = 14`.

### 6. MILP scaling on chained Transformer blocks (about 90 s)

```sh
uv run python experiments.py scaling
```

Solves `K` attention+MLP blocks as one connected DAG at `L_init = 9`,
`L_max = 14`, comparing the exact DP with the compact MILP (30 s limit).
Expected output from the report run:

```
K  nodes  edges  DP_latency  DP_time  MILP_latency  MILP_gap  MILP_nodes  MILP_time  same
 1     72     82  67607.6188     0.02s   67607.6188  0.00000          1      0.17s  True
 2    144    165 135964.9335     0.07s  135964.9335  0.00000         45      1.29s  True
 4    288    331 272679.5629     0.23s  272679.5629  0.00000       2519     22.28s  True
 6    432    497 409394.1923     0.54s  409394.1923  0.00779       1675     30.08s  True
 8    576    663 546108.8217     0.94s  546108.8217  0.01448        299     30.13s  True
12    864    995 819538.0805     1.95s           --       --         --        --  --
24   1728   1991 1639825.8569    7.96s           --       --         --        --  --
```

K=6 and K=8 hit the 30 s limit; the incumbent already equals the DP optimum,
but optimality is not certified.  The DP stays below 10 s at K=24.

### 7. Bootstrap2 ablation (about 1 s)

```sh
uv run python experiments.py ablation
```

Re-solves with `t2 = 1e7`, i.e. Bootstrap2 effectively forbidden:

```
block  L_init  full_f  #B1  #B2  noB2_f  #B1  #B2  penalty
MLP        0  26069.9524    4    4  29218.6324   12    0   12.08%
MLP       14  21911.5924    0    4  25060.2724    8    0   14.37%
Attention  0  45698.2664   10    8  50743.2025   23    0   11.04%
Attention  6  41537.6664    6    8  46582.6025   19    0   12.15%
```

### 8. Joint versus independent blocks (about 1 s)

```sh
uv run python experiments.py joint
```

```
independent: block0@9=67607.6188 + block1@0=71768.2188 = 139375.8376
joint K=2:  135964.9335  gain=2.447%
interface levels: b0_X_out_mlp=6, b1_X_in_attn=6
```

Solving the two blocks as one graph keeps the interface at level 6 and avoids
a refresh that the independent solution pays.

### 9. One chained Transformer (about 1 s per command)

```sh
uv run python solver.py --chain 8 --l-init 9
```

Prints `K`, node/edge counts, latency, `#B1`, `#B2`, depth, budget, elimination
width and runtime; `width=4` for every K.  Example:
`K=8 ... latency=546108.8217 ms ... width=4 ... scorer=True`.

### 10. Handout utility figures (optional)

```sh
uv run python dag_builder.py
```

Regenerates `mlp_empty_dag.png`, `attn_empty_dag.png`,
`baseline_inserted_dag.png` and `baseline_level_dag.png`.

## Files

- `dag_builder.py` — handout DAGs, latency table and reference scorer
- `solver.py` — exact min-sum variable-elimination solver; Transformer builder
  and the legacy B1-only greedy baseline
- `scipy_ilp.py` — compact chain-prefix MILP cross-check (HiGHS via SciPy)
- `orbit_ilp.py` — Orbit-style dense MILP cross-check
- `full_range.py` — full-range ILP tables, latency curve and placed-block figures
- `experiments.py` — scaling, Bootstrap2 ablation and joint-vs-independent runs
- `validate_model.py` — independent correctness checks for model and scorer
- `comparison.py` — greedy versus baseline experiment
- `dag_solver_example.py` — handout reference example and brute-force template
- `pyproject.toml`, `uv.lock` — pinned Python environment
- `requirements.txt` — plain-pip dependency list
- `final_report.pdf`, `final_report.tex` — final report and its XeLaTeX source
- `milestone_report_v3.docx` / `.pdf` — earlier milestone report

## Notes

- Every solver rebuilds and re-scores its solution with
  `dag_builder.evaluate_dag()` and asserts that the model objective matches the
  scorer latency; the MILPs also verify the rebuilt DAG.
- The exact DP solves a whole Transformer DAG as one graph, so cross-block
  interface levels are optimized jointly.
- Bootstrap2 is offered only on 8- and 16-ciphertext edges; a refresh is
  charged once per producer, so shared prefixes are not double-counted.
- The ILPs accept an optional latency table / bootstrap constants and return
  the best incumbent when a time limit is reached.  They are useful for
  small-instance certificates and for the scaling study, not as the scalable
  path.
