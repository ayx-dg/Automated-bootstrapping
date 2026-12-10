# Automated Bootstrapping Placement

## What this code is about

This repository studies **where to insert FHE Bootstrap operations in an
encrypted MLP / attention / Transformer graph** so that every operator receives
enough levels while the estimated latency is minimized.  A ciphertext enters a
block at level `L_init <= L_max = 14`; multiplications and polynomial
evaluations consume levels, and a Bootstrap restores them at a cost roughly
four orders of magnitude above an addition.  For every edge we choose one of
the six chains `{}`, `B1`, `B2`, `M(l)`, `B1M(l)`, `B2M(l)` so that the graph
is feasible for every `L_init = 0..14` at minimum latency.

The DAGs, the affine latency table and the *reference scorer*
(`evaluate_dag`, `depth_of`, `budget_of`) live in `dag_builder.py`, so the
repository is self-contained.  The final report is
[`final_report.docx`](final_report.docx), with a PDF preview at
[`final_report.pdf`](final_report.pdf).

## Benchmark DAGs

The two computation graphs used in the report. Each box is one operator
(`node · operator`); solid arrows are data dependencies and dotted arrows are
long residual/skip edges. The level cost `d_v` and ciphertext count `#ct` are
stored in `dag_builder.py`; `python dag_mermaid.py` prints the Mermaid source
below.  In the attention graph, `iter1`/`iter2`/`iter3` are the three softmax
iterations, and `Q_Wq`, `K_Wk`, `V_Wv` are the query/key/value projections.

### MLP block (21 operators)

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 12, "rankSpacing": 18}, "themeVariables": {"fontSize": "12px"}}}%%
flowchart TB
  X_in_mlp["X_in · Identity"]
  Conj_X_mlp["Conj_X · Conjugate"]
  Mul_mask_mlp["Mul_mask · Mul"]
  PCMM3_mlp["PCMM3 · PCMM3"]
  Mul_affine_mlp["Mul_affine · Mul"]
  GELU_mlp["GELU · PolyEval4"]
  PCMM4_mlp["PCMM4 · PCMM4"]
  Add_res_mlp["Add_res · Add"]
  x_mask2_mlp["x_mask2 · Mul"]
  sum_mu_mlp["sum_mu · Sum"]
  mask_mu_mlp["mask_mu · Mul"]
  div_768_mlp["div_768 · Mul"]
  add_z_mlp["add_z · Add"]
  mul_z_sq_mlp["mul_z_sq · Mul"]
  sum_y_mlp["sum_y · Sum"]
  mul_var_mlp["mul_var · Mul"]
  invsqrt_var_mlp["invsqrt_var · PolyEval2"]
  mask_lam_mlp["mask_lam · Mul"]
  mul_z_gamma_mlp["mul_z_gamma · Mul"]
  mul_X_out_mlp["mul_X_out · Mul"]
  X_out_mlp["X_out · Identity"]
  X_in_mlp --> Conj_X_mlp
  Conj_X_mlp --> Mul_mask_mlp
  Mul_mask_mlp --> PCMM3_mlp
  PCMM3_mlp --> Mul_affine_mlp
  Mul_affine_mlp --> GELU_mlp
  GELU_mlp --> PCMM4_mlp
  PCMM4_mlp --> Add_res_mlp
  X_in_mlp -.-> Add_res_mlp
  Add_res_mlp --> x_mask2_mlp
  x_mask2_mlp --> sum_mu_mlp
  x_mask2_mlp -.-> add_z_mlp
  sum_mu_mlp --> mask_mu_mlp
  mask_mu_mlp --> div_768_mlp
  div_768_mlp --> add_z_mlp
  add_z_mlp --> mul_z_sq_mlp
  add_z_mlp --> mul_z_gamma_mlp
  mul_z_sq_mlp --> sum_y_mlp
  sum_y_mlp --> mul_var_mlp
  mul_var_mlp --> invsqrt_var_mlp
  invsqrt_var_mlp --> mask_lam_mlp
  mask_lam_mlp --> mul_X_out_mlp
  mul_z_gamma_mlp -.-> mul_X_out_mlp
  mul_X_out_mlp --> X_out_mlp
```

### Attention block (51 operators)

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 12, "rankSpacing": 18}, "themeVariables": {"fontSize": "12px"}}}%%
flowchart TB
  X_in_attn["X_in · Identity"]
  Conj_back_X_attn["Conj_back_X · Conjugate back"]
  X_div2_attn["X_div2 · Mul"]
  V_Wv_attn["V_Wv · PCMM1"]
  Conj_V_attn["Conj_V · Conjugate"]
  Q_Wq_attn["Q_Wq · PCMM1"]
  K_Wk_attn["K_Wk · PCMM1"]
  QK_mul_attn["QK_mul · CCMM1"]
  qk_div2_attn["qk_div2 · Mul"]
  qk_affine_attn["qk_affine · Mul"]
  exp_y_attn["exp_y · PolyEval1"]
  mask_y_attn["mask_y · Mul"]
  iter1_y_sq_attn["iter1_y_sq · Mul"]
  iter1_sum_s_attn["iter1_sum_s · Sum"]
  iter1_affine_s_attn["iter1_affine_s · Mul"]
  iter1_invsqrt_attn["iter1_invsqrt · PolyEval3"]
  iter1_ylam_attn["iter1_ylam · Mul"]
  iter1_y_sq2_attn["iter1_y_sq2 · Mul"]
  iter2_y_sq_attn["iter2_y_sq · Mul"]
  iter2_sum_s_attn["iter2_sum_s · Sum"]
  iter2_affine_s_attn["iter2_affine_s · Mul"]
  iter2_invsqrt_attn["iter2_invsqrt · PolyEval2"]
  iter2_ylam_attn["iter2_ylam · Mul"]
  iter2_y_sq2_attn["iter2_y_sq2 · Mul"]
  iter3_y_sq_attn["iter3_y_sq · Mul"]
  iter3_sum_s_attn["iter3_sum_s · Sum"]
  iter3_affine_s_attn["iter3_affine_s · Mul"]
  iter3_invsqrt_attn["iter3_invsqrt · PolyEval2"]
  iter3_ylam_attn["iter3_ylam · Mul"]
  iter3_S_attn["iter3_S · Mul"]
  conj_S_attn["conj_S · Conjugate"]
  S_mask_attn["S_mask · Mul"]
  conj_back_S_attn["conj_back_S · Conjugate back"]
  SV_mul_attn["SV_mul · CCMM2"]
  rotate_SV_attn["rotate_SV · Rotate"]
  x_SV_Wo_attn["x_SV_Wo · PCMM2"]
  x_mask_attn["x_mask · Mul"]
  add_out_attn["add_out · Add"]
  x_mask2_attn["x_mask2 · Mul"]
  sum_mu_attn["sum_mu · Sum"]
  mask_mu_attn["mask_mu · Mul"]
  div_768_attn["div_768 · Mul"]
  add_z_attn["add_z · Add"]
  mul_z_sq_attn["mul_z_sq · Mul"]
  sum_y_attn["sum_y · Sum"]
  mul_var_attn["mul_var · Mul"]
  invsqrt_var_attn["invsqrt_var · PolyEval2"]
  mask_lam_attn["mask_lam · Mul"]
  mul_z_gamma_attn["mul_z_gamma · Mul"]
  mul_X_out_attn["mul_X_out · Mul"]
  X_out_attn["X_out · Identity"]
  X_in_attn --> Conj_back_X_attn
  X_in_attn --> V_Wv_attn
  X_in_attn --> Q_Wq_attn
  X_in_attn --> K_Wk_attn
  Conj_back_X_attn --> X_div2_attn
  V_Wv_attn --> Conj_V_attn
  Q_Wq_attn --> QK_mul_attn
  K_Wk_attn --> QK_mul_attn
  Conj_V_attn -.-> SV_mul_attn
  QK_mul_attn --> qk_div2_attn
  qk_div2_attn --> qk_affine_attn
  qk_affine_attn --> exp_y_attn
  exp_y_attn --> mask_y_attn
  mask_y_attn --> iter1_y_sq_attn
  mask_y_attn -.-> iter1_ylam_attn
  iter1_y_sq_attn --> iter1_sum_s_attn
  iter1_sum_s_attn --> iter1_affine_s_attn
  iter1_affine_s_attn --> iter1_invsqrt_attn
  iter1_invsqrt_attn --> iter1_ylam_attn
  iter1_ylam_attn --> iter1_y_sq2_attn
  iter1_y_sq2_attn --> iter2_y_sq_attn
  iter1_y_sq2_attn -.-> iter2_ylam_attn
  iter2_y_sq_attn --> iter2_sum_s_attn
  iter2_sum_s_attn --> iter2_affine_s_attn
  iter2_affine_s_attn --> iter2_invsqrt_attn
  iter2_invsqrt_attn --> iter2_ylam_attn
  iter2_ylam_attn --> iter2_y_sq2_attn
  iter2_y_sq2_attn --> iter3_y_sq_attn
  iter2_y_sq2_attn -.-> iter3_ylam_attn
  iter3_y_sq_attn --> iter3_sum_s_attn
  iter3_sum_s_attn --> iter3_affine_s_attn
  iter3_affine_s_attn --> iter3_invsqrt_attn
  iter3_invsqrt_attn --> iter3_ylam_attn
  iter3_ylam_attn --> iter3_S_attn
  iter3_S_attn --> conj_S_attn
  conj_S_attn --> S_mask_attn
  S_mask_attn --> conj_back_S_attn
  conj_back_S_attn --> SV_mul_attn
  SV_mul_attn --> rotate_SV_attn
  rotate_SV_attn --> x_SV_Wo_attn
  x_SV_Wo_attn --> x_mask_attn
  x_mask_attn --> add_out_attn
  X_div2_attn -.-> add_out_attn
  add_out_attn --> x_mask2_attn
  x_mask2_attn --> sum_mu_attn
  x_mask2_attn -.-> add_z_attn
  sum_mu_attn --> mask_mu_attn
  mask_mu_attn --> div_768_attn
  div_768_attn --> add_z_attn
  add_z_attn --> mul_z_sq_attn
  add_z_attn --> mul_z_gamma_attn
  mul_z_sq_attn --> sum_y_attn
  sum_y_attn --> mul_var_attn
  mul_var_attn --> invsqrt_var_attn
  invsqrt_var_attn --> mask_lam_attn
  mask_lam_attn --> mul_X_out_attn
  mul_z_gamma_attn -.-> mul_X_out_attn
  mul_X_out_attn --> X_out_attn
```

The attention output feeds the MLP block at two 8-ciphertext edges in the
71-node union; the union is the same two graphs connected, so it is not
repeated here.

## Method in one paragraph

`solver.py` solves the problem **exactly** by min-sum variable elimination
(bucket elimination).  A placement is described by a level variable `R_v` per
node and a bootstrap choice `y_u` per producer; the free Modswitch means the
only coupling is `R_v <= cap(u, y_u, R_u)`, where `cap` is `R_u - d_u`, `14`
or `13`.  Latencies are affine and increasing, so every factor is a small table
over at most four variables.  The factor graph of the benchmark graphs has
treewidth 3 (MLP) or 4 (attention, union, chained Transformer), which makes
elimination exact and linear in the number of nodes.  Every solution is rebuilt
as an inserted DAG and re-scored with `dag_builder.evaluate_dag()` before it is
reported.  The two MILPs in `scipy_ilp.py` and `orbit_ilp.py` are kept as
independent cross-checks and as the scaling experiment, not as the production
solver.

The speed comes from three implementation choices: one static min-fill
elimination order instead of rescanning all factors after every elimination;
factor buckets keyed by the order, so each factor is touched once; and NumPy
vectorization of factor construction and bucket combination.  With the older
dynamic min-degree rescan the same exact DP is up to ~56x slower on long
chains.

## Setup

Requires **Python 3.12 or newer** with NumPy, SciPy and Matplotlib.  Either use
the system Python (`/usr/bin/python`, which already has SciPy 1.18.1 and
Matplotlib 3.11.2 on the machine used for the report) or the pinned `uv`
environment:

```sh
git clone https://github.com/ayx-dg/Automated-bootstrapping.git
cd Automated-bootstrapping
git checkout final
uv sync                 # scipy, matplotlib, numpy, ...
```

Prefix commands with `uv run`, or activate `.venv` once with
`. .venv/bin/activate`.  `requirements.txt` lists the direct dependencies for
plain `pip`; `uv.lock` is the pinned environment used for the submitted
results.

`final_report.md` is the report source; `final_report.docx` and
`final_report.pdf` are the prebuilt submission.  Nothing in the numerical
results depends on the document toolchain, and no report build step is needed
to reproduce them.

## Reproducing the results in the report

Runtimes are wall-clock times on the machine used for the report and vary by a
few percent between runs; the latencies and placements are deterministic.

### 1. Correctness checks (Section 2.3, about 10 s; 15 s with `--ilps`)

```sh
python validate_model.py
python validate_model.py --ilps
```

Checks the 20-entry latency table against the reference values in
`dag_builder.py`, the scorer rules (fan-in minimum, shared prefix paid once,
B2 cost/output level, underflow), the three reference baselines, the small CNN
example, independent enumeration of the six chains against the DP on small
DAGs, the DP-to-scorer cost invariant for all 30 full-block instances, the
71-node union, the real 2-block interface chain, and the rebuilt Transformer
DAGs for `K = 1, 2, 4, 8`
(width 4, scorer cost equal).  `--ilps` additionally compares both MILPs with
the DP, including the union at `L_init = 0, 9, 14` and the Transformer at
`K = 1, 2`.  Expected final line: `all checks passed`.

### 2. Tables 1–2 — full range `L_init = 0..14` (about 1 s)

```sh
python solver.py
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

### 3. 71-node union, `L_init = 0..14` (about 0.1 s)

```sh
python solver.py --union
```

The union has 71 nodes and 81 edges (attention output feeding `Conj_X_mlp` and
`Add_res_mlp`).  Expected excerpt:

```
=== Attention + MLP union, 71 nodes / 81 edges (L_max = 14) ===
L_init        latency  #B1  #B2   #B  depth  budget    util       baseline     gain
     0     71768.2188   14   12   26     88     352  0.2500     81688.8215   12.14%
    ...   (rows 1..5 have the same latency 71768.2188)                        ...
     6     67607.6188   10   12   22     88     302  0.2914     81688.8215   17.24%
    ...   (rows 7..14 have the same latency 67607.6188)                       ...
    14     67607.6188   10   12   22     88     310  0.2839     81688.8215   17.24%
```

The union optimum equals the sum of the two independent block optima at the
corresponding input levels; the interface is not binding in this graph.

### 4. Solver speed: min-fill buckets versus dynamic rescan (about 20 s)

```sh
python experiments.py speed
```

Both variants are exact and return the same latency; only the elimination
order/bookkeeping differs.  One representative run:

```
instance        nodes  edges  width  minfill_s  dynamic_s  speedup
union            71     81      4     0.0056     0.0189     3.4x
K=1              72     82      4     0.0063     0.0198     3.2x
K=2             144    165      4     0.0133     0.0612     4.6x
K=4             288    331      4     0.0290     0.2159     7.4x
K=8             576    663      4     0.0560     0.8130    14.5x
K=16           1152   1327      4     0.1196     3.3957    28.4x
K=24           1728   1991      4     0.1848     7.5463    40.8x
K=32           2304   2655      4     0.2601    14.5951    56.1x

large chains (fast solver only)
instance        nodes  edges  width  minfill_s  latency
K=64           4608   5311      4      0.568  4374118.44
K=128          9216  10623      4      1.178  8748986.59
K=192         13824  15935      4      1.813 13123854.73
```

The quadratic growth of the dynamic rescan and the linear growth of the
min-fill bucket solver are the effect measured in Section 3.2 of the report.
The exact times differ by a few percent from the report's table because the
report used a different run on the same machine.

### 5. MILP scaling on chained Transformer blocks (about 2 min)

```sh
python experiments.py scaling
```

Solves `K` attention+MLP blocks as one connected DAG at `L_init = 9`,
`L_max = 14`, comparing the exact DP with the compact MILP (30 s limit per
instance).  Expected output:

```
K  nodes  edges  DP_latency  DP_time  MILP_latency  MILP_gap  MILP_nodes  MILP_time  same
 1    72     82  67607.6188     0.01s   67607.6188  0.00000          1      0.20s  True
 2   144    165 135964.9335     0.01s  135964.9335  0.00000         45      1.44s  True
 4   288    331 272679.5629     0.03s  272679.5629  0.00000       2519     23.57s  True
 6   432    497 409394.1923     0.05s  409394.1923  0.00779       1484     30.07s  True
 8   576    663 546108.8217     0.07s  546108.8217  0.01528        239     30.12s  True
12   864    995 819538.0805     0.12s           --       --         --        --  --
24  1728   1991 1639825.8569     0.20s           --       --         --        --  --
32  2304   2655 2186684.3745     0.29s           --       --         --        --  --
64  4608   5311 4374118.4449     0.60s           --       --         --        --  --
```

`K=6` and `K=8` hit the 30 s limit; the incumbent already equals the DP
optimum, but optimality is not certified.  Every MILP solution that finishes
is rebuilt and re-scored with `evaluate_dag()`.

### 6. Bootstrap2 ablation (about 1 s)

```sh
python experiments.py ablation
```

Re-solves with `t2 = 1e7`, i.e. Bootstrap2 effectively forbidden:

```
block  L_init  full_f  #B1  #B2  noB2_f  #B1  #B2  penalty
MLP        0  26069.9524    4    4  29218.6324   12    0   12.08%
MLP       14  21911.5924    0    4  25060.2724    8    0   14.37%
Attention  0  45698.2664   10    8  50743.2025   23    0   11.04%
Attention  6  41537.6664    6    8  46582.6025   19    0   12.15%
```

### 7. Joint versus independent blocks (about 1 s)

```sh
python experiments.py joint
```

```
independent: block0@9=67607.6188 + block1@0=71768.2188 = 139375.8376
joint K=2:  135964.9335  gain=2.447%
interface levels: b0_X_out_mlp=6, b1_X_in_attn=6
bootstrap at b0_X_out_mlp=0, at b1_X_in_attn=0
```

Solving the two blocks as one graph keeps the interface at level 6 and avoids
a refresh that the independent solution pays.

### 8. One chained Transformer (about 1 s per command)

```sh
python solver.py --chain 8 --l-init 9
python solver.py --chain 192 --l-init 9
```

Prints `K`, node/edge counts, latency, `#B1`, `#B2`, depth, budget, elimination
width, phase timings and the scorer check.  `width=4` for every `K`;
`K=192` has 13,824 nodes and 15,935 edges and solves in about 1.8 s.

### 9. Four-way comparison and greedy (about 3 s each)

```sh
python scipy_ilp.py --compare
python comparison.py
```

The two exact formulations (Orbit-style and compact SciPy MILP) agree on
`45698.2664` for `L_init = 1, 2`; the B1-only greedy is
`82342.5385` / `79784.7229`, i.e. 53.74% / 48.97% *slower* than the baseline.
The legacy greedy is kept only as a negative control.

### 10. Figures (about 15 s)

```sh
python full_range.py                  # tables + all figures
python full_range.py --no-figures     # tables only
```

Writes `latency_vs_linit.png` (Figure 1), the four compact placed-block figures
(`attn_ilp_placement_l1.png`, `attn_ilp_placement_l9.png`,
`mlp_ilp_placement_l6.png`, `mlp_ilp_placement_l14.png`) and
`attn_placement_panels.png` (Figure 2, the level profiles of the two attention
placements).  The four placement figures show every node, every inserted
operator (orange = B1/B2, blue = Modswitch), the delivered level of every edge,
and the summary numbers; Figure 2 shows the level each operator consumes in
topological order, with the B1/B2 jumps highlighted.

### 11. Full-size PNG exports (optional)

```sh
python dag_builder.py
```

The Mermaid diagrams above are the readable views.  This command also writes
standalone PNGs of the same DAGs (`mlp_empty_dag.png`, `attn_empty_dag.png`,
`baseline_inserted_dag.png`, `baseline_level_dag.png`) for print or slides.

## Files

- `dag_builder.py` — benchmark DAGs, latency table, reference scorer and
  `get_union_empty()` for the 71-node union
- `dag_mermaid.py` — prints the Mermaid DAGs embedded in this README
- `solver.py` — exact min-sum variable-elimination solver; Transformer and
  union builders; the legacy B1-only greedy baseline
- `scipy_ilp.py` — compact chain-prefix MILP cross-check (HiGHS via SciPy)
- `orbit_ilp.py` — Orbit-style dense MILP cross-check
- `full_range.py` — full-range ILP tables, latency curve and placed-block
  figures, including the level-profile Figure 2
- `experiments.py` — solver speed, MILP scaling, Bootstrap2 ablation and
  joint-vs-independent runs
- `validate_model.py` — independent correctness checks for model and scorer
- `comparison.py` — greedy versus baseline negative control
- `dag_solver_example.py` — reference example and brute-force template
- `final_report.md` — report source
- `final_report.docx`, `final_report.pdf` — submitted report and PDF preview
- `pyproject.toml`, `uv.lock` — pinned Python environment
- `requirements.txt` — plain-pip dependency list

## Notes

- Every solver rebuilds and re-scores its solution with
  `dag_builder.evaluate_dag()` and asserts that the model objective matches the
  scorer latency; the MILPs also verify the rebuilt DAG.
- The exact DP solves a whole Transformer DAG as one graph, so cross-block
  interface levels are optimized jointly.
- Bootstrap2 is offered only on 8- and 16-ciphertext edges; a refresh is
  charged once per producer, so shared prefixes are not double-counted.
- The MILPs accept an optional latency table / bootstrap constants and return
  the best incumbent when a time limit is reached.  They are useful for
  small-instance certificates and for the scaling study, not as the scalable
  path.
- The dynamic min-degree variant of the DP is kept behind
  `solve_placement(..., order="dynamic")` as a reproducible slow baseline for
  the speed comparison.
