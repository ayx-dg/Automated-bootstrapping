---
title: "Exact Bootstrapping Placement for Encrypted Transformer Inference"
author:
  - "Yuxian AN (72655423) · Yifei JIN (72655773) · Xin HUANG (72655830)"
  - "City University of Hong Kong (Dongguan) · 72655423@cityu-dg.edu.cn"
---

**Abstract.** In CKKS-style fully homomorphic encryption every multiplication consumes a level, and a Bootstrap restores it at a latency three to four orders of magnitude above arithmetic. We choose where to insert bootstraps in the handout's MLP, attention, and combined Transformer graphs for every input level $L_{\mathrm{init}}=0,\dots,14$. The placement is a discrete min-sum problem over small integer domains. Instead of solving a general integer program, we exploit the small treewidth of the level-constraint graph and solve it exactly by min-sum variable elimination. A static min-fill order plus factor buckets makes the solver linear in the number of nodes: the 71-node union takes 6.5 ms, and a 192-block chain with 13,824 nodes takes 1.8 s. The exact placements reduce latency by 14.68--22.44% on attention, 7.32--22.11% on MLP, and 12.14--17.24% on the union relative to the handout baseline. An independent MILP certifies the same optima on the union and on two chained blocks, but times out at eight blocks; a dynamic min-degree variant of the same DP is up to 56x slower, which isolates the effect of the ordering and bucket implementation.

# 1. Problem and motivation

Private inference with CKKS [2] represents a tensor by a ciphertext with a *level*: multiplicative operators consume levels, and when the level reaches zero the ciphertext must be refreshed by a Bootstrap. The handout fixes $L_{\max}=14$, gives an affine latency $c_v(\ell)=a_v\ell+b_v$ for every operator $v$, and charges 1040.15 ms per ciphertext for Bootstrap1 (B1) and 1293.13 ms per pair for Bootstrap2 (B2). For comparison, an addition costs $0.0034\ell+0.0379$ ms. In the reference placement, bootstraps account for about 36.9% of the MLP block and 36.8% of the attention block, yet that placement is level-agnostic: it inserts the same operators for every $L_{\mathrm{init}}$. Since operator latency grows with input level, while a refresh costs the same regardless of the level it restores, both the number and the position of bootstraps should be optimized.

For an edge $(u,v)$ the handout allows six chains: nothing, B1, B2, $\mathrm{M}(\ell)$, $\mathrm{B1M}(\ell)$, and $\mathrm{B2M}(\ell)$. B1 restores the level to 14; B2 restores it to 13 and is admissible only when the tensor has 8 or 16 ciphertexts; $\mathrm{M}(\ell)$ is a free Modswitch down to $\ell$, optionally after a refresh. All outgoing edges of a node carry the same tensor, so a refresh on a producer is paid once and shared by its successors. A multi-input node reads the minimum level among its inputs. The task is to choose one chain per edge, for each $L_{\mathrm{init}}$, minimizing the sum of operator and refresh latencies.

The handout's largest graph is the optional Section 4.6 union: the attention block and the MLP block as one connected DAG, with two 8-ciphertext edges from `X_out_attn` to `Conj_X_mlp` and `Add_res_mlp`. It has 71 nodes and 81 edges. We solve this union for all 15 input levels. As the natural scaling extension we also chain $K$ attention+MLP blocks into one DAG of $72K$ nodes and $82+83(K-1)$ edges; $K=1$ is the union in a different but equivalent form, and $K=192$ is 13,824 nodes. Dense cross-attention or arbitrary skip connections are outside this scope: they can raise the treewidth and are discussed in Section 4.

# 2. Method

## 2.1 Placement model

Let $G=(V,E)$ be the block DAG, $d_v$ the level cost of $v$, and $n_u$ the number of ciphertexts on the output of $u$. A placement is described by two families of variables: $R_v$, the level at which $v$ is evaluated, with $d_v\le R_v\le14$, and $y_u$ for no refresh, B1, or B2 at producer $u$. The free Modswitch makes the six chains collapse to a single cap constraint. For every edge $(u,v)$,

$$R_v \;\le\; \operatorname{cap}(u,y_u,R_u) \;=\; \begin{cases} R_u-d_u, & y_u=0,\\ 14, & y_u=1,\\ 13, & y_u=2, \end{cases}$$

with $y_u=2$ allowed only if $n_u=8$ or $16$. A source $u$ has $R_u=L_{\mathrm{init}}$. Equality is not required: any surplus is removed by a free Modswitch, which is exactly the $\mathrm{M}(\ell)$ chain. The objective is

$$F \;=\; \sum_{v\in V} c_v(R_v) \;+\; \sum_{u\in V} b(y_u),$$

where $b(0)=0$, $b(1)=n_u\cdot1040.15$, and $b(2)=(n_u/2)\cdot1293.13$. Since the refresh is charged on the producer, a shared prefix is paid once even when several successors read it. The problem is solved separately for each $L_{\mathrm{init}}$, because a placement must be feasible and fast for every input level.

## 2.2 Exact solution by variable elimination

Equations above define a discrete min-sum problem: $R_v$ has at most 15 values, $y_u$ has 2 or 3, and every constraint couples at most three variables. We build one factor per node, one per producer, and one per edge, then eliminate variables by bucket elimination [4]. If the induced width is $w$, every intermediate table has at most $15^w\cdot3$ entries; argmin pointers recover the placement by backtracking. For the handout graphs $w=3$ (MLP) and $w=4$ (attention, union, and chained Transformer), so runtime is linear in the number of nodes and the tables stay small.

The implementation has three speed-critical choices. First, we compute one static elimination order with a greedy min-fill heuristic [5] on the primal factor graph, instead of rescanning every remaining variable and every factor after each elimination. Second, each factor is stored in the bucket of its earliest variable in that order, so an eliminated variable's bucket contains exactly the factors that mention it and every factor is touched once. Third, factor construction and table combination are vectorized with NumPy: an edge factor is a $15\times3\times15$ Boolean table, and bucket combination is a broadcasted sum followed by an argmin. The resulting work is $O(V+F)$ table operations for a fixed width, rather than the $O(V^2)$ scope scans of the dynamic min-degree variant. This is the difference measured in Section 3.2.

A generic ILP must linearize the refresh disjunction with big-$M$ constants and the fan-in minimum with one-hot selectors; its LP relaxation is weak and branch-and-bound grows with the number of blocks. Variable elimination never relaxes the problem: it is exact by construction. We keep two MILPs as independent cross-checks: a compact chain-prefix model and an Orbit-style dense level model [3], both solved by HiGHS [6]. Every solution from any solver is rebuilt as an inserted DAG and re-scored with the handout's `evaluate_dag`; the solver asserts that the model cost equals the scorer latency.

## 2.3 Correctness evidence

We check the implementation against the handout rather than against itself. The 20-operator latency table matches the handout exactly. The scorer reproduces the published MLP, attention, and combined baselines (28,130.6497, 53,558.1718, and 81,688.8215 ms) with the published bootstrap counts, depth, and budget, and reproduces the CNN example's exhaustive optimum. On small DAGs that exercise all six chains, B2 eligibility, shared prefixes, fan-in minima, and level underflow, an independent enumeration of the chain space agrees with the DP for $L_{\mathrm{init}}=0,3,6,9,14$. For all 30 full-block instances the rebuilt DP placement is accepted by the scorer at the same cost. For the union, the DP optimum equals the MILP optimum at $L_{\mathrm{init}}=0,9,14$ with zero MIP gap. For chained Transformers, the rebuilt $K=1,2,4,8$ placements pass the scorer check with width 4, the $K=1,2$ optima match the MILP, and an independent enumeration of the real two-block interface chain matches the DP.

# 3. Results

## 3.1 Optimal placements over the full input range

Table 1 summarizes the exact optimum for both blocks and the union. The latency is piecewise constant in $L_{\mathrm{init}}$: the MLP pays 26,069.95 ms for $L_{\mathrm{init}}\le13$ and drops to 21,911.59 ms at 14, where no B1 is needed. Attention has a step at $L_{\mathrm{init}}=6$: it pays 45,698.27 ms for 0--5, then 41,537.67 ms for 6--14, because two B1 operations disappear. The union has the same step and equals the sum of the two block optima at the corresponding input levels: 14 B1 + 12 B2 for 0--5, and 10 B1 + 12 B2 for 6--14. More initial level changes the optimal placement, not merely the budget. The gains are 7.32--22.11% on MLP, 14.68--22.44% on attention, and 12.14--17.24% on the union. Figure 1 shows the curves: the baseline is nearly flat, while the exact placement exploits each plateau.

Table: **Table 1.** Exact optimum by input-level range ($L_{\max}=14$). Budget varies within a range because $L_{\mathrm{init}}$ is added to it.

| Block | $L_{\mathrm{init}}$ | $f$ (ms) | #B1 | #B2 | depth | budget | gain |
|:--|:--|--:|--:|--:|--:|--:|--:|
| MLP | 0--13 | 26,069.9524 | 4 | 4 | 26 | 108--121 | 7.32--7.33% |
| MLP | 14 | 21,911.5924 | 0 | 4 | 26 | 66 | 22.11% |
| Attention | 0--5 | 45,698.2664 | 10 | 8 | 62 | 244--249 | 14.68% |
| Attention | 6--14 | 41,537.6664 | 6 | 8 | 62 | 194--202 | 22.44% |
| Union | 0--5 | 71,768.2188 | 14 | 12 | 88 | 352--357 | 12.14% |
| Union | 6--14 | 67,607.6188 | 10 | 12 | 88 | 302--310 | 17.24% |

![**Figure 1.** Estimated latency versus $L_{\mathrm{init}}$ for the exact placement (solid) and the level-agnostic baseline (dashed).](latency_vs_linit.png){width=15.5cm}

## 3.2 Solver speed and why the methods differ

Table 2 separates algorithmic cost from solver cost. The *rescan* column is the same exact DP with the original dynamic min-degree order, which recomputes every variable's degree by scanning all factors after each elimination. Its time grows quadratically: 0.018 s at 72 nodes, 0.83 s at 576 nodes, and 15.0 s at 2304 nodes. The min-fill bucket solver takes 0.007 s, 0.057 s, and 0.266 s on the same instances; the speedup grows from 2.7x to 56x, exactly the signature of removing a quadratic scan. At $K=64,128,192$ (4,608, 9,216, and 13,824 nodes) it takes 0.57, 1.20, and 1.84 s, and the width stays 4. The union is solved in 6.5 ms for every input level.

Table: **Table 2.** Runtime on the union and on $K$ chained attention+MLP blocks ($L_{\mathrm{init}}=9$, $L_{\max}=14$). The last column is the compact MILP (time / final gap); ``---'' means not run. Speedup is rescan divided by min-fill.

| Instance | nodes | edges | width | min-fill (s) | rescan (s) | speedup | MILP (s / gap) |
|:--|--:|--:|--:|--:|--:|--:|:--|
| union | 71 | 81 | 4 | 0.0065 | 0.0174 | 2.7x | 0.25 / 0 |
| K=1 | 72 | 82 | 4 | 0.0069 | 0.0182 | 2.7x | 0.19 / 0 |
| K=2 | 144 | 165 | 4 | 0.0132 | 0.0592 | 4.5x | 1.47 / 0 |
| K=4 | 288 | 331 | 4 | 0.0270 | 0.2132 | 7.9x | 24.4 / 0 |
| K=8 | 576 | 663 | 4 | 0.0568 | 0.8282 | 14.6x | 30.1 / 0.0153 |
| K=16 | 1,152 | 1,327 | 4 | 0.1184 | 3.3941 | 28.7x | --- |
| K=24 | 1,728 | 1,991 | 4 | 0.1836 | 7.8746 | 42.9x | --- |
| K=32 | 2,304 | 2,655 | 4 | 0.2661 | 15.0091 | 56.4x | --- |

The MILP is competitive only at small sizes. It certifies the union and $K=1,2$ with zero gap, needs 24.4 s at $K=4$, and hits the 30 s limit at $K=6$ and $K=8$ with gaps of 0.78% and 1.53%. The incumbent already equals the DP optimum, but optimality is no longer certified. This is the expected behaviour of a big-$M$ formulation: the LP relaxation barely constrains the bootstrap disjunction, and branch-and-bound re-explores similar level assignments in every block. Chaining multiplies the number of copies of the same weak relaxation, whereas the exact DP's width does not grow with the number of blocks. The MILP remains valuable as a certificate at small sizes, which is exactly how we use it.

The union is the only graph larger than the two standalone blocks that the handout specifies; chained blocks are our extension. Both stay within the same treewidth regime because a block only exposes a constant-size interface (one level plus one refresh decision). The solver does not rely on a particular block order or on linearity in the objective beyond the affine cost table.

![**Figure 2.** Optimal attention placements at $L_{\mathrm{init}}=1$ (a) and $L_{\mathrm{init}}=9$ (b). Orange nodes are B1/B2, blue nodes are Modswitches, and every edge is labelled with its delivered level.](attn_placement_panels.png){width=16cm}

## 3.3 Ablations and joint optimization

**Bootstrap2.** Re-solving with $b(2)=10^7$, i.e. effectively forbidding B2, raises latency by 12.08% (MLP, $L_{\mathrm{init}}=0$), 14.37% (MLP, 14), 11.04% (attention, 0), and 12.15% (attention, 6). The solver replaces every B2 by more B1 operations: for example, attention at $L_{\mathrm{init}}=0$ moves from 10 B1 + 8 B2 to 23 B1, and latency rises from 45,698.27 to 50,743.20 ms.

**Joint versus independent blocks.** Solving two chained blocks jointly gives 135,964.93 ms, whereas optimizing each block independently at its own input level gives 139,375.84 ms, a 2.45% gain. The joint solution keeps the interface at level 6 and pays no refresh there. For the Section 4.6 union, the joint optimum equals the sum of the two block optima (67,607.62 ms at $L_{\mathrm{init}}\ge6$), so the interface decision is not binding in that graph; the gain appears when the MLP output must feed another attention block.

# 4. Limitations

The model inherits the handout's cost abstraction. Latencies are affine fits, not measurements on a particular FHE library, and the objective ignores noise growth, security parameters, key switching, rotations, and scale management; Orbit [3] shows that rescale and bootstrap placement are coupled, an effect absent here because Modswitch is free. The six-chain space is expressive for this handout but still assumes at most one refresh and one switch per edge, no refresh in the middle of an operator, and B2 only on 8/16-ciphertext tensors. The reported latencies are therefore estimates and relative comparisons, not end-to-end runtimes.

The exact method depends on small treewidth. The handout blocks and simple chains have width 3--4, but a Transformer with dense cross-block skip connections, cross-attention, or many-input operators can raise the width and make the tables exponential. The method is exact and fast for the submitted graphs, not a claim about arbitrary FHE programs. We optimize each $L_{\mathrm{init}}$ separately, as the handout requires; one placement for an unknown input level would instead need a robust objective.

# 5. Conclusion

Bootstrapping placement is a small-treewidth discrete optimization problem, not a problem that needs a general-purpose MILP. Modeling each placement by level and refresh variables turns the six chains into one cap constraint, and min-sum variable elimination with a static min-fill order and factor buckets solves the handout blocks exactly in milliseconds and a 192-block chain in under two seconds. The resulting placements beat the level-agnostic baseline by 14.68--22.44% on attention, 7.32--22.11% on MLP, and 12.14--17.24% on the union, use B2 systematically, and benefit from joint block optimization. Code, the pinned environment, and commands reproducing every number are at https://github.com/ayx-dg/Automated-bootstrapping, tag `final`.

# References

[1] Course handout, *Project Topic: Automated Bootstrapping Placement*, including the MLP/attention DAGs, latency table, and reference scorer.

[2] J. H. Cheon, A. Kim, M. Kim, and Y. Song, "Homomorphic Encryption for Arithmetic of Approximate Numbers," *ASIACRYPT*, 2017.

[3] Z. Zhou, W. Seo, E. Chen, A. Ozdemir, F. Brown, and W. Zheng, "Orbit: Optimizing Rescale and Bootstrap Placement with Integer Linear Programming Techniques for Secure Inference," *USENIX Security*, 2026.

[4] R. Dechter, "Bucket elimination: A unifying framework for reasoning," *Artificial Intelligence*, vol. 113, no. 1--2, pp. 41--85, 1999.

[5] U. Kjærulff, "Triangulation of graphs---algorithms giving small total state space," Tech. Rep. R-90-09, Aalborg University, 1990.

[6] Q. Huangfu and J. A. J. Hall, "Parallelizing the dual revised simplex method," *Mathematical Programming Computation*, vol. 10, no. 1, pp. 119--142, 2018.
