# reaction-order-polyhedra

Code to compute the **dominance regimes** and **reaction-order polyhedra** of a binding
network. This is the computational companion to the supplement *Universal polyhedral
geometry govern the behavior of biomolecular reaction systems* (Part III); each method
here corresponds to a method there, in the paper's `(q, k)` notation and backed by the
dominance-polytope theory.

## Notation

A binding network is given by two integer matrices.

| symbol | meaning | shape |
|---|---|---|
| `x` | species concentrations | `n` |
| `L` | conservation / totals matrix (atom-first `L = [I_d | L2]`) | `d × n` |
| `N` | reduced stoichiometry, `ker N = rowspan L`, `N Lᵀ = 0` | `r × n`, `r = n − d` |
| `q = L x` | conserved totals (the slow variables) | `d` |
| `k`, with `N log x = log k` | reduced binding (dissociation) constants | `r` |

A **dominance regime** `D_σ` is a `{0,1}` assignment matrix (one `1` per row) naming the
dominant species of each total; the regimes are the vertices of the dominance polytope
`DomP(L)`. The **reaction-order matrix** is `H = M(x;L)⁻¹` (suitably scaled), where
`M(x;L) = [[L diag(x)],[N]]`.

> **Note on notation.** Earlier versions of this code wrote the totals as `t` and the
> totals–constants chart as `tk`. These have been renamed to `q` and `qk` to match the
> paper's `(q, k)` notation (constructor keyword `q_sym`, chart string `'qk'`, methods
> `logder_qk_num`, `x2qk_num`, `qk2x_num`, …).

## Modules

### `src/dominance.py` — modern, theory-backed interface (recommended)

A clean, self-contained implementation of the Part III algorithms (depends only on
`numpy`/`scipy`):

* `reaction_order`, `reaction_order_row`, `activity_order` — the log-derivative formula
  and its cheap single-row (active-species) solve;
* `solve_equilibrium`, `integrate_trajectory` — homotopy continuation on the equilibrium
  manifold from the canonical start `x = 1`, with warm starts along a trajectory;
* `enumerate_regimes_ranking`, `enumerate_regimes_countpolytope` — the dominance regimes
  two independent ways (rankings and the count polytope) that cross-check;
* `regime_nullity`, `is_regular`, `regime_reaction_order`, `regime_vertex_and_rays` — the
  regular/singular classification and the regime→reaction-order map (a matrix inverse for
  regular regimes, vertex + rays for singular ones);
* `validity_constraints_chart`, `regime_feasible` — the validity cone of a regime as a
  linear program in the `x` and `(xa, k)` charts;
* `skeleton` — the dominance skeleton (vertices + edges), which doubles as the skeleton of
  the reaction-order polyhedron.

Run the verification suite: `python src/test_dominance.py`.

### `src/binding_network.py` — full engine

The original, fuller engine (also needs `cvxpy`, `sympy`). It defines the binding-network
object and the regime classes, with symbolic as well as numeric log-derivatives,
constrained (cooperativity) regimes, validity in the `x`, `(xa, k)` and `(q, k)` charts,
hull sampling, and neighbour/skeleton computation.

Object hierarchy: **binding network → vertex regimes → dom regimes → ld regimes**
(`A → B` means every `B` belongs to a parent `A`). A binding network has many vertex
regimes; adding a catalytic activity selects the dominant ones (dom regimes); regimes
sharing a log-derivative (reaction order) form an ld regime. A feasibility label marks
which regimes are reached on a positive-measure (nonzero projective measure) set of states.

## Tutorial

`examples/tutorial.ipynb` (and `examples/tutorial.py`) is an executed walkthrough of the
whole pipeline on a competitive-binding network: reaction order at a point, the two regime
enumerations, the regular/singular split, regime reaction orders, validity, the skeleton,
and a warm-started equilibrium trajectory.

`examples/plot_multirow_edge.py` reproduces the supplement's figure of the multi-row tie-wall edge `(C1,C1)-(C2,C2)` in both the dominance (count-polytope) and reaction-order spaces.

## Install

```
pip install numpy scipy            # for dominance.py
pip install cvxpy sympy            # additionally for binding_network.py
```
