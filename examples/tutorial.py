"""
Tutorial: dominance regimes and reaction-order polyhedra in (q, k) notation.

This walkthrough mirrors Part III of the supplement.  Run it as a script, or
read it cell-by-cell (cells are delimited by `# %%`).  It uses the modern,
theory-backed module `dominance.py`.
"""
# %% [setup] -------------------------------------------------------------
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import dominance as dm

# A binding network is given by its conservation/totals matrix L (atom-first,
# L = [I_d | L2]).  Example: competitive binding  E+S1<->C1,  E+S2<->C2.
#   columns (species):  E, S1, S2, C1, C2 ;  C1 = E+S1,  C2 = E+S2
L = np.array([[1,0,0,1,1],
              [0,1,0,1,0],
              [0,0,1,0,1]], float)
N = dm.N_from_atomfirst_L(L)          # reduced stoichiometry, ker N = rowspan L
d, n = L.shape
print(f"d={d} totals, n={n} species, r={n-d} reactions;  N L^T = 0 ? "
      f"{np.allclose(N@L.T,0)}")

# %% [reaction order at a point] ----------------------------------------
# Pick a positive state x; totals q = L x, reduced constants k = exp(N log x).
x = np.array([2., 1., 3., 0.5, 0.8])
q = L @ x
H = dm.reaction_order(x, L, N)        # d log x / d log(q, k), columns (log q, log k)
print("\nreaction-order matrix H (rows = species, cols = (q1,q2,q3,k1,k2)):")
print(np.round(H, 3))

# Often we want only one active species' order -- a single cheap solve:
print("\nrow for C1 (species 3) via single-row solve matches full H:",
      np.allclose(dm.reaction_order_row(x, L, N, 3), H[3]))

# %% [enumerate the dominance regimes] -----------------------------------
# Two independent routes -- rankings and the count polytope -- must agree.
R_rank = dm.enumerate_regimes_ranking(L)
R_count, counts = dm.enumerate_regimes_countpolytope(L)
print(f"\n#regimes by rankings = {len(R_rank)}, by count polytope = {len(R_count)}")
same = {D.tobytes() for D in R_rank} == {np.asarray(D).astype(int).tobytes() for D in R_count}
print("the two enumerations give identical regime sets:", same)

# %% [regular vs singular] ----------------------------------------------
print("\nregime | dominant species per total | nullity nu | regular?")
for D in R_rank:
    dom = tuple(int(np.flatnonzero(D[i])[0]) for i in range(d))
    nu = dm.regime_nullity(D, N)
    print(f"  {dom}            nu={nu}   {'regular' if nu==0 else 'SINGULAR'}")

# %% [regime -> reaction order] -----------------------------------------
# Regular regime: the reaction order is the constant inverse [D; N]^{-1}.
D0 = R_rank[0]
print("\nfirst regime is regular:", dm.is_regular(D0, N))
print("its (constant) reaction order [D;N]^{-1}:")
print(np.round(dm.regime_reaction_order(D0, N), 3))

# %% [validity region] ---------------------------------------------------
# Each regime is realised on a polyhedral cone {log x : C log x > 0}.  Test
# whether that cone is full-dimensional (the regime is genuinely achieved).
feas = [dm.regime_feasible(D, L, N, chart="x") for D in R_rank]
print(f"\n{sum(feas)}/{len(R_rank)} regimes are achieved on a positive-measure set")

# %% [the dominance skeleton] -------------------------------------------
# Edges are cover-flips of the dominance poset (Prop. edge-criterion); a single
# edge may switch several totals at once (a tie-wall / "zero-ray" edge).
regimes, edges = dm.skeleton(L)
print("\ndominance skeleton edges (dominant species per total):")
for (i, j) in sorted(edges):
    print(f"   {regimes[i]}  --  {regimes[j]}")

# %% [homotopy: simulate the binding equilibrium] -----------------------
# Solve N log x = log k, L x = q by Newton homotopy from the canonical x = 1.
x_solved = dm.solve_equilibrium(q, np.exp(N@np.log(x)), L, N)
print("\ncold homotopy recovers the equilibrium:", np.allclose(x_solved, x))

# A trajectory: ramp the enzyme total q1, warm-starting each solve.
q_path = [np.array([q[0]*t, q[1], q[2]]) for t in np.linspace(1, 6, 20)]
traj = dm.integrate_trajectory(q_path, np.exp(N@np.log(x)), L, N, warm_start=True)
print(f"warm-started trajectory of {len(q_path)} points solved; "
      f"free enzyme E along the ramp:\n   {np.round(traj[:,0],3)}")
print("\nDone.")
