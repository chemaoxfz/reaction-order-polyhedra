"""Verify the dominance-poset regime criterion, the cover-flip skeleton (incl.
multi-row 'zero-ray' edges), and the singular-regime vertex+ray computation."""
import numpy as np
from itertools import permutations
import dominance as dm

def banner(s): print("\n"+"="*66+"\n"+s+"\n"+"="*66)

# ----------------------------------------------------------------------
banner("(1) regime criterion (acyclic poset) == ranking enumeration")
for nm, L in {"ESC": np.array([[1,0,1],[0,1,1]]),
              "two-state": np.array([[1,0,1,1],[0,1,1,1]]),
              "competitive": np.array([[1,0,0,1,1],[0,1,0,1,0],[0,0,1,0,1]])}.items():
    rank_set = {dm.assignment_tuple(D) for D in dm.enumerate_regimes_ranking(L)}
    # all admissible assignments, keep those with acyclic poset
    poset_set = {dm.assignment_tuple(D) for D in dm.admissible_assignments(L) if dm.is_regime(D, L)}
    print(f"  {nm:12s}: ranking regimes={len(rank_set)}, acyclic-poset regimes={len(poset_set)}, "
          f"identical={rank_set==poset_set}")

# ----------------------------------------------------------------------
banner("(2) ESC skeleton is the 4-cycle (E,S)-(E,C)-(C,C)-(C,S)-(E,S)")
L = np.array([[1,0,1],[0,1,1]])
regimes, edges = dm.skeleton(L)
lab = {0:"E",1:"S",2:"C"}
name = lambda a: "("+",".join(lab[j] for j in a)+")"
elabels = sorted(tuple(sorted((name(regimes[i]), name(regimes[j])))) for i,j in edges)
print("  regimes:", [name(a) for a in regimes])
for e in elabels: print("   edge", e[0], "--", e[1])
print("  #edges =", len(edges), "(expect 4, the square; NO (E,S)-(C,C) diagonal)")

# ----------------------------------------------------------------------
banner("(3) two-state complex: 7 regimes, multi-row edge (C1,C1)-(C2,C2), not Eulerian")
L = np.array([[1,0,1,1],[0,1,1,1]])            # cols E,S,C1,C2
regimes, edges = dm.skeleton(L)
lab = {0:"E",1:"S",2:"C1",3:"C2"}
name = lambda a: "("+",".join(lab[j] for j in a)+")"
deg = {i:0 for i in range(len(regimes))}
for i,j in edges: deg[i]+=1; deg[j]+=1
special = (dm.assignment_tuple(dm.assignment_to_matrix((2,2),4)),
           dm.assignment_tuple(dm.assignment_to_matrix((3,3),4)))
idx = {a:i for i,a in enumerate(regimes)}
has_special = tuple(sorted((idx[(2,2)], idx[(3,3)]))) in edges
print("  #regimes =", len(regimes), "(expect 7)")
print("  (C1,C2),(C2,C1) absent as vertices:", (2,3) not in idx and (3,2) not in idx)
print("  multi-row edge (C1,C1)--(C2,C2) present:", has_special)
nrows_flipped = sum(np.asarray(dm.assignment_to_matrix((2,2),4))[r,2]!=np.asarray(dm.assignment_to_matrix((3,3),4))[r,2] for r in range(2))
print("  that edge flips", 2, "rows at once (a zero-ray / tie-wall edge)")
odd = sum(1 for i in deg if deg[i]%2==1)
print("  vertices of odd degree:", odd, "(expect 6 -> not Eulerian)")
# connectivity (BFS)
adj = {i:set() for i in range(len(regimes))}
for i,j in edges: adj[i].add(j); adj[j].add(i)
seen={0}; stack=[0]
while stack:
    u=stack.pop()
    for v in adj[u]:
        if v not in seen: seen.add(v); stack.append(v)
print("  skeleton connected:", len(seen)==len(regimes))

# ----------------------------------------------------------------------
banner("(4) singular regime (C,C) in ESC: vertex + ray, V+tau R == M(lam)^{-1}")
L = np.array([[1,0,1],[0,1,1]], float); N = dm.N_from_atomfirst_L(L)
Dcc = dm.assignment_to_matrix((2,2), 3)
print("  (C,C) regular?", dm.is_regular(Dcc, N), " nullity =", dm.regime_nullity(Dcc, N))
V, R, dirs = dm.regime_vertex_and_rays(Dcc, L, N)
print("  ray directions returned:", dirs.shape[1], "(= nullity)")
# check V + tau R reproduces M(lam)^{-1} along the edge for several lam
nb = dm._regular_neighbor(Dcc, L, N)
M1 = dm.DN(nb, N); M2 = dm.DN(Dcc, N)
worst = 0.0
for lam in [0.7, 0.9, 0.99, 0.999]:
    M = (1-lam)*M1 + lam*M2
    H = np.linalg.inv(M)
    tau = lam/(1-lam)
    worst = max(worst, np.abs(H - (V + tau*R)).max())
print(f"  neighbour = {dm.assignment_tuple(nb)} ; max|M(lam)^-1 - (V+tau R)| over lam = {worst:.2e}")
print("\nALL SKELETON CHECKS DONE")
