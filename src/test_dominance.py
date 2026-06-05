"""Verification of dominance.py against finite differences, ground truth, and
cross-checks between independent algorithms."""
import numpy as np
from itertools import permutations
import dominance as dm

np.random.seed(0)

def banner(s): print("\n" + "="*68 + "\n" + s + "\n" + "="*68)

# networks (atom-first): E+S<->C ; competitive ; two-site C2=E+2S
NETS = {
 "ESC":        np.array([[1,0,1],[0,1,1]]),
 "competitive":np.array([[1,0,0,1,1],[0,1,0,1,0],[0,0,1,0,1]]),
 "two-site":   np.array([[1,0,1,1],[0,1,1,2]]),
}

banner("(0) N from atom-first L satisfies N L^T = 0")
for nm, L in NETS.items():
    N = dm.N_from_atomfirst_L(L)
    print(f"  {nm:12s}: max|N L^T| = {np.abs(N@L.T).max():.1e}")

banner("(1) reaction_order matches finite differences (chart (q,k))")
for nm, L in NETS.items():
    L = L.astype(float); N = dm.N_from_atomfirst_L(L); d, n = L.shape; r = N.shape[0]
    worst = 0.0
    for _ in range(40):
        x = np.exp(np.random.randn(n)*1.2)
        H = dm.reaction_order(x, L, N)
        q = L@x; k = np.exp(N@np.log(x))
        # finite-diff: perturb (log q, log k), resolve x, measure d log x
        base = np.concatenate([np.log(q), np.log(k)]); eps=1e-6
        Hfd = np.zeros((n, n))
        for c in range(n):
            pert = base.copy(); pert[c]+=eps
            xp = dm.solve_equilibrium(np.exp(pert[:d]), np.exp(pert[d:]), L, N, x0=x, steps=3)
            xm_pert = base.copy(); xm_pert[c]-=eps
            xm = dm.solve_equilibrium(np.exp(xm_pert[:d]), np.exp(xm_pert[d:]), L, N, x0=x, steps=3)
            Hfd[:, c] = (np.log(xp)-np.log(xm))/(2*eps)
        worst = max(worst, np.abs(H-Hfd).max())
    print(f"  {nm:12s}: max|H - H_fd| = {worst:.2e}")

banner("(2) reaction_order_row equals the full row (sparse single-row solve)")
for nm, L in NETS.items():
    L = L.astype(float); N = dm.N_from_atomfirst_L(L); n = L.shape[1]
    x = np.exp(np.random.randn(n))
    H = dm.reaction_order(x, L, N)
    err = max(np.abs(dm.reaction_order_row(x,L,N,j)-H[j]).max() for j in range(n))
    print(f"  {nm:12s}: max row mismatch = {err:.1e}")

banner("(3) enumerate regimes: ranking vs count-polytope AGREE")
for nm, L in NETS.items():
    R1 = dm.enumerate_regimes_ranking(L)
    R2, cv = dm.enumerate_regimes_countpolytope(L)
    s1 = {D.tobytes() for D in R1}
    s2 = {np.asarray(D).astype(int).tobytes() for D in R2}
    print(f"  {nm:12s}: ranking={len(R1)} regimes, countpoly={len(R2)} vertices, "
          f"identical sets={s1==s2}")

banner("(4) regular/singular classification + nullity")
for nm, L in NETS.items():
    N = dm.N_from_atomfirst_L(L)
    R = dm.enumerate_regimes_ranking(L)
    nus = [dm.regime_nullity(D, N) for D in R]
    nreg = sum(nu==0 for nu in nus)
    print(f"  {nm:12s}: {nreg} regular, {len(R)-nreg} singular; nullities {sorted(set(nus))}")

banner("(5) regular regime order = limit of reaction_order along its validity cone")
L = NETS["ESC"].astype(float); N = dm.N_from_atomfirst_L(L)
for D in dm.enumerate_regimes_ranking(L):
    if dm.regime_nullity(D, N) != 0:
        continue
    Hreg = dm.regime_reaction_order(D, N)
    # find an interior log-x direction of the validity cone, march to infinity
    C,_ = dm.validity_constraints_x(D, L)
    # pick direction g with C g > 0 (Chebyshev center of the cone on the sphere)
    from scipy.optimize import linprog
    m,nv=C.shape
    A_ub=np.hstack([-C,np.ones((m,1))]); b=np.zeros(m)
    res=linprog(np.r_[np.zeros(nv),-1],A_ub=A_ub,b_ub=b,bounds=[(-1,1)]*nv+[(None,1)],method="highs")
    g=res.x[:nv]
    x=np.exp(20*g)
    Hlim=dm.reaction_order(x,L,N)
    print(f"  regime {D.tolist()} regular: max|H(limit)-[D;N]^-1| = {np.abs(Hlim-Hreg).max():.2e}")

banner("(6) validity feasibility: every regime achievable? (ESC, competitive)")
for nm in ["ESC","competitive"]:
    L=NETS[nm].astype(float); N=dm.N_from_atomfirst_L(L)
    R=dm.enumerate_regimes_ranking(L)
    feas=[dm.regime_feasible(D,L,N,chart="x") for D in R]
    print(f"  {nm:12s}: {sum(feas)}/{len(R)} regimes feasible (full-dim validity cone)")

banner("(7) dominance skeleton: vertices + edges (ESC)")
L=NETS["ESC"].astype(float); N=dm.N_from_atomfirst_L(L)
regimes,edges,feas=dm.skeleton(L,N)
labels={}
for i,D in enumerate(regimes):
    dom=tuple(int(np.flatnonzero(D[r])[0]) for r in range(D.shape[0]))
    labels[i]=dom
print("  vertices (dominant cols per row):", labels)
print("  edges:", sorted(edges))

banner("(8) homotopy: solve_equilibrium recovers known x; warm-start trajectory")
L=NETS["competitive"].astype(float); N=dm.N_from_atomfirst_L(L); n=L.shape[1]
x_true=np.exp(np.random.randn(n)); q=L@x_true; k=np.exp(N@np.log(x_true))
x_solved=dm.solve_equilibrium(q,k,L,N)
print(f"  cold solve: max|x-x_true| = {np.abs(x_solved-x_true).max():.2e}")
# trajectory: ramp the enzyme total q1 up, warm-started from the previous solve
q_base=L@x_true
qs=[np.array([q_base[0]*t, q_base[1], q_base[2]]) for t in np.linspace(1,5,12)]
traj=dm.integrate_trajectory(qs,k,L,N,warm_start=True)
# check each solves its equation
res=max(np.abs(np.concatenate([np.log(L@x),N@np.log(x)])-np.concatenate([np.log(qq),np.log(k)])).max()
        for x,qq in zip(traj,qs))
print(f"  warm-start trajectory ({len(qs)} pts): max equilibrium residual = {res:.1e}")
print("\nALL CHECKS DONE")
