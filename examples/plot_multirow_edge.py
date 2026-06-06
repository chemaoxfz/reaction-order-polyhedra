"""
The multi-row tie-wall edge (C1,C1)-(C2,C2) of the two-state complex, shown in
dominance space (count-polytope projection) and reaction-order space (order of the
bound complex C1).  Both endpoints differ in BOTH rows yet form a genuine edge.
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import linprog
import dominance as dm

np.random.seed(0)
L = np.array([[1,0,1,1],[0,1,1,1]], float); N = dm.N_from_atomfirst_L(L)
COL = {0:"E",1:"S",2:"C_1",3:"C_2"}
regimes, edges = dm.skeleton(L)
name = lambda a: "("+",".join(COL[j] for j in a)+")"
sing = {a for a in regimes if not dm.is_regular(dm.assignment_to_matrix(a,4), N)}
SPECIAL = tuple(sorted(((2,2),(3,3))))                      # (C1,C1)-(C2,C2)

# ---- count-polytope projection of a count vector s=(sE,sS,sC1,sC2) ----
def projc(s):
    sE,sS,sC1,sC2 = s
    return np.array([sC2 - sC1, sC1 + sC2 - 0.5*sE - 1.5*sS])

# ---- deep interior point of a regime's validity cone (for regime images) ----
def deep_point(a, M=22.0):
    D = dm.assignment_to_matrix(a,4); C,_ = dm.validity_constraints_x(D, L)
    m,nv = C.shape
    res = linprog(np.r_[np.zeros(nv),-1.0],
                  A_ub=np.hstack([-C, np.ones((m,1))]), b_ub=np.zeros(m),
                  bounds=[(-1,1)]*nv+[(None,1)], method="highs")
    g = res.x[:nv]
    return np.exp(M*g)

# ---- samples: dominance count vectors and the order of C1 ----
Sproj=[]; ord_pts=[]
for _ in range(9000):
    x = np.exp(np.random.randn(4)*4.0)
    Phi = (L*x[None,:])/(L@x)[:,None]
    Sproj.append(projc(Phi.sum(0)))
    H = dm.reaction_order(x, L, N)
    ord_pts.append(H[2][[0,2]])              # order of C1 wrt (q1, k1) -- k1 separates C1,C2
Sproj=np.array(Sproj); ord_pts=np.array(ord_pts)

# ---- regime images in both spaces ----
cnt = {a: projc(dm.count_vector(dm.assignment_to_matrix(a,4))) for a in regimes}
ordv = {}
for a in regimes:
    H = dm.reaction_order(deep_point(a), L, N)
    ordv[a] = H[2][[0,2]]
nonach = projc(np.array([0,0,1,1.0]))                       # count of (C1,C2)/(C2,C1)

# ====================== plot ======================
fig, ax = plt.subplots(1,2, figsize=(11.4,5.2))

def draw_edges(A, pts, special_col="#d62728"):
    for (i,j) in edges:
        a,b = regimes[i], regimes[j]
        p,q = pts[a], pts[b]
        if tuple(sorted((a,b)))==SPECIAL:
            A.plot([p[0],q[0]],[p[1],q[1]], color=special_col, lw=3.2, zorder=4)
        else:
            A.plot([p[0],q[0]],[p[1],q[1]], color="#888888", lw=1.0, zorder=2)

# ---------- (A) dominance space: count polytope ----------
a0=ax[0]
a0.scatter(Sproj[:,0], Sproj[:,1], s=4, c="#cfe3f3", alpha=0.5, lw=0, zorder=1, label="dominance map $\\Phi(\\mathbf{x})$ (sampled)")
# count-polytope hull
from scipy.spatial import ConvexHull
V=np.array([cnt[a] for a in regimes]); hull=ConvexHull(V)
for s in hull.simplices:
    a0.plot(V[s,0], V[s,1], color="#34557a", lw=1.4, ls=(0,(5,3)), zorder=3)
draw_edges(a0, cnt)
for a in regimes:
    p=cnt[a]; isS=a in sing
    a0.scatter(*p, s=120, c=("#ffffff"), edgecolors=("#d62728" if tuple(sorted((a,SPECIAL[0])))[0]==a or a in SPECIAL else "#1a1a1a"),
               linewidths=1.8, zorder=5)
    dy = 0.16 if p[1] < 1.6 else 0.18
    a0.annotate("$"+name(a)+"$", p, textcoords="offset points", xytext=(0,11 if p[1]>=0 else -16),
                ha="center", fontsize=10, zorder=6)
a0.scatter(*nonach, s=70, marker="x", c="#7a7a7a", zorder=7)
a0.annotate("non-achievable $(C_1,C_2),(C_2,C_1)$\nsit at the edge midpoint", nonach,
            textcoords="offset points", xytext=(18,-34), ha="center", va="center", fontsize=8.0,
            color="#555555", arrowprops=dict(arrowstyle="->", color="#999999", lw=0.8))
a0.set_title("(A) Dominance space (count polytope)", fontsize=11.5)
a0.set_xlabel("$s_{C_2}-s_{C_1}$"); a0.set_ylabel("$s_{C_1}+s_{C_2}-\\frac{1}{2}s_E-\\frac{3}{2}s_S$")
a0.legend(loc="upper center", bbox_to_anchor=(0.5,-0.13), ncol=1, fontsize=8.4, framealpha=0.9)
a0.set_xlim(-2.8,2.8); a0.set_ylim(-2.6,3.0); a0.grid(alpha=0.18)

# ---------- (B) reaction-order space: order of C1 ----------
a1=ax[1]
a1.scatter(ord_pts[:,0], ord_pts[:,1], s=4, c="#d8efd8", alpha=0.5, lw=0, zorder=1, label="order of $C_1$ (sampled)")
draw_edges(a1, ordv)
off = {(0,1):(8,-12), (3,3):(8,4)}                          # nudge a couple of labels
for a in regimes:
    p=ordv[a]; isS=a in sing
    a1.scatter(*p, s=120, c=("#fff2cc" if isS else "#ffffff"),
               edgecolors=("#d62728" if a in SPECIAL else "#1a1a1a"), linewidths=1.8, zorder=5,
               marker=("s" if isS else "o"))
    a1.annotate("$"+name(a)+"$", p, textcoords="offset points", xytext=off.get(a,(8,7)), fontsize=9.5, zorder=6)
a1.set_title("(B) Reaction-order space (order of $C_1$)", fontsize=11.5)
a1.set_xlabel("$\\partial\\log C_1/\\partial\\log q_1$")
a1.set_ylabel("$\\partial\\log C_1/\\partial\\log k_1$")
a1.plot([],[],"s",mfc="#fff2cc",mec="#1a1a1a",label="singular regime")
a1.legend(loc="upper center", bbox_to_anchor=(0.5,-0.13), ncol=2, fontsize=8.4, framealpha=0.9)
a1.set_xlim(-0.18,1.22); a1.set_ylim(-0.28,1.3); a1.grid(alpha=0.18)
a1.annotate("traversed in the\n$k$-direction", (0.5,0.5), textcoords="offset points",
            xytext=(34,0), ha="left", va="center", fontsize=8.0, color="#b03030",
            arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.9))

fig.suptitle("The tie-wall edge $(C_1,C_1)$--$(C_2,C_2)$ flips both rows at once "
             "(two-state complex $C_1,C_2{=}E{+}S$)", y=0.99, fontsize=12)
fig.tight_layout(rect=(0,0,1,0.96))
fig.savefig("fig-multirow-edge.pdf", bbox_inches="tight")
fig.savefig("fig-multirow-edge.png", dpi=135, bbox_inches="tight")
print("regime images (order of C1):")
for a in regimes: print(f"  {name(a):11s} count->{np.round(cnt[a],2)}  ordC1->{np.round(ordv[a],3)}  {'SING' if a in sing else ''}")
print("saved fig-multirow-edge.pdf")
