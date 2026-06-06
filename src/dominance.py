"""
dominance.py -- modern, theory-backed computation of dominance regimes and
reaction-order polyhedra for binding networks, in (q, k) notation.

This module is the computational companion to Part III of the supplement.  It
implements, with the dominance-polytope theorem as the organising principle:

  * the reaction-order (log-derivative) formula and its sparse single-row solve;
  * enumeration of the dominance regimes (vertices of the dominance polytope)
    two independent ways -- by rankings and by the count polytope -- that
    cross-check each other;
  * the regular / singular classification of regimes (Part II, Def. regular-singular)
    and the map from a regime to its reaction order (regular: a matrix inverse;
    singular: vertex + rays from the nullspace);
  * the validity region of a regime as a linear program in the x, (xa, k) and
    (q, k) charts;
  * the dominance skeleton (vertices + edges) and its image in reaction-order space.

Conventions (matching the paper).  x in R^n_{>0} species; L in Z^{d x n} the
conservation/totals matrix (atom-first L = [I_d | L2]); N in Z^{r x n} reduced
stoichiometry with ker N = rowspan L and N L^T = 0; totals q = L x; reduced
binding constants k with N log x = log k.  A dominance regime D_sigma is a
{0,1} assignment matrix (one 1 per row) picking the dominant species of each
total.  M(x; A) = [[A diag(x)], [N]];  reaction order H = M(x; L)^{-1} scaled.
"""
from __future__ import annotations
import numpy as np
from itertools import product, permutations, combinations

# --------------------------------------------------------------------------
# Network construction
# --------------------------------------------------------------------------

def N_from_atomfirst_L(L):
    """For atom-first L = [I_d | L2], return N = [-L2^T | I_r] (ker N = rowspan L)."""
    L = np.asarray(L, float); d, n = L.shape; r = n - d
    L2 = L[:, d:]
    return np.hstack([-L2.T, np.eye(r)])

def supports(L):
    """Column supports J_i = {j : L_ij != 0} of each row."""
    L = np.asarray(L)
    return [np.flatnonzero(L[i] != 0) for i in range(L.shape[0])]

# --------------------------------------------------------------------------
# Reaction-order formula (Part II) and sparse solve
# --------------------------------------------------------------------------

def M_matrix(x, L, N):
    """M(x; L) = [[L diag(x)], [N]]  (n x n)."""
    x = np.asarray(x, float)
    return np.vstack([L * x[None, :], N])

def reaction_order(x, L, N):
    """H = d log x / d log(q, k) = M(x;L)^{-1} diag([q ; 1_r]) ;  q = L x.

    Equivalently the inverse of [[diag(q)^{-1} L diag(x)],[N]].
    Returns the n x n matrix with columns ordered (log q, log k)."""
    x = np.asarray(x, float); d = L.shape[0]; r = N.shape[0]
    q = L @ x
    M = M_matrix(x, L, N)
    scale = np.concatenate([q, np.ones(r)])
    return np.linalg.solve(M, np.diag(scale))

def reaction_order_row(x, L, N, j):
    """Single row j of H (the reaction order of species x_j) by one linear solve
    M^T y = e_j, then row = (scale-weighted) y^T.  This is the cheap path used
    when only an active species' order is needed."""
    x = np.asarray(x, float); d = L.shape[0]; r = N.shape[0]
    q = L @ x
    M = M_matrix(x, L, N)
    e = np.zeros(M.shape[0]); e[j] = 1.0
    y = np.linalg.solve(M.T, e)               # row j of M^{-1}
    scale = np.concatenate([q, np.ones(r)])
    return y * scale

def activity_order(x, L, N, b):
    """Reaction order of an activity flux v = sum_j b_j x_j (b>=0): the
    activity-weighted average of the rows of H."""
    x = np.asarray(x, float); b = np.asarray(b, float)
    w = b * x; w = w / w.sum()
    H = reaction_order(x, L, N)
    return w @ H

# --------------------------------------------------------------------------
# Enumeration of dominance regimes  (vertices of the dominance polytope)
# --------------------------------------------------------------------------

def regime_from_ranking(L, order):
    """Greedy regime induced by a strict ranking `order` (order[0] is largest).
    Row i's dominant species = highest-ranked column in J_i.  O(nnz)."""
    Js = supports(L); d, n = L.shape
    rank_of = np.empty(n, int); rank_of[np.asarray(order)] = np.arange(n)
    D = np.zeros((d, n), int)
    for i, Ji in enumerate(Js):
        top = Ji[np.argmin(rank_of[Ji])]
        D[i, top] = 1
    return D

def enumerate_regimes_ranking(L):
    """All dominance regimes via the ranking map (Part II, Prop. regimes-achieved).
    Only the relative order of species that appear together in some row matters,
    so we deduplicate over the n! rankings.  Returns a list of {0,1} matrices."""
    d, n = np.asarray(L).shape
    seen = {}
    for order in permutations(range(n)):
        D = regime_from_ranking(L, order)
        seen.setdefault(D.tobytes(), D)
    return list(seen.values())

def admissible_assignments(L):
    """All L-admissible assignments a:[d]->[n] (a(i) in J_i), as {0,1} matrices."""
    Js = supports(L); d, n = np.asarray(L).shape
    out = []
    for choice in product(*[list(Ji) for Ji in Js]):
        D = np.zeros((d, n), int)
        for i, j in enumerate(choice):
            D[i, j] = 1
        out.append(D)
    return out

def count_vector(D):
    """s = 1^T D in Z_{>=0}^n : number of totals dominated by each species."""
    return np.asarray(D).sum(axis=0)

def enumerate_regimes_countpolytope(L):
    """Dominance regimes via the count polytope: the count vectors of the regimes
    are exactly the vertices of CountP(L) = conv{ 1^T P(a) : a admissible }, and a
    regime's count class is a singleton, so each vertex recovers a unique regime.

    We compute the vertices of the count polytope and, for each, recover the
    regime by the greedy top-of-menu rule restricted to that count vector.
    Returns (regimes, count_vectors)."""
    from scipy.spatial import ConvexHull
    assigns = admissible_assignments(L)
    S = np.array([count_vector(D) for D in assigns])          # |assign| x n
    # vertices of conv(S): unique rows that are extreme.  Use ConvexHull on the
    # affine hull (S lives in a hyperplane sum s_j = d, possibly lower-dim).
    uniq = np.unique(S, axis=0)
    verts = _polytope_vertices(uniq)
    regimes = [_regime_from_count(L, s) for s in verts]
    return regimes, verts

def _polytope_vertices(points):
    """Return the subset of `points` that are vertices of their convex hull,
    robust to low-dimensional (degenerate) embeddings."""
    from scipy.spatial import ConvexHull, QhullError
    P = np.asarray(points, float)
    if len(P) <= 1:
        return P.copy()
    # project onto affine hull
    c = P.mean(0); Q = P - c
    # orthonormal basis of row space via SVD
    U, sv, Vt = np.linalg.svd(Q, full_matrices=False)
    dim = int((sv > 1e-9).sum())
    if dim == 0:
        return P[:1].copy()
    Y = Q @ Vt[:dim].T
    if dim == 1:
        i0, i1 = np.argmin(Y[:, 0]), np.argmax(Y[:, 0])
        idx = sorted(set([i0, i1]))
        return P[idx].copy()
    try:
        hull = ConvexHull(Y)
        idx = sorted(set(hull.vertices.tolist()))
        return P[idx].copy()
    except QhullError:
        return P.copy()

def _regime_from_count(L, s):
    """Recover the unique regime whose count vector is the vertex s.  Among
    admissible assignments with count vector s there is exactly one achievable
    (ranking-induced) one; find it by a feasibility search over the dominant set
    {j : s_j > 0} consistent with the top-of-menu rule."""
    Js = supports(L); d, n = np.asarray(L).shape
    s = np.asarray(s, int)
    dominant = [j for j in range(n) if s[j] > 0]
    # try rankings that put the dominant species on top in some order; the unique
    # achievable assignment with this count vector is found greedily.
    for perm in permutations(dominant):
        order = list(perm) + [j for j in range(n) if j not in perm]
        D = regime_from_ranking(L, order)
        if np.array_equal(count_vector(D), s):
            return D
    raise ValueError(f"no regime recovers count vector {s}")

# --------------------------------------------------------------------------
# Regular / singular classification and reaction order of a regime
# --------------------------------------------------------------------------

def DN(D, N):
    """The stacked matrix [[D],[N]] whose invertibility defines a regular regime."""
    return np.vstack([np.asarray(D, float), N])

def regime_nullity(D, N):
    """nu(sigma) = dim ker [D; N] = d - rank(D L^T) ; 0 iff regular."""
    A = DN(D, N)
    return A.shape[1] - np.linalg.matrix_rank(A)

def is_regular(D, N, tol=1e-9):
    A = DN(D, N)
    return abs(np.linalg.det(A)) > tol

def regime_reaction_order(D, N):
    """Reaction order of a REGULAR regime: the constant matrix [D; N]^{-1}
    (Part II, Prop. admissible-regimes -- an S-system vertex)."""
    return np.linalg.inv(DN(D, N))

def regime_vertex_and_rays(D, L, N, neighbor=None, lam=1 - 1e-8):
    """Reaction-order data of a regime.

    Regular regime -> (H, []) with H = [D;N]^{-1}.

    Singular regime -> (V, R, ray_dirs): the order along an edge into the regime is
    H(lam) = V + tau R with tau = lam/(1-lam) -> infty.  We pick a regular skeleton
    neighbour D' (the other end of a cover-flip edge, Prop. edge-criterion), set
    M1 = [D';N], V = M1^{-1}, and take the residue
        R = lim_{lam->1} (1-lam) ( M(lam)^{-1} - M1^{-1} ),   M(lam)=(1-lam)M1+lam M2,
    which is the Sherman-Morrison ray for a single-row flip and the full divergent
    residue (rank nu) for a multi-row 'zero-ray' flip.  ray_dirs is an orthonormal
    basis (nu vectors) of the column space of R.  Verified: V + tau R matches
    M(lam)^{-1} along the edge to ~1e-6."""
    if is_regular(D, N):
        return regime_reaction_order(D, N), None, []
    # find a regular skeleton neighbour via a cover flip
    if neighbor is None:
        neighbor = _regular_neighbor(D, L, N)
    if neighbor is None:
        raise ValueError("no regular skeleton neighbour found for this singular regime")
    M1 = DN(neighbor, N); M2 = DN(D, N)
    V = np.linalg.inv(M1)
    M = (1 - lam) * M1 + lam * M2
    R = (1 - lam) * (np.linalg.solve(M, np.eye(M.shape[0])) - V)
    # divergence directions = column space of R, dimension nu
    U, sv, _ = np.linalg.svd(R)
    nu = regime_nullity(D, N)
    ray_dirs = U[:, :nu]
    return V, R, ray_dirs

def _regular_neighbor(D, L, N):
    """A regular regime sharing a skeleton edge (cover flip) with singular D."""
    a = assignment_tuple(D)
    for (p, q) in cover_relations(a, L):
        b = flip_across_cover(a, p, q, L)
        if b != a and is_regime(b, L):
            Db = assignment_to_matrix(b, np.asarray(L).shape[1])
            if is_regular(Db, N):
                return Db
    # fall back: any regular regime differing from D by a single-row switch
    n = np.asarray(L).shape[1]
    for Dp in enumerate_regimes_ranking(L):
        if is_regular(Dp, N) and 0 < int(np.any(Dp != np.asarray(D), axis=1).sum()):
            return Dp
    return None

# --------------------------------------------------------------------------
# Validity region of a regime (a linear program in log-coordinates)
# --------------------------------------------------------------------------

def validity_constraints_x(D, L):
    """Asymptotic validity in the x-chart: for each row i with dominant j_i, and
    each competitor j' in J_i \\ {j_i}, the inequality  log x_{j_i} - log x_{j'} > 0.
    Returns (C, c0) with C log x + c0 > 0 (here c0 = 0, asymptotic)."""
    Js = supports(L); d, n = np.asarray(L).shape
    rows = []
    for i in range(d):
        ji = int(np.flatnonzero(D[i])[0])
        for jp in Js[i]:
            if jp == ji:
                continue
            c = np.zeros(n); c[ji] = 1.0; c[jp] = -1.0
            rows.append(c)
    C = np.array(rows) if rows else np.zeros((0, n))
    return C, np.zeros(len(C))

def _xak_to_x(L, N):
    """Linear map log x = T [log xa ; log k] for atom-first L=[I|L2], N=[N1|N2]:
    T = [[I, 0],[L2^T, N2^{-1}]]."""
    d, n = L.shape; r = n - d
    L2 = L[:, d:]; N2 = N[:, d:]
    T = np.zeros((n, n))
    T[:d, :d] = np.eye(d)
    T[d:, :d] = L2.T
    T[d:, d:] = np.linalg.inv(N2)
    return T

def validity_constraints_chart(D, L, N, chart="x"):
    """Validity constraints C z + c0 > 0 in chart z: 'x' (log x), 'xak' (log xa,log k),
    or 'qk' is handled numerically elsewhere (nonlinear).  For 'xak' we compose with
    the linear chart map."""
    C, c0 = validity_constraints_x(D, L)
    if chart == "x":
        return C, c0
    if chart == "xak":
        T = _xak_to_x(L, N)
        return C @ T, c0
    raise ValueError("chart must be 'x' or 'xak' (qk validity is nonlinear; sample x)")

def regime_feasible(D, L, N, chart="x", tol=1e-7):
    """Is the regime's validity cone nonempty (full-dimensional)?  Solve the LP
    max e  s.t.  C z >= e 1,  -1 <= z <= 1 ;  feasible (with margin) iff e* > tol.
    A nonempty open cone <=> the regime is achieved on a positive-measure set."""
    from scipy.optimize import linprog
    C, c0 = validity_constraints_chart(D, L, N, chart=chart)
    if C.shape[0] == 0:
        return True
    m, nv = C.shape
    # variables [z (nv); e (1)]; maximise e
    A_ub = np.hstack([-C, np.ones((m, 1))])         # -C z + e <= c0  i.e. C z + c0 >= e ... use c0=0
    b_ub = c0.copy()
    bounds = [(-1, 1)] * nv + [(None, 1)]
    cobj = np.zeros(nv + 1); cobj[-1] = -1.0        # minimise -e
    res = linprog(cobj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    return bool(res.success and (-res.fun) > tol)

# --------------------------------------------------------------------------
# Dominance posets, the regime criterion, and the skeleton by cover flips
# --------------------------------------------------------------------------
# (Edges of the dominance skeleton are NOT always single-row switches: a tie
#  wall can flip several rows at once -- the multi-row 'zero-ray' edge.  The
#  correct, systematic criterion is the cover-flip of the dominance poset.)

def assignment_tuple(D):
    """The dominant column of each row, a tuple of length d."""
    D = np.asarray(D)
    return tuple(int(np.flatnonzero(D[i])[0]) for i in range(D.shape[0]))

def assignment_to_matrix(a, n):
    """{0,1} matrix of an assignment tuple a (length d) with n columns."""
    D = np.zeros((len(a), n), int)
    for i, j in enumerate(a):
        D[i, j] = 1
    return D

def dominance_poset(a, L):
    """Forced relations a(i) -> j for every j in J_i \\ {a(i)} (the dominant species
    of row i outranks its competitors), with transitive closure.  Returns
    (reach, acyclic): reach[p] = {q : p < q in Q(a)}."""
    Js = supports(L); n = np.asarray(L).shape[1]
    reach = {j: set() for j in range(n)}
    for i, ai in enumerate(a):
        for j in Js[i]:
            if j != ai:
                reach[ai].add(j)
    changed = True
    while changed:                                  # transitive closure
        changed = False
        for p in range(n):
            add = set().union(*[reach[m] for m in reach[p]]) if reach[p] else set()
            if not add <= reach[p]:
                reach[p] |= add; changed = True
    acyclic = all(p not in reach[p] for p in range(n))
    return reach, acyclic

def is_regime(a, L):
    """Regime criterion (Prop. poset-regime): an assignment is a dominance regime
    iff its dominance poset is acyclic.  Accepts a tuple or a {0,1} matrix."""
    if not isinstance(a, tuple):
        a = assignment_tuple(a)
    return dominance_poset(a, L)[1]

def cover_relations(a, L):
    """Cover relations p<q of the dominance poset Q(a) (no element strictly between)."""
    reach, ac = dominance_poset(a, L)
    if not ac:
        return []
    covers = []
    for p in reach:
        for q in reach[p]:
            if not any((q in reach[m]) for m in reach[p] if m != q):
                covers.append((p, q))
    return covers

def flip_across_cover(a, p, q, L):
    """a^{p->q} (Def. flip across a cover): every row assigned to p that also
    contains q switches its dominant species to q.  May change several rows."""
    Js = supports(L)
    return tuple(q if (ai == p and q in Js[i]) else ai for i, ai in enumerate(a))

def skeleton(L, N=None, feasible_chart=None):
    """The dominance skeleton via the edge criterion (Prop. edge-criterion).

    Returns (regimes, edges) where `regimes` is the list of regime assignment
    tuples (acyclic dominance posets, Prop. poset-regime) and `edges` is the set of
    index pairs {i,j} joined by a cover flip a^{p->q}.  An edge may flip several
    rows at once (a tie wall / zero ray); the single-row switch is the special case.
    By the Cayley-quotient corollary the skeleton is connected."""
    regimes = [assignment_tuple(D) for D in enumerate_regimes_ranking(L)]
    regset = set(regimes); idx = {a: i for i, a in enumerate(regimes)}
    edges = set()
    for a in regimes:
        for (p, q) in cover_relations(a, L):
            b = flip_across_cover(a, p, q, L)
            if b != a and b in regset:
                edges.add(tuple(sorted((idx[a], idx[b]))))
    return regimes, edges

def regimes_adjacent(D1, D2, L):
    """Do two regimes share a skeleton edge?  (A cover flip of one yields the other.)
    Replaces the naive 'differ in one row' test, which misses multi-row tie walls."""
    a, b = assignment_tuple(D1), assignment_tuple(D2)
    for (p, q) in cover_relations(a, L):
        if flip_across_cover(a, p, q, L) == b:
            return True
    for (p, q) in cover_relations(b, L):
        if flip_across_cover(b, p, q, L) == a:
            return True
    return False

# --------------------------------------------------------------------------
# Homotopy continuation: solve N log x = log k, L x = q  from canonical x = 1.
# --------------------------------------------------------------------------

def solve_equilibrium(q, k, L, N, x0=None, steps=24, newton_tol=1e-12, max_newton=50):
    """Solve the binding equilibrium f(log x) = (log q, log k) by Newton homotopy
    from a start point.  Canonical start x0 = 1 gives (q0, k0) = (L 1, exp(N 0)=1);
    we homotope (log q, log k) linearly from (log q0, log k0) to the target and
    Newton-correct using the exact Jacobian M(x;L) (Part II).  Warm starts: pass
    x0 from a nearby solved point to cut the step count."""
    L = np.asarray(L, float); N = np.asarray(N, float)
    n = L.shape[1]
    if x0 is None:
        x0 = np.ones(n)
    logx = np.log(np.asarray(x0, float))
    q0 = L @ np.exp(logx); k0 = np.exp(N @ logx)
    tgt = np.concatenate([np.log(q), np.log(k)])
    src = np.concatenate([np.log(q0), np.log(k0)])
    for s in range(1, steps + 1):
        goal = src + (tgt - src) * (s / steps)
        for _ in range(max_newton):
            x = np.exp(logx)
            F = np.concatenate([np.log(L @ x), N @ logx]) - goal
            if np.max(np.abs(F)) < newton_tol:
                break
            qq = L @ x
            J = np.vstack([(L * x[None, :]) / qq[:, None], N])     # d f / d log x
            logx = logx - np.linalg.solve(J, F)
    return np.exp(logx)

def integrate_trajectory(q_path, k, L, N, warm_start=True, **kw):
    """Solve the equilibrium at each total in q_path, optionally warm-starting each
    solve from the previous solution (the slow variable moves little between steps,
    so the previous x is an excellent predictor)."""
    xs = []; x_prev = None
    for q in q_path:
        x = solve_equilibrium(q, k, L, N, x0=(x_prev if warm_start else None),
                              steps=(4 if (warm_start and x_prev is not None) else kw.get("steps", 24)))
        xs.append(x); x_prev = x
    return np.array(xs)
