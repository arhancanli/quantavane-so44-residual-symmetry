"""SO(4,4) supergravity in four dimensions with a dyonic parameter c = tan w: two independent forms of the potential.

1. Embedding tensor: E7(7) in the 56-dimensional representation, basis x^{ab}, y_{ab} of SL(8);
   V = N (X_mn^r X_mn^r + 7 X_mn^r X_mr^n) for the dressed tensor (de Wit, Samtleben, Trigiante), normalised to V = 16 at the origin.
2. Three-forms: SL(2) x SO(6,6), the formula of Proposition 1 of the paper, for the 38 scalars that are fixed by an involution.
In the programs w is the angle omega of the paper.
Units: V = 16 at the point with symmetry SO(4) x SO(4); scalar directions have norm 1 when the roots of E7 have norm^2 2, then the
second derivatives of V are the values of m^2 (m^2 = -2 V for the tachyons at V = 16).
"""
import itertools as it, numpy as np
PAIRS = list(it.combinations(range(8), 2)); IX = {p: i for i, p in enumerate(PAIRS)}
ETA = np.array([1., 1, 1, 1, -1, -1, -1, -1])

def sign(p):
    return (-1) ** sum(p[i] > p[j] for i in range(len(p)) for j in range(i + 1, len(p)))

def sl8(L):
    "matrix of L in sl(8) on (x^{ab}, y_{ab})"
    A = np.zeros((28, 28))
    for i, (a, b) in enumerate(PAIRS):
        for j, (c, d) in enumerate(PAIRS):
            A[i, j] = L[a, c] * (b == d) - L[a, d] * (b == c) - L[b, c] * (a == d) + L[b, d] * (a == c)
    T = np.zeros((56, 56)); T[:28, :28] = A; T[28:, 28:] = -A.T
    return T

def fourform(S):
    "matrix of the four-form S = {4-subset: value}"
    T = np.zeros((56, 56))
    for q, v in S.items():
        r = tuple(k for k in range(8) if k not in q); e = sign(q + r)
        for a, b in it.combinations(range(4), 2):
            c, d = [k for k in range(4) if k not in (a, b)]; s = sign((a, b, c, d))
            T[28 + IX[(q[a], q[b])], IX[(q[c], q[d])]] += s * v
            T[IX[(r[a], r[b])], 28 + IX[(r[c], r[d])]] += s * v * e
    return T

def selfdual(q):
    r = tuple(k for k in range(8) if k not in q); return fourform({q: 1., r: float(sign(q + r))})

def unit(p):
    return p / np.sqrt(np.vdot(p, p) / 12)

def noncompact():
    "orthonormal basis of the 70 scalar directions"
    P = []
    for a, b in PAIRS:
        L = np.zeros((8, 8)); L[a, b] = L[b, a] = 1; P.append(unit(sl8(L)))
    for k in range(1, 8):
        P.append(unit(sl8(np.diag([1.] * k + [-k] + [0.] * (7 - k)))))
    return np.array(P + [unit(selfdual(q)) for q in it.combinations(range(8), 4) if 0 in q])

def gauge():
    "the 28 generators of so(4,4): matrices L with L eta + eta L^T = 0"
    out = []
    for a, b in PAIRS:
        L = np.zeros((8, 8)); L[a, b] = ETA[b]; L[b, a] = -ETA[a]; out.append(L)
    return out

def tensor(w):
    "X_{mn}^r, first index m = (x^{ab}: electric, y_{ab}: magnetic); stored as F[m, n, r]"
    F = np.zeros((56, 56, 56))
    # generators of so(4,4) labelled by pairs of axes, built with eta for the electric and with its inverse for the magnetic vectors
    for i, (a, b) in enumerate(PAIRS):
        L = np.zeros((8, 8)); L[a, :] += np.eye(8)[b] * ETA[b]; L[b, :] -= np.eye(8)[a] * ETA[a]
        K = np.zeros((8, 8)); K[:, a] += np.eye(8)[b] * ETA[b]; K[:, b] -= np.eye(8)[a] * ETA[a]
        F[i] = np.cos(w) * sl8(L).T; F[28 + i] = np.sin(w) * sl8(K).T
    return F

def act(p, F):
    "derivative of F under exp(t p): lower indices m, n, upper index r"
    return -(p.T @ F.reshape(56, -1)).reshape(56, 56, 56) - np.matmul(p.T, F) + np.matmul(F, p.T)

def move(g, F):
    gi = np.linalg.inv(g).T; G = (gi @ F.reshape(56, -1)).reshape(56, 56, 56); return np.matmul(np.matmul(gi, G), g.T)

def expm(p):
    e, U = np.linalg.eigh(p); return (U * np.exp(e)) @ U.T

def quad(F, G):
    return np.vdot(F, G) + 7 * np.vdot(F, np.transpose(G, (0, 2, 1)))

NORM = 16 / quad(tensor(0.), tensor(0.))

def V56(g, w):
    "potential at the point g K of E7(7)/SU(8)"
    F = move(np.linalg.inv(g), tensor(w)); return NORM * quad(F, F)

def derivatives(F, D, block=10):
    """V, gradient and Hessian at the origin for the dressed tensor F, in the directions D (point exp(sum x_i D_i)).
    The first derivatives are made again for every pair of blocks, so that the program stays small (about 100 MB)."""
    n = len(D); Fs = NORM * (F + 7 * np.transpose(F, (0, 2, 1))); v = np.vdot(F, Fs); g = np.zeros(n); H = np.zeros((n, n))
    first = lambda r: np.array([-act(D[i], F).ravel() for i in r]); parts = [range(i, min(i + block, n)) for i in range(0, n, block)]
    for ri in parts:
        A = first(ri); g[ri] = 2 * A @ Fs.ravel(); a = A.reshape(-1, 56, 56, 56); B = 2 * NORM * (A + 7 * a.transpose(0, 1, 3, 2).reshape(len(ri), -1))
        for k, i in enumerate(ri): B[k] += 2 * act(-D[i].T, Fs).ravel()
        for rj in parts:
            H[np.ix_(ri, rj)] = B @ (A if rj is ri else first(rj)).T
    return v, g, (H + H.T) / 2

# ---------------------------------------------------------------- three-forms
TRI = [t for t in it.combinations(range(6), 3)]
EPS6 = np.zeros((6,) * 6)
for _p in it.permutations(range(6)):
    EPS6[_p] = sign(_p)
STAR = EPS6.reshape(216, 216) / 6

def wedge(u):
    f = np.zeros((12, 12, 12))
    for p in it.permutations(range(3)):
        f += sign(p) * np.einsum('i,j,k->ijk', u[p[0]], u[p[1]], u[p[2]])
    return f

# Orientations of U_1..U_4, of E_- and E_+, and two signs of the map between the 56-dimensional basis and the doublets.
# They were found by trying all 256 choices at three points (exactly two choices fit; they differ by the sign of all eps_i).
SIGNS = {(0, 1, 2, 3): ((1, -1, -1, -1), (1, -1), 1, -1), (0, 1, 4, 5): ((1, -1, 1, 1), (1, -1), 1, 1)}

class Sector:
    """The 38 scalars that are fixed by the involution with eigenspaces A, B (four axes each).
    A = (0,1,2,3): z = diag(1_4,-1_4).   A = (0,1,4,5): z' = diag(1,1,-1,-1|1,1,-1,-1)."""
    def __init__(self, A):
        B = tuple(k for k in range(8) if k not in A); self.A, self.B = A, B
        up = [IX[p] for p in it.combinations(A, 2)] + [28 + IX[p] for p in it.combinations(B, 2)]
        dn = [28 + IX[p] for p in it.combinations(A, 2)] + [IX[p] for p in it.combinations(B, 2)]
        zz = np.zeros(8); zz[list(A)] = .5; zz[list(B)] = -.5
        self.h, self.t = unit(sl8(np.diag(zz))), unit(selfdual(A)); K = self.t[np.ix_(up, dn)]; K = K / np.sqrt(np.sum(K * K) / 12)
        full = np.zeros(56); full[up] = 1; full[dn] = 1; Z = np.diag(2 * full - 1)
        P = noncompact(); even = [p for p in P if abs(Z @ p - p @ Z).max() < 1e-12]
        # so(6,6): the part of the even directions that is orthogonal to the plane of h and t
        Q = np.array([p.ravel() for p in even]); pl = np.array([self.h.ravel(), self.t.ravel()]); Q = Q - (Q @ pl.T / 12) @ pl
        u, s, vt = np.linalg.svd(Q, full_matrices=False); self.D36 = [np.sqrt(12) * v.reshape(56, 56) for v in vt[:36]]; assert s[35] > 1e-6 and (len(s) == 36 or s[36] < 1e-9)
        self.up, self.dn, self.K = up, dn, K; self.D = [self.h, self.t] + self.D36
        # invariant metric of signature (6,6): wedge product on pairs from A, minus that on pairs from B (or plus: decided by invariance)
        def wd(S):
            m = np.zeros((6, 6)); q = list(it.combinations(S, 2))
            for i, x in enumerate(q):
                for j, y in enumerate(q):
                    if not set(x) & set(y): m[i, j] = sign(tuple(S.index(k) for k in x + y))
            return m
        for s in (1, -1):
            g = np.block([[wd(A), np.zeros((6, 6))], [np.zeros((6, 6)), s * wd(B)]]); X = [self.v12(d) for d in self.D36]
            if max(abs(g @ x + x.T @ g).max() for x in X) < 1e-12: self.g = g
        # explicit bases: in each block the two-forms (x +- star x)/sqrt 2 for the pairs x that contain the first axis;
        # they span U_i (selfdual, antiselfdual with respect to eta) and are orthonormal up to the sign of g
        fam = []
        for blk, S in ((0, A), (6, B)):
            q = list(it.combinations(S, 2)); star = wd(S) * np.array([ETA[a] * ETA[b] for a, b in q])[None, :]
            for sg in (1, -1):
                b = np.zeros((3, 12)); b[:, blk:blk + 6] = ((np.eye(6) + sg * star)[:, :3] / np.sqrt(2)).T
                fam.append((b, np.array([v @ self.g @ v for v in b]), blk))
        order = sorted(range(4), key=lambda i: (fam[i][2], -fam[i][1].sum())); fam = [fam[i] for i in order]
        self.signature = [int((l > 0).sum()) for _, l, _ in fam]; self.eps = [wedge((self.g @ b.T).T) for b, _, _ in fam]
        vec = [(l[i], b[i], (n, i)) for n, (b, l, _) in enumerate(fam) for i in range(3)]; vec = [v for v in vec if v[0] < 0] + [v for v in vec if v[0] > 0]
        self.U = np.array([v for _, v, _ in vec]).T; self.where = [q for _, _, q in vec]      # E_- and E_+ of the origin; where[j] = (i, m): vector m of U_{i+1}
        self.norm = np.array([np.sign(l) for l, _, _ in vec])
        self.signs = SIGNS.get(tuple(A))
    def v12(self, p): return p[np.ix_(self.up, self.up)]
    def v2(self, p):
        "the SL(2) part: 2 x 2 matrix on the doublet index"
        a = np.trace(p[np.ix_(self.up, self.up)]) / 12; d = np.trace(p[np.ix_(self.dn, self.dn)]) / 12; b = np.sum(p[np.ix_(self.up, self.dn)] * self.K) / 12; return np.array([[a, b], [b, d]])
    def columns(self, w):
        C, S = np.cos(w), np.sin(w); return np.array([[C, C, S, -S], [S, -S, -C, -C]])
    def tensor(self, w, signs):
        "f_a = sum_i c_ai eps_i, components in the basis of E_-, E_+ of the origin"
        o, _, _, e = signs; c = self.columns(w) * np.array([[1], [e]]); f = sum(o[i] * np.einsum('a,ijk->aijk', c[:, i], self.eps[i]) for i in range(4))
        return np.einsum('aijk,im,jn,kp->amnp', f, self.U, self.U, self.U, optimize=True)
    def dress(self, f, L, m):
        return np.einsum('ab,bijk,im,jn,kp->amnp', m, f, L, L, L, optimize=True)
    @staticmethod
    def blocks(f):
        a, b = slice(0, 6), slice(6, 12); return f[:, a, a, a], f[:, a, a, b], f[:, b, b, a], f[:, b, b, b]
    def V3(self, f, s, parts=False):
        "Proposition 1: 4 (|f_{--+}|^2 + |f_{-++}|^2 - |f_{---}|^2 - |f_{+++}|^2) + 16 s_- (f_1 ^ f_2)(E_-) + 16 s_+ (f_1 ^ f_2)(E_+)"
        mmm, mmp, ppm, ppp = self.blocks(f); W = 4 * ((mmp ** 2).sum() / 2 + (ppm ** 2).sum() / 2 - (mmm ** 2).sum() / 6 - (ppp ** 2).sum() / 6)
        k = 16 * (s[0] * mmm[0].ravel() @ STAR @ mmm[1].ravel() / 6 + s[1] * ppp[0].ravel() @ STAR @ ppp[1].ravel() / 6)
        return (W, k) if parts else W + k
    def V38(self, L12, m2, w, signs=None):
        "L12 in SO(6,6), m2 in SL(2) (symmetric), both in the 56-dimensional basis"
        signs = signs or self.signs; L = self.U.T @ L12 @ self.U; m = m2 if signs[2] > 0 else np.linalg.inv(m2); return self.V3(self.dress(self.tensor(w, signs), L, m), signs[1])
