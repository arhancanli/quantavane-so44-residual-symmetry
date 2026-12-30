"""Proposition 1 and Lemma 2 of the paper against the embedding tensor in the 56-dimensional representation.
usage: python3 compare.py [seed].  Exit code 1 if a comparison fails or a control does not fail."""
import sys
from so44 import *
rng = np.random.default_rng(int(sys.argv[1]) % 2**32 if len(sys.argv) > 1 else 7); bad = 0

def report(name, err, tol, control=False):
    global bad
    ok = (err > tol) if control else (err < tol); bad += not ok
    print('RESULT %-72s %8.1e  %s' % (name, err, 'ok' if ok else 'FAILED'), flush=True)

P = noncompact(); v, g, H = derivatives(tensor(.3), list(P)); e = np.linalg.eigvalsh(H) / v
report('origin, w = .3: V = 16 and gradient 0', max(abs(v - 16), abs(g).max()), 1e-12)
report('origin: m^2/V = -2 (2), 0 (16), 1 (16), 2 (36)', abs(e - np.repeat([-2., 0, 1, 2], [2, 16, 16, 36])).max(), 1e-12)

for A, name in (((0, 1, 2, 3), "z  = diag(1,1,1,1|-1,-1,-1,-1)"), ((0, 1, 4, 5), "z' = diag(1,1,-1,-1|1,1,-1,-1)")):
    S = Sector(A); err = 0; con = {'31 instead of 32 in the second part': 9e9, 'second part with the sign changed in one six-plane': 9e9, '8.1 instead of 8 in the first part': 9e9, 'w replaced by -w': 9e9}
    print(name, 'numbers of positive directions of U_1..U_4:', S.signature)
    for _ in range(30):
        w = rng.uniform(0, np.pi); x = rng.normal(size=38) * rng.choice([.1, .2, .3]); p36 = np.einsum('a,aij->ij', x[2:], S.D36); p2 = x[0] * S.h + x[1] * S.t
        g = expm(p36) @ expm(p2); F = move(np.linalg.inv(g), tensor(w)); size = NORM * np.vdot(F, F); v = NORM * quad(F, F)
        L, m = S.U.T @ S.v12(expm(p36)) @ S.U, expm(S.v2(p2)); f = S.dress(S.tensor(w, S.signs), L, m); s = S.signs[1]
        a, k = S.V3(f, s, True); k2 = S.V3(f, (s[0], -s[1]), True)[1]; f2 = S.dress(S.tensor(-w, S.signs), L, m)
        err = max(err, abs(a + k - v) / size)
        for key, val in zip(con, (a + 31 / 32 * k, a + k2, 8.1 / 8 * a + k, S.V3(f2, s))): con[key] = min(con[key], abs(val - v) / size)
    report('Proposition 1 at 30 random points, any w', err, 1e-12)
    for key, val in con.items(): report('  control: ' + key, val, 1e-9, True)

# Lemma 2: potential on SL(8)/SO(8), and no slope in the 35 directions of the four-forms
err = slope = 0
for _ in range(12):
    w = rng.uniform(0, np.pi); y = rng.normal(size=(8, 8)) * .3; y = (y + y.T) / 2; y -= np.eye(8) * np.trace(y) / 8; G = expm(y); g = expm(sl8(y)); T = G.T @ np.diag(ETA) @ G; Ti = np.linalg.inv(T)
    q = lambda M: 2 * np.sum(M * M) - np.trace(M) ** 2; val = np.cos(w) ** 2 * q(T) + np.sin(w) ** 2 * q(Ti)
    F = move(np.linalg.inv(g), tensor(w)); v = NORM * quad(F, F); Fs = NORM * (F + 7 * np.transpose(F, (0, 2, 1)))
    gr = np.array([-2 * np.vdot(act(p, F), Fs) for p in P[35:]]); size = NORM * np.vdot(F, F)
    err = max(err, abs(val - v) / size); slope = max(slope, abs(gr).max() / size)
report('Lemma 2: V on SL(8)/SO(8)', err, 1e-12); report('Lemma 2: slope along the 35 four-forms', slope, 1e-12)
import resource; print("RESULT peak memory %d MB" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // (2**20 if sys.platform == "darwin" else 1024)))
print('RESULT compare.py:', 'all comparisons passed' if not bad else '%d FAILED' % bad); sys.exit(int(bad > 0))
