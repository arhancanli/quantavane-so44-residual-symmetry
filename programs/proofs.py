"""The formulas and inequalities in the proofs, tested at random points (floating point) and at the points of data/points.json.
The proofs in the paper are by hand and do not use this program.   In the programs w is the angle omega of the paper and c = tan w.
usage: python3 proofs.py [seed].  Exit code 1 if anything fails."""
import sys, json, os, resource
from so44 import *
rng = np.random.default_rng(int(sys.argv[1]) % 2**32 if len(sys.argv) > 1 else 11); bad = 0
def report(name, err, tol, control=False):
    global bad
    ok = (err > tol) if control else (err < tol); bad += not ok; print('RESULT %-86s %9.1e  %s' % (name, err, 'ok' if ok else 'FAILED'), flush=True)
ALL = np.array(list(it.combinations(range(12), 3))); POS = {tuple(t): i for i, t in enumerate(ALL)}
MIXED = np.array([1. if (t < 6).sum() in (1, 2) else -1. for t in ALL])            # +1: types --+, -++; -1: ---, +++
COMP = [tuple(k for k in range(6) if k not in t) for t in TRI]; ORD = np.array([sign(t + c) for t, c in zip(TRI, COMP)])
HALF = [([POS[tuple(x + o for x in t)] for t in TRI], [POS[tuple(x + o for x in t)] for t in COMP]) for o in (0, 6)]
def columns(w): C, S = np.cos(w), np.sin(w); return np.array([[C, C, S, -S], [S, -S, -C, -C]])
def parts(E, c, s):
    "E: rows 0-5 span E_-, rows 6-11 E_+ ; coordinates (U_1, U_2, U_3, U_4), three each. c = the columns u_1..u_4 of the paper. Returns the matrix W_ab and the second part of V"
    d = np.array([np.linalg.det(E[ALL][:, :, 3 * i:3 * i + 3]) for i in range(4)]); f = c @ d; W = .5 * (f * MIXED) @ f.T
    return W, 16 * sum(s[o] * np.sum(ORD * f[0, HALF[o][0]] * f[1, HALF[o][1]]) for o in (0, 1))
def rotation(n): q, r = np.linalg.qr(rng.normal(size=(n, n))); q = q * np.sign(np.diag(r)); q[:, 0] *= np.sign(np.linalg.det(q)); return q
def sl2(size=.7): a, b = rng.normal(size=2) * size; return expm(np.array([[a, b], [b, -a]]))

# ---------------------------------------------------------------- Section 3 (Theorem A)
c_ = np.cosh; s_ = np.sinh; e1 = e2 = e3 = e4 = 0.; low = 9e9; count = 0; n_ineq = 0; worst = 0.
B = 8 - 4 * np.sqrt(3); Cdir = np.array([1, 1, 1, 1, 1, 0.])
def phi_gamma(r, T, e):
    x, y = c_(2 * r[T]), s_(2 * r[T]); return x.sum() - x.prod() - e * y.prod(), c_(r[T]).prod() + e * s_(r[T]).prod()
def d_phi(r, T, e): h = 1e-6; return (phi_gamma(r + h * Cdir, T, e)[0] - phi_gamma(r - h * Cdir, T, e)[0]) / (2 * h)
def growth(t, T, e):
    t = t[T]; tb = 5 not in T
    if tb: return (t.sum() + e * (t[0] * t[1] + t[0] * t[2] + t[1] * t[2])) / (1 + e * t.prod())
    return (t[0] + t[1]) * (1 + e * t[2]) / (1 + e * t.prod())
def dmin(a, b, c): return 1 - (1 - a) * (1 - b) * (1 - c) / (1 - a * b * c)
for tr in range(600):
    r = np.sort(rng.uniform(0, rng.choice([.05, .3, .8, 1.5, 2.5]), 6))[::-1].copy(); k = tr % 6
    if k == 1: r[:] = r[0]
    if k == 2: r[3:] = r[5]
    if k == 3: r[1:] = r[1]
    if k == 4: r[4:] = 0
    r[5] *= rng.choice([-1, 1]); w = rng.uniform(0, np.pi); t = np.tanh(r); dst = dmin(*t[:3])
    if tr < 150 and r[0] < 1.6:
        p, n = rotation(6), rotation(6); al = np.hstack([p[:, :3], 0 * p[:, :3], p[:, 3:], 0 * p[:, 3:]]); be = np.hstack([0 * n[:, :3], n[:, :3], 0 * n[:, 3:], n[:, 3:]]); c = columns(w)
        frame = lambda r: np.vstack([s_(r)[:, None] * al + c_(r)[:, None] * be, c_(r)[:, None] * al + s_(r)[:, None] * be])
        W, top = parts(frame(r), c, (-1, -1)); ka = [np.einsum('ai,ti->at', c[:, i], np.stack([np.linalg.det(M[list(T)][:, 3 * j:3 * j + 3]) for T in TRI for j in i]).reshape(20, 2)) for M, i in ((al, [0, 2]), (be, [1, 3]))]
        nm = np.zeros((2, 2)); G = 0.; mus = 0.; dn = np.zeros((2, 2)); dG = 0.
        for j, T in enumerate(TRI):
            T = list(T); Tc = list(COMP[j])
            for e in (1, -1):
                q = ka[1][:, j] + e * ka[0][:, j]; ph, ga = phi_gamma(r, T, e); gc = phi_gamma(r, Tc, e)[1]; mu = q @ q / 4; nm += np.outer(q, q) * ph / 8; dn += np.outer(q, q) * d_phi(r, T, e) / 8
                G += mu * ga * gc / 2; mus += mu / 2; dG += mu * ga * gc / 2 * (growth(t, T, e) + growth(t, Tc, e))
        big = np.exp(2 * r[:3].sum()); e1 = max(e1, abs(nm + W).max() / big); e2 = max(e2, abs(32 * G - top) / big, abs(mus - 1))
        if np.linalg.eigvalsh(nm)[0] > 1e-9 and r[0] > 1e-3:
            N = np.sqrt(np.linalg.det(nm)); val = 2 * dG - .5 * N * np.trace(np.linalg.inv(nm) @ dn); low = min(low, val / dst); count += 1
    # inequalities of Lemmas 4 to 7, one by one; tests: worst violation
    lam = 0.
    for T in TRI:
        T = list(T)
        for e in (1, -1):
            ph, ga = phi_gamma(r, T, e); dp = d_phi(r, T, e); g = growth(t, T, e); sc = np.exp(2 * abs(r[T]).sum()); tol = 1e-8
            worst = max(worst, (dp - 2 * g * ph) / sc, (dp - 2 * ph) / sc); n_ineq += 2
            if ph > 1e-6 * sc: lam = max(lam, dp / ph)
            i = np.argsort(-abs(r[T])); cm = c_(r[T][i[2]]); a = max(ph, 0) / (2 * ga); viol = [a - B * cm, a / cm + cm / ga - 2] + ([a - cm] if abs(t[T][i[2]]) <= 1 / 3 else []) + ([a - 1 / ga] if e * r[T].prod() >= 0 else [])
            worst = max(worst, max(viol) if ga > 1e-3 else 0); n_ineq += len(viol)
    if r[0] > 1e-3: worst = max(worst, lam - 2 * dst); n_ineq += 1
    for j, T in enumerate(TRI):
        T, Tc = list(T), list(COMP[j])
        if 5 in T: continue
        for e in (1, -1):
            kap = growth(t, T, e) + growth(t, Tc, e); worst = max(worst, dst - kap); n_ineq += 1
            v = [max(phi_gamma(r, X, e)[0], 0) / (2 * phi_gamma(r, X, e)[1]) > min(c_(r[X])) + 1e-9 for X in (T, Tc)]
            if any(v) and not (T == [0, 1, 2] and e < 0 and abs(t[5]) <= 1 / 3): worst = max(worst, B * dst - kap); n_ineq += 1
report('Section 3: W = -(1/8) sum q q^t Phi, 32 G = 8 sum |q|^2 gam gam\' (150 points, all minors)', max(e1, e2), 1e-12)
report('Section 3: Lemmas 4 to 7, largest violation in %d tests' % n_ineq, max(worst, 0), 1e-7)
report('Section 3: min of (2 dG - dN)/delta_* at %d points with n > 0 (must be > 0)' % count, low, 0, True)

# ---------------------------------------------------------------- Section 5 (Theorem C): torus rotates the negative planes of U_2 and U_4
# coordinates: U_1 = (+,+,-), U_2 = (+,-,-), U_3 = (+,+,-), U_4 = (+,-,-)
ETA12 = np.array([1, 1, -1, 1, -1, -1] * 2); ax = dict(e1=2, e2=3, e3=8, e4=9)
def boost(neutral):
    "random element of SO(p,q) on the listed coordinates"
    n = len(neutral); X = rng.normal(size=(n, n)) * .35; et = ETA12[neutral]; X = (X - X.T) @ np.diag(et); w_, R = np.linalg.eig(X); L = np.eye(12); L[np.ix_(neutral, neutral)] = (R * np.exp(w_) @ np.linalg.inv(R)).real; return L.T
def order(E0): return np.vstack([E0[ETA12 < 0], E0[ETA12 > 0]])
def gram(E): return abs(E @ np.diag(ETA12) @ E.T - np.diag([-1.] * 6 + [1.] * 6)).max()
err = ctl = fr = 0.; ctl = 9e9; sg = None
for tr in range(60):
    c = sl2() @ columns(rng.uniform(0, np.pi)); L = boost([0, 1, 2, 3, 6, 7, 8, 9]); E = order(L); fr = max(fr, gram(E)); n1, n2 = L[2], L[8]
    B24 = n1[3] * n2[9] - n1[9] * n2[3]; vv = 0
    for i in (0, 2):
        a, b = n1[3 * i:3 * i + 3], n2[3 * i:3 * i + 3]; vv += c[:, i] @ c[:, i] * np.sum(np.cross(a, b) ** 2 * ETA12[3 * i:3 * i + 3])
    for s in ((1, 1), (1, -1)) if sg is None else (sg,):
        W, top = parts(E, c, s); V = 8 * np.trace(W) + top; base = 4 * np.sum(c * c) + 8 * vv
        if sg is None and abs(abs(top) - 32 * abs(B24)) < 1e-9: sg = s; sr = np.sign(top * B24)
        if sg == s: err = max(err, abs(V - base - 32 * sr * B24) / (1 + abs(V))); ctl = min(ctl, max(abs(V - base), abs(V - 4 * np.sum(c * c) - 32 * sr * B24)))
report('Section 5: V = 4 sum |u_i|^2 + 8 |u_1|^2 v_1^2 + 8 |u_3|^2 v_3^2 +- 32 B_24 (60 points)', max(err, fr) if sg else 1., 1e-11)
report('Section 5: control, the formula without the last term or without the two middle terms', ctl if sg else 0., 1e-6, True)

# ---------------------------------------------------------------- Section 6 (Theorem D): torus rotates the positive plane of U_3 and the negative plane of U_4
def coordinates(E):
    "from the six-plane E_-: N_0, b, phi. Neutral coordinates 0..5 (U_1 + U_2), e_3 = 8, e_4 = 9; e_+- = (e_4 +- e_3)/sqrt 2"
    r2 = np.sqrt(.5); N = E; em = np.zeros(12); em[9] = r2; em[8] = -r2; val = N @ (ETA12 * em); u_, s, vt = np.linalg.svd(val[None, :]); u = np.sign(val @ vt[0]) * vt[0] @ N; rest = vt[1:] @ N
    return rest[:, :6], np.sqrt(2) * u[:6], np.log(np.sqrt(2) * (u @ (ETA12 * em)))
def frame4(N0, P0, b, phi):
    et = ETA12[:6]; r2 = np.sqrt(.5); ep, em = np.zeros(12), np.zeros(12); ep[9] = ep[8] = r2; em[9] = r2; em[8] = -r2; Bv = b * np.exp(-phi); b2 = np.sum(b * et * b); E = np.zeros((12, 12))
    for a in range(3):
        for o, X in ((0, N0), (6, P0)): E[o + a, :6] = X[a]; E[o + a] -= np.sum(Bv * et * X[a]) * em
    eb = np.zeros(12); eb[:6] = b; E[3] = r2 * (np.exp(phi) * ep + eb - np.exp(-phi) * (1 + b2 / 2) * em); E[9] = r2 * (np.exp(phi) * ep + eb + np.exp(-phi) * (1 - b2 / 2) * em)
    E[4, 10] = E[5, 11] = E[10, 6] = E[11, 7] = 1; return E
def vols(X): return np.array([np.linalg.det(X[:, :3]), np.linalg.det(X[:, 3:6])])
def contraction(c, b, N0, P0):
    "sum_a |(iota_b f'_a)^{(1,1)}|^2, f'_a = c_a1 eps_1 + c_a2 eps_2"
    tot = 0.
    for a in (0, 1): tot += sum(sum(c[a, i] * np.linalg.det(np.array([b, n, p])[:, 3 * i:3 * i + 3]) for i in (0, 1)) ** 2 for n in N0 for p in P0)
    return tot
def k_formula(pq, N0, b, phi):
    A = pq @ vols(N0); et = ETA12[:6]; b2 = np.sum(b * et * b); D = 0.
    for a in range(3): X = N0.copy(); X[a] = b; D += np.sum(b * et * N0[a]) * (pq @ vols(X))
    return .5 * (A * (np.exp(phi) - np.exp(-phi) * (1 + b2 / 2)) + np.exp(-phi) * D), A
R33 = list(range(6)); e_w = e_k = fr = 0.; ck = 9e9
def random4():
    L = boost(R33)[:6, :6]; N0, P0 = L[ETA12[:6] < 0], L[ETA12[:6] > 0]; return N0, P0, rng.normal(size=6) * .6, rng.normal() * .6
def constants(w):
    "p_1, p_2 from the potential on diagonal matrices (Section 6): |p_2| = 32, |p_1| = 32 |cos 2w|; the signs from two values at b = 0"
    c = columns(w); rows, val = [], []
    for _ in range(6): N0, P0, b, phi = random4(); rows.append(vols(N0)); val.append(parts(frame4(N0, P0, 0 * b, phi), c, sg4)[1] / np.sinh(phi))
    return np.linalg.lstsq(np.array(rows), np.array(val), rcond=None)[0]
sg4 = (1, 1)
if abs(abs(constants(.3)[1]) - 32) > 1e-6: sg4 = (1, -1)
pc = max(max(abs(abs(constants(w)) - [32 * abs(np.cos(2 * w)), 32])) for w in (.1, .7, 1.9)); report('Section 6: |p_1| = 32 |cos 2w|, |p_2| = 32', pc, 1e-9)
for tr in range(40):
    w = rng.uniform(0, np.pi); c0 = columns(w); m = sl2(); c = m @ c0; pq = constants(w); N0, P0, b, phi = random4(); E = frame4(N0, P0, b, phi); fr = max(fr, gram(E)); W, k = parts(E, c, sg4)
    W0, _ = parts(frame4(N0, P0, 0 * b, phi + rng.normal() * .5), c, sg4); e_w = max(e_w, abs(8 * np.trace(W) - 8 * np.trace(W0) - 4 * contraction(c, b, N0, P0)) / (1 + 8 * abs(np.trace(W)))); kk, A = k_formula(pq, N0, b, phi); e_k = max(e_k, abs(kk - k) / (1 + abs(k)))
report('Section 6: V = V_0(N_0,M) + q(b) + k, first part independent of phi, k as printed (40 points)', max(e_w, e_k, fr), 1e-9)

# diagonal matrices, case b = 0: V = mu P + nu R - 8 sinh(phi) (C^2 chi - S^2 chi'), P >= 8 C^2, R >= 8 S^2
err = 0.; mn = 9e9
for _ in range(400):
    w = rng.uniform(0, np.pi); C, S = np.cos(w) ** 2, np.sin(w) ** 2; q = rng.normal(size=4) * rng.choice([.3, 1.]); sig = np.exp(q - q.mean()); m, phi = np.exp(rng.normal() * .5), rng.normal(); et = np.array([1, 1, -1, -1.])
    x = np.array([m * np.exp(phi)] * 2 + [m * np.exp(-phi)] * 2 + list(sig / m)); h = np.array([1, 1, -1, -1, 1, 1, -1, -1.]); f = lambda y: 2 * np.sum(y * y) - np.sum(h * y) ** 2
    be, bp = np.sum(et * sig), np.sum(et / sig); Pq = 8 * C + S * (2 * np.sum(sig ** -2) - bp ** 2); Rq = 8 * S + C * (2 * np.sum(sig ** 2) - be ** 2); v = m * m * Pq + Rq / m / m - 8 * np.sinh(phi) * (C * be - S * bp)
    V = C * f(x) + S * f(1 / x); err = max(err, abs(v - V) / (C * np.sum(x * x) + S * np.sum(x ** -2))); mn = min(mn, Pq - 8 * C, Rq - 8 * S)
report('Section 6: V on diagonal matrices (400 points)', err, 1e-12); report('Section 6: P - 8 C^2 and R - 8 S^2, smallest value (must be > 0)', mn, 0, True)

# at the critical points with a two-torus in standard position
S_ = Sector((0, 1, 4, 5)); Pb = noncompact(); Zm = np.zeros(56); Zm[S_.up + S_.dn] = 1; Zm = np.diag(2 * Zm - 1); EV = [p for p in Pb if abs(Zm @ p - p @ Zm).max() < 1e-12]
pts = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'points.json')))['points']; e_c = e_h = 0.; gap = 9e9; nn = 0; kmax = -9e9
for q in pts:
    if q['torus'] != 'type I': continue
    p = sum(a * d for a, d in zip(q['x'], EV)); w = q['w_over_pi'] * np.pi; a, b_ = np.vdot(p, S_.h) / 12, np.vdot(p, S_.t) / 12; L = S_.U.T @ S_.v12(expm(p - a * S_.h - b_ * S_.t)) @ S_.U
    # coordinates of the program (E_-, E_+ of the origin) -> U_1..U_4 with the axis e_1 last in U_1 and U_3, first in U_2 and U_4
    perm = np.zeros((12, 12)); slot = {0: iter((0, 1)), 1: iter((4, 5)), 2: iter((6, 7)), 3: iter((10, 11))}; axis = {0: 2, 1: 3, 2: 8, 3: 9}
    for j, (i, m_) in enumerate(S_.where): perm[j, axis[i] if S_.norm[j] == (-1 if i in (0, 2) else 1) else next(slot[i])] = 1
    E = (L.T @ perm); N = E[:6]; keep = np.linalg.svd(N[:, [6, 7, 10, 11]])[0]; s_v = np.linalg.svd(N[:, [6, 7, 10, 11]], compute_uv=False); neutral = keep[:, 2:].T @ N; N0, b, phi = coordinates(neutral)
    P6 = E[6:]; kp = np.linalg.svd(P6[:, [6, 7, 10, 11]])[0]; proj = kp[:, 2:].T @ P6; em = np.zeros(12); em[9] = np.sqrt(.5); em[8] = -np.sqrt(.5); val = proj @ (ETA12 * em); vt = np.linalg.svd(val[None, :])[2]; P0 = (vt[1:] @ proj)[:, :6]
    f = S_.dress(S_.tensor(w, S_.signs), L, expm(S_.v2(p))); W, k = S_.V3(f, S_.signs[1], True); V = W + k
    # dressed columns: c = m columns(w) up to the signs of the eps_i; |c_i . c_j| is what enters contraction() through c_a1 eps_1 + c_a2 eps_2
    best = None; m2 = expm(S_.v2(p))
    for sg2 in it.product((1, -1), repeat=2):
        c = m2 @ (columns(w)[:, :2] * np.array(sg2)); ww = 4 * contraction(c, b, N0, P0); d = abs(ww + k * np.exp(-phi) * np.cosh(phi)); best = min(best, (d, ww)) if best else (d, ww)
    ww = best[1]; e_c = max(e_c, best[0] / abs(V)); kmax = max(kmax, k / abs(V)); nn += 1
    be = .5 * (np.sum((N0 * ETA12[:6] @ b) ** 2) + np.sum((P0 * ETA12[:6] @ b) ** 2)); h = k + 4 * ww; bound = (h - np.sqrt(h * h + 16 * ww * ww / be)) / 2
    F = move(np.linalg.inv(expm(p)), tensor(w)); D = EV; v7, g7, H7 = derivatives(F, D); lowm = np.linalg.eigvalsh(H7)[0]; gap = min(gap, (min(bound, k / (1 + be)) - lowm) / abs(V)); e_h = max(e_h, abs(v7 - q['V']))
    print('   w/pi %.4f  V %9.4f  k/|V| %8.4f  q/|V| %8.4f  bounds of Theorem D (c) on m^2/|V| %9.4f %9.4f  lowest m^2/|V| %9.4f' % (q['w_over_pi'], V, k / abs(V), ww / abs(V), bound / abs(V), k / (1 + be) / abs(V), lowm / abs(V)))
report('Section 6: q(b) = -k e^{-phi} cosh(phi) at the %d critical points' % nn, e_c, 1e-7); report('Section 6: -k/|V| at these points, smallest value (must be > 0)', -kmax, 0, True)
report('Section 6: bounds of Theorem D (c) minus lowest m^2, in units |V|, smallest value (must be >= 0)', gap + 1e-9, 0, True)
print('RESULT peak memory %d MB' % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // (2**20 if sys.platform == 'darwin' else 1024)))
print('RESULT proofs.py:', 'all tests passed' if not bad else '%d FAILED' % bad); sys.exit(int(bad > 0))
