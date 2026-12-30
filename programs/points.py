"""NUMERICAL illustration: the 34 critical points of data/points.json. For each one: V and the gradient in all 70 directions, the residual
symmetry, k = V - 8 M^{ab} W_ab, and the 70 eigenvalues m^2.   Exit code 1 if a stored point is not critical or a printed statement fails."""
import json, os, sys, resource
from so44 import *
S = Sector((0, 1, 4, 5)); P = noncompact(); Z = np.zeros(56); Z[S.up + S.dn] = 1; Z = np.diag(2 * Z - 1); E = np.array([p for p in P if abs(Z @ p - p @ Z).max() < 1e-12]); G = np.array([sl8(L) for L in gauge()])
pts = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'points.json')))['points']; bad = 0; low = {}
print('  w/pi        c          V     |grad|/|V|  residual       k/|V|   lowest three m^2/|V|          negative  zero')
for q in pts:
    w = q['w_over_pi'] * np.pi; p = np.einsum('a,aij->ij', q['x'], E); g = expm(p); gi = np.linalg.inv(g); F = move(gi, tensor(w)); v, gr, H = derivatives(F, list(P)); e = np.linalg.eigvalsh(H) / abs(v)
    A = np.array([gi @ x @ g for x in G]); A = (A + A.transpose(0, 2, 1)).reshape(28, -1); n = int((np.linalg.eigvalsh(A @ A.T) < 1e-9 * np.sum(A * A)).sum())
    a, b = np.vdot(p, S.h) / 12, np.vdot(p, S.t) / 12; f = S.dress(S.tensor(w, S.signs), S.U.T @ S.v12(expm(p - a * S.h - b * S.t)) @ S.U, expm(S.v2(p))); W, k = S.V3(f, S.signs[1], True)
    zero = int((abs(e) < 1e-6).sum()); neg = int((e < -1e-6).sum()); name = {3: 'SO(3)', 6: 'SO(3)xSO(3)'}.get(n, 'dim %d' % n)
    ok = abs(v - q['V']) < 1e-6 and abs(W + k - v) < 1e-8 * abs(v) and abs(gr).max() < 1e-9 * abs(v) and k < 0 and zero == 28 - n and neg >= 2; bad += not ok; low[(q['w_over_pi'], round(v, 2))] = (e, v)
    print('%.4f  %.6f  %10.5f  %8.0e   %-12s %8.3f  %9.5f %9.5f %9.5f   %d   %d%s' % (q['w_over_pi'], abs(np.tan(w)), v, abs(gr).max() / abs(v), name, k / abs(v), *e[:3], neg, zero, '' if ok else '   FAILED'), flush=True)
dS = [e[0] for e, v in low.values() if v > 0]; print('RESULT %d points, %d with V > 0; all of these have a negative m^2, the largest of the lowest values is %.4f V' % (len(pts), len(dS), max(dS))); bad += max(dS) >= 0
e, v = low[(.05, -44.83)]; m = 3 * e; d = 1.5 + np.sqrt(2.25 + m[0]); print('RESULT V = %.6f: m^2 L^2 = %.6f and %.6f; an N = 1 chiral multiplet with E_0 = %.5f has E_0(E_0-3) = %.6f, (E_0+1)(E_0-2) = %.6f; bound -2.25' % (v, m[0], m[1], d, d * (d - 3), (d + 1) * (d - 2))); bad += abs((d + 1) * (d - 2) - m[1]) > 1e-4 or m[0] < -2.25
e, v = low[(.05, -59.46)]; print('RESULT V = %.6f: lowest m^2 L^2 = %.4f, below -2.25' % (v, 3 * e[0])); bad += 3 * e[0] > -2.25
print('RESULT peak memory %d MB' % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // (2**20 if sys.platform == 'darwin' else 1024))); print('RESULT points.py:', 'all points confirmed' if not bad else '%d FAILED' % bad); sys.exit(int(bad > 0))
