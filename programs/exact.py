"""Exact checks (rational numbers and integers) of identities used in the proofs.   Exit code 1 if anything fails."""
import itertools as it, random, sys
from fractions import Fraction as Q
random.seed(3); bad = 0
def report(name, ok):
    global bad
    bad += not ok; print('RESULT %-100s %s' % (name, 'ok' if ok else 'FAILED'), flush=True)
def rat(): return Q(random.randint(-60, 60), random.randint(1, 30))
def many(f, n=60): return all(f() for _ in range(n))

# 1. Lemma 6: the three polynomials (degree 4 in eps: more than 5 points decide)
def poly(e):
    a = (1 - e)**2 / 2 + 4 / (1 + e) - (1 - e) - 3 + 4 * e / (1 + e)**2; b = (1 - e)**2 / 2 + 2 / (1 + e) - (1 - e) / 2 - 2 + 4 * e / (1 + e)**2
    return a * (1 + e)**2 == (1 - e)**2 * (e * e / 2 + 2 * e + Q(1, 2)) and b * (1 + e)**2 == e * (1 - e)**2 * (3 + e) / 2
report('Lemma 6: the two polynomials at omega = 1', all(poly(Q(k, 13)) for k in range(1, 13)))
class R3:      # a + b sqrt 3
    def __init__(s, a, b=0): s.a, s.b = Q(a), Q(b)
    def __add__(s, o): return R3(s.a + o.a, s.b + o.b)
    def __mul__(s, o): return R3(s.a * o.a + 3 * s.b * o.b, s.a * o.b + s.b * o.a)
B = R3(8, -4); lhs = R3(2) + B * B * R3(Q(1, 8)); report('Lemma 6: 2 + B^2/8 = 2 B for B = 8 - 4 sqrt 3', (lhs.a, lhs.b) == (16, -8) and (2 * B.a, 2 * B.b) == (16, -8))
report('Lemma 6: 1 < B < 9/8 < 15/13 (squares of 4 sqrt 3), and (2B+4)e - 4e^2 > 2B at e = 2/3', 7**2 > 48 and (8 - Q(9, 8))**2 < 48 and Q(9, 8) < Q(15, 13) and Q(8, 3) - Q(16, 9) > Q(2, 3) * Q(9, 8))
def lem7():
    s, v = rat(), rat(); d = 1 - s * v * v
    return d == 0 or (1 - s - 2 * v) * d + 2 * s * v * (s + v) * (1 - v) == (1 - s) * (1 - 2 * (1 + s) * v + s * v * v)
report('Lemma 7: derivative of (s+v)(1-v)/(1-s v^2)', many(lem7))
report('Lemma 7: 1 - (2/3)^3/(1 - 1/27) = 9/13, 2v/(1+v+v^2) = 6/13 at v = 1/3', 1 - Q(8, 27) / Q(26, 27) == Q(9, 13) and Q(2, 3) / (1 + Q(1, 3) + Q(1, 9)) == Q(6, 13))

# 2. Lemma 4: Phi = S^2/4 - (sum A_e^2)/2, with A_e = products of u_i^{+-1}; growth identities
def phi():
    u = [abs(rat()) + Q(1, 7) for _ in range(3)]; s = random.choice([1, -1]); A = [u[0]**a * u[1]**b * u[2]**c for a, b, c in it.product((1, -1), repeat=3) if a * b * c == s]; S = sum(A)
    x = [(t**2 + t**-2) / 2 for t in u]; y = [(t**2 - t**-2) / 2 for t in u]; ch = [(t + 1 / t) / 2 for t in u]; sh = [(t - 1 / t) / 2 for t in u]; ga = ch[0] * ch[1] * ch[2] + s * sh[0] * sh[1] * sh[2]
    F = x[0] + x[1] + x[2] - x[0] * x[1] * x[2] - s * y[0] * y[1] * y[2]; mix = sum((sh[i] * ch[j] * ch[k] + s * ch[i] * sh[j] * sh[k])**2 for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)))
    return ga == S / 4 and F == S * S / 4 - sum(a * a for a in A) / 2 and F == 2 * (ga * ga - mix)
report('Lemma 4: Phi = S^2/4 - (sum A^2)/2 = 2 (gam^2 - mixed terms), gam = S/4', many(phi, 200))
def rate():
    t = [Q(random.randint(1, 29), 30) for _ in range(3)]; a, b, c = t; p = a * b * c; e1, e2 = a + b + c, a * b + a * c + b * c; tau = Q(random.randint(-29, 29), 30)
    f = lambda x: 1 - (1 - a) * (1 - b) * (1 - x) / (1 - a * b * x)
    return (e1 - e2) / (1 - p) == f(c) and f(c) - f(tau) == (c - tau) * (1 - a * b) * (1 - a) * (1 - b) / ((1 - a * b * tau) * (1 - a * b * c)) and (e1 + e2) * (1 - p) >= (e1 - e2) * (1 + p) \
        and (a + b) * (1 - tau) / (1 - a * b * tau) + (tau - a * b) / (1 - a * b * tau) == f(tau)
report('Lemmas 4, 5: growth rates', many(rate, 300))

# 3. diagonal critical points: k_i = lam r_i / prod (r_i - r_j)
def slice_():
    r = random.sample([Q(n, d) for n in range(-40, 41) if n for d in (1, 2, 3)], 4)
    if len(set(r)) < 4: return True
    k = []
    for i in range(4):
        d = Q(1)
        for j in range(4):
            if j != i: d *= r[i] - r[j]
        k.append(r[i] / d)
    e4 = r[0] * r[1] * r[2] * r[3]; return sum(k) == 0 and sum(a * b for a, b in zip(k, r)) == 0 and sum(a / b for a, b in zip(k, r)) == 0 and sum(a * b * b for a, b in zip(k, r)) == 1 and sum(a / b / b for a, b in zip(k, r)) == -1 / e4
report('Lemma 3: divided differences', many(slice_, 100))

ETA = (1, 1, 1, 1, -1, -1, -1, -1)
def quad(x): return 2 * sum(a * a for a in x) - sum(e * a for e, a in zip(ETA, x))**2
def pos(): return abs(rat()) + Q(1, 9)
def type3():      # Section 5: V on diag(u,u,1/v,1/v|1/u,1/u,v,v), for both terms of Lemma 2
    u, v = pos(), pos(); x = (u, u, 1 / v, 1 / v, 1 / u, 1 / u, v, v); y = tuple(1 / a for a in x); want = 16 + 8 * (u - 1 / u) * (v - 1 / v)
    return quad(x) == want and quad(y) == want
report('Section 5: V = 16 + 32 sinh(xi) sinh(chi) on the diagonal matrices of type III', many(type3))
def type1():      # Section 6, case b = 0: axes (1,2 | 5,6) carry sigma/m, axes (3,4 | 7,8) carry m e^phi, m e^-phi
    m, f = pos(), pos(); a, b, c = pos(), pos(), pos(); sg = (a, b, c, 1 / (a * b * c)); x = (sg[0] / m, sg[1] / m, m * f, m * f, sg[2] / m, sg[3] / m, m / f, m / f); y = tuple(1 / t for t in x)
    ch, ci = sg[0] + sg[1] - sg[2] - sg[3], 1 / sg[0] + 1 / sg[1] - 1 / sg[2] - 1 / sg[3]; sh = (f - 1 / f) / 2; A2, B2 = 2 * sum(t * t for t in sg) - ch**2, 2 * sum(1 / t**2 for t in sg) - ci**2
    return quad(x) == 8 * m * m + A2 / m**2 - 8 * sh * ch and quad(y) == 8 / m**2 + B2 * m * m + 8 * sh * ci and A2 >= 0 and B2 >= 0
report("Section 6: 8 W_11 and 8 W_22 for b = 0, and 2 sum sigma^2 >= chi^2", many(type1, 200))

# 4. two-tori in SU(2)^4. The 70 scalars: weights on charges (n1,..,n4)
def weights():
    out = [(0,) * 4] * 2; tri = (-2, 0, 2)
    for i, j in ((0, 1), (2, 3), (0, 2), (1, 3)):
        for a in tri:
            for b in tri: w = [0] * 4; w[i], w[j] = a, b; out.append(tuple(w))
    return out + [s for s in it.product((1, -1), repeat=4)] * 2
W = weights(); SG = list(it.product((1, -1), repeat=4)); dot = lambda a, b: sum(x * y for x, y in zip(a, b)); inv = lambda T: sum(all(dot(w, t) == 0 for t in T) for w in W)
report('Section 4: 70 weights; 38 vanish on the centre element z, 18, 18, 14 invariant scalars for types I, II, III', len(W) == 70 and sum(sum(w) % 2 == 0 and (w[0] % 2 == 0) for w in W) == 38 and [inv(T) for T in (((1, 1, 0, 0), (0, 0, 1, 1)), ((1, 0, 1, 0), (0, 1, 0, 1)), ((1, 0, 0, 1), (0, 1, 1, 0)))] == [18, 18, 14])
def rank(M):
    M = [list(map(Q, r)) for r in M]; r = 0
    for c in range(4):
        p = next((i for i in range(r, len(M)) if M[i][c] != 0), None)
        if p is None: continue
        M[r], M[p] = M[p], M[r]
        for i in range(r + 1, len(M)): f = M[i][c] / M[r][c]; M[i] = [a - f * b for a, b in zip(M[i], M[r])]
        r += 1
    return r
kinds = {}
rng3 = range(-3, 4); vec = [v for v in it.product(rng3, repeat=4) if any(v)]
for _ in range(60000):
    T = random.sample(vec, 2)
    if rank(T) < 2: continue
    roots = [a for a in SG if all(dot(a, t) == 0 for t in T)]; key = 'none' if not roots else 'one' if len(roots) == 2 else 'orthogonal' if len(roots) == 4 and all(dot(a, b) in (0, 4, -4) for a in roots for b in roots) else 'su(2,1)' if len(roots) == 4 else '?'
    kinds.setdefault(key, set()).add(inv(T))
print('   numbers of invariant scalars for random two-tori:', {k: sorted(v) for k, v in kinds.items()}); report('Section 4: every two-torus is of one of the four types; one root: 10 or 12, su(2,1): 18, orthogonal roots: 18 or 14', set(kinds) <= {'none', 'one', 'orthogonal', 'su(2,1)'} and kinds['one'] == {10, 12} and kinds['su(2,1)'] == {18} and kinds['orthogonal'] == {14, 18})
pairs = [(a, b) for a in SG for b in SG if rank([a, b]) == 2]; ok = True
for a, b in pairs:
    inside = [c for c in SG if rank([a, b, c]) == 2]; d = dot(a, b); ok &= (d == 0 and len(inside) == 4) or (abs(d) == 2 and len(inside) == 4)
report('Section 4: a plane that contains two independent sign vectors contains exactly +-a, +-b', ok)
ok = True
for a in SG:      # the torus orthogonal to one root a contains a torus of type III
    T = [(1, 0, 0, -a[0] * a[3]), (0, 1, -a[1] * a[2], 0)]; ok &= all(dot(a, t) == 0 for t in T)
report('Section 4: every rank-three torus with an invariant (2,2,2,2) scalar contains (a,b,+-b,+-a)', ok)
print('RESULT exact.py:', 'all checks passed' if not bad else '%d FAILED' % bad); sys.exit(int(bad > 0))
