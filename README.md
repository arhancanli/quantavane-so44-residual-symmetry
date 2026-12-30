# Critical points of SO(4,4) supergravity with a large residual symmetry

**Arhan Canli** (Quantavane). Preprint, 30 December 2026, version 1.0: `paper/main.tex`, `paper/main.pdf`. The proofs are by hand. Not peer reviewed.

## The question
Maximal supergravity in four dimensions with gauge group SO(4,4) and a dyonic parameter c has critical points of its scalar potential with V > 0, that is, de Sitter solutions. Every one that we know is unstable. No proof is known that this has to be so. This paper treats the critical points, known or not, that keep a large part of the gauge symmetry. The *residual group* is the part of SO(4,4) that is not broken.

## The answer
For every c and all 70 scalars:

- **Theorem A.** Among the 38 scalars that are invariant under diag(1,1,1,1,-1,-1,-1,-1) the potential has exactly one critical point, the known one with symmetry SO(4) x SO(4). It has V > 0.
- **Corollary B, Theorem C.** The same point is the only one (up to gauge transformations) whose residual group has rank at least three, or contains a U(1) whose four charges satisfy no relation ±n1 ±n2 ±n3 ±n4 = 0, or a two-torus with charges (a,b,b,a).
- **Theorem D.** Suppose the residual group contains the rotations of a positive and of a negative 2-plane of R^(4,4), for example SO(3) x SO(3), or their image under the equivalence of the theories with c and (1 − c)/(1 + c). Then the matrix of second derivatives of V has a strictly negative eigenvalue. Off the known point V is strictly concave along an explicit direction.
- **Corollary E.** Together this covers every residual group whose Lie algebra is non-abelian of rank at least two. All these points with V ≥ 0 are unstable.

For V < 0 only "there is a negative m²" is shown. Nothing is said about the bound of Breitenlohner and Freedman.

## What is left open
- a finite or trivial residual group;
- rank one: U(1) with a relation between the charges, or SU(2) and SO(3) embedded in two or in four of the factors of su(2)^4;
- two kinds of U(1) x U(1), described in Section 1.2 of the paper.

The critical points with residual SO(3) that we found belong to the second case. The 19 of them with V > 0 all have a tachyon, numerically. One with V < 0 has masses that respect the bound of Breitenlohner and Freedman, numerically, and look like those of a point with N = 1 supersymmetry. So "every critical point is unstable" is probably false for V < 0.

## What was known before
- **C. M. Hull, N. P. Warner** (1984, 1985): the point with symmetry SO(4) x SO(4) for c = 0. **G. Dall'Agata, G. Inverso** ([arXiv:1112.3345](https://arxiv.org/abs/1112.3345), [arXiv:1211.3414](https://arxiv.org/abs/1211.3414)): this point and its masses for every c, and the family with residual SO(3) x SO(3) for 0 ≤ c < √2 − 1 with its masses. They showed that the family is unstable, with tachyons that become arbitrarily light. Theorem D adds nothing for this family itself.
- **H. Kodama, M. Nozawa** ([arXiv:1210.4238](https://arxiv.org/abs/1210.4238)): all critical points that SL(8,R) moves to the origin. This is used in the proof, with a short proof included. In [arXiv:1502.01378](https://arxiv.org/abs/1502.01378): uniqueness for the two scalars with SO(4) x SO(4), and a numerical search in the six scalars with SO(3) x SO(3). Our numerical list has four points with this symmetry that this search does not report; they are also critical points of the potential printed there.
- **G. Dall'Agata, G. Inverso, A. Marrani** ([arXiv:1405.2437](https://arxiv.org/abs/1405.2437)): the theories with c and (1 − c)/(1 + c) are the same.
- **N = 4 supergravity.** The form of the potential that we use is the known one of J. Schön and M. Weidner ([hep-th/0602024](https://arxiv.org/abs/hep-th/0602024)); see also G. Dibitetto, A. Guarino, D. Roest ([arXiv:1104.3587](https://arxiv.org/abs/1104.3587)). M. de Roo, D. B. Westra, S. Panda, M. Trigiante ([hep-th/0212216](https://arxiv.org/abs/hep-th/0212216), [hep-th/0310187](https://arxiv.org/abs/hep-th/0310187)) studied the potentials with semisimple gauge groups and the masses at the origin. A. Borghese, D. Roest ([arXiv:1012.3736](https://arxiv.org/abs/1012.3736)) proved a tachyon when supersymmetry is broken in the gravity sector only and left the mixed case, to which Theorem D belongs.
- **F. Catino, G. Dall'Agata, G. Inverso, F. Zwirner** ([arXiv:1307.4389](https://arxiv.org/abs/1307.4389)): the end of the family as a contraction, and vacua with V = 0. **R. Klein** (master thesis, Groningen 2014): a search for SO(5,3) with two residual groups.

We did not find Theorems A, C or D in these papers. HAL and MathOverflow were not searched.

## Relation to an earlier paper
[quantavane-maximal-supergravity-so3-sector](https://github.com/arhancanli/quantavane-maximal-supergravity-so3-sector) treats six scalars with an SO(3) x Z2 symmetry. Its Theorem 1 (a) is contained in Theorem A here. Its Theorem 2 is not.

## Programs
Python 3.12 with NumPy, less than two minutes and about 150 MB in all. The proofs do not depend on them.

    python3 -m pip install numpy
    python3 programs/compare.py    # the form of the potential against the embedding tensor in 56 dimensions, with controls that must fail
    python3 programs/proofs.py     # the formulas and every inequality of the proofs at random points
    python3 programs/exact.py      # polynomial identities and the list of two-tori, rational numbers
    python3 programs/points.py     # NUMERICAL: the 34 critical points of data/points.json; computes all 70 masses, prints the lowest three

Every program prints lines `RESULT ...` and ends with exit code 1 if something fails.

## Status and licence
AI tools were used for assistance in all parts of this work. The author takes responsibility for the content. The proofs have not been formalized in a proof assistant. Text: CC BY 4.0 (`LICENSE`). Programs: MIT (`LICENSE-CODE`).
