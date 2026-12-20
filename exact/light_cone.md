# The collision operator with no tensor (2026-12-19)

From Rodrigo's question: can the tensor-free method of `coulomb_landau` be carried over? Written with Claude. **The derivation has not been checked by a person.**

## The formula

Massless, sigma = 1. For x in R^3 put y = (|x|, x), a point on the light cone, and p.y = |p||x| - p.x (p.y >= 0). Transform with e^{-i p.y}:

    J^0(y) = int f(p) e^{-i p.y} dp,     J(y) = int f(p) (p/|p|) e^{-i p.y} dp,     J.J = (J^0)^2 - |J|^2.

Then

    Q^(y) = 2 pi [ int_0^1 J(ay).J(ay) da  -  J(0).J(y) ].

## Why

1. Weak form with the collision on the test function (README, step 1), with test function e^{-i p.y}.
2. For K = p + q, the average over omega of e^{-i p'.y}: in general sin(z)/z times a phase, with z = sqrt((K.y)^2 - K^2 y^2)/2. **On the light cone y^2 = 0**, so z = K.y/2 and
   the average is int_0^1 e^{-i a K.y} da. (p'.y is uniformly distributed between 0 and K.y.)
3. (1 - cos theta) = p.q/(|p||q|), and e^{-i a (p+q).y} is a product. So the integral over p and q separates into J(ay).J(ay).
4. The loss term is the same with a = 0 for one factor: J(0).J(y).

Check by hand: at y = 0 both terms are J(0).J(0), so mass is conserved.

**Only scalars.** With F = J^0 and u = int (f/|p|) e^{-i p.y} dp: J = (x/|x|) F - i grad u, so J.J = 2i F du/dr + |grad u|^2, and
2 |grad u|^2 = Lap(u^2) - 2 u Lap u, as in the Landau method.

## The algorithm

Coefficients -> F, u and derivatives at points x (3 dimensions) -> products -> harmonics -> average over a (it divides the power rho^m by m + 1) -> coefficients.
No table with three indices. The count is about n^4 per evaluation and n^3 numbers in memory, against about n^7 and n^6 for A x Gaunt. The prototype is not written for speed.

## Tests

| Test | Difference |
|---|---|
| `light_cone.py`: random states, all l and m, against `fast_q.py`, n = 2, 3, 4, 5, 6 | 1e-15, 2e-14, 4e-13, 2e-12, 6e-11 |
| the same, n = 8, 10 | 9e-8, 3e-5 |
| `light_cone_60digits.py`: l = 0, K = 5 to 40, with 60 digits, against `exact_tensor.py` | below 5e-14 |

So the formula is right, and the loss of digits comes from the arithmetic: the prototype goes through powers of rho (moments), which is badly conditioned.

## The stable version: `tensor_free.py`

`light_cone.py` goes through powers of rho, which is badly conditioned. The right variable is

    t = 4 i rho / (1 + 4 i rho),     z = 1 - t = 1/(1 + 4 i rho).

With the generating function of the Laguerre polynomials, sum_k h^k L_k^(a)(x) = (1-h)^(-a-1) exp(-x h/(1-h)), and int_0^inf r^(l+1) e^(-s r) j_l(rho r) dr = (2 rho)^l l!/(s^2+rho^2)^(l+1)
(and minus its derivative in s), the transforms of the basis functions of the **matched basis** become

    F of psi_klm:  const z t^(l+k) [ C(k+l+1,k) - C(k+l,k-1)/2  -  C(k+l+1,k) t/2 ] :   z times two powers of t.

u is a similar sum with powers l..l+k. So everything is a polynomial in t:

1. coefficients -> powers of t, by short recursions;
2. powers -> values on the unit circle |t| = 1 (FFT), then theta and phi;
3. multiply: J.J = z^2 V, V = -8 F u_t - 16 z^2 u_t^2 - (16/t^2)(u Lam u - Lam(u^2)/2), where Lam multiplies by l(l+1);
4. back to powers of t. The average over a is exact: gain^ = 2 pi z sum_m V_m t^m/(m+1);
5. powers -> coefficients: the two-term relation of F, solved for k = 0, 1, 2, ... In the normalized basis its factor is sqrt(k/(k+2l+2)) < 1, so errors do not grow in it.

The loss term is f (rho - p^.j): two small matrices per l, no Fourier.

| Test (random states, all m) | Largest difference |
|---|---|
| against `fast_q.py`: n = 5, 10, 15, 20 | 1e-14, 8e-13, 4e-11, 7e-9 |
| against `fast_q.py`: 30 x 5 (K x L), 5 x 15 | 4e-14, 8e-13 |
| n = 20, coefficients that decay | 2e-10 |
| 60 x 15, against itself with more points | 3e-11 |
| 30 x 30; 40 x 40; 60 x 60, the same | 3e-6; 6e-3; wrong |

**Limit: l, not k.** The radial size is free (100 x 15 takes 22 ms). In l, digits are lost, roughly a factor 2 to 3 per unit of l: for small k the transform of psi_klm on the cone has size about 2^(-l), so
rounding errors of the large modes cover it. L up to 15: ten digits. L = 20: eight. L = 30: five or six. L = 40 and more: not usable. Possible cures, not tried: several circles |t|,
points off the cone, or extra precision.

**Time**, one laptop, one state: n = 10: 2.2 ms (tensor 1.3); n = 12: 3.1 (4.0); n = 15: 4.3 (18); n = 20: 10 (106, and 190 s to build). The setup takes no time. With 32 states together the
tensor takes 1.9 ms per state at n = 15, so **for runs in space the tensor is still faster below n of about 20**, until this code also treats many states together.

## A full run in space and time: `transport_tensor_free.py`

The wave of `transport_vary_beta.py` with beta = 0.9, 12 x 12 modes, 32 space points, 900 steps, to d = 18. Here the wave goes along x_1 and not along the polar axis, so all m are active
(coefficients with |m| = l > 1 reach 0.3 of the largest one); the tensor run had only m = 0. By rotation the density must be the same.

| | q = 1/2 | q = 0 |
|---|---|---|
| largest difference in c/beta from the tensor run, all times | 6e-15 | 1e-14 |
| second harmonic | 9e-16 | 4e-15 |
| change of mass, momentum, energy | 6e-15 | 6e-14 |
| time | 3 min | 3 min |

The two runs share the basis, the transport and the time stepper, not the collision operator.

## Where it comes from (search of 2026-12-19)

| Piece | Source |
|---|---|
| In Fourier space the gain term is a product, so no table is needed | **Bobylev 1975**, classical Maxwell molecules |
| There, Laguerre functions times harmonics become monomials | Known for Maxwell molecules: Karlin, arXiv 2609.00040, with a short derivation and references. Our variable t plays that role |
| **Our formula for isotropic f** | **Known**: Bazow, Denicol, Heinz, Martinez, Noronha, arXiv 1507.07834 (and 1607.05245), eqs. (17)-(20), the sum over products of moments with the factor 1/(m+1). They compare it with Bobylev, Krook, Wu, and use a Fourier transform to recover f |
| the average over omega in closed form | Wagner, Ambrus, Molnar, arXiv 2309.09335 |
| Fourier transform of the relativistic gain term, with the same average over omega | Jang, Yun, arXiv 1808.10147, (2.2) on: plane waves in space only, so the average is sin(A)/A and does not separate; used for upper bounds (seen: abstract, and a text search) |

**Check by hand that the isotropic case is theirs.** With S(x) = sum_m rho_m x^m/(m+2)!, rho_m = int f r^m dp and x = -2 i rho, our definitions give J^0 = 2S + x S' and |J| = -x S' (up to the sign of the direction), so
J.J = 4 S (S + x S') = (2/x) d/dx (x^2 S^2). Its coefficient of x^m is 2(m+2) sum_j rho_j rho_(m-j)/((j+2)!(m-j+2)!), the sum in their (17). The average over a gives 1/(m+1).

**Not found:** the formula for f that depends on direction (the light cone, J(ay).J(ay)), the variable t, or a solver built on them. Searches: about nine, on the web; text search in the papers above, in arXiv 2606.30437, 2001.11672,
2411.16448, 2511.08652, 2207.07786. Not searched: MathSciNet, theses, and the Russian literature of the 1970s and 80s, where a relativistic version of Bobylev's formula could well be. **Do not call it new.**
Describe it as a Bobylev-type formula for the massless relativistic gas, which extends the isotropic one of Bazow et al.

See also Bobylev and Gamba on Maxwell models, for example arXiv cond-mat/0608397.

## Missing

- A derivation checked by a person. The steps above were derived with Claude and confirmed only by the numbers.
- Many space points at once; l above 20 (ideas: extra precision, several circles |t|, points off the cone).
- It uses zero mass and sigma = 1.

## Idea to try: split off the equilibrium

From the Landau solver. With f = w + g and w the equilibrium, Q(w,w) = 0 and Q(f,f) = Q(w,g) + Q(g,w) + Q(g,g). Take the linear part from the tensor, which is accurate at large l, and
only Q(g,g) from `tensor_free.py`. Here w is the first basis function (temperature 2) and is round, so the linear part is one K x K matrix for each l, the same for all m, and needs only the blocks of A
with l_s = 0 or l_u = 0. The rounding error of Q(g,g) goes like the square of the size of g, so this should help most for small waves, and little for beta = 0.9. With expansion part of g does
not die out, so the gain should be smaller than for Landau. The linear part could also be treated exactly in time. Not tested. First test: l = 20 and 30, how many digits are gained.
