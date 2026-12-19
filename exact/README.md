# The collision tensor with three integrals instead of eight

**Status (2026-12-19):** written with Claude. The numerical checks below pass, two of them against published formulas; where the saved n = 5 tensor differs, the saved one is off. The derivation
has not yet been checked by a person. Nothing else in the repo uses this folder. It started from a question asked while working on `coulomb_landau`.

Only for the case in the manuscript: massless, hard-ball cross section sigma = 1.

## The idea

1. Change variables so that the post-collision momentum is in the test function, not in the two trial functions:

       C[i,s,u] = 1/2 int int (1 - cos) psi_s(xi) psi_u(zeta) [ int phi_i(xi') d omega - 4 pi phi_i(xi) ] d xi d zeta

2. Do the integral over omega first. With E = |xi| + |zeta|, P = xi + zeta and x = omega . P/|P|,

       |xi'| = (E + |P| x) / 2,      xi' . P/|P| = (|P| + E x) / 2.

   The square root in the formula for xi' cancels. The average over the angle around P gives

       int phi_klm(xi') d omega = a_kl(E, |P|) Y_lm(P/|P|),

   and a_kl is a one-dimensional integral of a polynomial in x. The result is a polynomial in E and P.
3. Rotations: C[i,s,u] = A[k_i,k_s,k_u; l_i,l_s,l_u] * Gaunt(i,s,u). So only A is needed, and A has three integrals:
   r, rho and the cosine of the angle between xi and zeta. They are integrals of polynomials times exp(-r/2 - rho/2),
   so Gauss rules of a fixed size are exact.

## Results

| check | result | script |
|---|---|---|
| against the saved n = 3, n = 4 tensors | largest entries agree to 2e-12, 1e-11 (relative) | `compare_saved.py` |
| against the saved n = 5 tensor | entries differ by up to 2.6% (see below) | `compare_saved.py` |
| exact radial solution of Bazow et al. (2016), n = 4 to 16 | coefficients agree to 5e-15 | `matched_basis.py` |
| time for the tensor, on a laptop | n = 5: 0.01 s; n = 10: 1 s; n = 15: 17 s; n = 20: 160 s, 138 MB | `matched_basis.py` |
| each step of the derivation, against the original `src/` functions, n = 10 | 1e-14 | `check_steps.py` |
| every block of A against the original form (collision in the trial functions), n = 5, 6, 10 | 3e-14 of the integral of the absolute value of the integrand | `check_steps.py` |
| published closed formulas for the linearized operator, l = 0, 1, 2 (Wagner et al.) | 2e-15, one constant per l fitted | `check_published.py` |
| nonlinear equations printed by Lu, Shi: l = 0 up to n = 10, and k = 0, l = 2 to 4 | 2e-15, one constant in all (time unit) | `check_published.py` |
| conservation (n = 12); linearized operator symmetric, negative, null space 2, 1, 0, 0, ... for l = 0, 1, 2, ... | 1e-15 | `check_steps.py` |
| C(J,J) for a Juttner moving with v = 0.3, n = 4, 6, 8, 10, 12 | 3e-3, 6e-4, 8e-5, 1e-5, 1e-6 | `check_steps.py` |

"Largest entries" means those above 1e-6 times the maximum.

**The saved n = 5 tensor needs more radial points.** It used 11. The integrand in `src/integrand_numba.py`, for the
entry (4,2,0), (4,4,3), (4,4,3), gives (`one_entry.py`):

| radial points | value |
|---|---|
| 11 (saved) | 4298247714.06 |
| 13 | 4188257330.05 |
| 15 | 4188257330.00 |
| this folder | 4188257330.01 |

Counting degrees gives the same answer: that form has degree up to 6(n-1) in r, so it needs 3n - 2 radial points
(7, 10, 13 for n = 3, 4, 5), and degree up to 4(n-1) in omega, so Lebedev 9, 13, 17, as found by the sweeps.
The conservation tests did not see the error, and cannot: see below.

**Which entries are wrong.** An entry has radial degree (k_i+l_i) + (k_s+l_s) + (k_u+l_u), and 11 Gauss points are exact
up to degree 21. All 1350 large entries of degree 22 to 24 are wrong, and none of degree 21 or less (`n5_impact.py`). These
have (l_i; l_s,l_u) = (2;4,4), (3;3,4), (3;4,3), (4;2,4), (4;4,2), (4;3,3), (4;4,4). The conserved test functions have
k_i+l_i <= 1, so their entries have degree at most 17.

**The error does not change the n = 5 results so far.** Saved against exact tensor:

| n = 5 quantity | difference | script |
|---|---|---|
| transport amplitude figure of the manuscript, right panel, t <= 50 | c/beta: 4.7e-9 | `n5_transport.py` |
| `radial`, `dipole`, `zero_momentum` runs, all coefficients | 1.5e-10 | `n5_impact.py` |
| decay rates, linearized about the T = 2 Juttner, l = 0 to 4 | 5e-11 (relative) | `n5_impact.py` |
| made-up initial state with k = 4, l = 1 to 4 excited | 2.5e-4 during the run, 1.5e-10 at the end | `n5_impact.py` |

The wrong entries multiply two modes with l_s + l_u >= 6, which are small near equilibrium. A strongly anisotropic
n = 5 run could still see them.

**Mass matrix.** For l = 0 its condition number is 3e2, 4e3, 4e4, 4e9 for n = 3, 4, 5, 10. With Laguerre polynomials in
r/2 for the test functions (same spaces) it is the identity. `matched_basis.py` uses that basis.

## Not done, not known

- Step 3 may also turn the "Directional sparsity" conjecture of the manuscript into a theorem, since the m-dependence
  is all in the Gaunt numbers. To be checked by hand.
- Time evolution with the new tensor for l > 0, and other cross sections.

## Running

With the `ttenv` environment, from this folder: `python compare_saved.py`, `python matched_basis.py`,
`python one_entry.py`, `python check_steps.py`, `python check_published.py`, `python n5_impact.py`, `python n5_transport.py`.
`compare_saved.py` and the two `n5_` scripts need the saved tensors in `src/results/` (not in git); `n5_transport.py` also needs the manuscript and `rel_transport` repos.
