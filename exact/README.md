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

## The space-dependent test at larger n (2026-12-19)

The transport amplitude test of the manuscript (1D wave, beta = 0.1, J_2, q = 1/2), K radial and L angular modes. The wave is symmetric about
x, so with x as the polar axis only m = 0 is needed; this reproduces the stored manuscript curves for n = 3, 4, 5 (5e-9 at n = 5,
which is the known error of the saved tensor).

`transport_large_n.py` (data in `data/transport_large_n.npz`): with collisions to t = 100, largest difference in c/beta from K = 8, L = 24.
After t = 50 the signal itself is at most 0.071, so n = 4 and n = 5 cannot be used there.

| K x L | 4 x 4 | 5 x 5 | 6 x 6 | 8 x 8 | 8 x 10 | 8 x 12 |
|---|---|---|---|---|---|---|
| | 0.13 | 0.079 | 0.026 | 0.008 | 8e-4 | 2e-5 |

- These share the radial modes of the reference, so the last columns show **only the angular error**. Radial error with L = 12, against K = 12:
  5.4e-3, 2.5e-3, 1.1e-3, 3.6e-4 for K = 4, 6, 8, 10. Expect 1e-3 to 2e-3 in total for 8 x 12.
- Radial convergence is slow. Without collisions, against the exact solution: 3.8e-2 at K = 8, 2.1e-2 at K = 12. Possible reason, not tested: the factor r^l.
- With collisions 10 times weaker n = 5 is off by 0.45, and K = 10 and 12 still differ by 5e-3: not converged.
- Half the time step: 2e-8. Twice the space points: 1e-14.
- The radial, time-step and space-point checks are in part 4 of `transport_vary_beta.py`.

`transport_amplitude_large_n.py` (data in `data/`, figure `figures/transport_amplitude_large_n.png`): **the amplitude plot with collisions, n = 3, 4, 5 and n = 8, 10, 12**, beta = 0.1, q = 1/2. Difference in
c/beta from 14 x 14:

| K x L | 4 x 4 | 5 x 5 | 6 x 6 | 8 x 8 | 10 x 10 | 12 x 12 | 12 x 16 |
|---|---|---|---|---|---|---|---|
| to t = 100 | 0.13 | 0.079 | 0.026 | 8e-3 | 9e-4 | 2e-4 | 2e-4 |
| to t = 200 | 0.13 | 0.079 | 0.057 | 0.041 | 8e-3 | 3.5e-3 | 4e-4 |
| within 0.01 until t = | 19 | 32 | 50 | 142 | 200, the end | 200, the end | 200, the end |

The signal is at most 0.070 after t = 50 and 0.023 after t = 100.

`transport_vary_q.py` (data in `data/transport_vary_q.npz`, figure in `figures/`): the same wave for several q at 12 x 12, against the distance
d = int t^-q dt, so that the collisionless curve is the same for all q.

| q | 0 (flat) | 1/5 | 1/3 | 1/2 | 2/3 | 1 | no collisions |
|---|---|---|---|---|---|---|---|
| non-fluid part of the wave at d = 18 | 0.05 | 0.08 | 0.09 | 0.19 | 0.55 | 0.95 | 1.00 |
| changes with resolution by about | 4e-4 | 4e-4 | 4e-4 | 1e-3 | 1e-2 | 4e-2 | 5e-2 |

"Non-fluid": norm, in the orthonormal basis, of the first Fourier mode without its density, momentum and energy. The last row is for c/beta
(K = 8 against 12, L = 10 against 12). In flat space the wave is a damped sound wave (first return at d = 10.8; sound period 2 pi sqrt(3) = 10.9).
The total amount of collisions, int t^(-3q) dt, is finite only for q > 1/3.

`transport_vary_beta.py` (data in `data/transport_vary_beta.npz`): larger waves, 12 x 12 modes, to d = 18 (t = 100 for q = 1/2, t = 19 for q = 0).

| beta = 0.9 | flat, q = 0 | expanding, q = 1/2 |
|---|---|---|
| largest change of c/beta from the linear limit (beta = 0.01) | 0.11 | 0.028 |
| largest second harmonic / mean density | 0.17 (d = 9.7) | 0.044 (d = 3.3) |
| non-fluid part at d = 18 | 0.046 | 0.173 |

- At beta = 0.1 the change from the linear limit is only 1.3e-3 (flat) and 2.9e-4 (expanding): the manuscript's test is almost linear.
- Without collisions the second harmonic is zero to round-off, as it must be.
- Conservation 1e-15 in all runs. Resolution at beta = 0.9: first harmonic 4e-4 (flat), 1.2e-3 (expanding). **The late second harmonic of the
  expanding case is not resolved**: 7.6e-3 between L = 10 and 12, as large as its value there.

**Error of n = 5** in c/beta, against 12 x 12 (beta = 0.9; nearly the same at 0.1). Figure: `figures/transport_n5_flat_vs_expanding.png`.

| collision strength | flat | expanding | late signal, flat / expanding |
|---|---|---|---|
| 1 | 0.002 | 0.071 | 0.42 / 0.06 |
| 0.3 | 0.002 | 0.23 | 0.16 / 0.07 |
| 0.1 | 0.014 | 0.45 | 0.07 / 0.07 |

So n = 5 is enough for this wave in flat spacetime unless collisions are weak, and is not enough with expansion. It is not only the total amount of
collisions: flat with strength 0.1 and expanding with strength 1 have the same total up to d = 18 (1.8), and the errors are 0.014 and 0.071. Collisions
that fade leave the late fine angular structure alone. At strengths 0.3 and 0.1 with expansion, 8 x 10 and 12 x 12 still differ by 0.015 and 0.04.
All of this is one wave shape, in one space dimension, symmetric about x.

## The collision operator with no tensor at all

`tensor_free.py`: products at points on the light cone in Fourier space, in the spirit of Bobylev. Any K, and L up to about 20. It agrees with the tensor, for one evaluation (8e-13 at n = 10) and for
a full run in space and time (1e-14, `transport_tensor_free.py`). Derivation, sources, tests and limits: **`light_cone.md`**.

## The collision operator without the full tensor

`fast_q.py` computes Q(g,g) from A and the Gaunt numbers, for all l and m. Against the full tensor: 1e-15 to 6e-15 for n = 3, 5, 8. At n = 8, 1.1 ms
against 6.7 ms for 32 space points, and 0.6 MB against 96 MB. n = 15: 66 ms, 18 MB.

## What has been done before

**The tensor and every ingredient are known**; see `docs/prior_work.md` (search of 2026-12-19). In short: Lu and Shi (arXiv 2507.14243) have
this operator in the same spaces, with exact sums for the entries; Wagner, Ambrus and Molnar (2309.09335) have the omega integral of
step 2; Hiemstra, Kessler and Abdelmalik (2605.28475) have step 3 for the classical equation. We did not find the three steps put together.

## Not done, not known

- Step 3 may also turn the "Directional sparsity" conjecture of the manuscript into a theorem, since the m-dependence
  is all in the Gaunt numbers. To be checked by hand.
- A space-dependent run without symmetry about x (all m) at larger n, with `fast_q.py`; other wave shapes; other cross sections.
- `time_ev.py` still uses the saved tensors.

## Running

With the `ttenv` environment, from this folder: `python compare_saved.py`, `python matched_basis.py`,
`python one_entry.py`, `python check_steps.py`, `python check_published.py`, `python n5_impact.py`, `python n5_transport.py`, `python fast_q.py`,
`python transport_large_n.py data/transport_large_n.npz` (about 10 min), `python transport_vary_q.py` (1 min),
`python transport_vary_beta.py` (about 5 min).
`compare_saved.py` and the two `n5_` scripts need the saved tensors in `src/results/` (not in git); `n5_transport.py` also needs the manuscript and `rel_transport` repos, and `transport_large_n.py` the manuscript's.
