# Prior work on our scheme: what is known, what is still ours

Search of 2026-12-19, done with Claude. **Not yet checked by a person.** Everything here should be read in the original papers
before it goes in the manuscript or is said to a referee. "Not found" means not found in this search, not that it does not exist.

## Short version

1. **The homogeneous scheme of the manuscript has been published by others**: Lu and Shi, Phys. Rev. C 113, 034917 (2026), arXiv
   2507.14243 (July 2025). Same equation, same trial and test spaces. Their printed coefficients are ours to round-off.
2. **They have not done the space-dependent problem.** They write the equation and leave the runs to future work.
3. The faster way to compute the tensor (`exact/`) is made of known pieces. We did not find them put together.
4. This is good news for correctness: our tensor now agrees with two independent published sources.
5. **The full problem, equations (1)-(2) of the manuscript (space and expansion), was not found solved anywhere.** It also behaves differently from the flat
   one and needs more modes: see the next section.

## The full problem: equations (1)-(2) of the manuscript

| Term | Lu and Shi |
|---|---|
| transport in space | in their equations; no runs |
| expansion, -(2q/t) p . grad_p F | not there |
| factor t^(3q) in front of the collisions | not there |
| the collision integral itself | **the same** |

**The change of variables xi = t^(2q) p** gives dH/dt + t^(-q) xihat . grad_x H = t^(-3q) Q_0(H, H). The momentum term disappears, the equilibrium stops moving,
and Q_0 is the flat-spacetime operator, so one tensor serves all times and all q. This is the bridge between the two problems. It is standard: the
manuscript says so and cites Lee; Bazow et al. also use these momenta, with the same cancellation, in the homogeneous case. Going back is exact:
F(t,x,p) = H(t, x, t^(2q) p). Present it as the tool, not as the result.

**What it does not remove:** with space there are two different powers of t, and one new time variable cannot absorb both. With the distance d = int t^(-q) dt as clock,
dH/dd + xihat . grad_x H = t^(-2q) Q_0(H, H): the flat problem with collisions that fade. The total, int t^(-3q) dt, is finite only for q > 1/3.

**What we computed** (`exact/README.md`, scripts `exact/transport_*.py`), one wave in x, 12 x 12 modes:
- Flat: a damped sound wave. q = 1/2: between fluid and free streaming. q = 1: close to free streaming.
- n = 5 has an error of 0.002 in c/beta in flat spacetime and 0.071 with expansion at q = 1/2, where the late signal is about 0.06. Flat with collisions ten times weaker: 0.014.
- So the larger n that the cheap tensor allows is needed for this problem. (n = 5 is also the largest angular run we saw in Lu and Shi.)

**About speed:** we have not timed their method, and saw no timings in their papers. We can say that our tensor takes seconds at n = 12; not that it is faster than theirs.

## Lu and Shi against the manuscript

Papers: [A] X. Lu, S. Shi, "Spectral Bogoliubov-Born-Green-Kirkwood-Yvon hierarchical approach: A scalable scheme for nonlinear
Boltzmann and correlation kinetics", arXiv 2507.14243, doi 10.1103/zxkx-5t8k. [B] X. Lu, S. Shi, "Decoupling hydrodynamization from
thermalization via nonlinear Boltzmann equation", arXiv 2509.23978. Equation numbers are those of the arXiv versions.

| | Lu and Shi | manuscript |
|---|---|---|
| equation | massless, constant cross section, full nonlinear operator; flat spacetime | the same operator, on FLRW |
| trial functions | exp(-p/Lambda) (p/Lambda)^l Y_lm L_n^(2l+2)(p/Lambda), [A] (14) | exp(-r/2) r^l Y_lm L_k^(2l+2)(r): **same space** for Lambda = 2 |
| test functions | polynomials dual to the trial functions, [A] (16); mass matrix = identity | same space, with L_k(r); mass matrix not the identity |
| conservation | mass, momentum, energy exact, [A] (28)-(30) | Theorem (Discrete conservation) |
| selection rules | parity (39), m (43), polygon rule for l (44), general rotations (40); complex harmonics | Theorem (Anisotropic sparsity); Conjecture (Directional sparsity) |
| tensor entries | exact, as long nested sums, [A] (78), (95) | 8D quadrature; now also `exact/`, a 3D quadrature |
| transport matrix | closed form, [A] (73)-(74) | computed by quadrature |
| radial solutions | run with l_max = 0 | Theorem (Preservation of radial symmetry) |
| time stepping | RK4 ([B]) | Euler, RK4 |
| largest runs seen | (n_max, l_max) = (10, 0) and (4, 4), that is our n = 11 radial and n = 5 | n = 3, 4, 5 |
| space dependence | in the equations, [A] (18), [B] (2.16); **no runs** | 1D, Fourier collocation, with tests |
| expanding universe | not found in the text of either paper | yes, power-law expansion |

Two consequences:
- Same spaces and same operator give the same Galerkin solution at the same truncation, apart from quadrature and time stepping. The choice of basis
  inside the spaces does not matter for the solution (it does for round-off: see the mass matrix in `exact/README.md`).
- In the homogeneous case FLRW enters only through the factor t^(-3/2) (for q = 1/2), which is a change of time variable. So FLRW does not separate the
  homogeneous runs from theirs. With space it does: transport and collisions have different powers of t.

Their words on space, [B] sec. 2.3: "We restrict our attention to spatially homogeneous systems"; the simulations "remain
computationally demanding; therefore, we defer a full inhomogeneous study to future work".

### The numerical comparison (`exact/check_published.py`)

| compared with | entries | agreement | constants fitted |
|---|---|---|---|
| [B] (3.1), radial equations, n up to 10 | 1331 | 2e-15 | one for both rows: the unit of time |
| [B] (3.10), k = 0, m = 0, l = 2, 3, 4 | 8 | all 10 digits printed | (the same one) |
| Wagner et al. (83), (85), linearized operator, l = 0, 1, 2 | 192 | 2e-15 of the loss term | one per l |

The formulas of (3.10) are hard to read in the text extracted from the PDF; they were reconstructed before the comparison. Look at the PDF once.

## The pieces of `exact/`

| Piece | Where it is |
|---|---|
| collision moved to the test function | standard weak form |
| the omega integral in closed form, massless, constant cross section | **Wagner, Ambrus, Molnar, arXiv 2309.09335**, (D7)-(D10). We checked (D10) and the vector case against `postcoll_F`: 1e-15, the vector case up to the sign convention |
| the same for the nonlinear operator | Molnar, arXiv 2504.17422: axisymmetric f, low moments written out, "possible to compute the gain terms to arbitrary tensor rank" |
| C = A x angular factor, with the collision on the test function | **Hiemstra, Kessler, Abdelmalik, arXiv 2605.28475**: classical Boltzmann, 8D to 5D. They credit Kumar 1967 and Massot 1976; also Hanke, Torrilhon 2023 (cited in the manuscript) |
| identity mass matrix by rescaling the test functions | Lu, Shi, as above |
| radial case, exact solution | Bazow et al., arXiv 1607.05245 (in the manuscript's `.bib`, not cited) |

**Not found:** the omega integral first, then the factorization, then an exact 3D Gauss rule; anisotropic runs of this operator beyond n = 5. Do not call
either one new without a longer search.

## Who else solves the space-dependent problem

| Paper | Method | Read |
|---|---|---|
| Nugara, Greco, Plumari, arXiv 2409.12123 | 3+1D, test particles, full collision integral | abstract, method section |
| Zhang, Wu, Pu, Qin, Wang, arXiv 1912.04457 | grid in x and p, on GPUs, quarks and gluons; the test we saw uses one spatial cell | abstract, search for "grid" |

So **do not claim the first solution of the space-dependent relativistic Boltzmann equation.** Not found: a spectral Galerkin method in momentum with
space dependence, or any of this on FLRW with space dependence. Homogeneous FLRW is well studied (Bazow et al.; Lee; both in the `.bib`).

## How the search was done

- About ten web searches; text of the papers above downloaded from arXiv and the relevant sections read, not every page.
- Papers citing [A] and [B]: INSPIRE (9 and 4) and Semantic Scholar (6 and 2), by title; the abstracts of the authors' own newer papers also read. None does
  the space-dependent problem. The list of papers citing Bazow et al. (58) was read by title only.
- Blind spots: theses, conference proceedings, unpublished work, papers that use other words, and MathSciNet / zbMATH, not searched.

## For the manuscript (nothing changed there)

1. Cite Lu and Shi [A], [B] where the scheme is introduced. Neither is in the `.bib`. Compare honestly: same spaces, same operator.
2. The abstract and the structure present the homogeneous scheme as the development. Consider leading with the space-dependent problem on FLRW.
3. Still ours, as far as we found: the space-dependent runs with their tests; FLRW with space dependence; the statements proved as theorems;
   the cheap tensor, if it goes in (its pieces cited).
4. Section "Numerical Results" says that K = L = 3 and K = L = 4 (n = 4 and 5) "nearly coincide over the whole interval". Up to t = 50 they differ by up to 0.07 in c/beta, and n = 5 is
   off by up to 0.027 (n = 4: 0.054). After t = 50 neither can be used. The first minimum is fine.
5. The same section says that n_r = 11 for K = L = 4 is the lowest order "at which the discrete conservation identities hold to round-off".
   That is about conservation only: the tensor itself needs **n_r = 13** there, and has errors of up to 2.6% in some entries with 11. The transport figure
   does not change (4.7e-9). See `exact/README.md`.
6. "Directional sparsity" can probably become a theorem: the rule m_i = m_s + m_u for complex harmonics follows from rotations about the z axis (Lu and Shi (43));
   the real harmonics combine m and -m, which gives |m_i| = |m_s + m_u| or |m_s - m_u|. Write it out by hand.
7. Cite Bazow et al. for the covariant momenta.
8. Dates, to have at hand: [A] was posted on 2025-07-17 and [B] on 2025-09-28; the first commits of this repo and of the first version of the paper are of June 2026.

## To do

- [ ] Read [A] and [B] in full.
- [ ] Agree with the coauthors on the emphasis before rewriting.
- [ ] Longer search: MathSciNet, theses, talks; ask an expert in relativistic kinetic theory.
- [ ] Check by hand the change of variables of step 1 in `exact/README.md`.
