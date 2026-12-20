# Memory Index

- [Quadrature parameters for n=3, n=4, n=5](project_quadrature_params.md) — n_lebedev minimum: 9/13/17, n_laguerre: 7/11/13 (rule >= 3n-2; saved n=5 tensor used 11, too low, up to 2.6% off in high-degree entries)
- [Initial condition for time evolution](project_initial_condition.md) — "hot" radial, coeff[0]=2.0, coeff[9]=-0.8, all others zero
- [Time evolution runs](project_time_evolution.md) — stable run at t0=1.0, dt=1e-3; stability rule dt ∝ t0^{3/2}; now includes the first n=5 run (radial + new k=4 mode, matches analytical Jüttner)
- [Basis function bug fixes](project_basis_function_fixes.md) — assoc_legendre pole bug + basis_eval dedup, no impact on n=3 results
- [Quadrature build performance](project_quadrature_build_performance.md) — collision_quadrature() FIXED, now numpy-vectorized (~2.4s at n=4 scale)
- [Fast table-based tensor computation](project_fast_tensor_computation.md) — src/collision_tensor_fast.py, ~20x faster; n=3/n=4/n=5 tensors computed, sparsified, and checked for conservation (n=5 on TACC, 4.38h); that check cannot see the n=5 radial error, see quadrature parameters
- [Exact tensor](project_exact_tensor.md) — exact/, C = A x Gaunt, verified to n=10 and against published formulas; not yet in time_ev.py
- [Prior work](project_prior_work.md) — Lu & Shi (arXiv 2507.14243) published the same homogeneous scheme; space-dependent runs not found elsewhere; see docs/prior_work.md
- [Space-dependent wave at larger n](project_transport_large_n.md) — n=5 enough in flat spacetime, not with expansion; 12x12 good to 1e-3 at t=100; exact/transport_*.py
- [Tensor-free operator on the light cone](project_light_cone.md) — works, stable for any K and L up to about 20; exact/tensor_free.py, exact/light_cone.md
