---
name: project-exact-tensor
description: exact/ computes the collision tensor as A x Gaunt with 3 integrals; verified 2026-12-19 up to n=10 and against published formulas; not yet in time_ev.py
metadata:
  type: project
---

`exact/exact_tensor.py` (branch `exact-tensor`) replaces the 8D quadrature: collision moved to the test function, omega integral first, then
rotations. Checked step by step against the original code, for all blocks at n = 5, 6, 10, and against two published sources. The
derivation is not yet checked by hand by the user, who wants it written out in the manuscript's notation.

**Why:** n = 5 took 4.4 h on TACC, now 0.01 s; it also showed that the saved n = 5 tensor has a radial quadrature error ([[project-quadrature-params]]).

**How to apply:** use it for any new tensor. Next steps discussed: write the derivation; feed the n = 5 tensor to `time_ev.py`; then a `Q(f,f)`
that uses A and the Gaunt numbers without the full tensor, for n >= 10.
