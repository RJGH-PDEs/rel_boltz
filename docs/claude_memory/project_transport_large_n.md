---
name: project-transport-large-n
description: Space-dependent wave at larger n (2026-12-19) - n=5 enough in flat spacetime, not with expansion; 12x12 modes good to 1e-3 at t=100; scripts in exact/transport_*.py
metadata:
  type: project
---

Results of 2026-12-19, details and limits in `exact/README.md`:
- With collisions, q = 1/2: n = 4 and n = 5 cannot be used after t = 50. 12 x 12 modes are good to about 1e-3 up to t = 100. Angular modes matter most; radial convergence is slow.
- Against the distance travelled, flat spacetime gives a sound wave, q = 1 almost free streaming, q = 1/2 something in between. Total collisions are finite only for q > 1/3.
- n = 5 error: 0.002 flat, 0.071 expanding, 0.014 flat with collisions ten times weaker. Nonlinear effects are about four times smaller with expansion; beta = 0.1 is almost linear.

**Why:** this is the part that Lu and Shi do not have, and the reason for larger n: expansion and space together ([[project-prior-work]]).

**How to apply:** use beta = 0.5 or 0.9 for nonlinear tests. Not resolved yet: late second harmonic at q = 1/2, q = 2/3 and 1, weak collisions with expansion.
Only one wave shape, symmetric about x; without that symmetry use `exact/fast_q.py`. Tensor: [[project-exact-tensor]].
