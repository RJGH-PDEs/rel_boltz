---
name: project-light-cone
description: Tensor-free form of the relativistic collision operator (products at points on the light cone), found 2026-12-19; stable version works (exact/tensor_free.py), any K, L up to about 20
metadata:
  type: project
---

Rodrigo asked whether the tensor-free method of `coulomb_landau` (n = 100 there) carries over. There is an analogue: on the light cone in Fourier space the operator is
`2 pi [int_0^1 J(ay).J(ay) da - J(0).J(y)]`. Derivation, tests and what is missing: `exact/light_cone.md`; code `exact/light_cone.py`. On the branch `tensor-free`.

**Why:** cost about n^4 and memory n^3 by count, against n^7 and n^6 for A x Gaunt; it would make large n in space practical.

**How to apply:** use `exact/tensor_free.py` (stable, FFT in t = 4 i rho/(1 + 4 i rho)); `light_cone.py` is only the first prototype. K can be 100; L above 20 loses digits. Below n of about 20 `fast_q.py` is still faster for many space points. A full run in space and time with all m agrees with the tensor run to 1e-14 (`exact/transport_tensor_free.py`). Next: batch over space, larger L (later), a problem without symmetry. Not checked by hand. Literature (2026-12-19, in light_cone.md): idea is Bobylev 1975; the isotropic case is known
(Bazow et al., arXiv 1507.07834); the anisotropic formula was not found, do not call it new. See [[project-exact-tensor]], [[project-transport-large-n]], [[project-prior-work]].
