---
name: project-prior-work
description: Lu and Shi (arXiv 2507.14243, PRC 2026) already published the same homogeneous scheme; space-dependent runs and FLRW not found. Full record in docs/prior_work.md
metadata:
  type: project
---

Found 2026-12-19: X. Lu and S. Shi (arXiv 2507.14243, Phys. Rev. C 113, 034917; follow-up 2509.23978) have the same homogeneous scheme as
the manuscript (massless, constant cross section, Laguerre x real spherical harmonics, same trial and test spaces). Their printed
coefficients match our tensor to 2e-15 (`exact/check_published.py`). They leave the space-dependent problem to future work. The details, other sources and search limits are in `docs/prior_work.md`.

**Why:** the homogeneous scheme cannot be presented as new; the space-dependent problem on FLRW is what was not found elsewhere.

**How to apply:** check `docs/prior_work.md` before writing that anything is new or first. For the tensor method being first does
not matter, only being able to use it. Suggested emphasis: space plus expansion plus larger n ([[project-transport-large-n]]). See [[project-exact-tensor]].
