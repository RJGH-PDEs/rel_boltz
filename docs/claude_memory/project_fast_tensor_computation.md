---
name: project_fast_tensor_computation
description: Table-based collision-tensor prototype (src/collision_tensor_fast.py) — ~20x faster than the production pipeline, validated at n=3/n=4/n=5-shape; n=5 quadrature saved and gated, TACC job (job_n5.sh) ready to submit
metadata:
  node_type: memory
  type: project
---

## Where this idea came from

Sibling project `/Users/rjgh/Documents/Research/Projects/numba_landau` (a
numba reimplementation of the *Landau* collision tensor, not this project's
Boltzmann one) uses a "precompute once, lookup per entry" design: a kernel
table indexed only by quadrature node (`kernel.py:build_u_kernel_table`) and a
basis-value table indexed by `(k,l,m)` triple, not by tensor entry
(`basis_tables.py:build_basis_tables`), so the final tensor assembly
(`assemble.py:assemble_tensor`) is pure table lookups inside one
`@njit(parallel=True)` kernel. `rel_landau` (the sympy-based project
`numba_landau` was built to replace) is *not* where the speed trick lives —
it's actually slower than this project's existing numba pipeline (bare Python
loop, symbolic `lambdify` per entry, no vectorization at all).

## The waste this fixes in `src/collision_tensor.py` / `integrand_numba.py`

`collision_tensor.py` computes the tensor via `multiprocessing.Pool`, one task
per `(test, f, g)` select entry. Each task's `operator_numba` call
re-derives, from scratch, at every quadrature point:
- `kernel()` and `postcoll_F`/`postcoll_G` — depend **only on the quadrature
  point**, never on the entry's `(k,l,m)` triples, yet get recomputed
  identically for every one of the (thousands to hundreds of thousands of)
  entries.
- `f_tilde_eval`/`basis_eval` at a given `(k,l,m)` — recomputed independently
  by every entry that happens to share that triple (many do, since entries
  are built from combinations of only `n**3` distinct triples).

## The fix: `src/collision_tensor_fast.py` (prototype, not yet wired into the
production pipeline stage 3 in place of `collision_tensor.py`)

1. `precompute_points(quad)` — one `@njit(parallel=True)` pass over all
   `N_quad` points: kernel value + post-collision coordinates. Because this
   project's quadrature is already one flat `N_quad`-length list (unlike
   `numba_landau`'s `(p,u)` outer-product scheme, where `q=p-u` is a genuinely
   new point per pair), the post-collision points can be tabled at the same
   cost as the pre-collision ones — no "evaluate fresh per entry" fallback
   needed, unlike the Landau version.
2. `build_basis_tables(...)` — `basis_eval(k,l,m,c,...)` for every one of the
   `n**3` distinct triples (not per entry), at the 4 coordinate roles a tensor
   entry can need: pre-p, post-p, pre-q, post-q. Shape `(n**3, N_quad)` each.
3. `assemble(...)` — single `@njit(parallel=True)` kernel, `prange` over
   select entries, inner loop is pure table lookups + multiply-accumulate:
   `result[e] = sum_i w[i]*kern[i]*B_p_pre[test_idx,i]*mu1*mu2*(B_p_post[f1_idx,i]*B_q_post[f2_idx,i] - B_p_pre[f1_idx,i]*B_q_pre[f2_idx,i])`.

**Memory forced chunking:** materializing all 4 basis tables for the full
quadrature at once costs `4 * n**3 * N_quad * 8` bytes — **~100 GB at n=4**
(64 triples x 49M points), far beyond this machine's 17 GB RAM, even though
n=3 (27 triples x 2.7M points, ~2.3 GB) fit fine unchunked. `compute_tensor_fast_chunked(n, quad_path, chunk_size)` processes the
quadrature in blocks (table memory = `4*n**3*chunk_size*8` bytes, tunable),
accumulating each chunk's partial per-entry sum into a running total — same
total FLOP count as the unchunked version, just memory-bounded. This is what
made n=4 (previously TACC-only) run locally at all.

## Validation (both against real, previously-computed tensors — not just
self-consistency)

**n=3** (`results/tensor_n3_lag7_leb9_sparse_baseline.pkl` — a fresh rerun of
the existing `collision_tensor.py` — vs `..._fast.pkl`): 4185/4185 entries
match. Max absolute difference `2.1e-6` on a value of order `1.6e9` (relative
`~1e-15`, plain summation-order floating-point noise). The only large
*relative* differences are confined to entries of magnitude `~1e-8` — already
at the quadrature/sparsity noise floor CLAUDE.md's own conservation tests
treat as "zero".

**n=4** (existing TACC-computed `results/tensor_n4_lag11_leb13_sparse.pkl` vs
the new chunked run's `..._fast.pkl`): 44480/44480 entries match. Restricting
to the 19,241 entries with `|value| > 1.0` (i.e. excluding entries that are
themselves near-zero quadrature noise — median entry magnitude across all
44,480 is only `2.8e-6`, so more than half the sparsity-surviving entries are
numerically negligible once actually computed): **max relative difference
1.0e-11** — floating-point roundoff, full stop.

## Performance measured (this machine: 10 cores, 17 GB RAM)

| n | entries (sparse) | N_quad | baseline (`collision_tensor.py`) | fast/chunked |
|---|---|---|---|---|
| 3 | 4,185 | 2,688,728 | 358.75s (10-way multiprocessing) | 17.9s (unchunked) / 12.6s (chunked, `chunk_size=500k`) |
| 4 | 44,480 | 49,032,104 | not attempted locally (TACC-scale) | **2039.3s (~34 min)**, `chunk_size=1e6` (~2.05 GB/chunk) |

Calibrated rate from both real data points: **~0.9 ns per (entry x
quadrature-point) pair** on this 10-core machine (`total_time ≈ entries *
N_quad * 9e-10` seconds) — used for the n=5 projection below.

## n=5 status: quadrature built+saved+re-verified, code smoke-tested at n=5
shape, TACC job written — **full production run not yet submitted**

Quadrature order confirmed via [[project_quadrature_params]]'s n=5 section:
`n_laguerre=11, n_lebedev=17` → **161,051,000 points**. Sparse entry count
(pure combinatorics): **285,750** (`n**3=125` basis triples), vs n=4's
44,480 — entries grew `6.4x`, quadrature points grew `3.28x`, combined
`~21x` more total work than n=4.

**Quadrature built and saved:** `src/quadratures/collision_lag11_leb17.pkl`
(161,051,000 pts, ~11.6 GB, built in 24.4s via the already-vectorized
`collision_quadrature`). Re-ran the l=2/l=3/l=4 conservation cases against
this *saved* file (not just the in-memory sweep from the day before): all 8
cases still machine-zero (`1e-9` to `1e-11`), identical to the sweep —
confirms the saved file is correct and is the final go/no-go gate this
project's convention calls for before spending real compute budget.

**Full n=5 pipeline smoke-tested at real n=5 shape** (125 basis triples,
285,750 entries — untested shapes before today) on a 200,000-point slice of
the real n=5 quadrature (0.12% of the full 161M): `precompute_points`,
`build_basis_tables`, `assemble` all ran without error, no NaN/Inf, sane
output values. This is a shape/crash smoke test only — the *values* aren't
meaningful at this point count, only that the n=5-sized arrays/kernels work.

**Refined time projection** (from this real n=5 slice, not cross-n
extrapolation): 35.5s total for 285,750 entries x 200,000 points → scales
linearly (by design — no data-dependent branching that changes cost with
point count) to `35.5 * (161,051,000/200,000) ≈ 28,590s ≈ 7.9 hours` locally
(10 cores); `≈ 37 minutes` on a 128-core TACC node. Better than both the
initial wrong guess (21-50h, before the real quadrature order was known) and
the cross-n-calibrated guess (11.5h locally / ~1h TACC) from the day before.

**TACC job written:** `job_n5.sh` (repo root) + `src/run_n5_tensor.py`,
modeled structurally on the sibling `numba_landau` project's `job_n6.sh` (a
proven working TACC template for the same kind of numba-`prange`-parallel
workload) — **not a dependency on that project**, fully self-contained to
rel_boltz. `run_n5_tensor.py` builds-or-loads the `(11,17)` quadrature, calls
`compute_tensor_fast_chunked` with `chunk_size=10_000_000` (targets ~40 GB
basis-table memory per chunk, safe on any node >=64 GB RAM — tune upward if
the actual TACC node memory is confirmed larger), and saves to
`results/tensor_n5_lag11_leb17_sparse_fast.pkl` via `collision_tensor.py`'s
own `tensor_name()` naming convention. `job_n5.sh` requests `-N 1 -n 128`,
allocation `DMS23021`, `-p normal`, `-t 2:00:00` (comfortable margin over the
~37min projection), `cd`s into
`/work/09611/rodrigojosegonzalez/ls6/research/rel_boltz/src` — **this exact
path is an assumption by analogy with numba_landau's TACC layout, not
verified; confirm/adjust before submitting.**

**Resolved from the prior open-items list:**
1. The local-machine memory risk (quadrature array + chunked tables
   approaching this 17GB laptop's ceiling) is **moot for the TACC run** — ls6
   `normal`-queue nodes have far more RAM than the ~11.6GB quadrature array
   alone, so `compute_tensor_fast_chunked`'s full-quadrature-in-memory
   loading is not a blocker there. (Still worth fixing eventually for
   portability to smaller machines, but not gating this run.)
2. n=5 quadrature: built, saved, re-verified against the saved file (above).
3. `sparse.py` compatibility: confirmed by reading `sparse.py` directly —
   `load_operator`/`non_zeros`/`check_sparsity`/`simple_index`/`build_sparse`
   all consume exactly the `{'results': [[select, val], ...], 'n', 'n_laguerre', 'n_lebedev'}`
   shape that `compute_tensor_fast[_chunked]` already produces. No code
   changes needed. (Minor, non-blocking: `check_sparsity` prints one line per
   non-zero entry, which will be a lot of output at n=5's entry counts —
   cosmetic only.)

**How to apply:** confirm the `$WORK` path (and email/allocation if they've
changed) in `job_n5.sh`, `git push` from here, pull on TACC, `sbatch job_n5.sh`
from the repo root.

## Update (2026-09-26, live idev test on ls6): real per-chunk rate is much
worse than the cross-machine projection — checkpointing added, walltime bumped

Ran `run_n5_tensor.py` live in an `idev` session (confirmed `-N 1`,
`NUMBA_DEFAULT_NUM_THREADS=128`, `chunk_size=10_000_000`, 17 chunks). Real
measured numbers:
- Quadrature build: 8.5s (faster than the 24.4s measured on the M4 laptop —
  this specific step is not the bottleneck).
- **Chunk 1/17: 874.8s (~14.6 min).** Extrapolated: `17 * 874.8s ≈ 14,872s ≈
  4.1 hours` total — not the ~37min cross-machine-calibrated projection.

**Why the projection was so far off:** the projection assumed TACC's 128
cores would give roughly `12.8x` the throughput of the M4 laptop's 10 cores
(the user separately guessed each TACC core might be individually ~2x
slower, which would still net ~6.4x). The actual measured ratio was only
**~1.95x** (TACC rate 3.06e-10 s/(entry×point) vs local 5.97e-10) — implying
TACC's *per-core* throughput here is only ~1/6.6 of an M4 core's for this
specific workload, a much bigger gap than "cores are 2x slower" alone
explains. Best explanation: building + reducing over ~40GB of basis tables
with 119-way parallelism is memory-bandwidth-bound, not compute-bound, and
bandwidth doesn't scale with thread count the way FLOPs do — 128 threads all
hammering the same memory system can hit a bandwidth ceiling well short of
a naive core-count multiplier. **Not yet tested:** whether a smaller
`chunk_size` (less memory pressure per chunk, more chunks) parallelizes
better in practice — worth an experiment before the next long TACC run if
there's idle time to spend on it.

**Consequence:** at idev's ~30min-remaining budget when this was discovered,
the run was killed (not enough time left for even chunk 2, and no
checkpointing existed yet, so continuing would have produced nothing
recoverable). Two fixes made in response, both already committed:
1. **Checkpointing added to `compute_tensor_fast_chunked`** (`checkpoint_path`
   parameter): saves `{totals, next_chunk}` after every chunk, atomically
   (temp file + `os.replace`), and auto-resumes from it if the file exists
   and matches the run's `(n, chunk_size, N_quad, entry count)`. Verified
   correct on n=3: a full checkpointed run matches the known-good baseline
   (same roundoff-level noise as always), and calling it again against a
   fully-completed checkpoint returns identical totals near-instantly
   (skips the chunk loop entirely) rather than recomputing. `run_n5_tensor.py`
   now passes `checkpoint_path='results/n5_lag11_leb17_checkpoint.pkl'`.
2. **`job_n5.sh`'s walltime bumped from 2h to 6h** (comment in the script
   cites the 874.8s/chunk measurement and the ~4.1h projection it implies).
   If 6h still isn't enough, checkpointing means simply resubmitting the
   same job script resumes from the last completed chunk instead of
   restarting — no lost work, no manual bookkeeping needed.

**How to apply:** don't trust a cross-machine (laptop → TACC) timing
projection for this workload without a live single-chunk measurement on the
actual target node first — the core-count ratio alone was off by ~3.3x here.
If re-tuning for speed later, try a smaller `chunk_size` on TACC and compare
per-chunk elapsed time normalized by point count; if bandwidth-bound, smaller
chunks may reduce total wall-clock despite more chunk-loop overhead.

## Update (2026-09-27): n=5 tensor computed on TACC and validated — DONE

`sbatch job_n5.sh` → **job 3472070**, `normal` queue, ran **15,782.83s
(~4.38h)**, no errors, 17/17 chunks completed, saved
`src/results/tensor_n5_lag11_leb17_sparse_fast.pkl` (`scp`'d back to this
machine for verification). Close to the 4.1h projection from the live idev
chunk-1 measurement — the cross-machine (laptop-calibrated) projection had
been the wrong one, as already flagged above.

**Validation performed on the actual computed tensor** (285,750 entries):
1. Exact combinatorial match to `create_param_iterable(5, True)`'s select
   set (no missing/extra entries).
2. Zero `andrea`/`cai` sparsity-rule violations among computed entries.
3. No NaN/Inf.
4. **Conservation check, done properly this time** — see the important
   subtlety below.

**Important subtlety found while doing check 4 (worth internalizing for any
future n):** naively grepping the computed tensor for entries whose test
function is a conserved quantity (`[0,0,0]` mass, `[1,0,0]` energy,
`[0,1,-1/0/1]` momentum) and expecting them all near zero **fails** — 780 of
8650 such entries have magnitude up to `~1.6e6` (momentum) / `~2.3e5`
(energy). This is not a bug: **mass conservation holds *per entry*, for any
`(f1,f2)` pair, but momentum/energy conservation is the antisymmetric
identity `T[test,f1,f2] = -T[test,f2,f1]`**, which only forces an individual
entry to zero when `f1==f2`. Checked directly: every one of the 780
large-magnitude entries has its `f1<->f2` swap present in the sparse set,
and `T[test,f1,f2] + T[test,f2,f1]` has max relative residual `3.4e-12` —
the same roundoff floor seen everywhere else in this project. Since the
actual PDE only ever evaluates `Q(f,f)` (`CLAUDE.md`'s `df/dt =
½t^{-3/2}M⁻¹Q(f,f)` — the *same* coefficient vector in both trial slots),
this antisymmetric sum is exactly the quantity that matters, and it's clean.

This also retroactively explains why the n=3/n=4/n=5 quadrature-pinning
sweeps in [[project_quadrature_params]] (`run_conservation_tests`'s
hand-picked cases) never caught this: every one of those cases happens to
use `f1 == f2` (e.g. `[4,4,-4]x[4,4,-4]`) — which is mathematically forced
to zero by the antisymmetry alone, regardless of quadrature quality. Those
sweeps were still valid for choosing quadrature order (mass genuinely needs
per-entry convergence, and the `f1==f2` cases are real stress tests for
*that*), but they were structurally incapable of diagnosing a
momentum/energy convergence problem, since only `f1 != f2` pairs could ever
reveal one. **For n=6+: add at least one `f1 != f2` momentum/energy case to
the conservation sweep, and check the antisymmetrized sum, not raw
convergence to zero, to actually exercise this identity.**

**n=5 status: COMPLETE.** Tensor computed, transferred, and validated. Ran
`src/sparse.py` (see below) and did a rigorous full-slice antisymmetry check
(also below) — both done.

## `src/sparse.py` run for n=5

`analyze(tensor_name(5,11,17,True,tag='_fast'), out_tag='_fast')`: 113,266
non-zero entries (`tol=0.1`) out of 285,750, zero `andrea`/`cai` failures
among them, 125 CSR matrices (one per test function) built and saved to
`sparse_operators/sparse_n5_lag11_leb17_fast.pkl` (1.44 MB). `check_sparsity`
prints one line per non-zero entry — 113,270 lines total — redirect to a
file rather than the terminal at this scale (`src/sparse_n5_analyze.log`).

## Rigorous conservation check: full-slice antisymmetry, not a sample

The earlier antisymmetry finding (above) only sampled the 780
*large-magnitude* momentum/energy entries and confirmed they paired up. A
stronger, complete check: for a conserved test function `t`, `M_t[f1,f2] =
T[t,f1,f2]` is an `(n**3, n**3)` matrix, and `Q(f,f)_t = f^T M_t f` for
*any* coefficient vector `f`. That quadratic form vanishes for **every** `f`
iff `M_t` is *exactly* antisymmetric (`M_t = -M_t^T`) — a quadratic form
only sees a matrix's symmetric part, standard linear algebra. So checking
whole-slice antisymmetry is an `f`-independent guarantee, strictly stronger
than checking a handful of sampled entries.

Built the actual `(125, 125)` matrix for each of the 5 conserved test
functions directly from the raw (unthresholded) n=5 tensor and checked
`M_t + M_t^T`:

| slice | entries | missing swap-partner | `‖M‖_F` | `‖M+M^T‖_F` | relative |
|---|---|---|---|---|---|
| mass | 1,125 | 0 | 9.4e-08 | 1.18e-07 | 1.25 (see note) |
| energy | 1,125 | 0 | 8.84e+05 | 1.79e-06 | **2.0e-12** |
| mom_m-1 | 2,500 | 0 | 5.56e+06 | 1.39e-06 | **2.5e-13** |
| mom_m0 | 1,400 | 0 | 5.56e+06 | 1.74e-06 | **3.1e-13** |
| mom_m1 | 2,500 | 0 | 5.56e+06 | 1.42e-06 | **2.6e-13** |

**Zero missing swap-partners for every slice** — not just verified for the
large entries, structurally guaranteed: `andrea` (via `l1+l2-l`) and `cai`
(via `abs(m1+m2)`/`abs(m1-m2)`) are both invariant under swapping
`(l1,m1)<->(l2,m2)`, so `(t,f1,f2)` surviving sparsity pruning always
implies `(t,f2,f1)` does too.

**Energy and all three momentum slices are antisymmetric to `~1e-12` to
`1e-13` relative precision — machine roundoff, across the *entire* slice,
not a sample.** This is the complete, `f`-independent conservation guarantee.

**Mass's `relative=1.25` is not a red flag** — it's noise divided by noise.
Mass conservation holds *per entry* (stronger than antisymmetry: the whole
`M_mass` slice is already the zero matrix to roundoff, `‖M‖_F ~ 9.4e-8`), so
both the numerator and denominator of that "relative" ratio are themselves
just floating-point noise around zero; the meaningful number is the absolute
scale (`~1e-7`), which matches the roundoff floor seen everywhere else.

**n=5 tensor: fully validated, both mechanically (combinatorics, sparsity
rules, no NaN/Inf) and physically (rigorous, complete conservation check).**
Ready for `time_evol/time_ev.py`.

## Correction (2026-12-19): the n=5 tensor has a radial quadrature error

"Fully validated" above is too strong. `n_laguerre=11` is too low for n=5 (13 needed): 1,350 large entries are off by
up to 2.6%. None of the checks above could see it. The n=5 results so far do not change (<= 5e-9). Details and the rule
in [[project_quadrature_params]]; comparison scripts in `exact/`.
