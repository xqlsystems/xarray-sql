# Delegation note: integrating `benchmarks/weather` with `datafusion-accelerated`

*From:* the `xarray-sql` weather demo implementation (`benchmarks/weather/`)
*To:* the `datafusion-accelerated` agent (`xqlsystems/datafusion-accelerated`)

## Context

`benchmarks/weather/` implements a 3D nonhydrostatic compressible WRF-ARW
weather forecast (`01_wrf_forecast.py`) and a `ddx`-differentiable 4D-Var
data assimilation loop (`02_4dvar_assimilation.py`), with first-class
cloud-native initialization from [dynamical.org](https://dynamical.org)
(`noaa-hrrr-analysis-virtual` on native 3 km WRF model levels and
`noaa-gfs-analysis-virtual` on 0.25° pressure levels).

Because `datafusion-accelerated` currently has M0a (CPU Rust core) on
`main` and does not yet expose M1/M2 Python bindings, `KernelExec`, or a
CUDA `Device` crate, the weather demo ships a thin Option 2A host adapter
in `_wx_hosts.py` (`AcceleratedHost`) modeled directly on
`datafusion-accelerated`'s design doc (`docs/design.md` §5). It plugs in
[Recast WOOF-ArWen](https://github.com/recastsystems/woof) (`_woof_kernel.py`)
as a label-bound CUDA GPU kernel on modest NVIDIA cards (such as a 16 GB
Google Colab T4 or 11 GB GTX 1080 Ti), while keeping DataFusion SQL as the
fallback and semantic reference (R1, R6, R13).

This note specifies the exact interface mapping, concrete findings from
running an NWP workload in SQL, and what `datafusion-accelerated` needs to
drop in behind `benchmarks/weather/` with zero changes to the SQL or demo
scripts.

## 1. 1-to-1 interface mapping

| `benchmarks/weather/_wx_hosts.py` | `datafusion-accelerated` target (`docs/design.md`) | Notes |
|---|---|---|
| `AcceleratedHost(backend=..., strict=...)` | `SessionContext(SessionConfig().with_extension(AcceleratedConfig(strict=...))).with_extensions(Accelerator(), Cuda())` | §5.1; `strict` turns kernel declines into errors (R8). |
| `TableHandle(name, dataset, version, tier)` | `TableHandle` + `TableStore` in `RuntimeEnv` | §5.2; 5 mutable state handles (`state_col`, `state_mass`, `state_u`, `state_v`, `state_w`) + 11 read-only pinned static handles (`base_*`, `vert_*`, `ac_inv`, `lbc_*`). |
| `host.register_kernel("wrf.rk3_step", factory)` | `@runtime.kernel("wrf.rk3_step", prepare=..., assumes=["complete", "no_nulls"])` | §5.7; binds a Python/CUDA kernel (here WOOF's `dycore.step`) to a labelled step. |
| `host.compile_step(label, state_names=..., sql_fallback=...)` | `Program(ctx, STEPS, state=..., outputs=...).lower().compile()` | §5.4; compiles once, runs N steps without replanning (R3), publishes all 5 state handles atomically (R5). |
| `compiled.run(n_steps=N, check=True)` | `compiled.run()` with `SET accelerated.checking.sample = ...` | R1 / R8; runs DataFusion SQL beside the bound kernel and reports error diagnostics. |
| `host.explain()` | `compiled.explain()` + `EXPLAIN ANALYZE` | R8 / R10; prints schedule, declines, host↔device transfer bytes, and VRAM usage. |

## 2. Requirements & learnings from this NWP workload

### 2.1 Multi-table atomic state on staggered grids (validates R5 & D21)
WRF-ARW uses an Arakawa C-grid with five distinct coordinate shapes:
- `state_col (ny, nx)`
- `state_mass (nz, ny, nx)` (4 variables: `thp, qv, qc, qr`)
- `state_u (nz, ny, nx+1)`
- `state_v (nz, ny+1, nx)`
- `state_w (nz+1, ny, nx)` (2 variables: `w, php`)

Every forecast step updates all five together, while 11 static tables
(`base_col`, `base_mass`, `base_w`, `vert_mass`, `vert_w`, `vert_omega`,
`ac_inv`, `lbc_*`) stay pinned and immutable across the whole run.
`datafusion-accelerated`'s multi-table `Program` state and atomic publish
fit this cleanly; make sure Python `Program` allows mixed-dimensionality
state tables (2D + 3D staggered) in one atomic publish and marks read-only
tables as pinned on device across runs.

### 2.2 Stateful external GPU kernels (`prepare` + resident scratch + DLPack/CuPy borrow)
`WoofStepKernel` allocates a single persistent `woof.core.state.DomainState`
on GPU in `prepare()` and advances it in place across `N` steps without
allocating or copying between steps. For `datafusion-accelerated` §5.7:
- **Zero-copy CuPy / DLPack interop in Python `KernelArgs`**: let a bound
  Python kernel borrow resident device buffers via `__cuda_array_interface__`
  or `__dlpack__` on the runtime's CUDA stream, and let `prepare(signature)`
  allocate/register persistent kernel workspace inside the runtime's device
  `MemoryPool` (so `explain()` and OOM checks see WOOF's scratch VRAM too!).
- **Multi-step residency**: running 60–360 forecast steps (1–6 hours of
  3 km weather) must keep all 5 state handles in device memory and trigger
  `CopyExec` (device → host) *only* on history output intervals (e.g. every
  15 or 60 forecast minutes).

### 2.3 Checking mode tolerance for FP32 physics kernels vs FP64 SQL
Production NWP GPU kernels (like WOOF-ArWen) compute in **float32** to fit
regional domains on 12–16 GB cards (e.g., Google Colab T4), whereas
DataFusion SQL evaluates in **float64** (and may differ slightly in
sub-operator details such as 3rd-order vs 5th-order advection or exact WRF
limiter branches).
- Recommendation: expose configurable tolerance / custom comparator hooks
  in `accelerated.checking` (in addition to §6.3's strict float-sum bound
  for `einfold`-proved nodes), clearly distinguishing **proved** nodes
  (`einfold` folds/shifted folds, tight bound) from **hand-bound physics
  kernels** (tested by RMSE/physical tolerance, matching §5.7's note that
  "hand-written kernels are tested, not proved").

### 2.4 Pure-SQL GPU acceleration via `einfold` (beyond hand-bound WOOF)
Two core WRF-ARW numerical operators in `wrf_sql.py` were intentionally
written as pure relational contractions:
1. **Exact discrete vertical mass flux $\Omega$**: `JOIN vert_omega` +
   `SUM(weight * div) GROUP BY kw, j, i`
2. **Vertically implicit Crank–Nicolson acoustic solve**: `JOIN ac_inv` +
   `SUM(inv * rhs) GROUP BY kw, j, i`
3. **3rd-order upwind advection & 3D Laplacian diffusion**: shifted
   integer-coordinate joins (same pattern as `04_samudra.py` and
   `einfold#155` shifted folds).

Once `datafusion-accelerated` M2 + `datafusion-accelerated-einfold` land
B-0/B-1 for folds and shifted folds, **the pure SQL forecast itself** (not
just the hand-bound WOOF kernel!) can run directly on GPU/TPU via
`ArrayBackend` (JAX/XLA on Colab T4 & TPU, CuPy/Triton on CUDA, MLX on
Apple Silicon), giving an accelerator-agnostic pure-SQL path alongside the
WOOF CUDA path!

### 2.5 Plan size & shared CTEs for multi-step `ddx` 4D-Var
In `01_wrf_forecast.py`, materializing each physical stage into a session
table keeps DataFusion's execution time **~8× faster than DuckDB** on a
4×4×4 grid (2.5 s vs 21.5 s for 2 full RK3 steps). In
`02_4dvar_assimilation.py`, `ddx` differentiates a single-query view
(`forecast_next`) cleanly, but unrolling multiple RK3 steps inside one SQL
view hits DataFusion's CTE-inlining growth.
- `datafusion-accelerated-ddx` (M0/M1 + `ddx#168` shared CTE splitting +
  M3 save points / checkpointing) will unlock **multi-hour 4D-Var windows**
  in SQL directly on modest GPUs by checkpointing state handles between
  forecast steps!

## 3. Suggested integration sequence

1. **M0 Python bindings**: expose `Program`, `TableHandle`, and
   `Accelerator` via `SessionContext.with_extensions(...)`; swap
   `AcceleratedHost`'s CPU fallback path in `_wx_hosts.py` onto it (zero
   changes to `wrf_sql.py` or `01_wrf_forecast.py`).
2. **M1/M2 + CUDA integration**: expose Python `@runtime.kernel(label)`
   with `prepare` + DLPack/CuPy buffer borrowing; re-register
   `WoofStepKernel` directly on `datafusion_accelerated.Accelerator` and
   retire `_wx_hosts.py`'s prototype `CompiledStep`.
3. **M2 + `einfold` B-0/B-1**: benchmark the un-bound pure-SQL WRF-ARW
   path on T4 GPU and TPU through `datafusion-accelerated-einfold`, using
   `01_wrf_forecast.py` and `02_4dvar_assimilation.py` as NWP acceptance
   fixtures alongside nanoGPT and Samudra.
