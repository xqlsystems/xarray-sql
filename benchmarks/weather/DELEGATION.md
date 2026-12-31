# Delegation spec: running pure-SQL weather forecasting on GPUs with `datafusion-accelerated`

*From:* `xarray-sql` weather demo (`benchmarks/weather/`)
*To:* `datafusion-accelerated` agent (`xqlsystems/datafusion-accelerated`)

## Goal

Run the **pure variational SQL WRF-ARW forecast and 4D-Var assimilation** in `benchmarks/weather/wrf_sql.py` and `benchmarks/weather/wrf_sql_colab.ipynb` directly on a modest GPU (starting with a 16 GB Google Colab T4 or 11 GB GTX 1080 Ti) using `datafusion-accelerated` + `einfold` + `ddx`, with zero changes to the SQL queries and no dependency on an external weather model for GPU execution.

Recast WOOF (`_woof_kernel.py`) remains supported as an optional hand-bound CUDA kernel and as the concrete speed and accuracy benchmark (`13 to 26 ms/step` on `24x64x64` and live `dynamical.org` HRRR/GFS grids, `< 3.5 MB` VRAM on a GTX 1080 Ti).

## Why this workload is a clean target

On an `8x32x32` San Francisco Bay Area grid (8,192 cells), a full 3D nonhydrostatic RK3 + Kessler step in CPU DataFusion currently takes `2.6 s/step`. Almost all of that time is per-query planning and Python Arrow round-trips across ~25 small queries per RK3 step, not arithmetic. Every SQL query in `wrf_sql.py` and `wrf_sql_colab.ipynb` falls into four compact relational operator families.

## 1. Operator families to lower on device (`ArrayBackend`)

To run the pure-SQL forecast on GPU (via JAX/XLA or CuPy as `ArrayBackend` on a T4), `datafusion-accelerated` needs device lowering for four patterns:

| # | Operator family | Where it appears in `wrf_sql.py` / `wrf_sql_colab.ipynb` | Target array lowering |
|---|---|---|---|
| 1 | **Elementwise projections & same-key equi-joins** | `sql_diagnose_eos`, `sql_acoustic_p_inc`, `sql_kessler_microphysics`, Davies LBC relaxation, state folds (`+ - * /`, `power`, `exp`, `CASE WHEN`, `GREATEST`, `LEAST`) | Fused elementwise GPU kernels |
| 2 | **Batched 1D column contractions** (`SUM(w * x) GROUP BY ...`) | Vertical mass flux `Omega` (`JOIN vert_omega`), vertically implicit Crank-Nicolson `w` solve (`JOIN ac_inv`), column mass tendency `rmu` (`SUM(dnw * div)`) | `einfold` folds -> `einsum` / batched `matmul` |
| 3 | **Shifted integer-coordinate stencil equi-joins** | 1D neighbor tables (`shift_i`, `shift_j`, `shift_k`) and shifted face joins (`i+1`, `j+1`, `k+1`, clamped `±1, ±2`) for 3rd-order upwind advection, flux divergence, and C-grid averages | `einfold` shifted folds -> array slicing / `roll` / pad |
| 4 | **`ddx`-rewritten variational force & 4D-Var plans** | Forward forces (`vw.rdn * grad(wrf_energy, sw.php)`, `grad(wrf_pwork, u/v)`, `-kh * grad(wrf_dirichlet, thp)`) and 4D-Var `grad(loss, thp)` through `wrf_stage1` | Execute `ddx` rewritten forward/backward steps on device without copying temp tables (`__ddx_*`) to host |

## 2. Runtime & API requirements

### 2.1 Mixed-dimension Xarray schema residency (validates R3, R4, R5, D21)
`wrf_sql_colab.ipynb` registers the entire Arakawa C-grid as two mixed-dimension Xarray Datasets via `xarray-sql` schema registration:

- **Mutable prognostic schema `state`** (updated atomically every RK3 stage):
  - `state.col (j, i)`: `mup`
  - `state.mass (k, j, i)`: `thp, qv, qc, qr`
  - `state.u (k, j, iu)`: `u` (length `nx + 1`)
  - `state.v (k, jv, i)`: `v` (length `ny + 1`)
  - `state.w (kw, j, i)`: `w, php` (length `nz + 1`)
- **Pinned read-only schema `grid`** (immutable across all forecast steps):
  - `grid.col`, `grid.mass`, `grid.u`, `grid.v`, `grid.w`, `grid.vert_mass`, `grid.vert_w`, `grid.vert_omega`, `grid.ac_inv`, `grid.shift_i`, `grid.shift_j`

Requirements for Python `Program`:
1. Accept schema-qualified table names (`state.mass`, `grid.ac_inv`) in `Program(ctx, steps, state=..., outputs=...)`.
2. Keep all mutable `state.*` handles and read-only `grid.*` handles resident in device VRAM across `N` forecast steps, compiling the step plan once and copying device -> host only when history output is requested.
3. Publish updates to all five staggered `state.*` tables atomically per step.

### 2.2 Device-resident `ddx` execution & composable AD
1. **No host round-trip for `ddx` intermediates**: `wrf_sql.py` calls `grad(wrf_energy, php)`, `grad(wrf_pwork, u/v)`, and `grad(wrf_dirichlet, thp)` inside every RK3 stage. Today `ddxdb.rewrite()` registers temporary tables (`__ddx_*_grad_*`) on the CPU context. Keeping those intermediates on device inside `Program` removes the host barrier on every RK3 stage.
2. **Composable 2nd-order AD / `grad()` inside views**: Today `ddxdb` rejects `grad()` inside `CREATE VIEW` and materializes temp tables on rewrite, so `wrf_stage1` cannot yet embed `grad(wrf_energy, php)` and be differentiated a second time for 4D-Var. Exposing `ddx_ad`'s composable Substrait program chaining (`grad_plan` lowered directly without eager host materialization) will unify the variational forward view and 4D-Var into one plan.
3. **Checkpointing (M3 save points)**: Unrolling multiple RK3 steps inside one SQL view hits DataFusion CTE inlining growth. Device-resident save points between steps will enable multi-hour 4D-Var windows and online training of hybrid physics-ML subgrid closures directly in SQL.

### 2.3 Optional hand-bound GPU kernels (`@runtime.kernel`)
For hand-tuned external CUDA kernels like Recast WOOF (`_woof_kernel.py`):

| Prototype in `_wx_hosts.py` | Target in `datafusion-accelerated` (`docs/design.md`) |
|---|---|
| `AcceleratedHost(backend=..., strict=...)` | `SessionContext(SessionConfig().with_extension(AcceleratedConfig(strict=...))).with_extensions(Accelerator(), Cuda())` |
| `TableHandle(name, dataset, version, tier)` | `TableHandle` + `TableStore` in `RuntimeEnv` |
| `host.register_kernel("wrf.rk3_step", factory)` | `@runtime.kernel("wrf.rk3_step", prepare=..., assumes=["complete", "no_nulls"])` |
| `host.compile_step(label, state_names=..., sql_fallback=...)` | `Program(ctx, steps, state=..., outputs=...).lower().compile()` |
| `compiled.run(n_steps=N, check=True)` | `compiled.run()` with configurable checking tolerance (distinguishing proved `einfold` nodes from FP32 physics kernels tested by RMSE) |
| `host.explain()` | `compiled.explain()` + `EXPLAIN ANALYZE` (schedule, declines, host<->device bytes, VRAM) |

Support zero-copy `__cuda_array_interface__` / `__dlpack__` borrowing in Python `KernelArgs` and account for persistent `prepare()` scratch buffers in the device `MemoryPool`.

## 3. Concrete SQL constraints learned from live testing

Keep these constraints in mind when lowering or testing SQL from `benchmarks/weather/`:

- **Avoid `LATERAL` joins**: DataFusion 55 rejects scalar outer references in physical planning, `datafusion-substrait` / `einfold` reject `outer_ref`, and DuckDB decorrelates `LATERAL` by putting differentiated columns into `GROUP BY` keys (rejected by `ddx-ad`). All queries in `benchmarks/weather/` use flat CTEs and equi-joins.
- **Avoid unary minus inside `grad()` CTEs on DuckDB 1.4**: DuckDB 1.4's Substrait producer emits unary `-x` as 1-arg `subtract(x)`, which `ddx-ad` rejects. Write `0.0 - x` inside differentiated expressions.
- **1D neighbor lookup tables (`shift_i`, `shift_j`, `shift_k`)**: Used instead of `LEAST`/`GREATEST`/`%` in differentiable views so DataFusion, EinFold, and DuckDB all produce identical Substrait plans and exact `ddx` gradients (`7.6e-12` vs finite differences).

## 4. Acceptance criteria and milestones

### Milestone A: Pure-SQL residency & CPU `Program` (M0 Python bindings)
- Swap `_wx_hosts.py`'s CPU fallback path onto `datafusion_accelerated.Program` with zero changes to `wrf_sql.py` or `01_wrf_forecast.py`.
- `pytest tests/test_weather_demos.py -m "not integration"` passes with `< 1e-9` agreement against plain DataFusion.

### Milestone B: Pure-SQL WRF-ARW on Colab T4 GPU (`ArrayBackend` + `einfold` + `ddx`)
- Lower operator families 1 through 4 onto `ArrayBackend` (JAX/XLA or CuPy on CUDA 12 T4).
- **Correctness**: `01_wrf_forecast.py --init bubble --physics kessler --nz 8 --ny 8 --nx 8 --steps 5` running pure SQL on GPU matches CPU DataFusion to `< 1e-9` (FP64) or `< 1e-3` (FP32).
- **Throughput & residency**: `24x64x64`, 60 steps (Kessler) runs **pure SQL (no WOOF)** on a T4 GPU with zero per-step host<->device copies and `< 50 ms/step` warm (reference: WOOF CUDA runs at `24 ms/step`, `3.21 MB` VRAM on GTX 1080 Ti).
- **Notebook drop-in**: `benchmarks/weather/wrf_sql_colab.ipynb` runs on a Colab T4 GPU by enabling the `datafusion-accelerated` extension on `ctx`, with no edits to any SQL query.
- **4D-Var on GPU**: `02_4dvar_assimilation.py` runs `grad(loss, thp)` on device and matches central finite differences to `< 1e-8` (FP64) / `< 1e-4` (FP32).

### Milestone C: Optional hand-bound CUDA kernel integration
- Re-register `WoofStepKernel` directly via `@runtime.kernel("wrf.rk3_step")` with DLPack/CuPy buffer borrowing and retire `_wx_hosts.py`'s prototype `CompiledStep`.
