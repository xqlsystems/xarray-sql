# Numerical weather prediction in SQL

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xqlsystems/xarray-sql/blob/main/benchmarks/weather/wrf_sql_colab.ipynb)

This directory builds a 3D nonhydrostatic compressible atmospheric forecast
and a differentiable 4D-Var data assimilation loop in plain SQL over
[Xarray](https://xarray.dev/) Datasets registered through
[xarray-sql](../../README.md).

Three companion projects shape the design:

- [Recast WOOF](https://github.com/recastsystems/woof) (`WOOF-ArWen`), a
  GPU-native CUDA port of NCAR's Weather Research and Forecasting
  ([WRF-ARW](https://www.mmm.ucar.edu/models/wrf)) regional atmospheric
  model, supplies both the dynamical-core architecture and the bound CUDA
  GPU kernel for modest NVIDIA cards (such as a 16 GB Google Colab T4 or
  11 GB GTX 1080 Ti).
- [ddx](https://github.com/xqlsystems/ddx) differentiates SQL queries via
  `grad()`, `vjp()`, and `jvp()`, turning adjoint sensitivity and 4D-Var
  initial-condition assimilation into SQL statements over the forecast view.
- [DataFusion Accelerated](https://github.com/xqlsystems/datafusion-accelerated)
  defines the device-agnostic execution contract (`AcceleratedHost` in
  [`_wx_hosts.py`](_wx_hosts.py)): DataFusion SQL is the semantic specification
  and CPU fallback (R1, R6), state tables persist as versioned handles on
  the accelerator between steps (R3, R4, R5), and hardware integrations
  plug in without vendor lock-in in the core (R13). See
  [DELEGATION.md](DELEGATION.md) for the handoff to the
  `datafusion-accelerated` runtime.
- [dynamical.org](https://dynamical.org) provides first-class cloud-native
  weather initialization (`noaa-hrrr-analysis-virtual` on 3 km CONUS native
  WRF model levels and `noaa-gfs-analysis-virtual` on 0.25° global pressure
  levels), reading only the requested regional bounding box and cycle.

| # | Script | What it runs |
|---|---|---|
| 01 | [`01_wrf_forecast.py`](01_wrf_forecast.py) | 3D nonhydrostatic WRF-ARW forecast (Arakawa C-grid, Wicker–Skamarock RK3, 3rd-order upwind advection, vertically implicit Crank–Nicolson acoustic solve, optional Kessler warm-rain microphysics, Davies LBCs) initialized from `dynamical.org` HRRR/GFS or idealized benchmarks |
| 02 | [`02_4dvar_assimilation.py`](02_4dvar_assimilation.py) | Differentiable WRF-ARW forecast & 4D-Var data assimilation in SQL via `ddx` (`grad(loss, thp)`), verified against central finite differences |

## WRF-ARW mapped to SQL

| WRF-ARW / WOOF-ArWen component | In SQL ([`wrf_sql.py`](wrf_sql.py)) |
|---|---|
| Arakawa C-grid staggering | Five tables: `state_col (j, i)`, `state_mass (k, j, i)`, `state_u (k, j, iu)`, `state_v (k, jv, i)`, `state_w (kw, j, i)` |
| Hydrostatic base state & EOS | Exact discrete balance in [`_wx_init.py`](_wx_init.py) (resting atmosphere has zero tendency); perturbation pressure via `power()` + vertical shifted join |
| Exact discrete continuity ($\Omega$) | Column contraction `JOIN vert_omega` + `SUM(weight * div) GROUP BY kw, j, i` (`einfold` fold; $\Omega_0 = \Omega_{nz} = 0$ identically) |
| 3rd-order upwind flux advection | Shifted integer-coordinate joins (`i-2..i+2`) with Wicker–Skamarock (2002) finite-volume weights |
| Horizontal PG, Coriolis & diffusion | Staggered face differences with terrain metric, 4-point C-grid averages, and 3D Laplacian joins |
| Split-explicit acoustic substeps | Forward–backward `u''/v''` → `mu''/theta''` → vertically implicit Crank–Nicolson `w''/phi''` via precomputed column inverse `JOIN ac_inv` + `SUM` |
| Kessler warm-rain microphysics | Column SQL expressions for Tetens saturation adjustment, latent heat release, autoconversion, accretion, and rain fallout |
| Lateral boundary conditions | Davies Newtonian relaxation `(1 - relax) * q + relax * q_lbc` in outer rim |
| Adjoint sensitivity / 4D-Var | Single-statement `grad(loss, thp)` via `ddx` through EOS, implicit `ac_inv` solve, and 3D transport |

## Running

### Quick start (CPU, zero network)

```shell
# Dry rising warm thermal bubble across DataFusion, DuckDB, and AcceleratedHost
uv run benchmarks/weather/01_wrf_forecast.py --hosts datafusion duckdb accelerated \
    --nz 6 --ny 6 --nx 6 --steps 3

# Moist rising bubble with Kessler warm-rain microphysics
uv run benchmarks/weather/01_wrf_forecast.py --hosts datafusion duckdb \
    --physics kessler --nz 6 --ny 6 --nx 6 --steps 3

# 4D-Var adjoint sensitivity & data assimilation in SQL via ddx
uv run benchmarks/weather/02_4dvar_assimilation.py --hosts datafusion duckdb \
    --nz 4 --ny 4 --nx 4 --steps 3
```

### Cloud-native real weather from dynamical.org

```shell
# 3 km regional forecast over Norman, OK initialized from dynamical.org HRRR
# (reads only the requested regional cutout from the virtual Icechunk store)
uv run benchmarks/weather/01_wrf_forecast.py \
    --init hrrr --lat 35.3 --lon -97.5 --nz 8 --ny 16 --nx 16 \
    --physics kessler --steps 5 --hosts datafusion accelerated \
    --out-zarr /tmp/oklahoma_forecast.zarr

# Global-anywhere regional forecast from dynamical.org GFS 0.25°
uv run benchmarks/weather/01_wrf_forecast.py \
    --init gfs --lat 37.8 --lon -122.4 --nz 8 --ny 12 --nx 12 \
    --physics kessler --steps 4 --hosts datafusion accelerated
```

### GPU acceleration on a modest NVIDIA card (Google Colab T4 / GTX 1080 Ti)

Install Recast WOOF's CUDA 12 extra alongside `xarray-sql` and run the exact
same command with `--hosts accelerated --backend woof`:

```shell
pip install "xarray-sql[ml]" dynamical-catalog "recast-woof[gpu-cu12]"

# 3 km regional HRRR forecast running WOOF-ArWen CUDA kernels on a T4 GPU,
# keeping state resident in VRAM across all 60 steps (zero per-step copies):
python benchmarks/weather/01_wrf_forecast.py \
    --init hrrr --lat 35.3 --lon -97.5 --nz 24 --ny 64 --nx 64 \
    --physics kessler --steps 60 --hosts accelerated --backend woof --strict

# Optional checking mode: run DataFusion SQL beside WOOF on step 0 and report diff
python benchmarks/weather/01_wrf_forecast.py \
    --init bubble --nz 8 --ny 16 --nx 16 --steps 10 \
    --hosts accelerated --backend woof --check-accelerated
```

## Hosts

[`_wx_hosts.py`](_wx_hosts.py) exposes four hosts that accept the exact same SQL:

| Host | Forward forecast | Gradients (`ddx`) | Notes |
|---|---|---|---|
| `datafusion` | `xarray_sql.Context` | `ddx` | Semantic reference oracle (R1) |
| `einfold` | `xarray_sql.Context` + `einfold` | `ddx` | Rewrites `vert_omega` and `ac_inv` contractions |
| `duckdb` | DuckDB via `xql.register` | `ddx` (`ddxdb[duckdb]`) | Independent SQL engine cross-check |
| `accelerated` | `AcceleratedHost` + `WoofStepKernel` | `ddx` | Keeps state resident in GPU VRAM via WOOF CUDA; falls back to DataFusion on CPU unless `--strict` |

## Findings

Measured on an Intel Core i7-8700 (6 cores, 12 threads) with DataFusion
55.0.0, EinFold 0.2.0, DuckDB 1.5.6, and ddxdb 0.4.12:

- **Exact hydrostatic invariance**: an unperturbed resting atmosphere stays
  at rest to `< 1e-11` across all six prognostic fields after a full RK3
  split-explicit step.
- **Exact cross-engine agreement**: DataFusion, EinFold, and DuckDB agree
  to `0.0e+00` relative error on both dry dynamics and Kessler warm-rain
  microphysics (`4×4×4`, 2 full RK3 steps).
- **Stage materialization beats CTE inlining on DataFusion**: structuring
  the RK3 loop as modular stage tables (matching `datafusion-accelerated`'s
  `Program` model) makes DataFusion **8.5–12× faster than DuckDB** on the
  4×4×4 forecast (`2.52 s` vs `21.47 s` dry; `2.57 s` vs `30.80 s` Kessler).
- **4D-Var adjoint sensitivity via `ddx` matches finite differences to
  `7.6e-12` across all three engines** (`3×3×3`, single differentiable RK
  stage through nonhydrostatic EOS + implicit `ac_inv` solve + 3D
  transport):

| Host | Forward loss | Adjoint `grad(loss, thp)` | 4D-Var step | Error vs finite diff |
|---|---:|---:|---:|---:|
| `datafusion` | 0.053 s | 0.209 s | 0.170 s | `7.6e-12` |
| `einfold` | 0.090 s | 0.377 s | 0.342 s | `7.6e-12` |
| `duckdb` | 0.077 s | 0.434 s | 0.301 s | `7.6e-12` |

- **Pure equi-join neighbor tables (`shift_i`, `shift_j`, `shift_k`) unlock
  portable `ddx` differentiation on DuckDB**: DuckDB's Substrait producer
  emits `least_skip_null` and `%` for expression-based stencil clamping
  (which `ddx-ad` does not yet map back to SQL) and returned zero gradients
  through repeated `CASE WHEN` self-joins. Replacing stencil index
  expressions with 1D neighbor lookup tables (`shift_i`, `shift_j`,
  `shift_k`) turns every stencil into pure hash equi-joins that DataFusion,
  EinFold, and DuckDB all differentiate identically.
- **Vertically implicit acoustics fit relational engines naturally**:
  precomputing the per-column Crank–Nicolson inverse `ac_inv(dt_id, j, i, kw, kw2)`
  turns WRF's sequential Thomas tridiagonal solve into a pure batched
  einsum that runs portably on DataFusion and DuckDB and differentiates
  cleanly through `ddx`.

See [DELEGATION.md](DELEGATION.md) for the concrete design handoff to
`datafusion-accelerated`.
