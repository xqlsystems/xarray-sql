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
  `grad()`, `vjp()`, and `jvp()` — used **both inside the forward WRF-ARW
  forecast itself** (deriving vertical buoyancy/PGF from total internal +
  potential energy, horizontal C-grid PGF from pressure-volume work, and
  Laplacian diffusion from Dirichlet energy) **and** for 4D-Var adjoint
  sensitivity and initial-condition assimilation.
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

## WRF-ARW mapped to variational SQL

| WRF-ARW / WOOF-ArWen component | In SQL ([`wrf_sql.py`](wrf_sql.py)) |
|---|---|
| Arakawa C-grid staggering | Five tables: `state_col (j, i)`, `state_mass (k, j, i)`, `state_u (k, j, iu)`, `state_v (k, jv, i)`, `state_w (kw, j, i)` |
| Hydrostatic base state & canonical EOS | Exact discrete balance in [`_wx_init.py`](_wx_init.py); single `sql_eos_cte` shared by forward diagnosis, energies, microphysics, and 4D-Var |
| Vertical buoyancy & nonhydrostatic PGF | `vw.rdn * grad(wrf_energy, sw.php)` via `ddx` from total internal + gravitational potential energy $E = \sum \mu (-\Delta\eta)(c_v T + \phi)$ (vanishes identically at hydrostatic equilibrium) |
| Horizontal C-grid pressure gradient | `grad(wrf_pwork, u)` and `grad(wrf_pwork, v)` via `ddx` from pressure-volume work $\mathcal{W}_p = \sum p' \nabla_h \cdot \mathbf{v}$ (guarantees $\langle u, G p \rangle = -\langle D u, p \rangle$) |
| Horizontal Laplacian eddy diffusion | `-kh * grad(wrf_dirichlet, thp)` via `ddx` from discrete Dirichlet roughness energy $\frac{1}{2}\sum |\nabla_h \theta'|^2$ |
| Exact discrete continuity ($\Omega$) | Column contraction `JOIN vert_omega` + `SUM(weight * div) GROUP BY kw, j, i` (`einfold` fold; $\Omega_0 = \Omega_{nz} = 0$ identically) |
| 3rd-order upwind flux advection | Shifted integer-coordinate joins (`i-2..i+2`) with Wicker–Skamarock (2002) finite-volume weights |
| Split-explicit acoustic substeps | Forward–backward `u''/v''` → `mu''/Omega''/theta''` → vertically implicit Crank–Nicolson `w''/phi''` via precomputed column inverse `JOIN ac_inv` + `SUM` |
| Kessler warm-rain microphysics | Column SQL expressions for Tetens saturation adjustment, latent heat release, autoconversion, accretion, and rain fallout |
| Lateral boundary conditions | Davies Newtonian relaxation `(1 - relax) * q + relax * q_lbc` in outer rim |
| Adjoint sensitivity / 4D-Var | Single-statement `grad(loss, thp)` via `ddx` through the unified `wrf_stage1` view (built on the same `sql_eos_cte` and `ac_inv` solve) |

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

Measured on an Intel Core i7-8700 (6 cores, 12 threads) + NVIDIA GeForce
GTX 1080 Ti (11 GB VRAM) with DataFusion 55.0.0, EinFold 0.2.0, DuckDB 1.5.6,
ddxdb 0.4.12, CuPy 14.2.0, and Recast WOOF 1.2.2:

- **Variational `ddx` `grad()` reproduces WRF-ARW forces to machine precision**
  across DataFusion, EinFold, and DuckDB:
  - Vertical buoyancy + PGF from total energy (`vw.rdn * grad(wrf_energy, sw.php)`):
    `2.9e-10` vs manual WRF formula; vanishes (`< 1e-9`) at hydrostatic equilibrium.
  - Horizontal C-grid PGF from pressure-volume work (`grad(wrf_pwork, u/v)`):
    `5.55e-17` on both periodic and open regional boundaries.
  - Horizontal Laplacian diffusion from Dirichlet energy (`-kh * grad(wrf_dirichlet, thp)`):
    `2.17e-19`.
  - Full 3D RK3 step with `--formulation variational` matches `--formulation explicit`
    to `< 1e-8` across all five C-grid tables.
- **Exact hydrostatic invariance & cross-engine agreement**: an unperturbed
  resting atmosphere stays at rest to `< 1e-11`, and DataFusion, EinFold, and
  DuckDB agree to `0.0e+00` relative error on both dry dynamics and Kessler
  warm-rain microphysics.
- **Live GPU acceleration via Recast WOOF on GTX 1080 Ti (11 GB VRAM)** with
  all 19 state/static tables kept resident in VRAM across the entire rollout:

| Benchmark | Source | Grid | Steps (horizon) | Wall time (warm/step) | Peak VRAM | Diagnostics / check |
|---|---|---|---:|---:|---:|---|
| Warm bubble (dry) | Idealized | `8×8×8` | 5 (50 s) | 0.106 s kernel (`21 ms/step`) | 0.01 MB | `thp RMSE = 0.014 K` vs SQL |
| Warm bubble (Kessler) | Idealized | `8×8×8` | 5 (50 s) | — (`5.50 s` cold NVRTC) | 0.02 MB | `thp RMSE = 0.069 K` vs SQL |
| Convective plume (Kessler) | Idealized | `24×64×64` | 60 (5 min) | 1.628 s (`24 ms/step`) | 3.21 MB (0.03%) | `max_w = 31.88 m/s`, `max_thp = 16.40 K` |
| Live San Francisco (Kessler) | `dynamical.org` GFS 0.25° | `12×48×48` | 60 (1 h) | 4.073 s (`13 ms/step` warm) | 0.92 MB (0.01%) | Real terrain + Coriolis, `max_w = 1.11 m/s` |
| Live Norman, OK (Kessler) | `dynamical.org` HRRR 3 km | `8×64×64` | 60 (15 min) | 1.786 s (`26 ms/step`) | 1.10 MB (0.01%) | Real terrain + Coriolis, `max_w = 1.78 m/s` |

- **4D-Var adjoint sensitivity via `ddx` matches finite differences to
  `7.6e-12` across all three SQL engines** (`3×3×3`, unified `wrf_stage1`
  view through canonical EOS + implicit `ac_inv` solve + 3D transport;
  also verified on live `dynamical.org` GFS to `1.6e-10`):

| Host | Forward loss | Adjoint `grad(loss, thp)` | 4D-Var step | Error vs finite diff |
|---|---:|---:|---:|---:|
| `datafusion` | 0.053 s | 0.213 s | 0.172 s | `7.6e-12` |
| `einfold` | 0.088 s | 0.396 s | 0.339 s | `7.6e-12` |
| `duckdb` | 0.075 s | 0.427 s | 0.296 s | `7.6e-12` |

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
