# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "xarray-sql[ml,duckdb]",
#   "ddxdb[duckdb]>=0.4.6,<0.5",
#   "einfold[datafusion]>=0.1.0rc2,<0.2",
#   "dynamical-catalog",
# ]
#
# [tool.uv.sources]
# xarray-sql = { path = "../../", editable = true }
# ///
"""Demo 1: 3D nonhydrostatic WRF-ARW weather forecast in SQL, GPU-accelerated via WOOF.

Runs a 3D compressible nonhydrostatic atmospheric forecast modeled on
WRF-ARW (Skamarock et al., ARW Technical Note §2–3) and Recast WOOF-ArWen
(https://github.com/recastsystems/woof) as pure SQL over xarray Datasets
registered via xarray-sql.

Initialization supports both:
* **Cloud-native real weather via dynamical.org** (https://dynamical.org):
  ``--init hrrr`` (3 km CONUS, 50 native WRF model levels from
  ``noaa-hrrr-analysis-virtual``) and ``--init gfs`` (0.25° global
  ``noaa-gfs-analysis-virtual``), reading only the requested bounding box.
* **Deterministic idealized WRF-ARW cases** (zero network, fast CI):
  ``--init bubble`` (rising warm thermal bubble, dry or moist Kessler
  warm-rain) and ``--init baroclinic`` (mid-latitude jet with Coriolis).

The exact same SQL runs across ``datafusion``, ``einfold``, and ``duckdb``
and is cross-checked between engines. The device-agnostic ``accelerated``
host (modeled on DataFusion Accelerated,
https://github.com/xqlsystems/datafusion-accelerated) binds Recast WOOF's
CUDA WRF-ARW dycore to the ``wrf.rk3_step`` label on NVIDIA GPUs (such as
a 16 GB Google Colab T4 or 11 GB GTX 1080 Ti) while keeping state resident
in VRAM between steps, and cleanly falls back to DataFusion SQL on CPU.

Run ``uv run benchmarks/weather/01_wrf_forecast.py --help`` for options.
"""

from __future__ import annotations

import pathlib

import numpy as np
import xarray as xr
from _woof_kernel import woof_kernel_factory
from _wx_bench import Report, assert_close, cli, hosts
from _wx_hosts import AcceleratedHost
from _wx_init import (
    STATE_TABLES,
    WrfTables,
    init_baroclinic_jet,
    init_from_dynamical,
    init_warm_bubble,
    to_cf_dataset,
)
from wrf_sql import run_sql_rk3_step


def build_initial_state(args) -> tuple[WrfTables, xr.Dataset | None]:
    """Initialize WRF-ARW tables from an idealized case or dynamical.org."""
    if args.init == "bubble":
        dt = 4.0 if args.dt is None else args.dt
        return (
            init_warm_bubble(
                nz=args.nz,
                ny=args.ny,
                nx=args.nx,
                dx=args.dx or 1000.0,
                dy=args.dy or 1000.0,
                dt=dt,
                ns=args.ns,
                physics=args.physics,
            ),
            None,
        )
    if args.init == "baroclinic":
        dt = 60.0 if args.dt is None else args.dt
        return (
            init_baroclinic_jet(
                nz=args.nz,
                ny=args.ny,
                nx=args.nx,
                dx=args.dx or 25_000.0,
                dy=args.dy or 25_000.0,
                dt=dt,
                ns=args.ns,
                physics=args.physics,
            ),
            None,
        )
    return init_from_dynamical(
        args.init,
        lat=args.lat,
        lon=args.lon,
        nz=args.nz,
        ny=args.ny,
        nx=args.nx,
        dt=args.dt,
        ns=args.ns,
        physics=args.physics,
        init_time=args.init_time,
        lead_hours=args.lead_hours,
    )


def _diagnostics(state: dict, tables: WrfTables) -> dict[str, float]:
    thp = state["state_mass"]["thp"].values
    w = state["state_w"]["w"].values
    mup = state["state_col"]["mup"].values
    qc = state["state_mass"]["qc"].values
    qr = state["state_mass"]["qr"].values
    return {
        "max_thp_K": round(float(np.max(thp)), 4),
        "max_w_ms": round(float(np.max(w)), 4),
        "mean_mup_Pa": round(float(np.mean(mup)), 4),
        "max_qc_gkg": round(float(np.max(qc) * 1e3), 4),
        "max_qr_gkg": round(float(np.max(qr) * 1e3), 4),
    }


def main() -> None:
    parser = cli(__doc__.splitlines()[0])
    parser.add_argument(
        "--init",
        default="bubble",
        choices=["bubble", "baroclinic", "hrrr", "gfs"],
        help="initial condition source: idealized or dynamical.org (default: bubble)",
    )
    parser.add_argument(
        "--physics",
        default="dry",
        choices=["dry", "kessler"],
        help="physics suite: dry dynamics or Kessler warm-rain microphysics",
    )
    parser.add_argument(
        "--nz", type=int, default=6, help="vertical mass levels"
    )
    parser.add_argument("--ny", type=int, default=6, help="south-north cells")
    parser.add_argument("--nx", type=int, default=6, help="west-east cells")
    parser.add_argument(
        "--dx", type=float, default=None, help="west-east spacing [m]"
    )
    parser.add_argument(
        "--dy", type=float, default=None, help="south-north spacing [m]"
    )
    parser.add_argument(
        "--dt", type=float, default=None, help="RK3 big timestep [s]"
    )
    parser.add_argument(
        "--ns", type=int, default=4, help="acoustic substeps per stage 3"
    )
    parser.add_argument(
        "--steps", type=int, default=2, help="RK3 forecast steps"
    )
    parser.add_argument(
        "--lat", type=float, default=35.3, help="center lat for hrrr/gfs"
    )
    parser.add_argument(
        "--lon", type=float, default=-97.5, help="center lon for hrrr/gfs"
    )
    parser.add_argument(
        "--init-time", default=None, help="ISO timestamp for hrrr/gfs"
    )
    parser.add_argument(
        "--lead-hours", type=int, default=1, help="verification lead [h]"
    )
    parser.add_argument(
        "--out-zarr",
        default=None,
        help="optional path to write the final CF-style forecast xr.Dataset as Zarr",
    )
    parser.add_argument(
        "--formulation",
        default="auto",
        choices=["auto", "variational", "explicit"],
        help=(
            "SQL force formulation: 'variational' derives buoyancy/PGF and "
            "Laplacian diffusion via ddx grad() of physical energy functionals; "
            "'explicit' expands them in plain SQL; 'auto' uses variational "
            "when ddx is installed (default: auto)"
        ),
    )
    args = parser.parse_args()
    variational_opt: bool | None = (
        None
        if args.formulation == "auto"
        else (args.formulation == "variational")
    )

    tables, verify_ds = build_initial_state(args)
    cfg = tables.config
    grid_label = f"{cfg.nz}x{cfg.ny}x{cfg.nx}"
    src = tables.metadata.get("source", args.init)
    print(
        f"  WRF-ARW SQL forecast: source={src}, grid={grid_label}, "
        f"dx={cfg.dx:.0f}m, dt={cfg.dt:.1f}s (ns={cfg.ns}), "
        f"physics={cfg.physics}, steps={args.steps}"
    )
    if tables.metadata.get("init_time"):
        print(
            f"  init_time={tables.metadata['init_time']} "
            f"center=({tables.metadata['lat_center']:.2f}N, "
            f"{tables.metadata['lon_center']:.2f}E)"
        )

    report = Report("wrf_forecast", args.reps)
    reference_sql_state: dict | None = None
    last_state: dict | None = None

    for host in hosts(args.hosts, backend=args.backend, strict=args.strict):
        tables.load_into(host)

        if isinstance(host, AcceleratedHost):
            host.register_kernel("wrf.rk3_step", woof_kernel_factory(cfg))
            compiled = host.compile_step(
                "wrf.rk3_step",
                state_names=STATE_TABLES,
                sql_fallback=lambda ref_host: run_sql_rk3_step(
                    ref_host, cfg, variational=variational_opt
                ),
            )
            state = report.time(
                f"forecast ({args.steps} steps)",
                host,
                grid_label,
                compiled.run,
                args.steps,
                check=args.check_accelerated,
            )
            # If accelerated fell back to DataFusion SQL, verify exact match
            # against the SQL reference; if it ran WOOF CUDA, verify finiteness
            # and physical sanity (WOOF uses FP32 + exact WRF stencil order).
            entry = host.metrics.schedule["wrf.rk3_step"]
            for tbl_name, ds in state.items():
                for var, da in ds.data_vars.items():
                    assert np.isfinite(da.values).all(), (
                        f"non-finite {tbl_name}.{var} on {host.summary()}"
                    )
            if (
                entry.implementation.startswith("fallback")
                and reference_sql_state is not None
            ):
                err = max(
                    assert_close(
                        f"{t}.{v}",
                        state[t][v].values,
                        reference_sql_state[t][v].values,
                        rtol=1e-9,
                        atol=1e-9,
                    )
                    for t in STATE_TABLES
                    for v in state[t].data_vars
                )
                report.check(err)
            else:
                report.check_note(entry.check_summary or "finite (WOOF FP32)")
            diag = _diagnostics(state, tables)
            report.note("max_w", diag["max_w_ms"])
            report.note("max_thp", diag["max_thp_K"])
            print("\n" + host.explain() + "\n", flush=True)
            last_state = state
            continue

        def _run_sql_steps(h=host):
            st = None
            for _ in range(args.steps):
                st = run_sql_rk3_step(h, cfg, variational=variational_opt)
            return st

        state = report.time(
            f"forecast ({args.steps} steps)", host, grid_label, _run_sql_steps
        )
        for tbl_name, ds in state.items():
            for var, da in ds.data_vars.items():
                assert np.isfinite(da.values).all(), (
                    f"non-finite {tbl_name}.{var} on {host.name}"
                )
        if reference_sql_state is None:
            reference_sql_state = state
            report.check(0.0)
        else:
            err = max(
                assert_close(
                    f"{t}.{v} ({host.name} vs sql ref)",
                    state[t][v].values,
                    reference_sql_state[t][v].values,
                    rtol=1e-9,
                    atol=1e-9,
                )
                for t in STATE_TABLES
                for v in state[t].data_vars
            )
            report.check(err)
        diag = _diagnostics(state, tables)
        report.note("max_w", diag["max_w_ms"])
        report.note("max_thp", diag["max_thp_K"])
        last_state = state

    if last_state is not None:
        cf_ds = to_cf_dataset(
            last_state, tables, forecast_seconds=args.steps * cfg.dt
        )
        if verify_ds is not None:
            rmse = float(
                np.sqrt(
                    np.mean(
                        (cf_ds["theta_pert"].values - verify_ds["thp"].values)
                        ** 2
                    )
                )
            )
            print(
                f"  verification vs dynamical.org ({verify_ds.attrs.get('valid_time', '')}): "
                f"theta_pert RMSE = {rmse:.3f} K"
            )
        if args.out_zarr:
            out = pathlib.Path(args.out_zarr)
            cf_ds.to_zarr(out, mode="w")
            print(f"  wrote forecast CF Dataset to {out}")

    report.finish(args.csv)


if __name__ == "__main__":
    main()
