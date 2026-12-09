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
"""Demo 2: Differentiable WRF-ARW forecast & 4D-Var data assimilation in SQL via ddx.

Computes exact adjoint sensitivities of a nonhydrostatic WRF-ARW forecast
step with respect to initial atmospheric state (``grad(loss, state_mass.thp)``
and ``grad(loss, state_col.mup)``) in plain SQL using ddx
(https://github.com/xqlsystems/ddx).

Because the vertically implicit Crank-Nicolson acoustic solve is expressed
as a column einsum (``JOIN ac_inv`` + ``SUM``) and advection/diffusion as
shifted coordinate joins, ddx differentiates straight through the
nonhydrostatic EOS, buoyancy forcing, implicit vertical velocity solver,
and 3D transport in a single SQL statement:

* **Sensitivity check (adjoint oracle)**: checks every grid cell's
  ``grad(loss, thp)`` computed by ddx against central finite differences of
  the exact same SQL query on DataFusion, EinFold, and DuckDB.
* **4D-Var data assimilation in SQL**: perturbs the initial potential
  temperature field ``thp`` away from the truth (or initializes from
  ``dynamical.org`` HRRR/GFS) and runs gradient-descent assimilation steps
  in SQL to reduce the forecast misfit against target observations.

Run ``uv run benchmarks/weather/02_4dvar_assimilation.py --help`` for options.
"""

from __future__ import annotations

import numpy as np
import xarray as xr
from _wx_bench import Report, assert_close, cli, hosts
from _wx_init import init_from_dynamical, init_warm_bubble
from wrf_sql import sql_differentiable_step_view

import xarray_sql as xql

# 4D-Var observation misfit: mean squared error of forecast (thp, w_mid)
# against target observations table ``obs(k, j, i, thp_obs, w_obs)``.
LOSS_CTE = """
loss AS (
  SELECT
    AVG(
      power(f.thp - o.thp_obs, 2)
      + 0.25 * power(f.w_mid - o.w_obs, 2)
    ) AS l
  FROM forecast_next f
  JOIN obs o ON f.k = o.k AND f.j = o.j AND f.i = o.i
)"""

LOSS_SQL = f"WITH {LOSS_CTE} SELECT l FROM loss"

GRAD_THP_SQL = f"""
WITH {LOSS_CTE}
SELECT k, j, i, grad(loss, thp) AS g
FROM state_mass
ORDER BY k, j, i
"""

ASSIMILATE_STEP_SQL = """
WITH {loss_cte}
SELECT
  k, j, i,
  thp - {lr} * grad(loss, thp) AS thp,
  qv, qc, qr
FROM state_mass
ORDER BY k, j, i
"""


def _central_diff_grad_thp(
    host, base_mass: xr.Dataset, view_sql: str, eps: float = 1e-5
) -> np.ndarray:
    """Reference gradient d(loss)/d(thp) by central finite differences of the
    SQL query itself (checks ddx without duplicating the model in another language)."""
    thp0 = base_mass["thp"].values.copy()
    grad = np.zeros_like(thp0, dtype=np.float64)
    for idx in np.ndindex(thp0.shape):
        plus = thp0.copy()
        plus[idx] += eps
        host.load(
            "state_mass", base_mass.assign(thp=(base_mass["thp"].dims, plus))
        )
        host.execute(view_sql)
        l_plus = float(host.query(LOSS_SQL)["l"][0].as_py())

        minus = thp0.copy()
        minus[idx] -= eps
        host.load(
            "state_mass", base_mass.assign(thp=(base_mass["thp"].dims, minus))
        )
        host.execute(view_sql)
        l_minus = float(host.query(LOSS_SQL)["l"][0].as_py())

        grad[idx] = (l_plus - l_minus) / (2.0 * eps)
    # Restore original table
    host.load("state_mass", base_mass)
    host.execute(view_sql)
    return grad


def main() -> None:
    parser = cli(
        __doc__.splitlines()[0],
        default_hosts=["datafusion", "einfold", "duckdb"],
    )
    parser.add_argument(
        "--init",
        default="bubble",
        choices=["bubble", "hrrr", "gfs"],
        help="initial condition source (default: bubble)",
    )
    parser.add_argument("--nz", type=int, default=4, help="vertical levels")
    parser.add_argument("--ny", type=int, default=4, help="south-north cells")
    parser.add_argument("--nx", type=int, default=4, help="west-east cells")
    parser.add_argument(
        "--steps", type=int, default=3, help="4D-Var assimilation steps"
    )
    parser.add_argument(
        "--lr", type=float, default=10.0, help="4D-Var gradient step size"
    )
    parser.add_argument(
        "--lat", type=float, default=35.3, help="center lat for hrrr/gfs"
    )
    parser.add_argument(
        "--lon", type=float, default=-97.5, help="center lon for hrrr/gfs"
    )
    args = parser.parse_args()

    if args.init == "bubble":
        truth = init_warm_bubble(
            nz=args.nz,
            ny=args.ny,
            nx=args.nx,
            dx=1000.0,
            dy=1000.0,
            dt=4.0,
            ns=4,
        )
    else:
        truth, _ = init_from_dynamical(
            args.init,
            lat=args.lat,
            lon=args.lon,
            nz=args.nz,
            ny=args.ny,
            nx=args.nx,
            physics="dry",
        )
    cfg = truth.config
    grid_label = f"{cfg.nz}x{cfg.ny}x{cfg.nx}"
    view_sql = sql_differentiable_step_view(cfg)

    print(
        f"  4D-Var WRF-ARW assimilation in SQL via ddx: "
        f"source={truth.metadata.get('source', args.init)}, grid={grid_label}, "
        f"steps={args.steps}"
    )

    # Generate synthetic forecast observations from the true initial state
    # using a clean DataFusion session, then create a biased background guess
    # (0.6x the true warm anomaly + small noise) for 4D-Var to assimilate.
    oracle_host = hosts(["datafusion"])[0]
    truth.load_into(oracle_host)
    oracle_host.execute(view_sql)
    obs_rows = oracle_host.query(
        "SELECT k, j, i, thp AS thp_obs, w_mid AS w_obs "
        "FROM forecast_next ORDER BY k, j, i"
    )
    obs_ds = xql.to_dataset(obs_rows, dims=["k", "j", "i"])

    rng = np.random.default_rng(0)
    true_mass = truth.datasets["state_mass"]
    bg_thp = 0.6 * true_mass["thp"].values + rng.normal(
        0.0, 0.05, size=true_mass["thp"].shape
    )
    bg_mass = true_mass.assign(thp=(true_mass["thp"].dims, bg_thp))

    # Compute central finite-difference reference gradient on the background state.
    oracle_host.load("obs", obs_ds)
    oracle_host.load("state_mass", bg_mass)
    oracle_host.execute(view_sql)
    fd_grad = _central_diff_grad_thp(oracle_host, bg_mass, view_sql)

    report = Report("wrf_4dvar", args.reps)

    for host in hosts(args.hosts, backend=args.backend, strict=args.strict):
        truth.load_into(host)
        host.load("obs", obs_ds)
        host.load("state_mass", bg_mass)
        host.execute(view_sql)

        loss0 = report.time(
            "forward loss", host, grid_label, host.query, LOSS_SQL
        )
        l0_val = float(loss0["l"][0].as_py())
        report.note("loss", round(l0_val, 6))
        report.check(0.0)

        if not host.differentiates:
            report.skip(
                "adjoint grad(loss, thp)", host, grid_label, "no ddx backend"
            )
            continue

        grad_rows = report.attempt(
            "adjoint grad(loss, thp)",
            host,
            grid_label,
            host.query,
            GRAD_THP_SQL,
        )
        if grad_rows is None:
            continue
        got_grad = xql.to_dataset(grad_rows, dims=["k", "j", "i"])["g"].values
        err = assert_close(
            f"grad(loss, thp) on {host.name}",
            got_grad,
            fd_grad,
            rtol=1e-5,
            atol=1e-6,
        )
        report.check(err)

        # Run 4D-Var gradient-descent assimilation steps directly in SQL!
        prev_loss = l0_val
        for step in range(args.steps):
            step_sql = ASSIMILATE_STEP_SQL.format(loss_cte=LOSS_CTE, lr=args.lr)
            updated = report.attempt(
                f"4dvar step {step}", host, grid_label, host.query, step_sql
            )
            if updated is None:
                break
            next_mass = xql.to_dataset(updated, dims=["k", "j", "i"])
            host.load("state_mass", next_mass)
            host.execute(view_sql)
            cur_loss = float(host.query(LOSS_SQL)["l"][0].as_py())
            assert cur_loss <= prev_loss + 1e-12, (
                f"4D-Var loss did not decrease on {host.name}: {prev_loss} -> {cur_loss}"
            )
            report.note("loss", round(cur_loss, 6))
            report.check(0.0)
            prev_loss = cur_loss

    report.finish(args.csv)


if __name__ == "__main__":
    main()
