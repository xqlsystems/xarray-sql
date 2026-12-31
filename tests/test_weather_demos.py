"""Tests for the WRF-ARW SQL weather forecast and 4D-Var demos in ``benchmarks/weather``.

Covers:
* Exact hydrostatic at-rest invariance (a resting atmosphere stays at rest);
* Cross-engine numerical agreement between DataFusion and DuckDB on dry and
  Kessler warm-rain WRF-ARW RK3 steps;
* ``AcceleratedHost`` schedule, resident handle versioning, CPU fallback,
  and strict-mode refusal when no GPU kernel is available;
* ``ddx`` adjoint sensitivity accuracy against central finite differences
  (when ``ddxdb`` is installed);
* End-to-end CLI smoke tests of ``01_wrf_forecast.py`` and
  ``02_4dvar_assimilation.py``;
* Integration test initializing directly from ``dynamical.org`` cloud stores
  (marked ``@pytest.mark.integration``).
"""

from __future__ import annotations

import pathlib
import subprocess
import sys

import numpy as np
import pytest

WEATHER_DIR = pathlib.Path(__file__).parent.parent / "benchmarks" / "weather"
if str(WEATHER_DIR) not in sys.path:
    sys.path.insert(0, str(WEATHER_DIR))

from _woof_kernel import woof_kernel_factory
from _wx_hosts import AcceleratedHost, DataFusion, DuckDB
from _wx_init import (
    STATE_TABLES,
    init_baroclinic_jet,
    init_from_dynamical,
    init_warm_bubble,
    to_cf_dataset,
)
from wrf_sql import (
    run_sql_rk3_step,
    sql_diagnose_eos,
    sql_rk3_stage1_view,
    sql_variational_diff_thp,
    sql_variational_pgf_u,
    sql_variational_vertical_force,
)

pytest.importorskip("ddxdb")


def test_hydrostatic_at_rest_stays_at_rest():
    """An unperturbed hydrostatic atmosphere must have zero tendency."""
    tables = init_warm_bubble(nz=4, ny=4, nx=4, amplitude_k=0.0, ns=2)
    host = DataFusion()
    tables.load_into(host)
    state = run_sql_rk3_step(host, tables.config)

    assert np.max(np.abs(state["state_w"]["w"].values)) < 1e-11
    assert np.max(np.abs(state["state_w"]["php"].values)) < 1e-9
    assert np.max(np.abs(state["state_u"]["u"].values)) < 1e-11
    assert np.max(np.abs(state["state_v"]["v"].values)) < 1e-11
    assert np.max(np.abs(state["state_mass"]["thp"].values)) < 1e-11
    assert np.max(np.abs(state["state_col"]["mup"].values)) < 1e-9


@pytest.mark.parametrize("physics", ["dry", "kessler"])
def test_wrf_rk3_cross_engine_agreement(physics):
    """DataFusion and DuckDB run the exact same SQL and agree to 1e-9."""
    pytest.importorskip("duckdb")
    tables = init_warm_bubble(nz=4, ny=4, nx=4, ns=2, physics=physics)

    df_host = DataFusion()
    dk_host = DuckDB()
    tables.load_into(df_host)
    tables.load_into(dk_host)

    df_state = run_sql_rk3_step(df_host, tables.config)
    dk_state = run_sql_rk3_step(dk_host, tables.config)

    # Warm bubble generates positive upward vertical velocity
    assert float(np.max(df_state["state_w"]["w"].values)) > 0.0

    for tbl in STATE_TABLES:
        for var in df_state[tbl].data_vars:
            np.testing.assert_allclose(
                df_state[tbl][var].values,
                dk_state[tbl][var].values,
                rtol=1e-9,
                atol=1e-9,
                err_msg=f"{physics}: mismatch on {tbl}.{var}",
            )

    cf = to_cf_dataset(df_state, tables, forecast_seconds=tables.config.dt)
    assert {"temperature", "pressure", "u", "v", "w", "psfc"}.issubset(
        cf.data_vars
    )
    assert np.isfinite(cf["temperature"].values).all()
    assert np.all(cf["pressure"].values > 0.0)


def test_baroclinic_jet_runs_cleanly():
    """Mid-latitude jet with Coriolis forcing stays finite and balanced."""
    tables = init_baroclinic_jet(nz=4, ny=4, nx=4, ns=2)
    host = DataFusion()
    tables.load_into(host)
    state = run_sql_rk3_step(host, tables.config)
    for tbl in STATE_TABLES:
        for var in state[tbl].data_vars:
            assert np.isfinite(state[tbl][var].values).all()


def test_accelerated_host_cpu_fallback_and_strict_mode():
    """AcceleratedHost falls back to DataFusion on CPU and refuses in strict mode."""
    tables = init_warm_bubble(nz=4, ny=4, nx=4, ns=2)
    cfg = tables.config

    # CPU backend declines the WOOF GPU kernel and runs DataFusion SQL fallback
    host = AcceleratedHost(backend="cpu", strict=False)
    tables.load_into(host)
    host.register_kernel("wrf.rk3_step", woof_kernel_factory(cfg))
    compiled = host.compile_step(
        "wrf.rk3_step",
        state_names=STATE_TABLES,
        sql_fallback=lambda ref: run_sql_rk3_step(ref, cfg),
    )
    state = compiled.run(n_steps=1)
    assert float(np.max(state["state_w"]["w"].values)) > 0.0
    assert host.handles["state_mass"].version == 2
    assert "fallback(datafusion)" in host.explain()

    # Strict mode turns the decline into an explicit error (R8)
    strict_host = AcceleratedHost(backend="cpu", strict=True)
    tables.load_into(strict_host)
    strict_host.register_kernel("wrf.rk3_step", woof_kernel_factory(cfg))
    with pytest.raises(RuntimeError, match="strict mode"):
        strict_host.compile_step(
            "wrf.rk3_step",
            state_names=STATE_TABLES,
            sql_fallback=lambda ref: run_sql_rk3_step(ref, cfg),
        )


def test_variational_energy_gradients_match_analytic_stencils():
    """ddx grad() of physical energy functionals reproduces exact WRF-ARW stencils."""
    import xarray_sql as xql

    # 1. Hydrostatic equilibrium is a stationary point of wrf_energy: grad(E, php) == 0.
    rest = init_warm_bubble(nz=4, ny=4, nx=4, amplitude_k=0.0, ns=2)
    rest_host = DataFusion()
    rest.load_into(rest_host)
    f_vert = rest_host.query(sql_variational_vertical_force())[
        "f_vert"
    ].to_numpy()
    f_vert_3d = f_vert.reshape(
        rest.config.nz + 1, rest.config.ny, rest.config.nx
    )
    assert np.max(np.abs(f_vert_3d[1:-1])) < 1e-9

    # 2. On a warm bubble, grad(wrf_pwork, u) == -(p'_e - p'_w)/dx and
    #    -kh * grad(wrf_dirichlet, thp) == kh * nabla_h^2(thp) to machine precision.
    tables = init_warm_bubble(nz=4, ny=4, nx=4, ns=2, physics="dry")
    cfg = tables.config
    host = DataFusion()
    tables.load_into(host)
    eos = xql.to_dataset(
        host.query(sql_diagnose_eos(cfg)), dims=["k", "j", "i"]
    )
    host.load("diag_eos", eos)
    p_pert = eos["p_pert"].values
    pgf_u = xql.to_dataset(
        host.query(sql_variational_pgf_u(cfg)), dims=["k", "j", "i"]
    )["pgf_u"].values[:, :, :-1]
    want_pgf_u = -(p_pert - np.roll(p_pert, 1, axis=2)) / cfg.dx
    np.testing.assert_allclose(pgf_u, want_pgf_u, rtol=1e-12, atol=1e-12)

    diff_h = xql.to_dataset(
        host.query(sql_variational_diff_thp(cfg)), dims=["k", "j", "i"]
    )["diff_h"].values
    thp = tables.datasets["state_mass"]["thp"].values
    want_diff = cfg.kh * (
        (np.roll(thp, -1, axis=2) - 2.0 * thp + np.roll(thp, 1, axis=2))
        / (cfg.dx**2)
        + (np.roll(thp, -1, axis=1) - 2.0 * thp + np.roll(thp, 1, axis=1))
        / (cfg.dy**2)
    )
    np.testing.assert_allclose(diff_h, want_diff, rtol=1e-12, atol=1e-12)


def test_ddx_adjoint_sensitivity_matches_finite_differences():
    """ddx grad(loss, thp) matches central finite differences on DataFusion."""
    pytest.importorskip("ddxdb")
    import xarray_sql as xql

    tables = init_warm_bubble(nz=3, ny=3, nx=3, ns=2)
    host = DataFusion()
    tables.load_into(host)
    view_sql = sql_rk3_stage1_view(tables.config)
    host.execute(view_sql)

    # Observations from truth
    obs = xql.to_dataset(
        host.query(
            "SELECT k, j, i, thp AS thp_obs, w_mid AS w_obs "
            "FROM wrf_stage1 ORDER BY k, j, i"
        ),
        dims=["k", "j", "i"],
    )
    host.load("obs", obs)
    bg = tables.datasets["state_mass"].assign(
        thp=(
            tables.datasets["state_mass"]["thp"].dims,
            0.5 * tables.datasets["state_mass"]["thp"].values,
        )
    )
    host.load("state_mass", bg)
    host.execute(view_sql)

    loss_cte = (
        "loss AS ("
        "SELECT AVG(power(f.thp - o.thp_obs, 2) + 0.25 * power(f.w_mid - o.w_obs, 2)) AS l "
        "FROM wrf_stage1 f JOIN obs o ON f.k = o.k AND f.j = o.j AND f.i = o.i)"
    )
    ddx_grad = xql.to_dataset(
        host.query(
            f"WITH {loss_cte} SELECT k, j, i, grad(loss, thp) AS g "
            f"FROM state_mass ORDER BY k, j, i"
        ),
        dims=["k", "j", "i"],
    )["g"].values

    # Check a spot-check of cells against central differences
    eps = 1e-5
    thp0 = bg["thp"].values.copy()
    for idx in [(0, 1, 1), (1, 1, 1), (2, 1, 1)]:
        p = thp0.copy()
        p[idx] += eps
        host.load("state_mass", bg.assign(thp=(bg["thp"].dims, p)))
        host.execute(view_sql)
        lp = float(
            host.query(f"WITH {loss_cte} SELECT l FROM loss")["l"][0].as_py()
        )
        m = thp0.copy()
        m[idx] -= eps
        host.load("state_mass", bg.assign(thp=(bg["thp"].dims, m)))
        host.execute(view_sql)
        lm = float(
            host.query(f"WITH {loss_cte} SELECT l FROM loss")["l"][0].as_py()
        )
        fd = (lp - lm) / (2.0 * eps)
        np.testing.assert_allclose(ddx_grad[idx], fd, rtol=1e-5, atol=1e-6)


def test_forecast_cli_smoke():
    """01_wrf_forecast.py runs cleanly on DataFusion and CPU-fallback accelerated."""
    result = subprocess.run(
        [
            sys.executable,
            str(WEATHER_DIR / "01_wrf_forecast.py"),
            "--hosts",
            "datafusion",
            "accelerated",
            "--backend",
            "cpu",
            "--nz",
            "4",
            "--ny",
            "4",
            "--nx",
            "4",
            "--ns",
            "2",
            "--steps",
            "1",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.integration
def test_dynamical_org_hrrr_initialization():
    """Live cloud-native initialization from dynamical.org HRRR model levels."""
    pytest.importorskip("dynamical_catalog")
    tables, _ = init_from_dynamical(
        "hrrr",
        lat=35.3,
        lon=-97.5,
        nz=4,
        ny=4,
        nx=4,
        lead_hours=0,
        physics="dry",
    )
    host = DataFusion()
    tables.load_into(host)
    state = run_sql_rk3_step(host, tables.config)
    cf = to_cf_dataset(state, tables, forecast_seconds=tables.config.dt)
    assert np.isfinite(cf["temperature"].values).all()
    assert 180.0 < float(np.mean(cf["temperature"].values)) < 330.0
