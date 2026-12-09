"""3D nonhydrostatic compressible WRF-ARW dynamical core & Kessler microphysics in SQL.

Implements the flux-form Euler equations of WRF-ARW (Skamarock et al.,
ARW Technical Note §2–3; mirrored on GPU by Recast WOOF's ``woof/core/``)
as a single unified, engine-portable SQL specification over tables registered
from xarray Datasets.

When ``ddx`` is available (the default variational formulation), the
conservative forces and diffusion in the **forward forecast itself** are
derived directly via automatic differentiation (``grad()``) of three scalar
physical energy functionals — eliminating hand-derived C-grid adjoint stencils
and guaranteeing discrete energy/hydrostatic consistency by construction:

===============================  ====================================================
WRF-ARW / physics operator       Unified SQL + ``ddx`` formulation
===============================  ====================================================
Arakawa C-grid staggering        five tables: ``state_col``, ``state_mass``,
                                 ``state_u``, ``state_v``, ``state_w``
Nonhydrostatic compressible EOS  shared ``sql_eos_cte`` (used by forecast, energies,
                                 Kessler microphysics, and 4D-Var)
Vertical buoyancy & PGF          ``vw.rdn * grad(wrf_energy, sw.php)`` from total
                                 internal + potential energy ``E = sum mu(-deta)(cv T + phi)``
Horizontal C-grid PGF            ``grad(wrf_pwork, u)``, ``grad(wrf_pwork, v)`` from
                                 pressure-volume work ``W_p = sum p' div_h(v)``
Horizontal Laplacian diffusion   ``-kh * grad(wrf_dirichlet, thp)`` from discrete
                                 Dirichlet roughness energy ``D = 0.5 sum |grad_h thp|^2``
Continuity & vertical Omega      column contraction ``JOIN vert_omega`` + ``SUM``
                                 (exact discrete mass conservation, ``einfold`` fold)
3rd-order upwind advection       shifted integer-coordinate joins with Wicker–Skamarock
                                 upwind weights
Acoustic substeps                forward-backward ``u''/v''`` -> ``mu''/Omega''/theta''``
                                 -> vertically implicit Crank–Nicolson ``w''/phi''``
                                 via ``JOIN ac_inv`` + ``SUM`` (column einsum)
Kessler warm-rain physics        column expressions for saturation adjustment,
                                 autoconversion, accretion, evaporation & fallout
4D-Var adjoint sensitivity       ``grad(loss, state_mass.thp)`` through the unified
                                 ``wrf_stage1`` view built on the same ``sql_eos_cte``
===============================  ====================================================

Every SQL statement runs identically on DataFusion, EinFold, and DuckDB, and
the variational ``ddx`` forward formulation matches the algebraically expanded
explicit SQL fallback to ``< 1e-9``.
"""

from __future__ import annotations

import numpy as np
import xarray as xr
from _wx_init import (
    CP,
    GAMMA,
    LV,
    P0,
    RCP,
    RD,
    ForecastConfig,
    G,
)

import xarray_sql as xql


def _idx(col: str, offset: int, n: int, *, periodic: bool) -> str:
    """SQL expression for a shifted integer grid coordinate.

    Uses ANSI ``CASE WHEN`` rather than ``%`` or ``LEAST``/``GREATEST`` so
    both DataFusion and DuckDB's Substrait producers translate the stencil
    cleanly for ``ddx`` automatic differentiation.
    """
    if offset == 0:
        return col
    if periodic:
        shift = offset % n
        if shift == 0:
            return col
        return (
            f"(CASE WHEN {col} + {shift} >= {n} "
            f"THEN {col} + {shift} - {n} ELSE {col} + {shift} END)"
        )
    if offset > 0:
        return (
            f"(CASE WHEN {col} + {offset} > {n - 1} "
            f"THEN {n - 1} ELSE {col} + {offset} END)"
        )
    return (
        f"(CASE WHEN {col} + ({offset}) < 0 THEN 0 ELSE {col} + ({offset}) END)"
    )


def _u_face_idx(col: str, offset: int, nx: int, *, periodic: bool) -> str:
    """Shifted index for U-staggered faces ``0..nx``."""
    if offset == 0:
        return col
    if periodic:
        shift = (offset % nx + nx) % nx
        return f"(({col} + {shift}) % {nx})"
    if offset > 0:
        return f"LEAST({col} + {offset}, {nx})"
    return f"GREATEST({col} + ({offset}), 0)"


def _v_face_idx(col: str, offset: int, ny: int, *, periodic: bool) -> str:
    """Shifted index for V-staggered faces ``0..ny``."""
    if offset == 0:
        return col
    if periodic:
        shift = (offset % ny + ny) % ny
        return f"(({col} + {shift}) % {ny})"
    if offset > 0:
        return f"LEAST({col} + {offset}, {ny})"
    return f"GREATEST({col} + ({offset}), 0)"


# ---------------------------------------------------------------------------
# Stage 1: Canonical EOS & variational energy functionals (ddx grad() forces)
# ---------------------------------------------------------------------------


def sql_eos_cte(
    *,
    col_tbl: str = "state_col",
    mass_tbl: str = "state_mass",
    w_tbl: str = "state_w",
) -> str:
    """Canonical nonhydrostatic compressible EOS query body (single source of
    truth shared by forward diagnosis, variational energy functionals, Kessler
    microphysics, and the unified ``wrf_stage1`` 4D-Var view).

    Uses pure ANSI arithmetic and equi-joins (no ``GREATEST``/``%``) so
    DataFusion, EinFold, and DuckDB all differentiate through it identically.
    """
    return f"""
SELECT
  m.k, m.j, m.i,
  (bc.mub + sc.mup) AS mu,
  (bm.thb + m.thp) AS theta,
  (bm.thb + m.thp) * (1.0 + 1.61 * m.qv) AS theta_m,
  -(vm.rdnw * (w_hi.php - w_lo.php) + sc.mup * bm.alb)
    / (bc.mub + sc.mup) AS alp,
  bm.alb - (vm.rdnw * (w_hi.php - w_lo.php) + sc.mup * bm.alb)
    / (bc.mub + sc.mup) AS alpha,
  {P0} * power(
    {RD} * (bm.thb + m.thp) * (1.0 + 1.61 * m.qv)
      / ({P0} * (bm.alb - (vm.rdnw * (w_hi.php - w_lo.php) + sc.mup * bm.alb)
          / (bc.mub + sc.mup))),
    {GAMMA}
  ) - bm.pb AS p_pert
FROM {mass_tbl} m
JOIN {col_tbl} sc ON m.j = sc.j AND m.i = sc.i
JOIN base_col bc ON m.j = bc.j AND m.i = bc.i
JOIN base_mass bm ON m.k = bm.k AND m.j = bm.j AND m.i = bm.i
JOIN vert_mass vm ON m.k = vm.k
JOIN {w_tbl} w_lo ON m.k = w_lo.k AND m.j = w_lo.j AND m.i = w_lo.i
JOIN {w_tbl} w_hi ON (m.k + 1) = w_hi.k AND m.j = w_hi.j AND m.i = w_hi.i
"""


def sql_diagnose_eos(
    cfg: ForecastConfig,
    *,
    col_tbl: str = "state_col",
    mass_tbl: str = "state_mass",
    w_tbl: str = "state_w",
) -> str:
    """Diagnose ``mu``, ``alpha``, ``alp``, and ``p_pert`` on mass cells."""
    _ = cfg
    return (
        sql_eos_cte(col_tbl=col_tbl, mass_tbl=mass_tbl, w_tbl=w_tbl)
        + "ORDER BY m.k, m.j, m.i\n"
    )


def sql_variational_vertical_force(
    *,
    col_tbl: str = "state_col",
    mass_tbl: str = "state_mass",
    w_tbl: str = "state_w",
) -> str:
    """Derive vertical buoyancy & nonhydrostatic pressure gradient force via
    ``ddx`` ``grad()`` of total internal + gravitational potential energy:

    ``E = sum_{k,j,i} mu * (-dnw) * (cv * T + phi_mid)``

    On interior w-levels ``0 < k < nz``, ``rdn * dE/d(php)`` equals
    ``rdn * (p'_k - p'_{k-1}) - mu'`` identically (stationary at hydrostatic
    equilibrium).
    """
    return f"""
WITH cell_state AS (
  SELECT
    m.k, m.j, m.i,
    (bc.mub + sc.mup) AS mu,
    (-vm.dnw) AS d_eta,
    (w_hi.php + bw_hi.phb - w_lo.php - bw_lo.phb)
      / ((bc.mub + sc.mup) * (-vm.dnw)) AS alpha,
    (bm.thb + m.thp) * (1.0 + 1.61 * m.qv) AS theta_m,
    0.5 * (w_lo.php + bw_lo.phb + w_hi.php + bw_hi.phb) AS phi_mid
  FROM {mass_tbl} m
  JOIN {col_tbl} sc ON m.j = sc.j AND m.i = sc.i
  JOIN base_col bc ON m.j = bc.j AND m.i = bc.i
  JOIN base_mass bm ON m.k = bm.k AND m.j = bm.j AND m.i = bm.i
  JOIN vert_mass vm ON m.k = vm.k
  JOIN {w_tbl} w_lo ON m.k = w_lo.k AND m.j = w_lo.j AND m.i = w_lo.i
  JOIN {w_tbl} w_hi ON (m.k + 1) = w_hi.k AND m.j = w_hi.j AND m.i = w_hi.i
  JOIN base_w bw_lo ON m.k = bw_lo.k AND m.j = bw_lo.j AND m.i = bw_lo.i
  JOIN base_w bw_hi ON (m.k + 1) = bw_hi.k AND m.j = bw_hi.j AND m.i = bw_hi.i
),
wrf_energy AS (
  SELECT
    SUM(
      mu * d_eta * (
        (1.0 / ({GAMMA} - 1.0))
          * {P0} * power({RD} * theta_m / ({P0} * alpha), {GAMMA}) * alpha
        + phi_mid
      )
    ) AS total_energy
  FROM cell_state
)
SELECT
  sw.k, sw.j, sw.i,
  vw.rdn * grad(wrf_energy, sw.php) AS f_vert
FROM {w_tbl} sw
JOIN vert_w vw ON sw.k = vw.k
ORDER BY sw.k, sw.j, sw.i
"""


def _pwork_cte(
    cfg: ForecastConfig,
    *,
    eos_tbl: str = "diag_eos",
    u_tbl: str = "state_u",
    v_tbl: str = "state_v",
) -> str:
    """Pressure-volume work functional ``W_p = sum p' * div_h(v)``."""
    if cfg.periodic:
        return f"""
wrf_pwork AS (
  SELECT
    SUM(
      e.p_pert * (
        (u_e.u - u_w.u) / {cfg.dx}
        + (v_n.v - v_s.v) / {cfg.dy}
      )
    ) AS pwork
  FROM {eos_tbl} e
  JOIN shift_i si ON e.i = si.i
  JOIN shift_j sj ON e.j = sj.j
  JOIN {u_tbl} u_w ON e.k = u_w.k AND e.j = u_w.j AND e.i = u_w.i
  JOIN {u_tbl} u_e ON e.k = u_e.k AND e.j = u_e.j AND si.next = u_e.i
  JOIN {v_tbl} v_s ON e.k = v_s.k AND e.j = v_s.j AND e.i = v_s.i
  JOIN {v_tbl} v_n ON e.k = v_n.k AND sj.next = v_n.j AND e.i = v_n.i
)
"""
    return f"""
wrf_pwork AS (
  SELECT
    SUM(
      e.p_pert * (
        (u_e.u - u_w.u) / {cfg.dx}
        + (v_n.v - v_s.v) / {cfg.dy}
      )
    ) AS pwork
  FROM {eos_tbl} e
  JOIN {u_tbl} u_w ON e.k = u_w.k AND e.j = u_w.j AND e.i = u_w.i
  JOIN {u_tbl} u_e ON e.k = u_e.k AND e.j = u_e.j AND (e.i + 1) = u_e.i
  JOIN {v_tbl} v_s ON e.k = v_s.k AND e.j = v_s.j AND e.i = v_s.i
  JOIN {v_tbl} v_n ON e.k = v_n.k AND (e.j + 1) = v_n.j AND e.i = v_n.i
)
"""


def sql_variational_pgf_u(
    cfg: ForecastConfig,
    *,
    eos_tbl: str = "diag_eos",
    u_tbl: str = "state_u",
    v_tbl: str = "state_v",
) -> str:
    """Derive exact C-grid zonal pressure gradient ``-(p'_e - p'_w)/dx`` via
    ``ddx`` ``grad(wrf_pwork, u)`` (guarantees ``<u, G p> = -<D u, p>``)."""
    pwork = _pwork_cte(cfg, eos_tbl=eos_tbl, u_tbl=u_tbl, v_tbl=v_tbl)
    return f"""
WITH {pwork}
SELECT k, j, i, grad(wrf_pwork, u) AS pgf_u
FROM {u_tbl}
ORDER BY k, j, i
"""


def sql_variational_pgf_v(
    cfg: ForecastConfig,
    *,
    eos_tbl: str = "diag_eos",
    u_tbl: str = "state_u",
    v_tbl: str = "state_v",
) -> str:
    """Derive exact C-grid meridional pressure gradient ``-(p'_n - p'_s)/dy``
    via ``ddx`` ``grad(wrf_pwork, v)``."""
    pwork = _pwork_cte(cfg, eos_tbl=eos_tbl, u_tbl=u_tbl, v_tbl=v_tbl)
    return f"""
WITH {pwork}
SELECT k, j, i, grad(wrf_pwork, v) AS pgf_v
FROM {v_tbl}
ORDER BY k, j, i
"""


def sql_variational_diff_thp(
    cfg: ForecastConfig,
    *,
    mass_tbl: str = "state_mass",
) -> str:
    """Derive exact horizontal Laplacian eddy diffusion ``kh * nabla_h^2(thp)``
    via ``ddx`` ``-kh * grad(wrf_dirichlet, thp)`` of the discrete Dirichlet
    roughness energy ``0.5 * sum |grad_h thp|^2``."""
    return f"""
WITH wrf_dirichlet AS (
  SELECT
    0.5 * SUM(
      ((m_e.thp - m.thp) * (m_e.thp - m.thp)) / {cfg.dx * cfg.dx}
      + ((m_n.thp - m.thp) * (m_n.thp - m.thp)) / {cfg.dy * cfg.dy}
    ) AS dirichlet
  FROM {mass_tbl} m
  JOIN shift_i si ON m.i = si.i
  JOIN shift_j sj ON m.j = sj.j
  JOIN {mass_tbl} m_e ON m.k = m_e.k AND m.j = m_e.j AND si.next = m_e.i
  JOIN {mass_tbl} m_n ON m.k = m_n.k AND sj.next = m_n.j AND m.i = m_n.i
)
SELECT k, j, i, -{cfg.kh} * grad(wrf_dirichlet, thp) AS diff_h
FROM {mass_tbl}
ORDER BY k, j, i
"""


def sql_coupled_flux_div(
    cfg: ForecastConfig,
    *,
    col_tbl: str = "state_col",
    u_tbl: str = "state_u",
    v_tbl: str = "state_v",
) -> str:
    """Compute coupled horizontal mass divergence ``div`` on ``(k, j, i)``."""
    nx, ny = cfg.nx, cfg.ny
    p = cfg.periodic
    i_w = _idx("m.i", -1, nx, periodic=p)
    i_e = _idx("m.i", 1, nx, periodic=p)
    j_s = _idx("m.j", -1, ny, periodic=p)
    j_n = _idx("m.j", 1, ny, periodic=p)
    return f"""
WITH mu_col AS (
  SELECT sc.j, sc.i, bc.mub + sc.mup AS mu, bc.msf
  FROM {col_tbl} sc JOIN base_col bc ON sc.j = bc.j AND sc.i = bc.i
)
SELECT
  m.k, m.j, m.i,
  (mc.msf * mc.msf) * (
    (0.5 * (mc.mu + mc_e.mu) * u_e.u - 0.5 * (mc_w.mu + mc.mu) * u_w.u)
      / {cfg.dx}
    + (0.5 * (mc.mu + mc_n.mu) * v_n.v - 0.5 * (mc_s.mu + mc.mu) * v_s.v)
      / {cfg.dy}
  ) AS div
FROM base_mass m
JOIN mu_col mc ON m.j = mc.j AND m.i = mc.i
JOIN mu_col mc_w ON m.j = mc_w.j AND {i_w} = mc_w.i
JOIN mu_col mc_e ON m.j = mc_e.j AND {i_e} = mc_e.i
JOIN mu_col mc_s ON {j_s} = mc_s.j AND m.i = mc_s.i
JOIN mu_col mc_n ON {j_n} = mc_n.j AND m.i = mc_n.i
JOIN {u_tbl} u_w ON m.k = u_w.k AND m.j = u_w.j AND m.i = u_w.i
JOIN {u_tbl} u_e ON m.k = u_e.k AND m.j = u_e.j AND (m.i + 1) = u_e.i
JOIN {v_tbl} v_s ON m.k = v_s.k AND m.j = v_s.j AND m.i = v_s.i
JOIN {v_tbl} v_n ON m.k = v_n.k AND (m.j + 1) = v_n.j AND m.i = v_n.i
ORDER BY m.k, m.j, m.i
"""


def sql_diagnose_omega(div_tbl: str = "diag_div") -> str:
    """Exact discrete vertical mass flux ``Omega(k, j, i)`` via column einsum."""
    return f"""
SELECT
  vo.kw AS k, d.j, d.i,
  SUM(vo.weight * d.div) AS omega
FROM vert_omega vo
JOIN {div_tbl} d ON vo.k = d.k
GROUP BY vo.kw, d.j, d.i
ORDER BY vo.kw, d.j, d.i
"""


def sql_rmu_tendency(div_tbl: str = "diag_div") -> str:
    """Column dry-air mass tendency ``rmu(j, i) = sum_k dnw[k] * div[k, j, i]``."""
    return f"""
SELECT
  d.j, d.i,
  SUM(vm.dnw * d.div) AS rmu
FROM {div_tbl} d
JOIN vert_mass vm ON d.k = vm.k
GROUP BY d.j, d.i
ORDER BY d.j, d.i
"""


# ---------------------------------------------------------------------------
# Stage 2: Slow tendencies (3rd-order upwind advection, PG, Coriolis, diff)
# ---------------------------------------------------------------------------


def _upwind3_expr(flux: str, qm1: str, q0: str, qp1: str, qp2: str) -> str:
    """Wicker & Skamarock (2002) 3rd-order upwind finite-volume face value."""
    return (
        f"CASE WHEN {flux} >= 0.0 "
        f"THEN (-{qm1} + 5.0 * {q0} + 2.0 * {qp1}) / 6.0 "
        f"ELSE (-{qp2} + 5.0 * {qp1} + 2.0 * {q0}) / 6.0 END"
    )


def sql_tend_mass(
    cfg: ForecastConfig,
    *,
    mass_tbl: str = "state_mass",
    u_tbl: str = "state_u",
    v_tbl: str = "state_v",
    eos_tbl: str = "diag_eos",
    omega_tbl: str = "diag_omega",
    variational: bool = False,
    var_diff_tbl: str = "var_diff_thp",
) -> str:
    """Slow tendencies for ``thp`` (plus ``qv, qc, qr`` when moist) on mass
    cells: 3rd-order upwind flux-form advection + 3D eddy diffusion.

    When ``variational=True``, horizontal Laplacian diffusion of ``thp`` comes
    directly from ``-kh * grad(wrf_dirichlet, thp)`` (table ``var_diff_tbl``).
    """
    nz, ny, nx = cfg.nz, cfg.ny, cfg.nx
    p = cfg.periodic
    # Mass-cell indices around cell (k, j, i) for 3rd-order upwind fluxes
    im2 = _idx("c.i", -2, nx, periodic=p)
    im1 = _idx("c.i", -1, nx, periodic=p)
    ip1 = _idx("c.i", 1, nx, periodic=p)
    ip2 = _idx("c.i", 2, nx, periodic=p)
    jm2 = _idx("c.j", -2, ny, periodic=p)
    jm1 = _idx("c.j", -1, ny, periodic=p)
    jp1 = _idx("c.j", 1, ny, periodic=p)
    jp2 = _idx("c.j", 2, ny, periodic=p)
    km2 = _idx("c.k", -2, nz, periodic=False)
    km1 = _idx("c.k", -1, nz, periodic=False)
    kp1 = _idx("c.k", 1, nz, periodic=False)
    kp2 = _idx("c.k", 2, nz, periodic=False)

    # Advect full theta = thb + thp in flux form, minus base continuity residual
    def _scalar_tend(var: str, add_base: bool = False) -> str:
        val = (
            (lambda a: f"({a}.thb + {a}.thp)")
            if add_base
            else (lambda a: f"{a}.{var}")
        )
        # X-fluxes at east (i+1) and west (i) faces
        fx_e = "(0.5 * (c.mu + ep1.mu) * u_e.u)"
        fx_w = "(0.5 * (em1.mu + c.mu) * u_w.u)"
        qx_e = _upwind3_expr(fx_e, val("xm1"), val("c"), val("xp1"), val("xp2"))
        qx_w = _upwind3_expr(fx_w, val("xm2"), val("xm1"), val("c"), val("xp1"))
        # Y-fluxes at north (j+1) and south (j) faces
        fy_n = "(0.5 * (c.mu + en1.mu) * v_n.v)"
        fy_s = "(0.5 * (es1.mu + c.mu) * v_s.v)"
        qy_n = _upwind3_expr(fy_n, val("ym1"), val("c"), val("yp1"), val("yp2"))
        qy_s = _upwind3_expr(fy_s, val("ym2"), val("ym1"), val("c"), val("yp1"))
        # Vertical eta-fluxes at top (k+1) and bottom (k) w-levels (Omega=0 at boundaries)
        qz_hi = _upwind3_expr(
            "om_hi.omega", val("zm1"), val("c"), val("zp1"), val("zp2")
        )
        qz_lo = _upwind3_expr(
            "om_lo.omega", val("zm2"), val("zm1"), val("c"), val("zp1")
        )
        adv = (
            f"- (({fx_e} * ({qx_e}) - {fx_w} * ({qx_w})) / {cfg.dx} "
            f"+ ({fy_n} * ({qy_n}) - {fy_s} * ({qy_s})) / {cfg.dy} "
            f"+ vm.rdnw * (om_hi.omega * ({qz_hi}) - om_lo.omega * ({qz_lo})))"
        )
        # Explicit horizontal eddy diffusion on perturbation field
        if cfg.kh <= 0.0:
            diff_h = "0.0"
        elif variational and var == "thp":
            diff_h = "c.mu * vd.diff_h"
        else:
            diff_h = (
                f"{cfg.kh} * c.mu * ("
                f"(xp1.{var} - 2.0 * c.{var} + xm1.{var}) / {cfg.dx * cfg.dx} "
                f"+ (yp1.{var} - 2.0 * c.{var} + ym1.{var}) / {cfg.dy * cfg.dy})"
            )
        # Convert flux-form d(mu*q)/dt to d(q)/dt = (adv - q * (-div_tot)) / mu
        # Since d(mu)/dt + div_h + d(Omega)/deta = 0, flux-form advection of
        # coupled (mu*q) directly gives r_q = adv + diff_h (units: mu * q / s).
        # Subtract q * (-(div_h + dOmega/deta)) = q * rmu to get mu * dq/dt!
        return f"({adv} + ({val('c')}) * (({fx_e} - {fx_w}) / {cfg.dx} + ({fy_n} - {fy_s}) / {cfg.dy} + vm.rdnw * (om_hi.omega - om_lo.omega)) + ({diff_h}))"

    moist_cols = ""
    if cfg.physics == "kessler":
        moist_cols = (
            f",\n  {_scalar_tend('qv')} AS rqv,"
            f"\n  {_scalar_tend('qc')} AS rqc,"
            f"\n  {_scalar_tend('qr')} AS rqr"
        )
    else:
        moist_cols = ",\n  0.0 AS rqv, 0.0 AS rqc, 0.0 AS rqr"

    var_diff_join = (
        f"JOIN {var_diff_tbl} vd ON c.k = vd.k AND c.j = vd.j AND c.i = vd.i\n"
        if variational and cfg.kh > 0.0
        else ""
    )

    return f"""
WITH cell AS (
  SELECT m.k, m.j, m.i, m.thp, m.qv, m.qc, m.qr, bm.thb, e.mu
  FROM {mass_tbl} m
  JOIN base_mass bm ON m.k = bm.k AND m.j = bm.j AND m.i = bm.i
  JOIN {eos_tbl} e ON m.k = e.k AND m.j = e.j AND m.i = e.i
)
SELECT
  c.k, c.j, c.i,
  {_scalar_tend("thp", add_base=True)} AS rth{moist_cols}
FROM cell c
{var_diff_join}JOIN vert_mass vm ON c.k = vm.k
JOIN cell xm2 ON c.k = xm2.k AND c.j = xm2.j AND {im2} = xm2.i
JOIN cell xm1 ON c.k = xm1.k AND c.j = xm1.j AND {im1} = xm1.i
JOIN cell xp1 ON c.k = xp1.k AND c.j = xp1.j AND {ip1} = xp1.i
JOIN cell xp2 ON c.k = xp2.k AND c.j = xp2.j AND {ip2} = xp2.i
JOIN cell ym2 ON c.k = ym2.k AND {jm2} = ym2.j AND c.i = ym2.i
JOIN cell ym1 ON c.k = ym1.k AND {jm1} = ym1.j AND c.i = ym1.i
JOIN cell yp1 ON c.k = yp1.k AND {jp1} = yp1.j AND c.i = yp1.i
JOIN cell yp2 ON c.k = yp2.k AND {jp2} = yp2.j AND c.i = yp2.i
JOIN cell zm2 ON {km2} = zm2.k AND c.j = zm2.j AND c.i = zm2.i
JOIN cell zm1 ON {km1} = zm1.k AND c.j = zm1.j AND c.i = zm1.i
JOIN cell zp1 ON {kp1} = zp1.k AND c.j = zp1.j AND c.i = zp1.i
JOIN cell zp2 ON {kp2} = zp2.k AND c.j = zp2.j AND c.i = zp2.i
JOIN {eos_tbl} em1 ON c.k = em1.k AND c.j = em1.j AND {im1} = em1.i
JOIN {eos_tbl} ep1 ON c.k = ep1.k AND c.j = ep1.j AND {ip1} = ep1.i
JOIN {eos_tbl} es1 ON c.k = es1.k AND {jm1} = es1.j AND c.i = es1.i
JOIN {eos_tbl} en1 ON c.k = en1.k AND {jp1} = en1.j AND c.i = en1.i
JOIN {u_tbl} u_w ON c.k = u_w.k AND c.j = u_w.j AND c.i = u_w.i
JOIN {u_tbl} u_e ON c.k = u_e.k AND c.j = u_e.j AND (c.i + 1) = u_e.i
JOIN {v_tbl} v_s ON c.k = v_s.k AND c.j = v_s.j AND c.i = v_s.i
JOIN {v_tbl} v_n ON c.k = v_n.k AND (c.j + 1) = v_n.j AND c.i = v_n.i
JOIN {omega_tbl} om_lo ON c.k = om_lo.k AND c.j = om_lo.j AND c.i = om_lo.i
JOIN {omega_tbl} om_hi ON (c.k + 1) = om_hi.k AND c.j = om_hi.j AND c.i = om_hi.i
ORDER BY c.k, c.j, c.i
"""


def sql_tend_u(
    cfg: ForecastConfig,
    *,
    u_tbl: str = "state_u",
    v_tbl: str = "state_v",
    eos_tbl: str = "diag_eos",
    omega_tbl: str = "diag_omega",
    variational: bool = False,
    var_pgf_tbl: str = "var_pgf_u",
) -> str:
    """Slow tendency ``ru`` on U-faces ``(k, j, i=0..nx)``: horizontal pressure
    gradient (including hydrostatic base slope), advection, Coriolis ``+f * v``,
    and eddy diffusion.

    When ``variational=True``, the perturbation pressure gradient ``-(p'_e - p'_w)/dx``
    comes directly from ``grad(wrf_pwork, u)`` (table ``var_pgf_tbl``).
    """
    nz, ny, nx = cfg.nz, cfg.ny, cfg.nx
    p = cfg.periodic
    # Mass cells immediately west (i_L) and east (i_R) of U-face i
    if p:
        i_l = f"((u.i + {nx - 1}) % {nx})"
        i_r = f"(u.i % {nx})"
    else:
        i_l = "GREATEST(u.i - 1, 0)"
        i_r = f"LEAST(u.i, {nx - 1})"
    um1 = _u_face_idx("u.i", -1, nx, periodic=p)
    up1 = _u_face_idx("u.i", 1, nx, periodic=p)
    jm1 = _idx("u.j", -1, ny, periodic=p)
    jp1 = _idx("u.j", 1, ny, periodic=p)
    km1 = _idx("u.k", -1, nz, periodic=False)
    kp1 = _idx("u.k", 1, nz, periodic=False)

    # On non-periodic boundaries (i=0 or i=nx), zero pressure gradient so LBC holds
    interior_mask = (
        "1.0" if p else f"CASE WHEN u.i = 0 OR u.i = {nx} THEN 0.0 ELSE 1.0 END"
    )
    diff_h = (
        f"{cfg.kh} * 0.5 * (el.mu + er.mu) * ("
        f"(u_e.u - 2.0 * u.u + u_w.u) / {cfg.dx * cfg.dx} "
        f"+ (u_n.u - 2.0 * u.u + u_s.u) / {cfg.dy * cfg.dy})"
        if cfg.kh > 0.0
        else "0.0"
    )
    if variational:
        pgf_pert = "+ 0.5 * (el.alpha + er.alpha) * vp.pgf_u"
        vp_i = f"CASE WHEN u.i = {nx} THEN 0 ELSE u.i END" if p else "u.i"
        var_pgf_join = (
            f"JOIN {var_pgf_tbl} vp "
            f"ON u.k = vp.k AND u.j = vp.j AND {vp_i} = vp.i\n"
        )
    else:
        pgf_pert = f"- 0.5 * (el.alpha + er.alpha) * (er.p_pert - el.p_pert) / {cfg.dx}"
        var_pgf_join = ""
    return f"""
SELECT
  u.k, u.j, u.i,
  ({interior_mask}) * (
    -- Horizontal pressure gradient (WRF eq. 2.23)
    0.5 * (bcl.msf + bcr.msf) * 0.5 * (el.mu + er.mu) * (
        {pgf_pert}
        - 0.5 * (el.alp + er.alp) * (bmr.pb - bml.pb) / {cfg.dx}
      )
    -- Advection of u (centered flux-form along x, y, eta)
    - 0.5 * (el.mu + er.mu) * (
        u.u * (u_e.u - u_w.u) / (2.0 * {cfg.dx})
        + 0.25 * (vs_l.v + vs_r.v + vn_l.v + vn_r.v)
          * (u_n.u - u_s.u) / (2.0 * {cfg.dy})
      )
    - 0.25 * (om_l_lo.omega + om_r_lo.omega + om_l_hi.omega + om_r_hi.omega)
      * vm.rdnw * (0.5 * (u_hi.u - u_lo.u))
    -- Coriolis force +f * mu_u * v_bar
    + 0.5 * (bcl.f_cor + bcr.f_cor) * 0.5 * (el.mu + er.mu)
      * 0.25 * (vs_l.v + vs_r.v + vn_l.v + vn_r.v)
    -- Eddy diffusion
    + ({diff_h})
  ) AS ru
FROM {u_tbl} u
{var_pgf_join}JOIN vert_mass vm ON u.k = vm.k
JOIN {eos_tbl} el ON u.k = el.k AND u.j = el.j AND {i_l} = el.i
JOIN {eos_tbl} er ON u.k = er.k AND u.j = er.j AND {i_r} = er.i
JOIN base_col bcl ON u.j = bcl.j AND {i_l} = bcl.i
JOIN base_col bcr ON u.j = bcr.j AND {i_r} = bcr.i
JOIN base_mass bml ON u.k = bml.k AND u.j = bml.j AND {i_l} = bml.i
JOIN base_mass bmr ON u.k = bmr.k AND u.j = bmr.j AND {i_r} = bmr.i
JOIN {u_tbl} u_w ON u.k = u_w.k AND u.j = u_w.j AND {um1} = u_w.i
JOIN {u_tbl} u_e ON u.k = u_e.k AND u.j = u_e.j AND {up1} = u_e.i
JOIN {u_tbl} u_s ON u.k = u_s.k AND {jm1} = u_s.j AND u.i = u_s.i
JOIN {u_tbl} u_n ON u.k = u_n.k AND {jp1} = u_n.j AND u.i = u_n.i
JOIN {u_tbl} u_lo ON {km1} = u_lo.k AND u.j = u_lo.j AND u.i = u_lo.i
JOIN {u_tbl} u_hi ON {kp1} = u_hi.k AND u.j = u_hi.j AND u.i = u_hi.i
JOIN {v_tbl} vs_l ON u.k = vs_l.k AND u.j = vs_l.j AND {i_l} = vs_l.i
JOIN {v_tbl} vs_r ON u.k = vs_r.k AND u.j = vs_r.j AND {i_r} = vs_r.i
JOIN {v_tbl} vn_l ON u.k = vn_l.k AND (u.j + 1) = vn_l.j AND {i_l} = vn_l.i
JOIN {v_tbl} vn_r ON u.k = vn_r.k AND (u.j + 1) = vn_r.j AND {i_r} = vn_r.i
JOIN {omega_tbl} om_l_lo ON u.k = om_l_lo.k AND u.j = om_l_lo.j AND {i_l} = om_l_lo.i
JOIN {omega_tbl} om_r_lo ON u.k = om_r_lo.k AND u.j = om_r_lo.j AND {i_r} = om_r_lo.i
JOIN {omega_tbl} om_l_hi ON (u.k + 1) = om_l_hi.k AND u.j = om_l_hi.j AND {i_l} = om_l_hi.i
JOIN {omega_tbl} om_r_hi ON (u.k + 1) = om_r_hi.k AND u.j = om_r_hi.j AND {i_r} = om_r_hi.i
ORDER BY u.k, u.j, u.i
"""


def sql_tend_v(
    cfg: ForecastConfig,
    *,
    u_tbl: str = "state_u",
    v_tbl: str = "state_v",
    eos_tbl: str = "diag_eos",
    omega_tbl: str = "diag_omega",
    variational: bool = False,
    var_pgf_tbl: str = "var_pgf_v",
) -> str:
    """Slow tendency ``rv`` on V-faces ``(k, j=0..ny, i)``: horizontal pressure
    gradient, advection, Coriolis ``-f * u``, and eddy diffusion.

    When ``variational=True``, the perturbation pressure gradient ``-(p'_n - p'_s)/dy``
    comes directly from ``grad(wrf_pwork, v)`` (table ``var_pgf_tbl``).
    """
    nz, ny, nx = cfg.nz, cfg.ny, cfg.nx
    p = cfg.periodic
    if p:
        j_s = f"((v.j + {ny - 1}) % {ny})"
        j_n = f"(v.j % {ny})"
    else:
        j_s = "GREATEST(v.j - 1, 0)"
        j_n = f"LEAST(v.j, {ny - 1})"
    vm1 = _v_face_idx("v.j", -1, ny, periodic=p)
    vp1 = _v_face_idx("v.j", 1, ny, periodic=p)
    im1 = _idx("v.i", -1, nx, periodic=p)
    ip1 = _idx("v.i", 1, nx, periodic=p)
    km1 = _idx("v.k", -1, nz, periodic=False)
    kp1 = _idx("v.k", 1, nz, periodic=False)

    interior_mask = (
        "1.0" if p else f"CASE WHEN v.j = 0 OR v.j = {ny} THEN 0.0 ELSE 1.0 END"
    )
    diff_h = (
        f"{cfg.kh} * 0.5 * (es.mu + en.mu) * ("
        f"(v_e.v - 2.0 * v.v + v_w.v) / {cfg.dx * cfg.dx} "
        f"+ (v_n.v - 2.0 * v.v + v_s.v) / {cfg.dy * cfg.dy})"
        if cfg.kh > 0.0
        else "0.0"
    )
    if variational:
        pgf_pert = "+ 0.5 * (es.alpha + en.alpha) * vp.pgf_v"
        vp_j = f"CASE WHEN v.j = {ny} THEN 0 ELSE v.j END" if p else "v.j"
        var_pgf_join = (
            f"JOIN {var_pgf_tbl} vp "
            f"ON v.k = vp.k AND {vp_j} = vp.j AND v.i = vp.i\n"
        )
    else:
        pgf_pert = f"- 0.5 * (es.alpha + en.alpha) * (en.p_pert - es.p_pert) / {cfg.dy}"
        var_pgf_join = ""
    return f"""
SELECT
  v.k, v.j, v.i,
  ({interior_mask}) * (
    0.5 * (bcs.msf + bcn.msf) * 0.5 * (es.mu + en.mu) * (
        {pgf_pert}
        - 0.5 * (es.alp + en.alp) * (bmn.pb - bms.pb) / {cfg.dy}
      )
    - 0.5 * (es.mu + en.mu) * (
        0.25 * (uw_s.u + uw_n.u + ue_s.u + ue_n.u)
          * (v_e.v - v_w.v) / (2.0 * {cfg.dx})
        + v.v * (v_n.v - v_s.v) / (2.0 * {cfg.dy})
      )
    - 0.25 * (om_s_lo.omega + om_n_lo.omega + om_s_hi.omega + om_n_hi.omega)
      * vm.rdnw * (0.5 * (v_hi.v - v_lo.v))
    - 0.5 * (bcs.f_cor + bcn.f_cor) * 0.5 * (es.mu + en.mu)
      * 0.25 * (uw_s.u + uw_n.u + ue_s.u + ue_n.u)
    + ({diff_h})
  ) AS rv
FROM {v_tbl} v
{var_pgf_join}JOIN vert_mass vm ON v.k = vm.k
JOIN {eos_tbl} es ON v.k = es.k AND {j_s} = es.j AND v.i = es.i
JOIN {eos_tbl} en ON v.k = en.k AND {j_n} = en.j AND v.i = en.i
JOIN base_col bcs ON {j_s} = bcs.j AND v.i = bcs.i
JOIN base_col bcn ON {j_n} = bcn.j AND v.i = bcn.i
JOIN base_mass bms ON v.k = bms.k AND {j_s} = bms.j AND v.i = bms.i
JOIN base_mass bmn ON v.k = bmn.k AND {j_n} = bmn.j AND v.i = bmn.i
JOIN {v_tbl} v_w ON v.k = v_w.k AND v.j = v_w.j AND {im1} = v_w.i
JOIN {v_tbl} v_e ON v.k = v_e.k AND v.j = v_e.j AND {ip1} = v_e.i
JOIN {v_tbl} v_s ON v.k = v_s.k AND {vm1} = v_s.j AND v.i = v_s.i
JOIN {v_tbl} v_n ON v.k = v_n.k AND {vp1} = v_n.j AND v.i = v_n.i
JOIN {v_tbl} v_lo ON {km1} = v_lo.k AND v.j = v_lo.j AND v.i = v_lo.i
JOIN {v_tbl} v_hi ON {kp1} = v_hi.k AND v.j = v_hi.j AND v.i = v_hi.i
JOIN {u_tbl} uw_s ON v.k = uw_s.k AND {j_s} = uw_s.j AND v.i = uw_s.i
JOIN {u_tbl} uw_n ON v.k = uw_n.k AND {j_n} = uw_n.j AND v.i = uw_n.i
JOIN {u_tbl} ue_s ON v.k = ue_s.k AND {j_s} = ue_s.j AND (v.i + 1) = ue_s.i
JOIN {u_tbl} ue_n ON v.k = ue_n.k AND {j_n} = ue_n.j AND (v.i + 1) = ue_n.i
JOIN {omega_tbl} om_s_lo ON v.k = om_s_lo.k AND {j_s} = om_s_lo.j AND v.i = om_s_lo.i
JOIN {omega_tbl} om_n_lo ON v.k = om_n_lo.k AND {j_n} = om_n_lo.j AND v.i = om_n_lo.i
JOIN {omega_tbl} om_s_hi ON (v.k + 1) = om_s_hi.k AND {j_s} = om_s_hi.j AND v.i = om_s_hi.i
JOIN {omega_tbl} om_n_hi ON (v.k + 1) = om_n_hi.k AND {j_n} = om_n_hi.j AND v.i = om_n_hi.i
ORDER BY v.k, v.j, v.i
"""


def sql_tend_w_phi(
    cfg: ForecastConfig,
    *,
    col_tbl: str = "state_col",
    mass_tbl: str = "state_mass",
    u_tbl: str = "state_u",
    v_tbl: str = "state_v",
    w_tbl: str = "state_w",
    eos_tbl: str = "diag_eos",
    omega_tbl: str = "diag_omega",
    variational: bool = False,
    var_vert_tbl: str = "var_force_w",
) -> str:
    """Slow tendencies ``rw`` (buoyancy + vertical PG + advection + diffusion)
    and ``rph`` (geopotential advection + ``g * w``) on full levels ``0..nz``.

    When ``variational=True``, the vertical buoyancy & nonhydrostatic pressure
    gradient ``g * (rdn * (p'_hi - p'_lo) - mu')`` comes directly from
    ``g * rdn * grad(wrf_energy, php)`` (table ``var_vert_tbl``).
    """
    nz, ny, nx = cfg.nz, cfg.ny, cfg.nx
    p = cfg.periodic
    im1 = _idx("sw.i", -1, nx, periodic=p)
    ip1 = _idx("sw.i", 1, nx, periodic=p)
    jm1 = _idx("sw.j", -1, ny, periodic=p)
    jp1 = _idx("sw.j", 1, ny, periodic=p)
    km1_w = _idx("sw.k", -1, nz + 1, periodic=False)
    kp1_w = _idx("sw.k", 1, nz + 1, periodic=False)
    k_lo = "(CASE WHEN sw.k - 1 < 0 THEN 0 ELSE sw.k - 1 END)"
    k_hi = f"(CASE WHEN sw.k > {nz - 1} THEN {nz - 1} ELSE sw.k END)"

    hydrometeor_drag = (
        f"- {G} * (bc.mub + sc.mup) * 0.5 * (mlo.qc + mlo.qr + mhi.qc + mhi.qr)"
        if cfg.physics == "kessler"
        else ""
    )
    if variational:
        vert_force = f"{G} * vf.f_vert"
        var_vert_join = (
            f"JOIN {var_vert_tbl} vf "
            "ON sw.k = vf.k AND sw.j = vf.j AND sw.i = vf.i\n"
        )
    else:
        vert_force = f"{G} * (vw.rdn * (ehi.p_pert - elo.p_pert) - sc.mup)"
        var_vert_join = ""
    return f"""
SELECT
  sw.k, sw.j, sw.i,
  CASE WHEN sw.k = 0 OR sw.k = {nz} THEN 0.0 ELSE (
    -- Vertical pressure gradient & buoyancy: g * (d(p')/d(eta) - mu')
    {vert_force}
    {hydrometeor_drag}
    -- Horizontal & vertical advection of w
    - (bc.mub + sc.mup) * (
        0.25 * (uw_lo.u + ue_lo.u + uw_hi.u + ue_hi.u)
          * (w_e.w - w_w.w) / (2.0 * {cfg.dx})
        + 0.25 * (vs_lo.v + vn_lo.v + vs_hi.v + vn_hi.v)
          * (w_n.w - w_s.w) / (2.0 * {cfg.dy})
      )
    - om.omega * vw.rdn * (0.5 * (w_up.w - w_dn.w))
    -- Horizontal eddy diffusion on w
    + {cfg.kh} * (bc.mub + sc.mup) * (
        (w_e.w - 2.0 * sw.w + w_w.w) / {cfg.dx * cfg.dx}
        + (w_n.w - 2.0 * sw.w + w_s.w) / {cfg.dy * cfg.dy}
      )
  ) END AS rw,
  CASE WHEN sw.k = 0 THEN 0.0 ELSE (
    -- Advective-form geopotential tendency (WRF rhs_ph) + g * w
    - 0.25 * (uw_lo.u + ue_lo.u + uw_hi.u + ue_hi.u)
      * ((bw_e.phb + w_e.php) - (bw_w.phb + w_w.php)) / (2.0 * {cfg.dx})
    - 0.25 * (vs_lo.v + vn_lo.v + vs_hi.v + vn_hi.v)
      * ((bw_n.phb + w_n.php) - (bw_s.phb + w_s.php)) / (2.0 * {cfg.dy})
    - (om.omega / (bc.mub + sc.mup)) * (
        CASE WHEN sw.k = {nz}
        THEN (bw.phb + sw.php) - (bw_dn.phb + w_dn.php)
        ELSE 0.5 * ((bw_up.phb + w_up.php) - (bw_dn.phb + w_dn.php))
        END
      ) * (CASE WHEN sw.k = {nz} THEN vm_top.rdnw ELSE vw.rdn END)
    + {G} * sw.w
  ) END AS rph
FROM {w_tbl} sw
{var_vert_join}JOIN vert_w vw ON sw.k = vw.k
JOIN vert_mass vm_top ON {nz - 1} = vm_top.k
JOIN {col_tbl} sc ON sw.j = sc.j AND sw.i = sc.i
JOIN base_col bc ON sw.j = bc.j AND sw.i = bc.i
JOIN base_w bw ON sw.k = bw.k AND sw.j = bw.j AND sw.i = bw.i
JOIN base_w bw_w ON sw.k = bw_w.k AND sw.j = bw_w.j AND {im1} = bw_w.i
JOIN base_w bw_e ON sw.k = bw_e.k AND sw.j = bw_e.j AND {ip1} = bw_e.i
JOIN base_w bw_s ON sw.k = bw_s.k AND {jm1} = bw_s.j AND sw.i = bw_s.i
JOIN base_w bw_n ON sw.k = bw_n.k AND {jp1} = bw_n.j AND sw.i = bw_n.i
JOIN base_w bw_dn ON {km1_w} = bw_dn.k AND sw.j = bw_dn.j AND sw.i = bw_dn.i
JOIN base_w bw_up ON {kp1_w} = bw_up.k AND sw.j = bw_up.j AND sw.i = bw_up.i
JOIN {w_tbl} w_w ON sw.k = w_w.k AND sw.j = w_w.j AND {im1} = w_w.i
JOIN {w_tbl} w_e ON sw.k = w_e.k AND sw.j = w_e.j AND {ip1} = w_e.i
JOIN {w_tbl} w_s ON sw.k = w_s.k AND {jm1} = w_s.j AND sw.i = w_s.i
JOIN {w_tbl} w_n ON sw.k = w_n.k AND {jp1} = w_n.j AND sw.i = w_n.i
JOIN {w_tbl} w_dn ON {km1_w} = w_dn.k AND sw.j = w_dn.j AND sw.i = w_dn.i
JOIN {w_tbl} w_up ON {kp1_w} = w_up.k AND sw.j = w_up.j AND sw.i = w_up.i
JOIN {eos_tbl} elo ON {k_lo} = elo.k AND sw.j = elo.j AND sw.i = elo.i
JOIN {eos_tbl} ehi ON {k_hi} = ehi.k AND sw.j = ehi.j AND sw.i = ehi.i
JOIN {mass_tbl} mlo ON {k_lo} = mlo.k AND sw.j = mlo.j AND sw.i = mlo.i
JOIN {mass_tbl} mhi ON {k_hi} = mhi.k AND sw.j = mhi.j AND sw.i = mhi.i
JOIN {omega_tbl} om ON sw.k = om.k AND sw.j = om.j AND sw.i = om.i
JOIN {u_tbl} uw_lo ON {k_lo} = uw_lo.k AND sw.j = uw_lo.j AND sw.i = uw_lo.i
JOIN {u_tbl} ue_lo ON {k_lo} = ue_lo.k AND sw.j = ue_lo.j AND (sw.i + 1) = ue_lo.i
JOIN {u_tbl} uw_hi ON {k_hi} = uw_hi.k AND sw.j = uw_hi.j AND sw.i = uw_hi.i
JOIN {u_tbl} ue_hi ON {k_hi} = ue_hi.k AND sw.j = ue_hi.j AND (sw.i + 1) = ue_hi.i
JOIN {v_tbl} vs_lo ON {k_lo} = vs_lo.k AND sw.j = vs_lo.j AND sw.i = vs_lo.i
JOIN {v_tbl} vn_lo ON {k_lo} = vn_lo.k AND (sw.j + 1) = vn_lo.j AND sw.i = vn_lo.i
JOIN {v_tbl} vs_hi ON {k_hi} = vs_hi.k AND sw.j = vs_hi.j AND sw.i = vs_hi.i
JOIN {v_tbl} vn_hi ON {k_hi} = vn_hi.k AND (sw.j + 1) = vn_hi.j AND sw.i = vn_hi.i
ORDER BY sw.k, sw.j, sw.i
"""


# ---------------------------------------------------------------------------
# Stage 3: Split-explicit acoustic substep (with implicit Crank-Nicolson w/phi)
# ---------------------------------------------------------------------------


def sql_acoustic_p_inc(
    *,
    col_inc: str = "ac_col",
    mass_inc: str = "ac_mass",
    w_inc: str = "ac_w",
) -> str:
    """Linearized acoustic pressure increment ``p''`` on mass cells."""
    return f"""
SELECT
  m.k, m.j, m.i,
  ({GAMMA} * bm.pb) * (
    m.thp_p / bm.thb
    + c.mup_p / bc.mub
    + (vm.rdnw / (bc.mub * bm.alb)) * (whi.php_p - wlo.php_p)
  ) AS p_inc
FROM {mass_inc} m
JOIN {col_inc} c ON m.j = c.j AND m.i = c.i
JOIN base_col bc ON m.j = bc.j AND m.i = bc.i
JOIN base_mass bm ON m.k = bm.k AND m.j = bm.j AND m.i = bm.i
JOIN vert_mass vm ON m.k = vm.k
JOIN {w_inc} wlo ON m.k = wlo.k AND m.j = wlo.j AND m.i = wlo.i
JOIN {w_inc} whi ON (m.k + 1) = whi.k AND m.j = whi.j AND m.i = whi.i
ORDER BY m.k, m.j, m.i
"""


def sql_acoustic_u(
    cfg: ForecastConfig,
    dtau: float,
    *,
    u_inc: str = "ac_u",
    p_inc: str = "ac_p",
    ru_tbl: str = "tend_u",
) -> str:
    """Explicit forward acoustic substep for zonal velocity increment ``u''``."""
    nx = cfg.nx
    p = cfg.periodic
    i_l = f"((u.i + {nx - 1}) % {nx})" if p else "GREATEST(u.i - 1, 0)"
    i_r = f"(u.i % {nx})" if p else f"LEAST(u.i, {nx - 1})"
    mask = (
        "1.0" if p else f"CASE WHEN u.i = 0 OR u.i = {nx} THEN 0.0 ELSE 1.0 END"
    )
    return f"""
SELECT
  u.k, u.j, u.i,
  u.u_p + ({mask}) * ({dtau} / (0.5 * (bcl.mub + bcr.mub))) * (
    ru.ru
    - 0.5 * (bcl.msf + bcr.msf) * 0.5 * (bcl.mub + bcr.mub)
      * 0.5 * (bml.alb + bmr.alb) * (pr.p_inc - pl.p_inc) / {cfg.dx}
  ) AS u_p
FROM {u_inc} u
JOIN {ru_tbl} ru ON u.k = ru.k AND u.j = ru.j AND u.i = ru.i
JOIN base_col bcl ON u.j = bcl.j AND {i_l} = bcl.i
JOIN base_col bcr ON u.j = bcr.j AND {i_r} = bcr.i
JOIN base_mass bml ON u.k = bml.k AND u.j = bml.j AND {i_l} = bml.i
JOIN base_mass bmr ON u.k = bmr.k AND u.j = bmr.j AND {i_r} = bmr.i
JOIN {p_inc} pl ON u.k = pl.k AND u.j = pl.j AND {i_l} = pl.i
JOIN {p_inc} pr ON u.k = pr.k AND u.j = pr.j AND {i_r} = pr.i
ORDER BY u.k, u.j, u.i
"""


def sql_acoustic_v(
    cfg: ForecastConfig,
    dtau: float,
    *,
    v_inc: str = "ac_v",
    p_inc: str = "ac_p",
    rv_tbl: str = "tend_v",
) -> str:
    """Explicit forward acoustic substep for meridional velocity increment ``v''``."""
    ny = cfg.ny
    p = cfg.periodic
    j_s = f"((v.j + {ny - 1}) % {ny})" if p else "GREATEST(v.j - 1, 0)"
    j_n = f"(v.j % {ny})" if p else f"LEAST(v.j, {ny - 1})"
    mask = (
        "1.0" if p else f"CASE WHEN v.j = 0 OR v.j = {ny} THEN 0.0 ELSE 1.0 END"
    )
    return f"""
SELECT
  v.k, v.j, v.i,
  v.v_p + ({mask}) * ({dtau} / (0.5 * (bcs.mub + bcn.mub))) * (
    rv.rv
    - 0.5 * (bcs.msf + bcn.msf) * 0.5 * (bcs.mub + bcn.mub)
      * 0.5 * (bms.alb + bmn.alb) * (pn.p_inc - ps.p_inc) / {cfg.dy}
  ) AS v_p
FROM {v_inc} v
JOIN {rv_tbl} rv ON v.k = rv.k AND v.j = rv.j AND v.i = rv.i
JOIN base_col bcs ON {j_s} = bcs.j AND v.i = bcs.i
JOIN base_col bcn ON {j_n} = bcn.j AND v.i = bcn.i
JOIN base_mass bms ON v.k = bms.k AND {j_s} = bms.j AND v.i = bms.i
JOIN base_mass bmn ON v.k = bmn.k AND {j_n} = bmn.j AND v.i = bmn.i
JOIN {p_inc} ps ON v.k = ps.k AND {j_s} = ps.j AND v.i = ps.i
JOIN {p_inc} pn ON v.k = pn.k AND {j_n} = pn.j AND v.i = pn.i
ORDER BY v.k, v.j, v.i
"""


def sql_acoustic_mu_th(
    cfg: ForecastConfig,
    dtau: float,
    *,
    col_inc: str = "ac_col",
    mass_inc: str = "ac_mass",
    u_inc: str = "ac_u",
    v_inc: str = "ac_v",
    rmu_tbl: str = "tend_col",
    rth_tbl: str = "tend_mass",
) -> tuple[str, str, str]:
    """Update ``mu''``, ``Omega''``, and ``theta''`` using updated ``u'', v''``
    (forward-backward acoustic step, WRF Tech Note eq. 3.11)."""
    nx, ny = cfg.nx, cfg.ny
    p = cfg.periodic
    i_w = _idx("m.i", -1, nx, periodic=p)
    i_e = _idx("m.i", 1, nx, periodic=p)
    j_s = _idx("m.j", -1, ny, periodic=p)
    j_n = _idx("m.j", 1, ny, periodic=p)

    div_cte = f"""
div_inc AS (
  SELECT
    m.k, m.j, m.i,
    (bc.msf * bc.msf) * (
      (0.5 * (bc.mub + bc_e.mub) * u_e.u_p - 0.5 * (bc_w.mub + bc.mub) * u_w.u_p) / {cfg.dx}
      + (0.5 * (bc.mub + bc_n.mub) * v_n.v_p - 0.5 * (bc_s.mub + bc.mub) * v_s.v_p) / {cfg.dy}
    ) AS div
  FROM base_mass m
  JOIN base_col bc ON m.j = bc.j AND m.i = bc.i
  JOIN base_col bc_w ON m.j = bc_w.j AND {i_w} = bc_w.i
  JOIN base_col bc_e ON m.j = bc_e.j AND {i_e} = bc_e.i
  JOIN base_col bc_s ON {j_s} = bc_s.j AND m.i = bc_s.i
  JOIN base_col bc_n ON {j_n} = bc_n.j AND m.i = bc_n.i
  JOIN {u_inc} u_w ON m.k = u_w.k AND m.j = u_w.j AND m.i = u_w.i
  JOIN {u_inc} u_e ON m.k = u_e.k AND m.j = u_e.j AND (m.i + 1) = u_e.i
  JOIN {v_inc} v_s ON m.k = v_s.k AND m.j = v_s.j AND m.i = v_s.i
  JOIN {v_inc} v_n ON m.k = v_n.k AND (m.j + 1) = v_n.j AND m.i = v_n.i
)"""
    sql_col = f"""
WITH {div_cte},
col_div AS (
  SELECT d.j, d.i, SUM(vm.dnw * d.div) AS dmu
  FROM div_inc d JOIN vert_mass vm ON d.k = vm.k
  GROUP BY d.j, d.i
)
SELECT
  c.j, c.i,
  c.mup_p + {dtau} * (rmu.rmu + cd.dmu) AS mup_p
FROM {col_inc} c
JOIN {rmu_tbl} rmu ON c.j = rmu.j AND c.i = rmu.i
JOIN col_div cd ON c.j = cd.j AND c.i = cd.i
ORDER BY c.j, c.i
"""
    sql_omega = f"""
WITH {div_cte}
SELECT
  vo.kw AS k, d.j, d.i,
  SUM(vo.weight * d.div) AS omega_p
FROM vert_omega vo
JOIN div_inc d ON vo.k = d.k
GROUP BY vo.kw, d.j, d.i
ORDER BY vo.kw, d.j, d.i
"""
    km1 = _idx("m.k", -1, cfg.nz, periodic=False)
    kp1 = _idx("m.k", 1, cfg.nz, periodic=False)
    sql_mass = f"""
SELECT
  m.k, m.j, m.i,
  m.thp_p + ({dtau} / bc.mub) * (
    rt.rth
    - 0.5 * (om_lo.omega_p + om_hi.omega_p) * vm.rdnw
      * (0.5 * (bm_up.thb - bm_dn.thb))
  ) AS thp_p
FROM {mass_inc} m
JOIN {rth_tbl} rt ON m.k = rt.k AND m.j = rt.j AND m.i = rt.i
JOIN base_col bc ON m.j = bc.j AND m.i = bc.i
JOIN vert_mass vm ON m.k = vm.k
JOIN base_mass bm_dn ON {km1} = bm_dn.k AND m.j = bm_dn.j AND m.i = bm_dn.i
JOIN base_mass bm_up ON {kp1} = bm_up.k AND m.j = bm_up.j AND m.i = bm_up.i
JOIN ac_omega om_lo ON m.k = om_lo.k AND m.j = om_lo.j AND m.i = om_lo.i
JOIN ac_omega om_hi ON (m.k + 1) = om_hi.k AND m.j = om_hi.j AND m.i = om_hi.i
ORDER BY m.k, m.j, m.i
"""
    return sql_col, sql_omega, sql_mass


def sql_acoustic_w_phi(
    cfg: ForecastConfig,
    dtau: float,
    dt_id: int,
    *,
    col_inc: str = "ac_col",
    mass_inc: str = "ac_mass",
    w_inc: str = "ac_w",
    p_inc: str = "ac_p",
    rw_tbl: str = "tend_w",
) -> str:
    """Vertically implicit Crank-Nicolson solve for ``(w'', phi'')`` via
    the precomputed column inverse einsum ``ac_inv`` (WRF Tech Note §3.1.2)."""
    nz = cfg.nz
    beta_p = 0.5 * (1.0 + cfg.epssm)
    beta_m = 0.5 * (1.0 - cfg.epssm)
    k_lo = "(CASE WHEN sw.k - 1 < 0 THEN 0 ELSE sw.k - 1 END)"
    k_hi = f"(CASE WHEN sw.k > {nz - 1} THEN {nz - 1} ELSE sw.k END)"

    return f"""
WITH phi_star AS (
  -- Explicit portion of phi''^(n+1):
  -- phi''^n + dtau * (rph + g * beta_m * w''^n + alpha_b * omega'')
  -- (WRF-ARW Tech Note eq. 3.12: -omega''/mub * d(phb)/d(eta) = +alb * omega'')
  SELECT
    sw.k, sw.j, sw.i,
    CASE WHEN sw.k = 0 THEN 0.0
    ELSE sw.php_p + {dtau} * (
      tw.rph
      + {G * beta_m} * sw.w_p
      + 0.5 * (bmlo.alb + bmhi.alb) * om.omega_p
    )
    END AS php_s
  FROM {w_inc} sw
  JOIN {rw_tbl} tw ON sw.k = tw.k AND sw.j = tw.j AND sw.i = tw.i
  JOIN ac_omega om ON sw.k = om.k AND sw.j = om.j AND sw.i = om.i
  JOIN base_mass bmlo ON {k_lo} = bmlo.k AND sw.j = bmlo.j AND sw.i = bmlo.i
  JOIN base_mass bmhi ON {k_hi} = bmhi.k AND sw.j = bmhi.j AND sw.i = bmhi.i
),
p_star AS (
  -- Pressure increment using updated (mu'', theta'') and explicit phi_star
  SELECT
    m.k, m.j, m.i,
    ({GAMMA} * bm.pb) * (
      m.thp_p / bm.thb
      + c.mup_p / bc.mub
      + (vm.rdnw / (bc.mub * bm.alb)) * (phi_hi.php_s - phi_lo.php_s)
    ) AS p_s
  FROM {mass_inc} m
  JOIN {col_inc} c ON m.j = c.j AND m.i = c.i
  JOIN base_col bc ON m.j = bc.j AND m.i = bc.i
  JOIN base_mass bm ON m.k = bm.k AND m.j = bm.j AND m.i = bm.i
  JOIN vert_mass vm ON m.k = vm.k
  JOIN phi_star phi_lo ON m.k = phi_lo.k AND m.j = phi_lo.j AND m.i = phi_lo.i
  JOIN phi_star phi_hi ON (m.k + 1) = phi_hi.k AND m.j = phi_hi.j AND m.i = phi_hi.i
),
rhs_w AS (
  SELECT
    sw.k, sw.j, sw.i,
    CASE WHEN sw.k = 0 OR sw.k = {nz} THEN 0.0
    ELSE sw.w_p
      + ({dtau} / bc.mub) * tw.rw
      + ({dtau * G} / bc.mub) * (
          vw.rdn * (
            {beta_p} * (ps_hi.p_s - ps_lo.p_s)
            + {beta_m} * (po_hi.p_inc - po_lo.p_inc)
          )
          - c.mup_p
        )
    END AS rhs
  FROM {w_inc} sw
  JOIN vert_w vw ON sw.k = vw.k
  JOIN base_col bc ON sw.j = bc.j AND sw.i = bc.i
  JOIN {col_inc} c ON sw.j = c.j AND sw.i = c.i
  JOIN {rw_tbl} tw ON sw.k = tw.k AND sw.j = tw.j AND sw.i = tw.i
  JOIN p_star ps_lo ON {k_lo} = ps_lo.k AND sw.j = ps_lo.j AND sw.i = ps_lo.i
  JOIN p_star ps_hi ON {k_hi} = ps_hi.k AND sw.j = ps_hi.j AND sw.i = ps_hi.i
  JOIN {p_inc} po_lo ON {k_lo} = po_lo.k AND sw.j = po_lo.j AND sw.i = po_lo.i
  JOIN {p_inc} po_hi ON {k_hi} = po_hi.k AND sw.j = po_hi.j AND sw.i = po_hi.i
),
w_solved AS (
  -- Exact vertically implicit tridiagonal solve as a batched column einsum
  SELECT
    a.kw AS k, a.j, a.i,
    SUM(a.inv * r.rhs) AS w_p
  FROM ac_inv a
  JOIN rhs_w r ON a.j = r.j AND a.i = r.i AND a.kw2 = r.k
  WHERE a.dt_id = {dt_id}
  GROUP BY a.kw, a.j, a.i
)
SELECT
  w.k, w.j, w.i,
  w.w_p,
  CASE WHEN w.k = 0 THEN 0.0
  ELSE ps.php_s + {dtau * G * beta_p} * w.w_p
  END AS php_p
FROM w_solved w
JOIN phi_star ps ON w.k = ps.k AND w.j = ps.j AND w.i = ps.i
ORDER BY w.k, w.j, w.i
"""


# ---------------------------------------------------------------------------
# Stage 4: Kessler warm-rain microphysics (column physics in SQL)
# ---------------------------------------------------------------------------


def sql_kessler_microphysics(
    cfg: ForecastConfig,
    *,
    mass_tbl: str = "state_mass",
    eos_tbl: str = "diag_eos",
) -> str:
    """WRF Kessler warm-rain microphysics (``mp_physics = 1``) in SQL:
    Tetens saturation adjustment with latent heating, autoconversion
    (``qc -> qr``), accretion, rain evaporation, and vertical fallout."""
    nz = cfg.nz
    dt = cfg.dt
    kp1 = f"LEAST(m.k + 1, {nz - 1})"
    # Standard Kessler constants (WRF phys/module_mp_kessler.F)
    k1 = 0.001  # autoconversion rate [s^-1]
    qc_thresh = 0.001  # cloud water autoconversion threshold [kg/kg]
    k2 = 2.2  # accretion coefficient
    v_rain = 4.0  # nominal raindrop terminal velocity [m/s]
    return f"""
WITH thermo AS (
  SELECT
    m.k, m.j, m.i,
    m.thp,
    GREATEST(m.qv, 0.0) AS qv,
    GREATEST(m.qc, 0.0) AS qc,
    GREATEST(m.qr, 0.0) AS qr,
    bm.thb,
    bm.pb + e.p_pert AS p_full,
    power(GREATEST((bm.pb + e.p_pert) / {P0}, 1e-4), {RCP}) AS exner,
    (bm.thb + m.thp) * power(GREATEST((bm.pb + e.p_pert) / {P0}, 1e-4), {RCP}) AS temp_k,
    -- Saturation vapor mixing ratio via Tetens formula
    (380.0 / GREATEST(bm.pb + e.p_pert, 100.0))
      * exp(17.27 * (
          (bm.thb + m.thp) * power(GREATEST((bm.pb + e.p_pert) / {P0}, 1e-4), {RCP})
          - 273.15
        ) / GREATEST(
          (bm.thb + m.thp) * power(GREATEST((bm.pb + e.p_pert) / {P0}, 1e-4), {RCP})
          - 35.86, 10.0
        )) AS qvs
  FROM {mass_tbl} m
  JOIN base_mass bm ON m.k = bm.k AND m.j = bm.j AND m.i = bm.i
  JOIN {eos_tbl} e ON m.k = e.k AND m.j = e.j AND m.i = e.i
),
micro AS (
  SELECT
    k, j, i, thp, exner,
    -- Condensation (>0) or cloud evaporation (<0), clamped so qc >= 0
    CASE
      WHEN qv > qvs THEN (qv - qvs) / (1.0 + ({LV} / {CP}) * qvs * 4093.0 / power(GREATEST(temp_k - 35.86, 10.0), 2))
      ELSE -LEAST(qc, qvs - qv)
    END AS dcond,
    -- Autoconversion + accretion (qc -> qr)
    LEAST(
      qc,
      {dt} * ({k1} * GREATEST(qc - {qc_thresh}, 0.0) + {k2} * qc * power(GREATEST(qr, 0.0), 0.875))
    ) AS dprod,
    qv, qc, qr
  FROM thermo
),
adjusted AS (
  SELECT
    k, j, i,
    thp + ({LV} / ({CP} * exner)) * dcond AS thp,
    GREATEST(qv - dcond, 0.0) AS qv,
    GREATEST(qc + dcond - dprod, 0.0) AS qc,
    GREATEST(qr + dprod, 0.0) AS qr
  FROM micro
)
-- Rain sedimentation (upwind vertical fallout with terminal velocity v_rain)
SELECT
  m.k, m.j, m.i,
  m.thp,
  m.qv,
  m.qc,
  GREATEST(
    m.qr + LEAST(0.5, {dt * v_rain} / GREATEST((bw_hi.phb - bw_lo.phb) / {G}, 50.0))
      * ((CASE WHEN m.k = {nz - 1} THEN 0.0 ELSE m_up.qr END) - m.qr),
    0.0
  ) AS qr
FROM adjusted m
JOIN adjusted m_up ON {kp1} = m_up.k AND m.j = m_up.j AND m.i = m_up.i
JOIN base_w bw_lo ON m.k = bw_lo.k AND m.j = bw_lo.j AND m.i = bw_lo.i
JOIN base_w bw_hi ON (m.k + 1) = bw_hi.k AND m.j = bw_hi.j AND m.i = bw_hi.i
ORDER BY m.k, m.j, m.i
"""


# ---------------------------------------------------------------------------
# Stage 5: Full RK3 step driver over any SQL Host (DataFusion / EinFold / DuckDB)
# ---------------------------------------------------------------------------


def _table_to_ds(rows, dims: list[str]) -> xr.Dataset:
    return xql.to_dataset(rows, dims=dims)


def _diff_ds(
    a: xr.Dataset, b: xr.Dataset, rename: dict[str, str]
) -> xr.Dataset:
    """Compute ``a - b`` per variable, renamed for acoustic perturbations
    ``q'' = q^t - q^{t*}`` (WRF-ARW Tech Note §3.1.2)."""
    data_vars = {}
    for old, new in rename.items():
        da = a[old]
        data_vars[new] = (
            da.dims,
            np.asarray(da.values - b[old].values, dtype=np.float64),
        )
    return xr.Dataset(data_vars, coords=da.coords)


def run_sql_rk3_step(
    host,
    cfg: ForecastConfig,
    *,
    variational: bool | None = None,
) -> dict[str, xr.Dataset]:
    """Advance the registered WRF-ARW state tables by one full RK3 step
    (``cfg.dt``) using pure SQL on ``host`` (DataFusion, EinFold, or DuckDB).

    When ``variational`` is ``True`` (the default whenever
    ``host.differentiates`` is ``True``), vertical buoyancy/PGF, horizontal
    C-grid PGF, and horizontal Laplacian diffusion are derived directly via
    ``ddx`` ``grad()`` of the atmospheric energy functionals (``wrf_energy``,
    ``wrf_pwork``, and ``wrf_dirichlet``).
    """
    use_variational = (
        bool(getattr(host, "differentiates", False))
        if variational is None
        else bool(variational)
    )
    if use_variational and not getattr(host, "differentiates", False):
        raise RuntimeError(
            "variational WRF-ARW formulation requires ddx (install xarray-sql[ml])"
        )

    # Snapshot time-t prognostic state tables so every RK3 stage integrates
    # forward from time t using the latest stage's slow tendencies.
    col_t = _table_to_ds(
        host.query("SELECT j, i, mup FROM state_col ORDER BY j, i"), ["j", "i"]
    )
    mass_t = _table_to_ds(
        host.query(
            "SELECT k, j, i, thp, qv, qc, qr FROM state_mass ORDER BY k, j, i"
        ),
        ["k", "j", "i"],
    )
    u_t = _table_to_ds(
        host.query("SELECT k, j, i, u FROM state_u ORDER BY k, j, i"),
        ["k", "j", "i"],
    )
    v_t = _table_to_ds(
        host.query("SELECT k, j, i, v FROM state_v ORDER BY k, j, i"),
        ["k", "j", "i"],
    )
    w_t = _table_to_ds(
        host.query("SELECT k, j, i, w, php FROM state_w ORDER BY k, j, i"),
        ["k", "j", "i"],
    )
    host.load("t0_col", col_t)
    host.load("t0_mass", mass_t)
    host.load("t0_u", u_t)
    host.load("t0_v", v_t)
    host.load("t0_w", w_t)

    # Track the latest RK3 stage estimate t* (equals time-t on stage 1).
    col_star, mass_star, u_star, v_star, w_star = (
        col_t,
        mass_t,
        u_t,
        v_t,
        w_t,
    )

    for stage_idx, dt_stage, n_sub, dtau in cfg.stage_specs:
        dt_id = 0 if stage_idx == 1 else 1

        # 1. Diagnose EOS, coupled horizontal divergence, and vertical Omega at t*
        host.load(
            "diag_eos",
            _table_to_ds(host.query(sql_diagnose_eos(cfg)), ["k", "j", "i"]),
        )
        host.load(
            "diag_div",
            _table_to_ds(
                host.query(sql_coupled_flux_div(cfg)), ["k", "j", "i"]
            ),
        )
        host.load(
            "diag_omega",
            _table_to_ds(host.query(sql_diagnose_omega()), ["k", "j", "i"]),
        )

        # 1b. Variational energy gradients via ddx (conservative forces + diffusion)
        if use_variational:
            host.load(
                "var_force_w",
                _table_to_ds(
                    host.query(sql_variational_vertical_force()),
                    ["k", "j", "i"],
                ),
            )
            host.load(
                "var_pgf_u",
                _table_to_ds(
                    host.query(sql_variational_pgf_u(cfg)), ["k", "j", "i"]
                ),
            )
            host.load(
                "var_pgf_v",
                _table_to_ds(
                    host.query(sql_variational_pgf_v(cfg)), ["k", "j", "i"]
                ),
            )
            if cfg.kh > 0.0:
                host.load(
                    "var_diff_thp",
                    _table_to_ds(
                        host.query(sql_variational_diff_thp(cfg)),
                        ["k", "j", "i"],
                    ),
                )

        # 2. Compute slow tendencies at t*
        host.load(
            "tend_col",
            _table_to_ds(host.query(sql_rmu_tendency()), ["j", "i"]),
        )
        host.load(
            "tend_mass",
            _table_to_ds(
                host.query(sql_tend_mass(cfg, variational=use_variational)),
                ["k", "j", "i"],
            ),
        )
        host.load(
            "tend_u",
            _table_to_ds(
                host.query(sql_tend_u(cfg, variational=use_variational)),
                ["k", "j", "i"],
            ),
        )
        host.load(
            "tend_v",
            _table_to_ds(
                host.query(sql_tend_v(cfg, variational=use_variational)),
                ["k", "j", "i"],
            ),
        )
        host.load(
            "tend_w",
            _table_to_ds(
                host.query(sql_tend_w_phi(cfg, variational=use_variational)),
                ["k", "j", "i"],
            ),
        )

        # 3. Initialize acoustic perturbations relative to t*: q'' = q^t - q^{t*}
        # (WRF Tech Note §3.1.2: zero on stage 1; removes t* PG double-counting
        # on stages 2 and 3).
        host.load("ac_col", _diff_ds(col_t, col_star, {"mup": "mup_p"}))
        host.load("ac_mass", _diff_ds(mass_t, mass_star, {"thp": "thp_p"}))
        host.load("ac_u", _diff_ds(u_t, u_star, {"u": "u_p"}))
        host.load("ac_v", _diff_ds(v_t, v_star, {"v": "v_p"}))
        host.load("ac_w", _diff_ds(w_t, w_star, {"w": "w_p", "php": "php_p"}))

        # 4. Run n_sub acoustic substeps
        for _ in range(n_sub):
            host.load(
                "ac_p",
                _table_to_ds(host.query(sql_acoustic_p_inc()), ["k", "j", "i"]),
            )
            host.load(
                "ac_u",
                _table_to_ds(
                    host.query(sql_acoustic_u(cfg, dtau)), ["k", "j", "i"]
                ),
            )
            host.load(
                "ac_v",
                _table_to_ds(
                    host.query(sql_acoustic_v(cfg, dtau)), ["k", "j", "i"]
                ),
            )
            sql_ac_col, sql_ac_omega, sql_ac_mass = sql_acoustic_mu_th(
                cfg, dtau
            )
            host.load(
                "ac_col",
                _table_to_ds(host.query(sql_ac_col), ["j", "i"]),
            )
            host.load(
                "ac_omega",
                _table_to_ds(host.query(sql_ac_omega), ["k", "j", "i"]),
            )
            host.load(
                "ac_mass",
                _table_to_ds(host.query(sql_ac_mass), ["k", "j", "i"]),
            )
            host.load(
                "ac_w",
                _table_to_ds(
                    host.query(sql_acoustic_w_phi(cfg, dtau, dt_id)),
                    ["k", "j", "i"],
                ),
            )

        # 5. Fold acoustic perturbations back into t* state: q_new = q^{t*} + q''
        # (+ Davies LBC relaxation on regional domains).
        relax_expr = (
            "(1.0 - bc.relax) * ({val}) + bc.relax * ({lbc})"
            if not cfg.periodic
            else "({val})"
        )
        new_col = _table_to_ds(
            host.query(
                f"SELECT s.j, s.i, "
                f"{relax_expr.format(val='s.mup + a.mup_p', lbc='l.mup')} AS mup "
                f"FROM state_col s JOIN ac_col a ON s.j = a.j AND s.i = a.i "
                f"JOIN base_col bc ON s.j = bc.j AND s.i = bc.i "
                f"JOIN lbc_col l ON s.j = l.j AND s.i = l.i "
                f"ORDER BY s.j, s.i"
            ),
            ["j", "i"],
        )
        moist_upd = (
            f"GREATEST(t.qv + ({dt_stage} / bc.mub) * tm.rqv, 0.0) AS qv, "
            f"GREATEST(t.qc + ({dt_stage} / bc.mub) * tm.rqc, 0.0) AS qc, "
            f"GREATEST(t.qr + ({dt_stage} / bc.mub) * tm.rqr, 0.0) AS qr"
            if cfg.physics == "kessler"
            else "t.qv, t.qc, t.qr"
        )
        new_mass = _table_to_ds(
            host.query(
                f"SELECT s.k, s.j, s.i, "
                f"{relax_expr.format(val='s.thp + a.thp_p', lbc='l.thp')} AS thp, "
                f"{moist_upd} "
                f"FROM state_mass s "
                f"JOIN t0_mass t ON s.k = t.k AND s.j = t.j AND s.i = t.i "
                f"JOIN ac_mass a ON s.k = a.k AND s.j = a.j AND s.i = a.i "
                f"JOIN tend_mass tm ON s.k = tm.k AND s.j = tm.j AND s.i = tm.i "
                f"JOIN base_col bc ON s.j = bc.j AND s.i = bc.i "
                f"JOIN lbc_mass l ON s.k = l.k AND s.j = l.j AND s.i = l.i "
                f"ORDER BY s.k, s.j, s.i"
            ),
            ["k", "j", "i"],
        )
        # Keep periodic face nx == face 0 identically
        u_wrap = (
            f"CASE WHEN s.i = {cfg.nx} THEN 0 ELSE s.i END"
            if cfg.periodic
            else "s.i"
        )
        v_wrap = (
            f"CASE WHEN s.j = {cfg.ny} THEN 0 ELSE s.j END"
            if cfg.periodic
            else "s.j"
        )
        new_u = _table_to_ds(
            host.query(
                f"SELECT s.k, s.j, s.i, "
                f"{relax_expr.format(val='s.u + a.u_p', lbc='l.u')} AS u "
                f"FROM state_u s "
                f"JOIN ac_u a ON s.k = a.k AND s.j = a.j AND {u_wrap} = a.i "
                f"JOIN base_col bc ON s.j = bc.j AND LEAST(s.i, {cfg.nx - 1}) = bc.i "
                f"JOIN lbc_u l ON s.k = l.k AND s.j = l.j AND s.i = l.i "
                f"ORDER BY s.k, s.j, s.i"
            ),
            ["k", "j", "i"],
        )
        new_v = _table_to_ds(
            host.query(
                f"SELECT s.k, s.j, s.i, "
                f"{relax_expr.format(val='s.v + a.v_p', lbc='l.v')} AS v "
                f"FROM state_v s "
                f"JOIN ac_v a ON s.k = a.k AND {v_wrap} = a.j AND s.i = a.i "
                f"JOIN base_col bc ON LEAST(s.j, {cfg.ny - 1}) = bc.j AND s.i = bc.i "
                f"JOIN lbc_v l ON s.k = l.k AND s.j = l.j AND s.i = l.i "
                f"ORDER BY s.k, s.j, s.i"
            ),
            ["k", "j", "i"],
        )
        new_w = _table_to_ds(
            host.query(
                "SELECT s.k, s.j, s.i, s.w + a.w_p AS w, s.php + a.php_p AS php "
                "FROM state_w s JOIN ac_w a ON s.k = a.k AND s.j = a.j AND s.i = a.i "
                "ORDER BY s.k, s.j, s.i"
            ),
            ["k", "j", "i"],
        )

        host.load("state_col", new_col)
        host.load("state_mass", new_mass)
        host.load("state_u", new_u)
        host.load("state_v", new_v)
        host.load("state_w", new_w)
        col_star, mass_star, u_star, v_star, w_star = (
            new_col,
            new_mass,
            new_u,
            new_v,
            new_w,
        )

    # 6. Post-RK3 column microphysics (WRF solve_em non-timesplit slot)
    if cfg.physics == "kessler":
        host.load(
            "diag_eos",
            _table_to_ds(host.query(sql_diagnose_eos(cfg)), ["k", "j", "i"]),
        )
        new_mass = _table_to_ds(
            host.query(sql_kessler_microphysics(cfg)), ["k", "j", "i"]
        )
        host.load("state_mass", new_mass)

    return {
        "state_col": new_col,
        "state_mass": new_mass,
        "state_u": new_u,
        "state_v": new_v,
        "state_w": new_w,
    }


# ---------------------------------------------------------------------------
# Unified single-statement RK3 Stage-1 view (for 4D-Var & adjoint sensitivity)
# ---------------------------------------------------------------------------


def sql_rk3_stage1_view(
    cfg: ForecastConfig,
    dt_step: float | None = None,
    *,
    view_name: str = "wrf_stage1",
) -> str:
    """Create the single-statement WRF-ARW RK3 Stage-1 view (``wrf_stage1``)
    by composing the canonical ``sql_eos_cte`` with the vertically implicit
    Crank-Nicolson ``ac_inv`` solve and 3D transport/diffusion over the 1D
    neighbor tables ``shift_i``, ``shift_j``, ``shift_k``.

    Because every operator is composed in one relational view without Python
    materialization boundaries, ``ddx`` differentiates right through it
    (``grad(loss, state_mass.thp)`` for 4D-Var assimilation and adjoint
    sensitivity) identically on DataFusion, EinFold, and DuckDB.
    """
    dt = cfg.dt / 3.0 if dt_step is None else dt_step
    nz = cfg.nz
    beta_p = 0.5 * (1.0 + cfg.epssm)
    eos_body = sql_eos_cte().strip()

    return f"""
CREATE OR REPLACE VIEW {view_name} AS
WITH eos AS (
{eos_body}
),
rhs_w AS (
  -- Vertical buoyancy & pressure-gradient forcing on interior w-levels 1..nz-1
  -- (boundary levels k=0 and k=nz have w=0 identically; absent rows contribute 0).
  SELECT
    sw.k, sw.j, sw.i,
    sw.w + ({dt * G} / bc.mub) * (vw.rdn * (ehi.p_pert - elo.p_pert) - sc.mup) AS rhs
  FROM state_w sw
  JOIN vert_w vw ON sw.k = vw.k
  JOIN base_col bc ON sw.j = bc.j AND sw.i = bc.i
  JOIN state_col sc ON sw.j = sc.j AND sw.i = sc.i
  JOIN eos elo ON (sw.k - 1) = elo.k AND sw.j = elo.j AND sw.i = elo.i
  JOIN eos ehi ON sw.k = ehi.k AND sw.j = ehi.j AND sw.i = ehi.i
  WHERE sw.k > 0 AND sw.k < {nz}
),
w_next AS (
  -- Vertically implicit Crank-Nicolson w solve via ac_inv column einsum
  SELECT
    a.kw AS k, a.j, a.i,
    SUM(a.inv * r.rhs) AS w
  FROM ac_inv a
  JOIN rhs_w r ON a.j = r.j AND a.i = r.i AND a.kw2 = r.k
  WHERE a.dt_id = 0
  GROUP BY a.kw, a.j, a.i
)
-- Next potential temperature perturbation (3D transport + horizontal diffusion)
SELECT
  m.k, m.j, m.i,
  m.thp
  - {dt} * (
      0.5 * (u_w.u + u_e.u) * (m_e.thp - m_w.thp) / (2.0 * {cfg.dx})
      + 0.5 * (v_s.v + v_n.v) * (m_n.thp - m_s.thp) / (2.0 * {cfg.dy})
      + 0.5 * (w_lo.w + w_hi.w)
        * ((bm_up.thb + m_up.thp) - (bm_dn.thb + m_dn.thp))
        / ((bw_hi.phb - bw_lo.phb) / {G})
    )
  + {dt * cfg.kh} * (
      (m_e.thp - 2.0 * m.thp + m_w.thp) / {cfg.dx * cfg.dx}
      + (m_n.thp - 2.0 * m.thp + m_s.thp) / {cfg.dy * cfg.dy}
    ) AS thp,
  0.5 * (w_lo.w + w_hi.w) AS w_mid,
  e.p_pert + {dt * G * beta_p} * (w_hi.w - w_lo.w) AS p_pert
FROM state_mass m
JOIN shift_i si ON m.i = si.i
JOIN shift_j sj ON m.j = sj.j
JOIN shift_k sk ON m.k = sk.k
JOIN eos e ON m.k = e.k AND m.j = e.j AND m.i = e.i
JOIN state_mass m_w ON m.k = m_w.k AND m.j = m_w.j AND si.prev = m_w.i
JOIN state_mass m_e ON m.k = m_e.k AND m.j = m_e.j AND si.next = m_e.i
JOIN state_mass m_s ON m.k = m_s.k AND sj.prev = m_s.j AND m.i = m_s.i
JOIN state_mass m_n ON m.k = m_n.k AND sj.next = m_n.j AND m.i = m_n.i
JOIN state_mass m_dn ON sk.prev = m_dn.k AND m.j = m_dn.j AND m.i = m_dn.i
JOIN state_mass m_up ON sk.next = m_up.k AND m.j = m_up.j AND m.i = m_up.i
JOIN base_mass bm_dn ON sk.prev = bm_dn.k AND m.j = bm_dn.j AND m.i = bm_dn.i
JOIN base_mass bm_up ON sk.next = bm_up.k AND m.j = bm_up.j AND m.i = bm_up.i
JOIN base_w bw_lo ON m.k = bw_lo.k AND m.j = bw_lo.j AND m.i = bw_lo.i
JOIN base_w bw_hi ON (m.k + 1) = bw_hi.k AND m.j = bw_hi.j AND m.i = bw_hi.i
JOIN state_u u_w ON m.k = u_w.k AND m.j = u_w.j AND m.i = u_w.i
JOIN state_u u_e ON m.k = u_e.k AND m.j = u_e.j AND (m.i + 1) = u_e.i
JOIN state_v v_s ON m.k = v_s.k AND m.j = v_s.j AND m.i = v_s.i
JOIN state_v v_n ON m.k = v_n.k AND (m.j + 1) = v_n.j AND m.i = v_n.i
JOIN w_next w_lo ON m.k = w_lo.k AND m.j = w_lo.j AND m.i = w_lo.i
JOIN w_next w_hi ON (m.k + 1) = w_hi.k AND m.j = w_hi.j AND m.i = w_hi.i
"""
