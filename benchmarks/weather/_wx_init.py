"""WRF-ARW grid construction and cloud-native initialization from dynamical.org.

Builds hydrostatically balanced Arakawa C-grid tables for the SQL WRF-ARW
dynamical core (matching WRF-ARW Technical Note §2–3 and WOOF-ArWen's
``DomainState`` layout) from two sources:

1. **Cloud-native real weather via dynamical.org** (https://dynamical.org):
   - ``hrrr``: ``noaa-hrrr-analysis-virtual`` (3 km CONUS Lambert grid,
     50 native terrain-following model levels + surface pressure/orography).
   - ``gfs``: ``noaa-gfs-analysis-virtual`` (0.25° global lat/lon grid,
     pressure levels + surface pressure/orography).
   Only the requested regional bounding box and timestamps are read from the
   cloud Icechunk/Zarr store.

2. **Deterministic idealized WRF-ARW test cases** (zero network, fast CI):
   - ``bubble``: 3D rising warm thermal bubble (Skamarock & Klemp / Robert
     1993 benchmark), dry or with a moist boundary layer for Kessler warm-rain
     cloud and precipitation formation.
   - ``baroclinic``: mid-latitude zonal jet with Coriolis forcing and a warm
     frontal perturbation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import xarray as xr

# Physical constants (WRF module_model_constants.F / woof/core/constants.py)
G = 9.81  # gravitational acceleration [m s^-2]
RD = 287.0  # dry air gas constant [J kg^-1 K^-1]
CP = 1004.5  # specific heat at constant pressure [J kg^-1 K^-1]
CV = CP - RD  # specific heat at constant volume [717.5 J kg^-1 K^-1]
GAMMA = CP / CV  # ratio of specific heats [1.4]
RCP = RD / CP  # R_d / c_p [~0.285714]
CVCP = CV / CP  # c_v / c_p [~0.714286]
P0 = 100_000.0  # reference pressure [Pa]
LV = 2.5e6  # latent heat of vaporization [J kg^-1]
OMEGA_EARTH = 7.292115e-5  # Earth rotation rate [rad s^-1]
EARTH_RADIUS = 6_371_000.0  # mean Earth radius [m]

STATE_TABLES = ("state_col", "state_mass", "state_u", "state_v", "state_w")
STATIC_TABLES = (
    "base_col",
    "base_mass",
    "base_w",
    "vert_mass",
    "vert_w",
    "vert_omega",
    "ac_inv",
    "shift_i",
    "shift_j",
    "shift_k",
    "lbc_col",
    "lbc_mass",
    "lbc_u",
    "lbc_v",
)


@dataclass(frozen=True)
class ForecastConfig:
    """Numerical and physical parameters for a WRF-ARW forecast run."""

    nz: int
    ny: int
    nx: int
    dx: float  # west-east grid spacing [m]
    dy: float  # south-north grid spacing [m]
    dt: float  # big RK3 time step [s]
    ns: int = 4  # acoustic substeps in RK3 stage 3 (even, >= 2)
    p_top: float = 5_000.0  # model top pressure [Pa]
    epssm: float = 0.1  # Crank-Nicolson acoustic off-centering (WRF epssm)
    kh: float = 250.0  # horizontal eddy diffusivity [m^2 s^-1]
    kv: float = 10.0  # vertical eddy diffusivity [m^2 s^-1]
    rayleigh_tau: float = 0.0  # upper-level w damping rate [s^-1]
    div_damp: float = 0.05  # 3D acoustic divergence damping coeff
    periodic: bool = True  # True for idealized, False for regional LBC
    physics: str = "dry"  # "dry" or "kessler"
    lbc_width: int = 2  # Davies lateral relaxation rim width (cells)

    @property
    def stage_specs(self) -> tuple[tuple[int, float, int, float], ...]:
        """Wicker & Skamarock RK3 stages: (stage_idx, dt_stage, n_sub, dtau)."""
        ns_half = max(1, self.ns // 2)
        return (
            (1, self.dt / 3.0, 1, self.dt / 3.0),
            (2, self.dt / 2.0, ns_half, (self.dt / 2.0) / ns_half),
            (3, self.dt, self.ns, self.dt / self.ns),
        )


@dataclass
class WrfTables:
    """All prognostic, static, metric and boundary tables as xarray Datasets."""

    config: ForecastConfig
    datasets: dict[str, xr.Dataset]
    metadata: dict[str, Any] = field(default_factory=dict)

    def load_into(self, host) -> None:
        """Register every table on ``host`` via xarray-sql."""
        for name, ds in self.datasets.items():
            host.load(name, ds)


def build_vertical_metrics(
    eta_w: np.ndarray,
) -> tuple[xr.Dataset, xr.Dataset, xr.Dataset]:
    """Compute WRF 1D vertical eta metrics and exact discrete Omega operator.

    ``eta_w`` has length ``nz + 1`` decreasing monotonically from 1.0 (surface)
    to 0.0 (model top).
    """
    eta_w = np.asarray(eta_w, dtype=np.float64)
    nz = len(eta_w) - 1
    eta_m = 0.5 * (eta_w[:-1] + eta_w[1:])
    dnw = eta_w[1:] - eta_w[:-1]  # negative
    rdnw = 1.0 / dnw  # negative

    # Metrics at w-levels 0..nz (interior levels 1..nz-1 carry active values;
    # boundary levels 0 and nz carry 0 so joins remain complete and finite).
    dn = np.zeros(nz + 1, dtype=np.float64)
    rdn = np.zeros(nz + 1, dtype=np.float64)
    fnp = np.zeros(nz + 1, dtype=np.float64)
    fnm = np.zeros(nz + 1, dtype=np.float64)
    for kw in range(1, nz):
        dn[kw] = 0.5 * (dnw[kw] + dnw[kw - 1])
        rdn[kw] = 1.0 / dn[kw]
        fnp[kw] = 0.5 * dnw[kw - 1] / dn[kw]
        fnm[kw] = 0.5 * dnw[kw] / dn[kw]

    # Exact discrete vertical integration matrix for Omega(kw) from horizontal
    # mass divergence D(k):
    #   Omega(kw) = sum_{k=0}^{nz-1} dnw[k] * (1[k >= kw] - eta_w[kw]) * D(k)
    # Satisfies Omega(0) = Omega(nz) = 0 and d(mu)/dt + D(k) + d(Omega)/d(eta) = 0
    # to machine precision.
    omega_mat = np.zeros((nz + 1, nz), dtype=np.float64)
    for kw in range(nz + 1):
        for k in range(nz):
            heaviside = 1.0 if k >= kw else 0.0
            omega_mat[kw, k] = dnw[k] * (heaviside - eta_w[kw])

    vert_mass = xr.Dataset(
        {
            "eta_m": ("k", eta_m),
            "dnw": ("k", dnw),
            "rdnw": ("k", rdnw),
        },
        coords={"k": np.arange(nz, dtype=np.int64)},
    )
    vert_w = xr.Dataset(
        {
            "eta_w": ("k", eta_w),
            "dn": ("k", dn),
            "rdn": ("k", rdn),
            "fnp": ("k", fnp),
            "fnm": ("k", fnm),
        },
        coords={"k": np.arange(nz + 1, dtype=np.int64)},
    )
    vert_omega = xr.Dataset(
        {"weight": (("kw", "k"), omega_mat)},
        coords={
            "kw": np.arange(nz + 1, dtype=np.int64),
            "k": np.arange(nz, dtype=np.int64),
        },
    )
    return vert_mass, vert_w, vert_omega


def build_acoustic_inverse(
    config: ForecastConfig,
    mub: np.ndarray,
    pb: np.ndarray,
    alb: np.ndarray,
    vert_mass: xr.Dataset,
    vert_w: xr.Dataset,
) -> xr.Dataset:
    """Precompute per-column inverses of the vertically implicit Crank-Nicolson
    tridiagonal operator for ``w''`` (WRF-ARW Tech Note §3.1.2).

    Because the linearized vertical acoustic matrix ``A = I - (beta_+ dtau)^2 C``
    is a strictly diagonally dominant M-matrix that depends only on the static
    hydrostatic base state and ``dtau``, storing ``A^{-1}(stage_dt, j, i, kw, kw2)``
    lets every acoustic substep compute the exact vertically implicit solve as
    one relational einsum (differentiable by ddx and fusable by einfold).
    """
    nz, ny, nx = config.nz, config.ny, config.nx
    rdnw = vert_mass["rdnw"].values  # (nz,), negative
    rdn = vert_w["rdn"].values  # (nz+1,), negative on 1..nz-1
    beta_p = 0.5 * (1.0 + config.epssm)

    # Distinct acoustic step sizes across the 3 RK3 stages:
    # dt_id=0 -> stage 1 (dt/3); dt_id=1 -> stages 2 & 3 (dt/ns).
    dtaus = [config.dt / 3.0, config.dt / config.ns]
    inv = np.zeros((2, ny, nx, nz + 1, nz + 1), dtype=np.float64)

    for dt_id, dtau in enumerate(dtaus):
        coeff = (beta_p * dtau) ** 2
        for j in range(ny):
            for i in range(nx):
                mu0 = mub[j, i]
                # Positive vertical stiffness s_k = (g^2 * gamma * pb_k / (mu0^2 * alb_k)) * |rdnw_k|
                s = (
                    G * G * GAMMA * pb[:, j, i] / (mu0 * mu0 * alb[:, j, i])
                ) * (-rdnw)
                mat = np.eye(nz + 1, dtype=np.float64)
                for kw in range(1, nz):
                    rdn_abs = -rdn[kw]
                    # Upper-level Rayleigh sponge damping folded implicitly on w.
                    z_frac = 1.0 - vert_w["eta_w"].values[kw]
                    ray = (
                        config.rayleigh_tau
                        * max(0.0, (z_frac - 0.75) / 0.25) ** 2
                        if config.rayleigh_tau > 0.0
                        else 0.0
                    )
                    mat[kw, kw] = (
                        1.0 + dtau * ray + coeff * rdn_abs * (s[kw] + s[kw - 1])
                    )
                    if kw > 1:
                        mat[kw, kw - 1] = -coeff * rdn_abs * s[kw - 1]
                    if kw < nz - 1:
                        mat[kw, kw + 1] = -coeff * rdn_abs * s[kw]
                # Boundary rows kw=0 and kw=nz enforce w''=0 identically.
                mat_inv = np.linalg.inv(mat)
                mat_inv[0, :] = 0.0
                mat_inv[nz, :] = 0.0
                inv[dt_id, j, i] = mat_inv

    return xr.Dataset(
        {"inv": (("dt_id", "j", "i", "kw", "kw2"), inv)},
        coords={
            "dt_id": np.arange(2, dtype=np.int64),
            "j": np.arange(ny, dtype=np.int64),
            "i": np.arange(nx, dtype=np.int64),
            "kw": np.arange(nz + 1, dtype=np.int64),
            "kw2": np.arange(nz + 1, dtype=np.int64),
        },
    )


def build_hydrostatic_base(
    eta_w: np.ndarray,
    psfc_base: np.ndarray,
    ht: np.ndarray,
    thb: np.ndarray,
    p_top: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact discrete hydrostatic base state ``(mub, pb, alb, phb)``.

    Guarantees ``(phb[k+1] - phb[k]) / dnw[k] == -alb[k] * mub`` to machine
    precision, so a resting unperturbed atmosphere has zero tendency.
    """
    nz = len(eta_w) - 1
    ny, nx = psfc_base.shape
    eta_m = 0.5 * (eta_w[:-1] + eta_w[1:])
    dnw = eta_w[1:] - eta_w[:-1]

    mub = np.asarray(psfc_base, dtype=np.float64) - p_top
    pb = p_top + eta_m[:, None, None] * mub[None, :, :]
    alb = (RD * thb / P0) * np.power(pb / P0, -CVCP)

    phb = np.zeros((nz + 1, ny, nx), dtype=np.float64)
    phb[0] = G * ht
    for k in range(nz):
        phb[k + 1] = phb[k] - dnw[k] * alb[k] * mub
    return mub, pb, alb, phb


def _davies_relaxation_mask(
    ny: int, nx: int, width: int, periodic: bool
) -> np.ndarray:
    """Lateral boundary Davies relaxation weight in [0, 1] (0 in interior)."""
    if periodic or width <= 0:
        return np.zeros((ny, nx), dtype=np.float64)
    jj, ii = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
    dist = np.minimum.reduce([jj, ny - 1 - jj, ii, nx - 1 - ii])
    relax = np.where(
        dist < width, ((width - dist) / float(width)) ** 2 * 0.25, 0.0
    )
    return relax.astype(np.float64)


def _assemble_tables(
    config: ForecastConfig,
    *,
    eta_w: np.ndarray,
    mub: np.ndarray,
    ht: np.ndarray,
    f_cor: np.ndarray,
    msf: np.ndarray,
    thb: np.ndarray,
    pb: np.ndarray,
    alb: np.ndarray,
    phb: np.ndarray,
    qvb: np.ndarray,
    mup: np.ndarray,
    thp: np.ndarray,
    qv: np.ndarray,
    qc: np.ndarray,
    qr: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    php: np.ndarray,
    lbc_mup: np.ndarray | None = None,
    lbc_thp: np.ndarray | None = None,
    lbc_qv: np.ndarray | None = None,
    lbc_u: np.ndarray | None = None,
    lbc_v: np.ndarray | None = None,
    metadata: dict[str, Any] | None = None,
) -> WrfTables:
    """Package numpy C-grid fields into the standardized xarray-sql tables."""
    nz, ny, nx = config.nz, config.ny, config.nx
    vert_mass, vert_w, vert_omega = build_vertical_metrics(eta_w)
    ac_inv = build_acoustic_inverse(config, mub, pb, alb, vert_mass, vert_w)
    relax = _davies_relaxation_mask(ny, nx, config.lbc_width, config.periodic)

    k_m = np.arange(nz, dtype=np.int64)
    k_w = np.arange(nz + 1, dtype=np.int64)
    j_m = np.arange(ny, dtype=np.int64)
    j_v = np.arange(ny + 1, dtype=np.int64)
    i_m = np.arange(nx, dtype=np.int64)
    i_u = np.arange(nx + 1, dtype=np.int64)

    def _shift_1d(n: int, dim: str, *, periodic: bool) -> xr.Dataset:
        idx = np.arange(n, dtype=np.int64)
        if periodic:
            prev_idx = (idx - 1) % n
            next_idx = (idx + 1) % n
        else:
            prev_idx = np.maximum(idx - 1, 0)
            next_idx = np.minimum(idx + 1, n - 1)
        return xr.Dataset(
            {"prev": (dim, prev_idx), "next": (dim, next_idx)},
            coords={dim: idx},
        )

    datasets = {
        "state_col": xr.Dataset(
            {"mup": (("j", "i"), np.asarray(mup, dtype=np.float64))},
            coords={"j": j_m, "i": i_m},
        ),
        "state_mass": xr.Dataset(
            {
                "thp": (("k", "j", "i"), np.asarray(thp, dtype=np.float64)),
                "qv": (("k", "j", "i"), np.asarray(qv, dtype=np.float64)),
                "qc": (("k", "j", "i"), np.asarray(qc, dtype=np.float64)),
                "qr": (("k", "j", "i"), np.asarray(qr, dtype=np.float64)),
            },
            coords={"k": k_m, "j": j_m, "i": i_m},
        ),
        "state_u": xr.Dataset(
            {"u": (("k", "j", "i"), np.asarray(u, dtype=np.float64))},
            coords={"k": k_m, "j": j_m, "i": i_u},
        ),
        "state_v": xr.Dataset(
            {"v": (("k", "j", "i"), np.asarray(v, dtype=np.float64))},
            coords={"k": k_m, "j": j_v, "i": i_m},
        ),
        "state_w": xr.Dataset(
            {
                "w": (("k", "j", "i"), np.asarray(w, dtype=np.float64)),
                "php": (("k", "j", "i"), np.asarray(php, dtype=np.float64)),
            },
            coords={"k": k_w, "j": j_m, "i": i_m},
        ),
        "base_col": xr.Dataset(
            {
                "mub": (("j", "i"), np.asarray(mub, dtype=np.float64)),
                "ht": (("j", "i"), np.asarray(ht, dtype=np.float64)),
                "f_cor": (("j", "i"), np.asarray(f_cor, dtype=np.float64)),
                "msf": (("j", "i"), np.asarray(msf, dtype=np.float64)),
                "relax": (("j", "i"), relax),
            },
            coords={"j": j_m, "i": i_m},
        ),
        "base_mass": xr.Dataset(
            {
                "thb": (("k", "j", "i"), np.asarray(thb, dtype=np.float64)),
                "pb": (("k", "j", "i"), np.asarray(pb, dtype=np.float64)),
                "alb": (("k", "j", "i"), np.asarray(alb, dtype=np.float64)),
                "qvb": (("k", "j", "i"), np.asarray(qvb, dtype=np.float64)),
            },
            coords={"k": k_m, "j": j_m, "i": i_m},
        ),
        "base_w": xr.Dataset(
            {"phb": (("k", "j", "i"), np.asarray(phb, dtype=np.float64))},
            coords={"k": k_w, "j": j_m, "i": i_m},
        ),
        "vert_mass": vert_mass,
        "vert_w": vert_w,
        "vert_omega": vert_omega,
        "ac_inv": ac_inv,
        "shift_i": _shift_1d(nx, "i", periodic=config.periodic),
        "shift_j": _shift_1d(ny, "j", periodic=config.periodic),
        "shift_k": _shift_1d(nz, "k", periodic=False),
        "lbc_col": xr.Dataset(
            {
                "mup": (
                    ("j", "i"),
                    np.asarray(
                        mup if lbc_mup is None else lbc_mup, dtype=np.float64
                    ),
                )
            },
            coords={"j": j_m, "i": i_m},
        ),
        "lbc_mass": xr.Dataset(
            {
                "thp": (
                    ("k", "j", "i"),
                    np.asarray(
                        thp if lbc_thp is None else lbc_thp, dtype=np.float64
                    ),
                ),
                "qv": (
                    ("k", "j", "i"),
                    np.asarray(
                        qv if lbc_qv is None else lbc_qv, dtype=np.float64
                    ),
                ),
            },
            coords={"k": k_m, "j": j_m, "i": i_m},
        ),
        "lbc_u": xr.Dataset(
            {
                "u": (
                    ("k", "j", "i"),
                    np.asarray(u if lbc_u is None else lbc_u, dtype=np.float64),
                )
            },
            coords={"k": k_m, "j": j_m, "i": i_u},
        ),
        "lbc_v": xr.Dataset(
            {
                "v": (
                    ("k", "j", "i"),
                    np.asarray(v if lbc_v is None else lbc_v, dtype=np.float64),
                )
            },
            coords={"k": k_m, "j": j_v, "i": i_m},
        ),
    }
    return WrfTables(config=config, datasets=datasets, metadata=metadata or {})


# ---------------------------------------------------------------------------
# 1. Idealized WRF-ARW test cases (zero network, deterministic)
# ---------------------------------------------------------------------------


def init_warm_bubble(
    *,
    nz: int = 8,
    ny: int = 8,
    nx: int = 8,
    dx: float = 1000.0,
    dy: float = 1000.0,
    dt: float = 4.0,
    ns: int = 4,
    physics: str = "dry",
    amplitude_k: float = 2.0,
) -> WrfTables:
    """Classic WRF-ARW rising warm thermal bubble in a hydrostatic atmosphere.

    In ``dry`` mode, starts from a resting, neutrally stratified (300 K)
    atmosphere with a cosine-squared ``+2 K`` warm bubble centered near the
    lower third of the domain. In ``kessler`` mode, adds a humid boundary
    layer so adiabatic lifting inside the rising plume triggers saturation,
    cloud condensation, latent heating, and rain fallout.
    """
    config = ForecastConfig(
        nz=nz,
        ny=ny,
        nx=nx,
        dx=dx,
        dy=dy,
        dt=dt,
        ns=ns,
        p_top=10_000.0,
        kh=0.05 * dx * dx / max(dt, 1.0) * 0.05,
        kv=5.0,
        rayleigh_tau=0.005,
        periodic=True,
        physics=physics,
    )
    eta_w = np.linspace(1.0, 0.0, nz + 1)
    psfc_base = np.full((ny, nx), P0, dtype=np.float64)
    ht = np.zeros((ny, nx), dtype=np.float64)
    f_cor = np.zeros((ny, nx), dtype=np.float64)
    msf = np.ones((ny, nx), dtype=np.float64)

    # Mildly stratified base state (300 K at surface -> 315 K at top)
    eta_m = 0.5 * (eta_w[:-1] + eta_w[1:])
    thb_1d = 300.0 + 15.0 * (1.0 - eta_m)
    thb = np.broadcast_to(thb_1d[:, None, None], (nz, ny, nx)).copy()
    mub, pb, alb, phb = build_hydrostatic_base(
        eta_w, psfc_base, ht, thb, config.p_top
    )
    z_m = 0.5 * (phb[:-1] + phb[1:]) / G

    # Centered cosine-squared warm bubble
    cx = 0.5 * (nx - 1) * dx
    cy = 0.5 * (ny - 1) * dy
    z_top = float(np.max(z_m))
    cz = 0.28 * z_top
    rx = max(2.0 * dx, 0.22 * nx * dx)
    ry = max(2.0 * dy, 0.22 * ny * dy)
    rz = max(0.18 * z_top, 1200.0)

    x_1d = np.arange(nx, dtype=np.float64) * dx
    y_1d = np.arange(ny, dtype=np.float64) * dy
    dist = np.sqrt(
        ((x_1d[None, None, :] - cx) / rx) ** 2
        + ((y_1d[None, :, None] - cy) / ry) ** 2
        + ((z_m - cz) / rz) ** 2
    )
    thp = np.where(
        dist < 1.0, amplitude_k * np.cos(0.5 * np.pi * dist) ** 2, 0.0
    )

    # Optional moist boundary layer for Kessler warm-rain physics
    if physics == "kessler":
        qv = 0.016 * np.exp(-z_m / 2500.0) + np.where(
            dist < 1.0, 0.004 * np.cos(0.5 * np.pi * dist) ** 2, 0.0
        )
    else:
        qv = np.zeros((nz, ny, nx), dtype=np.float64)

    return _assemble_tables(
        config,
        eta_w=eta_w,
        mub=mub,
        ht=ht,
        f_cor=f_cor,
        msf=msf,
        thb=thb,
        pb=pb,
        alb=alb,
        phb=phb,
        qvb=qv.copy(),
        mup=np.zeros((ny, nx), dtype=np.float64),
        thp=thp,
        qv=qv,
        qc=np.zeros((nz, ny, nx), dtype=np.float64),
        qr=np.zeros((nz, ny, nx), dtype=np.float64),
        u=np.zeros((nz, ny, nx + 1), dtype=np.float64),
        v=np.zeros((nz, ny + 1, nx), dtype=np.float64),
        w=np.zeros((nz + 1, ny, nx), dtype=np.float64),
        php=np.zeros((nz + 1, ny, nx), dtype=np.float64),
        metadata={"source": "idealized:warm_bubble", "physics": physics},
    )


def init_baroclinic_jet(
    *,
    nz: int = 8,
    ny: int = 12,
    nx: int = 12,
    dx: float = 25_000.0,
    dy: float = 25_000.0,
    dt: float = 60.0,
    ns: int = 6,
    physics: str = "dry",
) -> WrfTables:
    """Mid-latitude zonal jet with Coriolis forcing and a warm frontal wave."""
    config = ForecastConfig(
        nz=nz,
        ny=ny,
        nx=nx,
        dx=dx,
        dy=dy,
        dt=dt,
        ns=ns,
        p_top=5_000.0,
        kh=5_000.0,
        kv=10.0,
        rayleigh_tau=0.001,
        periodic=True,
        physics=physics,
    )
    eta_w = np.linspace(1.0, 0.0, nz + 1)
    eta_m = 0.5 * (eta_w[:-1] + eta_w[1:])
    psfc_base = np.full((ny, nx), P0, dtype=np.float64)
    ht = np.zeros((ny, nx), dtype=np.float64)
    f0 = 2.0 * OMEGA_EARTH * np.sin(np.deg2rad(45.0))
    f_cor = np.full((ny, nx), f0, dtype=np.float64)
    msf = np.ones((ny, nx), dtype=np.float64)

    thb_1d = 290.0 + 50.0 * (1.0 - eta_m) ** 1.3
    thb = np.broadcast_to(thb_1d[:, None, None], (nz, ny, nx)).copy()
    mub, pb, alb, phb = build_hydrostatic_base(
        eta_w, psfc_base, ht, thb, config.p_top
    )

    y_norm = np.linspace(0.0, 1.0, ny)
    x_norm = np.linspace(0.0, 1.0, nx)
    jet_v = np.sin(np.pi * (1.0 - eta_m)) ** 1.5
    jet_y = np.sin(np.pi * y_norm) ** 2
    u_mass = 25.0 * jet_v[:, None, None] * jet_y[None, :, None]
    u = np.zeros((nz, ny, nx + 1), dtype=np.float64)
    u[:, :, :-1] = u_mass
    u[:, :, -1] = u_mass[:, :, 0]

    # Meridional temperature gradient + localized zonal wave perturbation
    thp = -6.0 * (y_norm[None, :, None] - 0.5) + 1.5 * np.sin(
        2.0 * np.pi * x_norm[None, None, :]
    ) * jet_y[None, :, None] * np.sin(np.pi * eta_m[:, None, None])
    qv = (
        0.010 * (eta_m[:, None, None] ** 2) * np.ones((1, ny, nx))
        if physics == "kessler"
        else np.zeros((nz, ny, nx), dtype=np.float64)
    )
    return _assemble_tables(
        config,
        eta_w=eta_w,
        mub=mub,
        ht=ht,
        f_cor=f_cor,
        msf=msf,
        thb=thb,
        pb=pb,
        alb=alb,
        phb=phb,
        qvb=qv.copy(),
        mup=np.zeros((ny, nx), dtype=np.float64),
        thp=thp,
        qv=qv,
        qc=np.zeros((nz, ny, nx), dtype=np.float64),
        qr=np.zeros((nz, ny, nx), dtype=np.float64),
        u=u,
        v=np.zeros((nz, ny + 1, nx), dtype=np.float64),
        w=np.zeros((nz + 1, ny, nx), dtype=np.float64),
        php=np.zeros((nz + 1, ny, nx), dtype=np.float64),
        metadata={"source": "idealized:baroclinic_jet", "physics": physics},
    )


# ---------------------------------------------------------------------------
# 2. First-class cloud-native initialization from dynamical.org
# ---------------------------------------------------------------------------


def _interp_profile_to_eta(
    p_src: np.ndarray,
    field_src: np.ndarray,
    p_target: np.ndarray,
) -> np.ndarray:
    """Log-pressure vertical interpolation of a 3D field ``(nz_src, ny, nx)``
    onto WRF target mass pressures ``(nz, ny, nx)``."""
    nz, ny, nx = p_target.shape
    out = np.empty((nz, ny, nx), dtype=np.float64)
    for j in range(ny):
        for i in range(nx):
            ps = np.asarray(p_src[:, j, i], dtype=np.float64)
            fs = np.asarray(field_src[:, j, i], dtype=np.float64)
            valid = np.isfinite(ps) & np.isfinite(fs) & (ps > 0.0)
            if not np.any(valid):
                out[:, j, i] = 0.0
                continue
            order = np.argsort(ps[valid])
            xp = np.log(ps[valid][order])
            fp = fs[valid][order]
            out[:, j, i] = np.interp(
                np.log(np.maximum(p_target[:, j, i], 1.0)), xp, fp
            )
    return out


def _stagger_horizontal(
    u_mass: np.ndarray, v_mass: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate mass-centered winds (nz, ny, nx) to Arakawa C-grid faces."""
    nz, ny, nx = u_mass.shape
    u = np.empty((nz, ny, nx + 1), dtype=np.float64)
    u[:, :, 0] = u_mass[:, :, 0]
    u[:, :, 1:-1] = 0.5 * (u_mass[:, :, :-1] + u_mass[:, :, 1:])
    u[:, :, -1] = u_mass[:, :, -1]

    v = np.empty((nz, ny + 1, nx), dtype=np.float64)
    v[:, 0, :] = v_mass[:, 0, :]
    v[:, 1:-1, :] = 0.5 * (v_mass[:, :-1, :] + v_mass[:, 1:, :])
    v[:, -1, :] = v_mass[:, -1, :]
    return u, v


def _hrrr_latlon_to_xy(lat_deg: float, lon_deg: float) -> tuple[float, float]:
    """Spherical Lambert Conformal Conic forward projection matching HRRR's
    CF ``spatial_ref`` (R=6371229 m, lat0=lat1=lat2=38.5 deg, lon0=-97.5 deg).

    Lets us locate the ``(y, x)`` bounding box in microseconds using only the
    1D ``x``/``y`` coordinate arrays instead of downloading the full 30 MB 2D
    CONUS ``latitude``/``longitude`` grids.
    """
    r_earth = 6_371_229.0
    lat0 = np.deg2rad(38.5)
    lon0 = np.deg2rad(-97.5)
    lat = np.deg2rad(lat_deg)
    # Normalize longitude to [-180, 180]
    lon = np.deg2rad(((lon_deg + 180.0) % 360.0) - 180.0)
    n = np.sin(lat0)
    f = np.cos(lat0) * np.power(np.tan(0.25 * np.pi + 0.5 * lat0), n) / n
    rho0 = r_earth * f / np.power(np.tan(0.25 * np.pi + 0.5 * lat0), n)
    rho = r_earth * f / np.power(np.tan(0.25 * np.pi + 0.5 * lat), n)
    theta = n * (lon - lon0)
    return float(rho * np.sin(theta)), float(rho0 - rho * np.cos(theta))


def _hrrr_xy_to_latlon(
    x_2d: np.ndarray, y_2d: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse spherical Lambert Conformal Conic for HRRR ``(x, y) -> (lat, lon)``."""
    r_earth = 6_371_229.0
    lat0 = np.deg2rad(38.5)
    lon0 = np.deg2rad(-97.5)
    n = np.sin(lat0)
    f = np.cos(lat0) * np.power(np.tan(0.25 * np.pi + 0.5 * lat0), n) / n
    rho0 = r_earth * f / np.power(np.tan(0.25 * np.pi + 0.5 * lat0), n)
    dy = rho0 - y_2d
    rho = np.hypot(x_2d, dy)
    theta = np.arctan2(x_2d, dy)
    lat = 2.0 * np.arctan(np.power(r_earth * f / rho, 1.0 / n)) - 0.5 * np.pi
    lon = lon0 + theta / n
    return np.rad2deg(lat), np.rad2deg(lon)


def _init_hrrr_from_dynamical(
    *,
    lat: float,
    lon: float,
    nz: int,
    ny: int,
    nx: int,
    dt: float | None,
    ns: int,
    physics: str,
    init_time: str | None,
    lead_hours: int,
) -> tuple[WrfTables, xr.Dataset | None]:
    """Initialize a 3 km regional WRF-ARW domain directly from dynamical.org's
    ``noaa-hrrr-analysis-virtual`` (native WRF model levels + surface)."""
    import dynamical_catalog

    ds_sfc = dynamical_catalog.open("noaa-hrrr-analysis-virtual", chunks=None)
    ds_ml = dynamical_catalog.open(
        "noaa-hrrr-analysis-virtual", group="model_level", chunks=None
    )

    # Pick timestamp (default: a recent completed analysis, 6 hours before end
    # so a valid-time verification frame exists too).
    times = ds_sfc["time"].values
    if init_time is None:
        t_idx = max(0, len(times) - 1 - max(lead_hours, 6))
    else:
        t_idx = int(np.argmin(np.abs(times - np.datetime64(init_time))))
    t_init = times[t_idx]

    # Locate nearest (y, x) cell on HRRR's 3 km Lambert Conformal Conic grid
    # analytically via 1D x/y coords (avoids reading 30 MB 2D lat/lon grids).
    x_1d = np.asarray(ds_sfc["x"].values, dtype=np.float64)
    y_1d = np.asarray(ds_sfc["y"].values, dtype=np.float64)
    x_pt, y_pt = _hrrr_latlon_to_xy(lat, lon)
    cx = int(np.argmin(np.abs(x_1d - x_pt)))
    cy = int(np.argmin(np.abs(y_1d - y_pt)))
    y0 = max(0, min(cy - ny // 2, len(y_1d) - ny))
    x0 = max(0, min(cx - nx // 2, len(x_1d) - nx))
    ys = slice(y0, y0 + ny)
    xs = slice(x0, x0 + nx)
    flip_y = bool(ny > 1 and y_1d[y0 + 1] < y_1d[y0])

    def _orient_2d(a: np.ndarray) -> np.ndarray:
        return a[::-1, :] if flip_y else a

    def _orient_3d(a: np.ndarray) -> np.ndarray:
        return a[:, ::-1, :] if flip_y else a

    # Subsample vertical levels BEFORE reading from cloud storage: each
    # virtual HRRR model level is an individual GRIB2 message, so selecting
    # only the levels needed to bracket our ``nz`` eta layers cuts cloud I/O
    # by 5-10x on modest connections and Colab.
    n_ml = int(ds_ml.sizes["model_level"])
    ml_idx = np.unique(
        np.linspace(0, n_ml - 1, min(n_ml, max(nz + 2, 8)), dtype=int)
    )

    # Pull only the requested regional cutout, levels & timestamp from cloud storage.
    sfc_sub = (
        ds_sfc[["pressure_surface", "geopotential_height_surface"]]
        .isel(time=t_idx, y=ys, x=xs)
        .load()
    )
    want_vars = ["pressure", "temperature", "wind_u", "wind_v"]
    if physics == "kessler":
        want_vars.extend(
            ["specific_humidity", "cloud_mixing_ratio", "rain_mixing_ratio"]
        )
    ml_vars = [v for v in want_vars if v in ds_ml]
    ml_sub = (
        ds_ml[ml_vars].isel(time=t_idx, model_level=ml_idx, y=ys, x=xs).load()
    )

    psfc = _orient_2d(
        np.asarray(sfc_sub["pressure_surface"].values, dtype=np.float64)
    )
    ht = _orient_2d(
        np.nan_to_num(
            np.asarray(
                sfc_sub["geopotential_height_surface"].values, dtype=np.float64
            ),
            nan=0.0,
        )
    )

    # HRRR model_level runs surface (1) upward to 50. Transpose to (level, y, x).
    p_ml = _orient_3d(
        np.asarray(
            ml_sub["pressure"].transpose("model_level", "y", "x").values,
            dtype=np.float64,
        )
    )
    # dynamical.org temperatures are in degrees Celsius; convert to Kelvin.
    t_ml_raw = _orient_3d(
        np.asarray(
            ml_sub["temperature"].transpose("model_level", "y", "x").values,
            dtype=np.float64,
        )
    )
    t_ml = t_ml_raw + 273.15 if np.nanmean(t_ml_raw) < 150.0 else t_ml_raw
    u_ml = _orient_3d(
        np.nan_to_num(
            np.asarray(
                ml_sub["wind_u"].transpose("model_level", "y", "x").values
            ),
            nan=0.0,
        )
    )
    v_ml = _orient_3d(
        np.nan_to_num(
            np.asarray(
                ml_sub["wind_v"].transpose("model_level", "y", "x").values
            ),
            nan=0.0,
        )
    )
    qv_ml = (
        _orient_3d(
            np.clip(
                np.nan_to_num(
                    np.asarray(
                        ml_sub["specific_humidity"]
                        .transpose("model_level", "y", "x")
                        .values
                    ),
                    nan=0.0,
                ),
                0.0,
                0.05,
            )
        )
        if "specific_humidity" in ml_sub
        else np.zeros_like(t_ml)
    )
    qc_ml = (
        _orient_3d(
            np.clip(
                np.nan_to_num(
                    np.asarray(
                        ml_sub["cloud_mixing_ratio"]
                        .transpose("model_level", "y", "x")
                        .values
                    ),
                    nan=0.0,
                ),
                0.0,
                0.02,
            )
        )
        if "cloud_mixing_ratio" in ml_sub
        else np.zeros_like(t_ml)
    )
    qr_ml = (
        _orient_3d(
            np.clip(
                np.nan_to_num(
                    np.asarray(
                        ml_sub["rain_mixing_ratio"]
                        .transpose("model_level", "y", "x")
                        .values
                    ),
                    nan=0.0,
                ),
                0.0,
                0.02,
            )
        )
        if "rain_mixing_ratio" in ml_sub
        else np.zeros_like(t_ml)
    )

    p_top = max(5_000.0, float(np.nanpercentile(p_ml[-1], 95)))
    dx = float(np.abs(np.diff(ds_sfc["x"].values[xs]).mean()))
    dy = float(np.abs(np.diff(ds_sfc["y"].values[ys]).mean()))
    step_dt = float(dt if dt is not None else min(15.0, 0.005 * min(dx, dy)))
    config = ForecastConfig(
        nz=nz,
        ny=ny,
        nx=nx,
        dx=dx,
        dy=dy,
        dt=step_dt,
        ns=ns,
        p_top=p_top,
        kh=0.02 * dx * dx / max(step_dt, 1.0) * 0.05,
        kv=5.0,
        rayleigh_tau=0.002,
        periodic=False,
        physics=physics,
    )

    eta_w = np.linspace(1.0, 0.0, nz + 1)
    eta_m = 0.5 * (eta_w[:-1] + eta_w[1:])
    # Reference base state from domain-mean surface pressure & mean theta(eta).
    psfc_mean = np.full((ny, nx), float(np.nanmean(psfc)), dtype=np.float64)
    p_target = p_top + eta_m[:, None, None] * (psfc - p_top)[None, :, :]
    t_eta = _interp_profile_to_eta(p_ml, t_ml, p_target)
    u_eta = _interp_profile_to_eta(p_ml, u_ml, p_target)
    v_eta = _interp_profile_to_eta(p_ml, v_ml, p_target)
    qv_eta = _interp_profile_to_eta(p_ml, qv_ml, p_target)
    qc_eta = _interp_profile_to_eta(p_ml, qc_ml, p_target)
    qr_eta = _interp_profile_to_eta(p_ml, qr_ml, p_target)

    theta_eta = t_eta * np.power(P0 / np.maximum(p_target, 100.0), RCP)
    thb_1d = np.mean(theta_eta, axis=(1, 2))
    thb = np.broadcast_to(thb_1d[:, None, None], (nz, ny, nx)).copy()
    mub, pb, alb, phb = build_hydrostatic_base(eta_w, psfc_mean, ht, thb, p_top)
    mup = (psfc - p_top) - mub
    thp = theta_eta - thb

    # Hydrostatically balanced initial php so the real atmosphere starts quiet
    # (no spurious initial acoustic shock!).
    dnw = eta_w[1:] - eta_w[:-1]
    theta_m = theta_eta * (1.0 + 1.61 * qv_eta)
    alpha_full = (RD * theta_m / P0) * np.power(p_target / P0, -CVCP)
    mu_full = mub + mup
    php = np.zeros((nz + 1, ny, nx), dtype=np.float64)
    for k in range(nz):
        php[k + 1] = php[k] - dnw[k] * (alpha_full[k] * mu_full - alb[k] * mub)

    u_stag, v_stag = _stagger_horizontal(u_eta, v_eta)
    y_sub = y_1d[ys][::-1] if flip_y else y_1d[ys]
    x_sub = x_1d[xs]
    yy_2d, xx_2d = np.meshgrid(y_sub, x_sub, indexing="ij")
    lat_sub, lon_sub = _hrrr_xy_to_latlon(xx_2d, yy_2d)
    f_cor = 2.0 * OMEGA_EARTH * np.sin(np.deg2rad(lat_sub))
    msf = np.ones((ny, nx), dtype=np.float64)

    # Optional verification frame at t_init + lead_hours (reuses ml_idx)
    verify_ds = None
    t_ver_idx = min(len(times) - 1, t_idx + lead_hours)
    if lead_hours > 0 and t_ver_idx > t_idx:
        ver_ml = (
            ds_ml[["pressure", "temperature"]]
            .isel(time=t_ver_idx, model_level=ml_idx, y=ys, x=xs)
            .load()
        )
        p_ver = _orient_3d(
            np.asarray(
                ver_ml["pressure"].transpose("model_level", "y", "x").values,
                dtype=np.float64,
            )
        )
        t_ver_raw = _orient_3d(
            np.asarray(
                ver_ml["temperature"].transpose("model_level", "y", "x").values,
                dtype=np.float64,
            )
        )
        t_ver = (
            t_ver_raw + 273.15 if np.nanmean(t_ver_raw) < 150.0 else t_ver_raw
        )
        t_ver_eta = _interp_profile_to_eta(p_ver, t_ver, p_target)
        theta_ver = t_ver_eta * np.power(P0 / np.maximum(p_target, 100.0), RCP)
        verify_ds = xr.Dataset(
            {
                "thp": (("k", "j", "i"), theta_ver - thb),
                "temperature": (("k", "j", "i"), t_ver_eta),
            },
            coords={
                "k": np.arange(nz, dtype=np.int64),
                "j": np.arange(ny, dtype=np.int64),
                "i": np.arange(nx, dtype=np.int64),
            },
            attrs={"valid_time": str(times[t_ver_idx])},
        )

    tables = _assemble_tables(
        config,
        eta_w=eta_w,
        mub=mub,
        ht=ht,
        f_cor=f_cor,
        msf=msf,
        thb=thb,
        pb=pb,
        alb=alb,
        phb=phb,
        qvb=qv_eta.copy(),
        mup=mup,
        thp=thp,
        qv=qv_eta,
        qc=qc_eta,
        qr=qr_eta,
        u=u_stag,
        v=v_stag,
        w=np.zeros((nz + 1, ny, nx), dtype=np.float64),
        php=php,
        metadata={
            "source": "dynamical.org:noaa-hrrr-analysis-virtual",
            "init_time": str(t_init),
            "lat_center": float(np.mean(lat_sub)),
            "lon_center": float(np.mean(lon_sub)),
            "lat_2d": lat_sub,
            "lon_2d": lon_sub,
            "physics": physics,
        },
    )
    return tables, verify_ds


def _init_gfs_from_dynamical(
    *,
    lat: float,
    lon: float,
    nz: int,
    ny: int,
    nx: int,
    dt: float | None,
    ns: int,
    physics: str,
    init_time: str | None,
    lead_hours: int,
) -> tuple[WrfTables, xr.Dataset | None]:
    """Initialize a regional WRF-ARW domain anywhere on Earth from dynamical.org's
    ``noaa-gfs-analysis-virtual`` (0.25° global pressure levels + surface)."""
    import dynamical_catalog

    ds_sfc = dynamical_catalog.open("noaa-gfs-analysis-virtual", chunks=None)
    ds_pl = dynamical_catalog.open(
        "noaa-gfs-analysis-virtual", group="pressure_level", chunks=None
    )

    times = ds_sfc["time"].values
    if init_time is None:
        t_idx = max(0, len(times) - 1 - max(lead_hours, 6))
    else:
        t_idx = int(np.argmin(np.abs(times - np.datetime64(init_time))))
    t_init = times[t_idx]

    lats = np.asarray(ds_sfc["latitude"].values, dtype=np.float64)
    lons = np.asarray(ds_sfc["longitude"].values, dtype=np.float64)
    lon_adj = lon if np.min(lons) < 0 else (lon % 360.0)
    cy = int(np.argmin(np.abs(lats - lat)))
    cx = int(np.argmin(np.abs(lons - lon_adj)))
    y0 = max(0, min(cy - ny // 2, len(lats) - ny))
    x0 = max(0, min(cx - nx // 2, len(lons) - nx))
    ys = slice(y0, y0 + ny)
    xs = slice(x0, x0 + nx)

    # Prune stratospheric pressure levels above p_top and subsample vertically
    # BEFORE reading from the virtual Icechunk store to minimize cloud I/O.
    all_plevs = np.asarray(ds_pl["pressure_level"].values, dtype=np.float64)
    all_plevs_pa = (
        all_plevs * 100.0 if np.max(all_plevs) < 2000.0 else all_plevs
    )
    keep_mask = all_plevs_pa >= 5_000.0
    keep_idx = np.flatnonzero(keep_mask)
    if len(keep_idx) == 0:
        keep_idx = np.arange(len(all_plevs))
    pl_idx = keep_idx[
        np.unique(
            np.linspace(
                0,
                len(keep_idx) - 1,
                min(len(keep_idx), max(nz + 2, 8)),
                dtype=int,
            )
        )
    ]

    sfc_sub = (
        ds_sfc[["pressure_surface", "geopotential_height_surface"]]
        .isel(time=t_idx, latitude=ys, longitude=xs)
        .load()
    )
    want_pl = ["temperature", "wind_u", "wind_v"]
    if physics == "kessler":
        want_pl.append("specific_humidity")
    pl_vars = [v for v in want_pl if v in ds_pl]
    pl_sub = (
        ds_pl[pl_vars]
        .isel(time=t_idx, pressure_level=pl_idx, latitude=ys, longitude=xs)
        .load()
    )

    lat_sub = lats[ys]
    lon_sub = lons[xs]
    # Ensure south-to-north ordering (increasing latitude along j)
    flip_y = bool(len(lat_sub) > 1 and lat_sub[1] < lat_sub[0])

    def _orient_2d(a: np.ndarray) -> np.ndarray:
        return a[::-1, :] if flip_y else a

    def _orient_3d(a: np.ndarray) -> np.ndarray:
        return a[:, ::-1, :] if flip_y else a

    if flip_y:
        lat_sub = lat_sub[::-1]

    psfc = _orient_2d(
        np.asarray(sfc_sub["pressure_surface"].values, dtype=np.float64)
    )
    ht = _orient_2d(
        np.nan_to_num(
            np.asarray(
                sfc_sub["geopotential_height_surface"].values, dtype=np.float64
            ),
            nan=0.0,
        )
    )

    plevs_pa = all_plevs_pa[pl_idx]
    p_src = np.broadcast_to(plevs_pa[:, None, None], (len(plevs_pa), ny, nx))

    t_raw = _orient_3d(
        np.asarray(
            pl_sub["temperature"]
            .transpose("pressure_level", "latitude", "longitude")
            .values,
            dtype=np.float64,
        )
    )
    t_pl = t_raw + 273.15 if np.nanmean(t_raw) < 150.0 else t_raw
    u_pl = _orient_3d(
        np.nan_to_num(
            np.asarray(
                pl_sub["wind_u"]
                .transpose("pressure_level", "latitude", "longitude")
                .values
            ),
            nan=0.0,
        )
    )
    v_pl = _orient_3d(
        np.nan_to_num(
            np.asarray(
                pl_sub["wind_v"]
                .transpose("pressure_level", "latitude", "longitude")
                .values
            ),
            nan=0.0,
        )
    )
    qv_pl = (
        _orient_3d(
            np.clip(
                np.nan_to_num(
                    np.asarray(
                        pl_sub["specific_humidity"]
                        .transpose("pressure_level", "latitude", "longitude")
                        .values
                    ),
                    nan=0.0,
                ),
                0.0,
                0.05,
            )
        )
        if "specific_humidity" in pl_sub
        else np.zeros_like(t_pl)
    )

    dlat_rad = (
        np.deg2rad(abs(float(np.mean(np.diff(lat_sub)))))
        if ny > 1
        else np.deg2rad(0.25)
    )
    dlon_rad = (
        np.deg2rad(abs(float(np.mean(np.diff(lon_sub)))))
        if nx > 1
        else np.deg2rad(0.25)
    )
    lat_mean_rad = np.deg2rad(float(np.mean(lat_sub)))
    dy = EARTH_RADIUS * dlat_rad
    dx = EARTH_RADIUS * np.cos(lat_mean_rad) * dlon_rad
    p_top = 10_000.0
    step_dt = float(dt if dt is not None else min(60.0, 0.003 * min(dx, dy)))

    config = ForecastConfig(
        nz=nz,
        ny=ny,
        nx=nx,
        dx=dx,
        dy=dy,
        dt=step_dt,
        ns=ns,
        p_top=p_top,
        kh=5_000.0,
        kv=10.0,
        rayleigh_tau=0.001,
        periodic=False,
        physics=physics,
    )
    eta_w = np.linspace(1.0, 0.0, nz + 1)
    eta_m = 0.5 * (eta_w[:-1] + eta_w[1:])
    psfc_mean = np.full((ny, nx), float(np.nanmean(psfc)), dtype=np.float64)
    p_target = p_top + eta_m[:, None, None] * (psfc - p_top)[None, :, :]
    t_eta = _interp_profile_to_eta(p_src, t_pl, p_target)
    u_eta = _interp_profile_to_eta(p_src, u_pl, p_target)
    v_eta = _interp_profile_to_eta(p_src, v_pl, p_target)
    qv_eta = _interp_profile_to_eta(p_src, qv_pl, p_target)

    theta_eta = t_eta * np.power(P0 / np.maximum(p_target, 100.0), RCP)
    thb_1d = np.mean(theta_eta, axis=(1, 2))
    thb = np.broadcast_to(thb_1d[:, None, None], (nz, ny, nx)).copy()
    mub, pb, alb, phb = build_hydrostatic_base(eta_w, psfc_mean, ht, thb, p_top)
    mup = (psfc - p_top) - mub
    thp = theta_eta - thb

    dnw = eta_w[1:] - eta_w[:-1]
    theta_m = theta_eta * (1.0 + 1.61 * qv_eta)
    alpha_full = (RD * theta_m / P0) * np.power(p_target / P0, -CVCP)
    mu_full = mub + mup
    php = np.zeros((nz + 1, ny, nx), dtype=np.float64)
    for k in range(nz):
        php[k + 1] = php[k] - dnw[k] * (alpha_full[k] * mu_full - alb[k] * mub)

    u_stag, v_stag = _stagger_horizontal(u_eta, v_eta)
    lat_2d, lon_2d = np.meshgrid(lat_sub, lon_sub, indexing="ij")
    f_cor = 2.0 * OMEGA_EARTH * np.sin(np.deg2rad(lat_2d))
    msf = np.ones((ny, nx), dtype=np.float64)

    tables = _assemble_tables(
        config,
        eta_w=eta_w,
        mub=mub,
        ht=ht,
        f_cor=f_cor,
        msf=msf,
        thb=thb,
        pb=pb,
        alb=alb,
        phb=phb,
        qvb=qv_eta.copy(),
        mup=mup,
        thp=thp,
        qv=qv_eta,
        qc=np.zeros((nz, ny, nx), dtype=np.float64),
        qr=np.zeros((nz, ny, nx), dtype=np.float64),
        u=u_stag,
        v=v_stag,
        w=np.zeros((nz + 1, ny, nx), dtype=np.float64),
        php=php,
        metadata={
            "source": "dynamical.org:noaa-gfs-analysis-virtual",
            "init_time": str(t_init),
            "lat_center": float(np.mean(lat_sub)),
            "lon_center": float(np.mean(lon_sub)),
            "lat_2d": lat_2d,
            "lon_2d": lon_2d,
            "physics": physics,
        },
    )
    return tables, None


def init_from_dynamical(
    source: str = "hrrr",
    *,
    lat: float = 35.3,
    lon: float = -97.5,
    nz: int = 12,
    ny: int = 32,
    nx: int = 32,
    dt: float | None = None,
    ns: int = 4,
    physics: str = "kessler",
    init_time: str | None = None,
    lead_hours: int = 1,
) -> tuple[WrfTables, xr.Dataset | None]:
    """Initialize a regional WRF-ARW forecast from dynamical.org cloud datasets.

    Default coordinates ``(35.3, -97.5)`` center on Norman, Oklahoma (classic
    CONUS severe-weather test region, same point as WOOF's quickstart).
    """
    if source == "hrrr":
        return _init_hrrr_from_dynamical(
            lat=lat,
            lon=lon,
            nz=nz,
            ny=ny,
            nx=nx,
            dt=dt,
            ns=ns,
            physics=physics,
            init_time=init_time,
            lead_hours=lead_hours,
        )
    if source == "gfs":
        return _init_gfs_from_dynamical(
            lat=lat,
            lon=lon,
            nz=nz,
            ny=ny,
            nx=nx,
            dt=dt,
            ns=ns,
            physics=physics,
            init_time=init_time,
            lead_hours=lead_hours,
        )
    raise ValueError(
        f"unknown dynamical.org source {source!r}; use 'hrrr' or 'gfs'"
    )


def to_cf_dataset(
    state: dict[str, xr.Dataset],
    tables: WrfTables,
    *,
    forecast_seconds: float = 0.0,
) -> xr.Dataset:
    """Reconstruct a CF-style meteorological ``xr.Dataset`` from C-grid tables.

    Destaggers ``u``, ``v``, ``w``, and ``phi`` to mass cell centers and
    diagnoses full pressure ``p``, temperature ``T`` [K], height ``z`` [m],
    and surface pressure ``psfc`` [Pa] for plotting, Zarr export, or skill
    verification.
    """
    cfg = tables.config
    mub = tables.datasets["base_col"]["mub"].values
    thb = tables.datasets["base_mass"]["thb"].values
    pb = tables.datasets["base_mass"]["pb"].values
    alb = tables.datasets["base_mass"]["alb"].values
    phb = tables.datasets["base_w"]["phb"].values
    rdnw = tables.datasets["vert_mass"]["rdnw"].values

    mup = state["state_col"]["mup"].values
    thp = state["state_mass"]["thp"].values
    qv = state["state_mass"]["qv"].values
    qc = state["state_mass"]["qc"].values
    qr = state["state_mass"]["qr"].values
    u = state["state_u"]["u"].values
    v = state["state_v"]["v"].values
    w = state["state_w"]["w"].values
    php = state["state_w"]["php"].values

    mu = mub + mup
    theta = thb + thp
    theta_m = theta * (1.0 + 1.61 * qv)
    dphp_deta = rdnw[:, None, None] * (php[1:] - php[:-1])
    alp = -(dphp_deta + mup[None, :, :] * alb) / mu[None, :, :]
    alpha = np.maximum(alb + alp, 1e-4)
    p = P0 * np.power(np.maximum(RD * theta_m / (P0 * alpha), 1e-6), GAMMA)
    temperature = theta * np.power(p / P0, RCP)
    height = 0.5 * ((phb[:-1] + php[:-1]) + (phb[1:] + php[1:])) / G

    coords: dict[str, Any] = {
        "k": np.arange(cfg.nz, dtype=np.int64),
        "j": np.arange(cfg.ny, dtype=np.int64),
        "i": np.arange(cfg.nx, dtype=np.int64),
    }
    if "lat_2d" in tables.metadata:
        coords["latitude"] = (("j", "i"), tables.metadata["lat_2d"])
        coords["longitude"] = (("j", "i"), tables.metadata["lon_2d"])

    return xr.Dataset(
        {
            "temperature": (("k", "j", "i"), temperature),
            "theta": (("k", "j", "i"), theta),
            "theta_pert": (("k", "j", "i"), thp),
            "pressure": (("k", "j", "i"), p),
            "pressure_pert": (("k", "j", "i"), p - pb),
            "height": (("k", "j", "i"), height),
            "u": (("k", "j", "i"), 0.5 * (u[:, :, :-1] + u[:, :, 1:])),
            "v": (("k", "j", "i"), 0.5 * (v[:, :-1, :] + v[:, 1:, :])),
            "w": (("k", "j", "i"), 0.5 * (w[:-1] + w[1:])),
            "qv": (("k", "j", "i"), qv),
            "qc": (("k", "j", "i"), qc),
            "qr": (("k", "j", "i"), qr),
            "psfc": (("j", "i"), cfg.p_top + mu),
        },
        coords=coords,
        attrs={
            "source": tables.metadata.get("source", "unknown"),
            "init_time": tables.metadata.get("init_time", ""),
            "forecast_seconds": forecast_seconds,
            "dx_m": cfg.dx,
            "dy_m": cfg.dy,
            "physics": cfg.physics,
        },
    )
