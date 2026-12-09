"""Recast WOOF-ArWen GPU kernel integration for ``AcceleratedHost``.

Binds Recast WOOF (https://github.com/recastsystems/woof) as a
label-bound device kernel (``wrf.rk3_step``) following DataFusion
Accelerated's kernel contract (§5.7, R13).

At ``prepare()`` time, the xarray-sql tables (initialized from
``dynamical.org`` HRRR/GFS or an idealized case) are uploaded once into
WOOF's GPU-resident ``DomainState`` (CuPy/CUDA VRAM). Each call to
``step()`` runs ``woof.core.dycore.step(state, cfg)`` entirely on the GPU
with zero host transfers, and ``read_state()`` copies the final fields
back into xarray Datasets only when requested.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import xarray as xr
from _wx_backends import AcceleratorBackend
from _wx_hosts import BoundStepKernel
from _wx_init import ForecastConfig


class WoofStepKernel(BoundStepKernel):
    """GPU-resident WRF-ARW RK3 step backed by Recast WOOF-ArWen."""

    def __init__(self, config: ForecastConfig):
        self.config = config
        self._state = None
        self._woof_cfg = None
        self._cp = None
        self._coords: dict[str, dict[str, np.ndarray]] = {}

    def prepare(self, tables: Mapping[str, xr.Dataset]) -> int:
        import cupy as cp
        from woof.config import RunConfig
        from woof.core.grid import BaseState, VerticalCoord
        from woof.core.state import DomainState

        self._cp = cp
        cfg = self.config

        # Keep table coordinates so read_state() rebuilds identical Datasets.
        for name in (
            "state_col",
            "state_mass",
            "state_u",
            "state_v",
            "state_w",
        ):
            self._coords[name] = {
                str(k): np.asarray(v.values)
                for k, v in tables[name].coords.items()
            }

        eta_w = np.asarray(tables["vert_w"]["eta_w"].values, dtype=np.float64)
        eta_m = np.asarray(
            tables["vert_mass"]["eta_m"].values, dtype=np.float64
        )
        dnw = np.asarray(tables["vert_mass"]["dnw"].values, dtype=np.float64)
        rdnw = np.asarray(tables["vert_mass"]["rdnw"].values, dtype=np.float64)
        dn = np.asarray(tables["vert_w"]["dn"].values[:-1], dtype=np.float64)
        rdn = np.asarray(tables["vert_w"]["rdn"].values[:-1], dtype=np.float64)
        fnp = np.asarray(tables["vert_w"]["fnp"].values[:-1], dtype=np.float64)
        fnm = np.asarray(tables["vert_w"]["fnm"].values[:-1], dtype=np.float64)

        ones_f = np.ones(cfg.nz + 1, dtype=np.float64)
        zeros_f = np.zeros(cfg.nz + 1, dtype=np.float64)
        ones_h = np.ones(cfg.nz, dtype=np.float64)
        zeros_h = np.zeros(cfg.nz, dtype=np.float64)
        coord = VerticalCoord(
            znw=eta_w,
            znu=eta_m,
            dnw=dnw,
            rdnw=rdnw,
            dn=dn,
            rdn=rdn,
            fnp=fnp,
            fnm=fnm,
            hybrid_opt=0,
            p_top=cfg.p_top,
            c1f=ones_f,
            c2f=zeros_f,
            c3f=eta_w,
            c4f=zeros_f,
            c1h=ones_h,
            c2h=zeros_h,
            c3h=eta_m,
            c4h=zeros_h,
        )

        mub = np.asarray(tables["base_col"]["mub"].values, dtype=np.float64)
        ht = np.asarray(tables["base_col"]["ht"].values, dtype=np.float64)
        has_terrain = bool(np.any(ht != 0.0) or np.ptp(mub) > 1e-6)
        if has_terrain:
            base = BaseState(
                mub=mub,
                p_top=cfg.p_top,
                pb=np.asarray(
                    tables["base_mass"]["pb"].values, dtype=np.float64
                ),
                alb=np.asarray(
                    tables["base_mass"]["alb"].values, dtype=np.float64
                ),
                thb=np.asarray(
                    tables["base_mass"]["thb"].values, dtype=np.float64
                ),
                phb=np.asarray(
                    tables["base_w"]["phb"].values, dtype=np.float64
                ),
                terrain_z=ht,
            )
        else:
            base = BaseState(
                mub=float(mub[0, 0]),
                p_top=cfg.p_top,
                pb=np.asarray(
                    tables["base_mass"]["pb"].values[:, 0, 0], dtype=np.float64
                ),
                alb=np.asarray(
                    tables["base_mass"]["alb"].values[:, 0, 0], dtype=np.float64
                ),
                thb=np.asarray(
                    tables["base_mass"]["thb"].values[:, 0, 0], dtype=np.float64
                ),
                phb=np.asarray(
                    tables["base_w"]["phb"].values[:, 0, 0], dtype=np.float64
                ),
                terrain_z=None,
            )

        ztop = float(np.max(tables["base_w"]["phb"].values) / 9.81)
        mp_physics = 1 if cfg.physics == "kessler" else 0
        woof_cfg = RunConfig(
            nx=cfg.nx,
            ny=cfg.ny,
            nz=cfg.nz,
            dx=cfg.dx,
            dy=cfg.dy,
            ztop=ztop,
            dt=cfg.dt,
            run_seconds=0.0,
            time_step_sound=cfg.ns,
            mp_physics=mp_physics,
            moist=(mp_physics != 0),
            terrain_opt=1 if has_terrain else 0,
            open_x=not cfg.periodic,
            open_y=not cfg.periodic,
            km_opt=1 if cfg.kh > 0.0 else 0,
            khdif=cfg.kh,
            kvdif=cfg.kv,
            damp_opt=3 if cfg.rayleigh_tau > 0.0 else 0,
        )
        state = DomainState(woof_cfg)
        state.load_base(coord, base)
        f_cor = np.asarray(tables["base_col"]["f_cor"].values, dtype=np.float64)
        if np.any(f_cor != 0.0):
            state.set_map_coriolis(f=f_cor)

        # Upload prognostic C-grid fields once into GPU VRAM (FP32).
        state.mup[...] = cp.asarray(
            tables["state_col"]["mup"].values, dtype=cp.float32
        )
        state.thp[...] = cp.asarray(
            tables["state_mass"]["thp"].values, dtype=cp.float32
        )
        state.u[...] = cp.asarray(
            tables["state_u"]["u"].values, dtype=cp.float32
        )
        state.v[...] = cp.asarray(
            tables["state_v"]["v"].values, dtype=cp.float32
        )
        state.w[...] = cp.asarray(
            tables["state_w"]["w"].values, dtype=cp.float32
        )
        state.php[...] = cp.asarray(
            tables["state_w"]["php"].values, dtype=cp.float32
        )
        if mp_physics != 0:
            state.qv[...] = cp.asarray(
                tables["state_mass"]["qv"].values, dtype=cp.float32
            )
            state.qc[...] = cp.asarray(
                tables["state_mass"]["qc"].values, dtype=cp.float32
            )
            state.qr[...] = cp.asarray(
                tables["state_mass"]["qr"].values, dtype=cp.float32
            )

        self._state = state
        self._woof_cfg = woof_cfg
        return self.device_bytes()

    def step(self) -> None:
        from woof.core.dycore import step as woof_step

        assert self._state is not None and self._woof_cfg is not None
        woof_step(self._state, self._woof_cfg, acoustic=True)

    def read_state(self) -> dict[str, xr.Dataset]:
        assert self._state is not None and self._cp is not None
        cp = self._cp
        s = self._state

        def _host(arr):
            return cp.asnumpy(arr).astype(np.float64)

        zeros_mass = np.zeros(s.thp.shape, dtype=np.float64)
        qv = _host(s.qv) if getattr(s, "qv", None) is not None else zeros_mass
        qc = _host(s.qc) if getattr(s, "qc", None) is not None else zeros_mass
        qr = _host(s.qr) if getattr(s, "qr", None) is not None else zeros_mass

        return {
            "state_col": xr.Dataset(
                {"mup": (("j", "i"), _host(s.mup))},
                coords=self._coords["state_col"],
            ),
            "state_mass": xr.Dataset(
                {
                    "thp": (("k", "j", "i"), _host(s.thp)),
                    "qv": (("k", "j", "i"), qv),
                    "qc": (("k", "j", "i"), qc),
                    "qr": (("k", "j", "i"), qr),
                },
                coords=self._coords["state_mass"],
            ),
            "state_u": xr.Dataset(
                {"u": (("k", "j", "i"), _host(s.u))},
                coords=self._coords["state_u"],
            ),
            "state_v": xr.Dataset(
                {"v": (("k", "j", "i"), _host(s.v))},
                coords=self._coords["state_v"],
            ),
            "state_w": xr.Dataset(
                {
                    "w": (("k", "j", "i"), _host(s.w)),
                    "php": (("k", "j", "i"), _host(s.php)),
                },
                coords=self._coords["state_w"],
            ),
        }

    def device_bytes(self) -> int:
        if self._state is None or self._cp is None:
            return 0
        total = 0
        for attr in ("mup", "thp", "u", "v", "w", "php", "qv", "qc", "qr"):
            arr = getattr(self._state, attr, None)
            if isinstance(arr, self._cp.ndarray):
                total += int(arr.nbytes)
        return total


def woof_kernel_factory(config: ForecastConfig):
    """Return a kernel factory for ``AcceleratedHost.register_kernel``."""

    def _factory(backend: AcceleratorBackend) -> BoundStepKernel | None:
        if backend.info.backend != "woof":
            return None
        return WoofStepKernel(config)

    return _factory
