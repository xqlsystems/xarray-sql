"""Device-agnostic SQL hosts for the weather forecast benchmarks.

Every demo writes its numerical weather prediction (NWP) model once as plain
SQL over tables registered from xarray Datasets via xarray-sql, and runs that
same SQL across several *hosts* (engines that execute the plan):

* ``datafusion``: xarray-sql's ``Context``, with ``ddx`` gradients.
* ``einfold``: ``xarray-sql.Context`` with einfold as its query planner.
* ``duckdb``: DuckDB via ``xql.register``, with ``ddx``'s DuckDB backend.
* ``accelerated``: a device-agnostic host modeled on DataFusion Accelerated
  (https://github.com/xqlsystems/datafusion-accelerated):

  - **R1 (The SQL is the meaning)**: DataFusion is always the fallback and
    reference oracle. In checking mode (``--check-accelerated``), the bound
    GPU kernel is compared beside DataFusion running the exact SQL.
  - **R3 (Programs, not queries)**: a forecast step is compiled once and run
    repeatedly without replanning.
  - **R4 / R5 (Resident handles & atomic publish)**: state stays resident on
    the accelerator between steps (e.g., WOOF's CUDA ``DomainState``) and
    copies to host memory only when a history frame is materialized.
  - **R8 / R10 (Visible schedule & costs)**: ``explain()`` prints every step,
    whether it ran on a bound GPU kernel or fell back to DataFusion, transfer
    bytes, and device memory usage.
  - **R13 (Core delegates to hardware)**: hardware kernels plug in through
    ``register_kernel(label, ...)`` and ``_wx_backends.py`` (``woof`` on NVIDIA
    GPUs such as Google Colab T4s, or ``cpu`` fallback).

See ``DELEGATION.md`` for the 1-to-1 mapping onto DataFusion Accelerated's
M1/M2 Rust+Python APIs.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pyarrow as pa
import xarray as xr
from _wx_backends import AcceleratorBackend, make_backend

import xarray_sql as xql


class Host:
    """An engine that runs the weather demos' SQL."""

    name = ""
    differentiates = False
    refusals: tuple[type[Exception], ...] = ()

    def load(self, name: str, data: xr.Dataset, **options) -> None:
        raise NotImplementedError

    def execute(self, sql: str) -> None:
        raise NotImplementedError

    def query(self, sql: str) -> pa.Table:
        raise NotImplementedError

    def query_all(self, sqls: Sequence[str]) -> list[pa.Table]:
        return [self.query(sql) for sql in sqls]

    def operators(self, sql: str) -> int:
        raise NotImplementedError

    def summary(self) -> str:
        return self.name


class DataFusion(Host):
    """xarray-sql's ``Context``, with ddx gradients when ``ddxdb`` is installed."""

    name = "datafusion"

    def __init__(self):
        self.ctx = xql.Context()
        try:
            from ddxdb import DdxError

            self.differentiates = True
            self.refusals = (DdxError,)
        except ImportError:
            self.differentiates = False
            self.refusals = ()

    def load(self, name, data, **options):
        self.ctx.deregister_table(name)
        self.ctx.from_dataset(name, data, **options)

    def execute(self, sql):
        self.ctx.sql(sql).collect()

    def query(self, sql):
        return self.ctx.sql(sql).to_arrow_table()

    def query_all(self, sqls: Sequence[str]) -> list[pa.Table]:
        return [df.to_arrow_table() for df in xql.ad.sql_all(self.ctx, sqls)]

    def operators(self, sql: str) -> int:
        plan = self.ctx.sql(sql).execution_plan().display_indent()
        return len(plan.splitlines())


class EinFold(DataFusion):
    """xarray-sql's ``Context`` with einfold installed as its query planner."""

    name = "einfold"

    def __init__(self):
        from einfold.datafusion import EinFold as EinFoldExtension

        super().__init__()
        self.einfold = EinFoldExtension()
        self.ctx.with_extensions(self.einfold)


class DuckDB(Host):
    """DuckDB through xarray-sql's adapter, with ddx's DuckDB backend."""

    name = "duckdb"

    def __init__(self):
        import duckdb

        self.con = duckdb.connect()
        try:
            from ddxdb import DdxError
            from ddxdb import duckdb as ddx_duckdb

            self._ddx_duckdb = ddx_duckdb
            self.differentiates = True
            self.refusals = (DdxError, duckdb.NotImplementedException)
        except ImportError:
            self._ddx_duckdb = None
            self.differentiates = False
            self.refusals = (duckdb.NotImplementedException,)

    def load(self, name, data, **options):
        xql.register(self.con, name, data, **options)

    def execute(self, sql):
        self.con.execute(sql)

    def query(self, sql):
        if self.differentiates and xql.ad.calls_ad(sql):
            return self.query_all([sql])[0]
        rel = self.con.sql(sql)
        return (
            rel.to_arrow_table()
            if hasattr(rel, "to_arrow_table")
            else rel.fetch_arrow_table()
        )

    def query_all(self, sqls):
        if not self.differentiates:
            return [self.query(sql) for sql in sqls]
        return [
            (
                rel.to_arrow_table()
                if hasattr(rel, "to_arrow_table")
                else rel.fetch_arrow_table()
            )
            for rel in self._ddx_duckdb.sql_all(self.con, sqls)
        ]

    def operators(self, sql):
        (_, plan), *_ = self.con.sql(f"EXPLAIN (FORMAT JSON) {sql}").fetchall()
        return sum(_count(node) for node in json.loads(plan))


def _count(node: dict) -> int:
    return 1 + sum(_count(child) for child in node.get("children", []))


# ---------------------------------------------------------------------------
# Device-agnostic AcceleratedHost (Option 2A, cf. datafusion-accelerated §5)
# ---------------------------------------------------------------------------


@dataclass
class TableHandle:
    """Versioned table handle owned by ``AcceleratedHost`` (cf. §5.2)."""

    name: str
    dataset: xr.Dataset
    version: int = 1
    tier: str = "host"

    def nbytes(self) -> int:
        return int(self.dataset.nbytes)


@dataclass
class ScheduleEntry:
    """Visible schedule record for one labelled step (cf. R8 & R10)."""

    label: str
    implementation: str
    chosen_by: str
    runs: int = 0
    declines: int = 0
    decline_reason: str = ""
    total_seconds: float = 0.0
    checked: bool = False
    check_summary: str = ""


class BoundStepKernel:
    """Lifecycle protocol for a label-bound device kernel (cf. §5.7).

    A kernel owns device-resident state across steps so nothing bounces to
    host memory between iterations:
    - ``prepare(tables)`` uploads initial state onto the device once;
    - ``step(n_steps)`` advances resident state in place on the device;
    - ``read_state()`` explicitly copies resident state back as Datasets.
    """

    def prepare(self, tables: Mapping[str, xr.Dataset]) -> int:
        """Upload initial tables; returns resident device bytes allocated."""
        raise NotImplementedError

    def step(self) -> None:
        """Advance resident device state by one forecast step."""
        raise NotImplementedError

    def read_state(self) -> dict[str, xr.Dataset]:
        """Materialize resident state back to host xarray Datasets."""
        raise NotImplementedError

    def device_bytes(self) -> int:
        """Current resident device bytes held by this kernel."""
        return 0


@dataclass
class RuntimeMetrics:
    bytes_host_to_device: int = 0
    bytes_device_to_host: int = 0
    peak_device_bytes: int = 0
    schedule: dict[str, ScheduleEntry] = field(default_factory=dict)


class CompiledStep:
    """A compiled forecast step over resident handles (cf. §5.4)."""

    def __init__(
        self,
        host: AcceleratedHost,
        label: str,
        state_names: Sequence[str],
        sql_fallback: Callable[[DataFusion], Mapping[str, xr.Dataset]],
        kernel: BoundStepKernel | None,
    ):
        self.host = host
        self.label = label
        self.state_names = tuple(state_names)
        self.sql_fallback = sql_fallback
        self.kernel = kernel
        self._prepared = False

    def run(
        self, n_steps: int = 1, *, check: bool = False
    ) -> dict[str, xr.Dataset]:
        """Advance resident state by ``n_steps``; return final state Datasets."""
        entry = self.host.metrics.schedule[self.label]
        if self.kernel is None:
            t0 = time.perf_counter()
            self.host._sync_handles_to_sql()
            state: dict[str, xr.Dataset] = {}
            for _ in range(n_steps):
                state = dict(self.sql_fallback(self.host.reference))
                for name in self.state_names:
                    self.host.handles[name].dataset = state[name]
                    self.host.handles[name].version += 1
                    self.host.reference.load(name, state[name])
                entry.runs += 1
            entry.total_seconds += time.perf_counter() - t0
            return state

        # Upload once into resident device memory (R4).
        if not self._prepared:
            host_tables = {n: h.dataset for n, h in self.host.handles.items()}
            dev_bytes = self.kernel.prepare(host_tables)
            self.host.metrics.bytes_host_to_device += dev_bytes
            self.host.metrics.peak_device_bytes = max(
                self.host.metrics.peak_device_bytes, self.kernel.device_bytes()
            )
            self._prepared = True

        # Checking mode (R1, R8): run DataFusion SQL from the same starting
        # snapshot for 1 step so the user sees SQL vs GPU kernel diagnostics.
        sql_ref: Mapping[str, xr.Dataset] | None = None
        if check:
            self.host._sync_handles_to_sql()
            sql_ref = self.sql_fallback(self.host.reference)

        t0 = time.perf_counter()
        for _ in range(n_steps):
            self.kernel.step()
            entry.runs += 1
        if hasattr(self.host.backend, "sync"):
            self.host.backend.sync()
        entry.total_seconds += time.perf_counter() - t0

        state = self.kernel.read_state()
        for name in self.state_names:
            self.host.handles[name].dataset = state[name]
            self.host.handles[name].version += 1
            self.host.metrics.bytes_device_to_host += int(state[name].nbytes)
            self.host._sql_dirty.add(name)

        if check and sql_ref is not None:
            got_thp = state["state_mass"]["thp"].values
            ref_thp = sql_ref["state_mass"]["thp"].values
            rmse = float(np.sqrt(np.mean((got_thp - ref_thp) ** 2)))
            max_abs = float(np.max(np.abs(got_thp - ref_thp)))
            entry.checked = True
            entry.check_summary = (
                f"thp RMSE={rmse:.3e} K, max|diff|={max_abs:.3e} K"
            )

        return state


class AcceleratedHost(Host):
    """Device-agnostic accelerated DataFusion host (Option 2A).

    Wraps DataFusion as the SQL fallback & specification oracle (R1) and
    delegates labelled forecast stages to pluggable device kernels (such as
    WOOF-ArWen on CUDA) without hardcoding any vendor API in the core (R13).
    """

    name = "accelerated"

    def __init__(self, *, backend: str = "auto", strict: bool = False):
        self.reference = DataFusion()
        self.backend: AcceleratorBackend = make_backend(backend)
        self.strict = strict
        self.differentiates = self.reference.differentiates
        self.refusals = self.reference.refusals
        self.handles: dict[str, TableHandle] = {}
        self._kernel_factories: dict[
            str, Callable[[AcceleratorBackend], BoundStepKernel | None]
        ] = {}
        self.metrics = RuntimeMetrics()
        self._sql_dirty: set[str] = set()

    def summary(self) -> str:
        info = self.backend.info
        return f"{self.name}[{info.backend}/{info.device_kind}]"

    def register_kernel(
        self,
        label: str,
        factory: Callable[[AcceleratorBackend], BoundStepKernel | None],
    ) -> None:
        """Bind a kernel factory to ``label`` (returns None to decline)."""
        self._kernel_factories[label] = factory

    def load(self, name: str, data: xr.Dataset, **options) -> None:
        if name in self.handles:
            self.handles[name].dataset = data
            self.handles[name].version += 1
        else:
            self.handles[name] = TableHandle(name=name, dataset=data)
        self._sql_dirty.add(name)

    def _sync_handles_to_sql(self) -> None:
        for name in list(self._sql_dirty):
            if name in self.handles:
                self.reference.load(name, self.handles[name].dataset)
            self._sql_dirty.discard(name)

    def execute(self, sql: str) -> None:
        self._sync_handles_to_sql()
        self.reference.execute(sql)

    def query(self, sql: str) -> pa.Table:
        self._sync_handles_to_sql()
        return self.reference.query(sql)

    def query_all(self, sqls: Sequence[str]) -> list[pa.Table]:
        self._sync_handles_to_sql()
        return list(self.reference.query_all(sqls))

    def operators(self, sql: str) -> int:
        self._sync_handles_to_sql()
        return int(self.reference.operators(sql))

    def compile_step(
        self,
        label: str,
        *,
        state_names: Sequence[str],
        sql_fallback: Callable[[DataFusion], Mapping[str, xr.Dataset]],
    ) -> CompiledStep:
        """Lower and compile a labelled step (R3, R8, R10)."""
        factory = self._kernel_factories.get(label)
        kernel = factory(self.backend) if factory is not None else None
        info = self.backend.info

        if kernel is None:
            reason = (
                "no kernel registered for label"
                if factory is None
                else f"backend {info.backend!r} declined (no GPU/WOOF)"
            )
            if self.strict:
                raise RuntimeError(f"strict mode: {label}: {reason}")
            self.metrics.schedule[label] = ScheduleEntry(
                label=label,
                implementation="fallback(datafusion)",
                chosen_by="default",
                declines=1,
                decline_reason=reason,
            )
            return CompiledStep(
                self, label, state_names, sql_fallback, kernel=None
            )

        self.metrics.schedule[label] = ScheduleEntry(
            label=label,
            implementation=f"kernel({info.backend}/{info.device_kind})",
            chosen_by="binding",
        )
        return CompiledStep(
            self, label, state_names, sql_fallback, kernel=kernel
        )

    def explain(self) -> str:
        """Render the runtime's visible schedule, residency, and transfers."""
        info = self.backend.info
        lines = [
            f"AcceleratedHost schedule ({info.device_name}):",
            (
                f"  resident handles : {len(self.handles)} tables "
                f"({self.metrics.peak_device_bytes / 1e6:.2f} MB peak device VRAM)"
            ),
            f"  host -> device   : {self.metrics.bytes_host_to_device / 1e6:.2f} MB",
            f"  device -> host   : {self.metrics.bytes_device_to_host / 1e6:.2f} MB",
        ]
        if info.memory_limit_bytes:
            pct = (
                100.0 * self.metrics.peak_device_bytes / info.memory_limit_bytes
            )
            lines.append(
                f"  device VRAM      : {info.memory_limit_bytes / 1e9:.2f} GB "
                f"({pct:.2f}% used)"
            )
        for label, entry in self.metrics.schedule.items():
            extra = f" [{entry.check_summary}]" if entry.check_summary else ""
            if entry.declines:
                extra += f" (declined: {entry.decline_reason})"
            lines.append(
                f"  step {label:<18} {entry.implementation:<24} "
                f"runs={entry.runs} time={entry.total_seconds:.3f}s{extra}"
            )
        return "\n".join(lines)


HOSTS: dict[str, type[Host]] = {
    "datafusion": DataFusion,
    "einfold": EinFold,
    "duckdb": DuckDB,
    "accelerated": AcceleratedHost,
}


def make_host(
    name: str, *, backend: str = "auto", strict: bool = False
) -> Host:
    if name == "accelerated":
        return AcceleratedHost(backend=backend, strict=strict)
    return HOSTS[name]()
