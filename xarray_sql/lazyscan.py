"""Re-executable engine handles behind the lazy chunked round-trip.

The lazy path of ``to_dataset(chunks=...)`` re-executes the engine's
query per accessed chunk, narrowed to that chunk's coordinate window and
columns. That requires the engine result to be *re-executable* — a
handle onto the query, not a one-shot stream of its rows. Each handle
here adapts one engine's native lazy surface to the three operations the
reconstruction needs:

* [schema][xarray_sql.lazyscan.LazyResultHandle.schema] — result column names/types, without
  executing the query;
* [distinct][xarray_sql.lazyscan.LazyResultHandle.distinct] — one column's distinct values
  (coordinate discovery; the caller sorts);
* [fetch][xarray_sql.lazyscan.LazyResultHandle.fetch] — the result narrowed by per-dimension
  windows and projected to the requested columns, as Arrow batches.

Windows are passed as [DimSpec][xarray_sql.lazyscan.DimSpec] values instead of rendered SQL so
each engine can express them with its own *typed* expression API —
strings would re-open every literal-formatting pitfall (timestamps,
floats, quoting) per dialect.

Handles compose with the registration seam: when the wrapped query
scans a Dataset registered through xarray-sql's pushdown machinery, the
per-chunk range filter flows back through the engine into
[XarrayPushdownDataset][xarray_sql.backends.pyarrow.XarrayPushdownDataset], so each
output chunk's access reads only the source chunks it maps onto.
"""

from __future__ import annotations

import contextlib
import os
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal, Protocol, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .df import _CAN_START_THREADS

DimSpec = tuple[Literal["range", "values"], Any, Any]
"""One dimension's window: ``("range", lo, hi)`` (inclusive bounds; the
requested coordinate positions are contiguous) or ``("values", array,
None)`` (explicit value list, for stepped/fancy indexers).

The payload stays ``Any``: the values are coordinate scalars handed to
the engine's typed expression API, which does the comparing — Python
never orders them, and a concrete union over coordinate dtypes
(timestamps, cftime, numerics, strings) would stay incomplete."""


def _collect_streaming(lf: Any) -> Any:
    """Collect a Polars LazyFrame on the streaming engine, if available.

    ``collect(engine="streaming")`` needs polars >= 1.25 (the test
    extra pins higher); an older installed polars raises TypeError on
    the unknown keyword, and the plain in-memory collect is a correct,
    if less memory-frugal, fallback.
    """
    try:
        return lf.collect(engine="streaming")
    except TypeError:
        return lf.collect()


def _plain(value: Any) -> Any:
    """A plain-Python literal (numpy scalars don't travel to engines)."""
    if isinstance(value, np.datetime64):
        return pd.Timestamp(value)
    if isinstance(value, np.timedelta64):
        return pd.Timedelta(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


class LazyResultHandle(Protocol):
    """A re-executable query result (see module docstring)."""

    def schema(self) -> pa.Schema: ...

    def distinct(self, column: str) -> np.ndarray: ...

    def fetch(
        self, specs: dict[str, DimSpec], columns: list[str]
    ) -> list[pa.RecordBatch]: ...

    def spill_parquet(self, path: str) -> None: ...

    # Handles may additionally offer ``stream(columns)``, yielding the
    # unfiltered result's Arrow batches incrementally instead of
    # materializing it first. The eager round-trip uses it to enforce
    # ``max_result_bytes`` while collecting; handles without it refuse
    # the budget rather than blow past it after collecting.


class DataFusionHandle:
    """Handle over a ``datafusion.DataFrame``."""

    def __init__(self, df: Any) -> None:
        self._df = df

    def schema(self) -> pa.Schema:
        return self._df.schema()

    def distinct(self, column: str) -> np.ndarray:
        from datafusion import col

        dim_only = self._df.select(col(f'"{column}"')).distinct()
        batches = [b.to_pyarrow() for b in dim_only.execute_stream()]
        if not batches:
            return cast(np.ndarray, np.asarray([]))
        return cast(
            np.ndarray,
            np.concatenate(
                [b.column(0).to_numpy(zero_copy_only=False) for b in batches]
            ),
        )

    def fetch(
        self, specs: dict[str, DimSpec], columns: list[str]
    ) -> list[pa.RecordBatch]:
        from datafusion import col, literal

        predicate = None
        for dim, (kind, a, b) in specs.items():
            c = col(f'"{dim}"')
            if kind == "range":
                p = (c >= literal(a)) & (c <= literal(b))
            else:
                # DataFusion 52.0.0 exposes no clean ``Expr.in_list``
                # from Python; OR-chained equalities constant-fold
                # equivalently and stay typed.
                p = c == literal(a[0])
                for v in a[1:]:
                    p = p | (c == literal(v))
            predicate = p if predicate is None else predicate & p
        out = self._df if predicate is None else self._df.filter(predicate)
        out = out.select(*(col(f'"{n}"') for n in columns))
        return [b.to_pyarrow() for b in out.execute_stream()]

    def stream(self, columns: list[str]) -> Iterator[pa.RecordBatch]:
        """Execute once, yielding Arrow batches as the plan produces them."""
        from datafusion import col

        out = self._df.select(*(col(f'"{n}"') for n in columns))
        return (b.to_pyarrow() for b in out.execute_stream())

    def spill_parquet(self, path: str) -> None:
        with pq.ParquetWriter(path, self.schema()) as writer:
            for batch in self._df.execute_stream():
                writer.write_batch(batch.to_pyarrow())


_STREAM_CLOSING = -1
_scan_state = threading.local()


@contextlib.contextmanager
def _duckdb_source_scan() -> Iterator[bool]:
    """Mark the current thread as loading a source block for an outer scan.

    Yields ``True`` when the shared DuckDB runner is busy (an outer DuckDB
    query or stream is active), so callers can evaluate nested Dask blocks
    synchronously on this thread without mutating global Dask config, and
    nested ``DuckDBHandle`` calls run on the nested lock instead of queuing
    behind the outer query and deadlocking.
    """
    prev = getattr(_scan_state, "nested", False)
    nested = prev or _duckdb_runner.is_busy
    _scan_state.nested = nested
    try:
        yield nested
    finally:
        _scan_state.nested = prev


class _DuckDBRunner:
    """Process-wide single-worker executor shared by all DuckDB handles.

    DuckDB's concurrency boundary is the connection rather than the
    individual relation, and ``DuckDBPyRelation`` does not expose its
    parent connection to Python. Routing all DuckDB handles through one
    shared engine thread ensures concurrent dask tasks across multiple
    handles backed by the same connection never enter it simultaneously.
    """

    _lock: threading.Lock
    _nested_lock: threading.Lock
    _stream_cond: threading.Condition
    _executor: ThreadPoolExecutor | None
    _thread_id: int | None
    _stream_owner: int | None
    _stream_token: object | None
    _active_tasks: int

    def __init__(self) -> None:
        self.reset_after_fork()

    def reset_after_fork(self) -> None:
        self._lock = threading.Lock()
        self._nested_lock = threading.Lock()
        self._stream_cond = threading.Condition(self._lock)
        self._executor = None
        self._thread_id = None
        self._stream_owner = None
        self._stream_token = None
        self._active_tasks = 0

    @property
    def is_busy(self) -> bool:
        return self._active_tasks > 0 or self._stream_owner is not None

    def run_nested(self, fn: Any) -> Any:
        with self._nested_lock:
            return fn()

    def _ensure_started(self) -> tuple[ThreadPoolExecutor, int]:
        if self._executor is None:
            with self._lock:
                if self._executor is None:
                    executor = ThreadPoolExecutor(
                        max_workers=1, thread_name_prefix="xarray-sql-duckdb"
                    )
                    try:
                        thread_id = executor.submit(
                            threading.get_ident
                        ).result()
                    except BaseException:
                        executor.shutdown(wait=False)
                        raise
                    self._thread_id = thread_id
                    self._executor = executor
        assert self._thread_id is not None
        return self._executor, self._thread_id

    def _wait_for_stream_locked(
        self, caller_id: int, thread_id: int | None
    ) -> None:
        while self._stream_owner is not None:
            if self._stream_owner == caller_id or caller_id == thread_id:
                raise RuntimeError(
                    "cannot execute another DuckDB operation while a "
                    "stream() is active"
                )
            self._stream_cond.wait()

    def _submit(
        self,
        fn: Any,
        *,
        allow_during_stream: bool = False,
        claim_token: object | None = None,
    ) -> Any:
        def tracked() -> Any:
            if self._active_tasks == 0:
                # Drain any in-flight nested prefetch from an early-stopped
                # outer scan before starting a new top-level DuckDB query.
                with self._nested_lock:
                    pass
            self._active_tasks += 1
            try:
                return fn()
            finally:
                self._active_tasks -= 1

        caller_id = threading.get_ident()
        if not _CAN_START_THREADS:
            # Single-threaded interpreters (Pyodide) have no other
            # threads to deadlock against; run engine calls inline.
            if not allow_during_stream:
                with self._stream_cond:
                    self._wait_for_stream_locked(caller_id, None)
                    if claim_token is not None:
                        self._stream_owner = caller_id
                        self._stream_token = claim_token
            return tracked()

        executor, thread_id = self._ensure_started()
        future: Any = None
        if allow_during_stream:
            if caller_id != thread_id:
                future = executor.submit(tracked)
        else:
            # Hold _stream_cond across the ownership check/claim AND
            # FIFO submission so another thread's open_stream() cannot
            # enqueue ahead of a run() that passed the check.
            with self._stream_cond:
                self._wait_for_stream_locked(caller_id, thread_id)
                if claim_token is not None:
                    self._stream_owner = caller_id
                    self._stream_token = claim_token
                if caller_id != thread_id:
                    future = executor.submit(tracked)
        if future is None:
            return tracked()

        try:
            return future.result()
        except BaseException:
            future.cancel()
            raise

    def run(self, fn: Any, *, allow_during_stream: bool = False) -> Any:
        return self._submit(fn, allow_during_stream=allow_during_stream)

    def open_stream(self, fn: Any) -> Any:
        token = object()
        aborted = False
        opened_reader: Any = None
        state_lock = threading.Lock()

        def open_on_engine() -> Any:
            nonlocal opened_reader
            with state_lock:
                if aborted:
                    return None
            reader = fn()
            with state_lock:
                if aborted:
                    reader.close()
                    return None
                opened_reader = reader
            return reader

        try:
            return self._submit(open_on_engine, claim_token=token)
        except BaseException:
            with state_lock:
                aborted = True
                reader_to_close = opened_reader
            if reader_to_close is not None:
                with self._stream_cond:
                    if self._stream_token is token:
                        self._stream_owner = _STREAM_CLOSING
                self.close_stream(reader_to_close.close, wait=False)
            else:
                with self._stream_cond:
                    if self._stream_token is token:
                        self._stream_owner = None
                        self._stream_token = None
                        self._stream_cond.notify_all()
            raise

    def close_stream(self, close_fn: Any, *, wait: bool = True) -> None:
        def close_on_engine() -> None:
            try:
                close_fn()
            finally:
                with self._stream_cond:
                    self._stream_owner = None
                    self._stream_token = None
                    self._stream_cond.notify_all()

        executor, thread_id = self._executor, self._thread_id
        if (
            not _CAN_START_THREADS
            or executor is None
            or threading.get_ident() == thread_id
        ):
            close_on_engine()
            return
        try:
            future = executor.submit(close_on_engine)
        except RuntimeError:
            # Executor already shut down at interpreter exit.
            close_on_engine()
            return
        if wait:
            future.result()


_duckdb_runner = _DuckDBRunner()
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_duckdb_runner.reset_after_fork)


class DuckDBHandle:
    """Handle over a ``duckdb.DuckDBPyRelation``.

    Relations are lazy relational algebra: ``filter``/``project`` derive
    new relations and every materialization runs the query again, so a
    single relation can serve any number of per-chunk fetches, each
    narrowed to its own window — the *re-executable* property the
    module docstring requires of every handle. Predicates are built
    with DuckDB's typed expression API, never rendered SQL text.

    Every engine call runs on one shared module-level engine thread,
    including building derived relations: ``filter`` and ``project``
    bind against the connection and take its lock. A query over a table
    registered through xarray-sql re-enters Python from DuckDB's
    execution threads (the Arrow scan callback) and needs the GIL, so a
    consumer thread (dask computing output chunks) that touched the
    connection while holding the GIL would deadlock against a running
    scan, and two handles sharing a connection would collide on it. With
    every call on one thread, no other thread enters the engine, and
    consumer threads only wait on a GIL-releasing future.
    """

    def __init__(self, rel: Any) -> None:
        self._rel = rel
        self._schema: pa.Schema | None = None
        self._nested_lock = threading.Lock()

    def _run(self, fn: Any) -> Any:
        def locked() -> Any:
            with self._nested_lock:
                return fn()

        if getattr(_scan_state, "nested", False):
            return _duckdb_runner.run_nested(locked)
        return _duckdb_runner.run(locked)

    @staticmethod
    def _to_arrow_table(rel: Any) -> pa.Table:
        if hasattr(rel, "to_arrow_table"):
            return rel.to_arrow_table()
        return rel.fetch_arrow_table()  # duckdb < 1.5

    @staticmethod
    def _to_arrow_reader(rel: Any) -> pa.RecordBatchReader:
        if hasattr(rel, "to_arrow_reader"):
            return rel.to_arrow_reader()
        return rel.fetch_record_batch()  # duckdb < 1.5

    def schema(self) -> pa.Schema:
        if self._schema is None:
            self._schema = cast(
                pa.Schema,
                self._run(
                    lambda: self._to_arrow_table(self._rel.limit(0)).schema
                ),
            )
        return self._schema

    def distinct(self, column: str) -> np.ndarray:
        import duckdb

        table = self._run(
            lambda: self._to_arrow_table(
                self._rel.project(duckdb.ColumnExpression(column)).distinct()
            )
        )
        return cast(
            np.ndarray,
            np.asarray(table.column(0).to_numpy(zero_copy_only=False)),
        )

    def fetch(
        self, specs: dict[str, DimSpec], columns: list[str]
    ) -> list[pa.RecordBatch]:
        import duckdb

        predicate = None
        for dim, (kind, a, b) in specs.items():
            c = duckdb.ColumnExpression(dim)
            if kind == "range":
                p = (c >= duckdb.ConstantExpression(_plain(a))) & (
                    c <= duckdb.ConstantExpression(_plain(b))
                )
            else:
                p = c.isin(*(duckdb.ConstantExpression(_plain(v)) for v in a))
            predicate = p if predicate is None else predicate & p

        def run() -> list[pa.RecordBatch]:
            rel = (
                self._rel if predicate is None else self._rel.filter(predicate)
            )
            rel = rel.project(*(duckdb.ColumnExpression(n) for n in columns))
            with self._to_arrow_reader(rel) as reader:
                return list(reader)

        return cast(list[pa.RecordBatch], self._run(run))

    def stream(self, columns: list[str]) -> Iterator[pa.RecordBatch]:
        """Execute once, yielding Arrow batches as DuckDB produces them.

        The reader is closed on the engine thread, even when the consumer
        stops early, so the query is never torn down from another thread.
        Callers should exhaust or ``.close()`` the returned iterator
        (for example with ``contextlib.closing``) because an active
        stream holds the shared DuckDB runner until closed.
        """
        import duckdb

        reader = _duckdb_runner.open_stream(
            lambda: self._to_arrow_reader(
                self._rel.project(
                    *(duckdb.ColumnExpression(n) for n in columns)
                )
            )
        )
        try:
            batches = iter(reader)
            while (
                batch := _duckdb_runner.run(
                    lambda: next(batches, None), allow_during_stream=True
                )
            ) is not None:
                yield batch
        finally:
            _duckdb_runner.close_stream(reader.close)

    def spill_parquet(self, path: str) -> None:
        def run() -> None:
            with self._to_arrow_reader(self._rel) as reader:
                with pq.ParquetWriter(path, reader.schema) as writer:
                    for batch in reader:
                        writer.write_batch(batch)

        self._run(run)


def _nanosecond(dtype: Any) -> str | None:
    """The numpy ``[ns]`` type matching a Polars time column, else ``None``."""
    import polars as pl

    if isinstance(dtype, pl.Datetime):
        return "datetime64[ns]"
    if isinstance(dtype, pl.Duration):
        return "timedelta64[ns]"
    return None


def _in_zone(expr: Any, dtype: Any) -> Any:
    """*expr*, a naive UTC time, in *dtype*'s zone if it has one."""
    zone = getattr(dtype, "time_zone", None)
    if zone:
        return expr.dt.replace_time_zone("UTC").dt.convert_time_zone(zone)
    return expr


def _polars_times(values: np.ndarray, dtype: Any) -> Any:
    """Window times or durations as a Polars Series of the column's type.

    Built from the numpy values, so nanoseconds survive: Polars reads a
    ``pd.Timestamp``, ``pd.Timedelta``, or ``datetime`` literal as
    microseconds, which never equals a value in a nanosecond column
    (``is_in`` then matches nothing, or fails as a join on mismatched
    key types). A naive window time is a UTC instant; it is expressed in
    the column's zone, if any.
    """
    import polars as pl

    series = pl.Series(np.asarray(values, dtype=_nanosecond(dtype)))
    return _in_zone(series, dtype).cast(dtype)


def _polars_value(value: Any, dtype: Any) -> Any:
    """One window bound as a Polars literal comparable with *dtype*."""
    import polars as pl

    unit = _nanosecond(dtype)
    if unit and isinstance(value, (np.datetime64, np.timedelta64)):
        # From the integer count, which is exact; a Python object is not.
        nanos = int(value.astype(unit).astype("int64"))
        literal = pl.lit(nanos, dtype=pl.Int64).cast(type(dtype)("ns"))
        return _in_zone(literal, dtype).cast(dtype)
    return _plain(value)


class PolarsHandle:
    """Handle over a ``polars.LazyFrame``.

    Per-window fetches run on the streaming engine, so a window read
    never materializes more than the window even when the frame scans
    an out-of-core source.
    """

    def __init__(self, lf: Any) -> None:
        self._lf = lf

    def schema(self) -> pa.Schema:
        import polars as pl

        return pl.DataFrame(schema=self._lf.collect_schema()).to_arrow().schema

    def distinct(self, column: str) -> np.ndarray:
        import polars as pl

        out = _collect_streaming(self._lf.select(pl.col(column).unique()))
        return cast(np.ndarray, out.to_series().to_numpy())

    def fetch(
        self, specs: dict[str, DimSpec], columns: list[str]
    ) -> list[pa.RecordBatch]:
        import polars as pl

        schema = self._lf.collect_schema()
        exprs = []
        for dim, (kind, a, b) in specs.items():
            dtype = schema.get(dim)
            if kind == "range":
                exprs.append(
                    pl.col(dim).is_between(
                        _polars_value(a, dtype), _polars_value(b, dtype)
                    )
                )
            elif getattr(a, "dtype", None) is not None and a.dtype.kind == "f":
                # Upstream Polars translates float ``is_in`` literals
                # imprecisely (silently matching nothing); degenerate
                # ranges compare exactly. Reproduced on polars 1.42.
                # ``any_horizontal`` keeps the disjunction flat — a
                # left-deep OR chain plans quadratically in the number
                # of values.
                exprs.append(
                    pl.any_horizontal(
                        [pl.col(dim).is_between(*(_plain(v),) * 2) for v in a]
                    )
                )
            elif _nanosecond(dtype):
                exprs.append(pl.col(dim).is_in(_polars_times(a, dtype)))
            else:
                exprs.append(pl.col(dim).is_in([_plain(v) for v in a]))
        lf = self._lf.filter(*exprs) if exprs else self._lf
        out = _collect_streaming(lf.select([pl.col(n) for n in columns]))
        return cast(list[pa.RecordBatch], out.to_arrow().to_batches())

    def stream(self, columns: list[str]) -> Iterator[pa.RecordBatch]:
        """Execute once, yielding Arrow batches incrementally.

        Unlike [fetch][xarray_sql.lazyscan.PolarsHandle.fetch], whose ``collect`` materializes the whole
        result inside the engine before any batch surfaces, this yields
        batches as the streaming engine produces them, so a byte budget
        can fire before the result is fully in memory. Requires
        ``LazyFrame.collect_batches`` (polars >= 1.33); older Polars
        raises here, before anything is collected.
        """
        import polars as pl

        lf = self._lf.select([pl.col(n) for n in columns])
        if not hasattr(lf, "collect_batches"):
            raise ValueError(
                "streaming collection of a Polars LazyFrame requires "
                "polars >= 1.33 (LazyFrame.collect_batches)."
            )

        def generate() -> Iterator[pa.RecordBatch]:
            for frame in lf.collect_batches(engine="streaming"):
                yield from frame.to_arrow().to_batches()

        return generate()

    def spill_parquet(self, path: str) -> None:
        self._lf.sink_parquet(path)


def resolve_lazy_handle(result: Any) -> LazyResultHandle | None:
    """Adapt an engine result to a handle, or ``None`` if it is one-shot.

    Recognizes DuckDB relations, Polars lazy *and* eager frames (an
    eager frame re-executes trivially over its in-memory data), and
    DataFusion DataFrames. ``pyarrow`` tables/readers and bare
    ``__arrow_c_stream__`` objects are one-shot streams: there is no
    query to re-execute, so the lazy path cannot serve them.
    """
    root = type(result).__module__.split(".")[0]
    if root in ("duckdb", "_duckdb") and hasattr(result, "filter"):
        return DuckDBHandle(result)
    if root == "polars":
        import polars as pl

        if isinstance(result, pl.LazyFrame):
            return PolarsHandle(result)
        if isinstance(result, pl.DataFrame):
            return PolarsHandle(result.lazy())
    if hasattr(result, "execute_stream") and hasattr(result, "logical_plan"):
        return DataFusionHandle(result)
    return None
