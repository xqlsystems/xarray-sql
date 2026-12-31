"""Engine-agnostic round-trip: Arrow query results → labeled ``xr.Dataset``.

The second seam of xarray-sql. Any engine's result — a DuckDB relation,
a ``pyarrow.Table``, a ``pyarrow.RecordBatchReader``, or any object
implementing the Arrow PyCapsule stream protocol — plus the registered
Dataset as a *template* is enough to rebuild a labeled, metadata-carrying
Dataset. Nothing here is engine-specific: results arrive as Arrow record
batches regardless of which engine executed the SQL.

Reconstruction of a *re-executable* result — a DuckDB relation, a
Polars LazyFrame (or eager DataFrame), or a DataFusion DataFrame; see
[xarray_sql.lazyscan][] — is lazy by default: data variables are read
on access by re-executing the engine's query narrowed to the selection.
Passing ``chunks=`` additionally wraps them in a chunk manager, one
window per chunk. DuckDB relations refuse the chunked path (a
thread-safety limitation noted on
[DuckDBHandle][xarray_sql.lazyscan.DuckDBHandle]); pair them with
``spill=True`` instead. One-shot Arrow streams have nothing to
re-execute and are materialized once into a dense in-memory Dataset.
"""

from __future__ import annotations

import os
import tempfile
import weakref
from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import xarray as xr

from .ds import (
    Sparsity,
    XarrayDataFrame,
    _build_lazy_scan,
    _dataset_from_batches,
    _finish_dataset,
    _read_or_discover,
    _result_dims,
)
from .lazyscan import LazyResultHandle, PolarsHandle, resolve_lazy_handle


def _guarded(batches: Any, max_bytes: int | None) -> list[pa.RecordBatch]:
    """Collect a batch iterable, erroring cleanly past ``max_bytes``.

    A result that would blow past the budget raises with the running
    size instead of exhausting memory, before the (larger) dense
    reconstruction is even attempted.
    """
    if max_bytes is None:
        return list(batches)
    out: list[pa.RecordBatch] = []
    total = 0
    for batch in batches:
        total += batch.nbytes
        if total > max_bytes:
            raise ValueError(
                f"result exceeded max_result_bytes={max_bytes:,} while "
                f"materializing (>= {total:,} bytes after "
                f"{sum(b.num_rows for b in out) + batch.num_rows:,} rows). "
                "Aggregate further, or reconstruct lazily with chunks=."
            )
        out.append(batch)
    return out


def _open_stream(result: Any) -> tuple[pa.Schema, Any] | None:
    """The result's Arrow batches as ``(schema, iterable)``, or ``None``.

    Probes, in order: ``pyarrow.Table`` / ``pyarrow.RecordBatch``,
    ``pyarrow.RecordBatchReader``, ``__arrow_c_stream__`` (the Arrow
    PyCapsule protocol — DuckDB relations qualify on duckdb >= 1.1), and
    a ``fetch_record_batch()`` method (DuckDB relations on older
    versions).
    """
    if isinstance(result, pa.RecordBatch):
        return result.schema, [result]
    if isinstance(result, pa.Table):
        return result.schema, result.to_batches()
    if isinstance(result, pa.RecordBatchReader):
        return result.schema, result
    if hasattr(result, "__arrow_c_stream__"):
        reader = pa.RecordBatchReader.from_stream(result)
        return reader.schema, reader
    if hasattr(result, "fetch_record_batch"):
        reader = result.fetch_record_batch()
        return reader.schema, reader
    return None


def _result_to_batches(
    result: Any, max_bytes: int | None = None
) -> tuple[pa.Schema, list[pa.RecordBatch]]:
    """Normalize an engine result into ``(schema, record batches)``.

    Accepts everything ``_open_stream`` recognizes, then objects
    with a ``to_arrow_table()`` method (DataFusion DataFrames and the
    [XarrayDataFrame][xarray_sql.ds.XarrayDataFrame] wrapper), then re-executable
    results without a stream protocol (a Polars LazyFrame), executed
    once through their lazy handle.
    """
    opened = _open_stream(result)
    if opened is not None:
        schema, batches = opened
        if isinstance(result, (pa.RecordBatch, pa.Table)):
            # Already in memory: nothing left for the budget to bound
            # (the dense-size check still applies downstream).
            return schema, list(batches)
        return schema, _guarded(batches, max_bytes)
    handle = resolve_lazy_handle(result)
    if hasattr(result, "to_arrow_table") and (
        max_bytes is None or handle is None
    ):
        # This branch materializes the whole result in one call before
        # the budget can observe a single batch, so with a budget set a
        # re-executable result streams through its handle below instead;
        # the post-materialization nbytes check is the fallback guard
        # for one-shot results whose only surface is to_arrow_table().
        table = result.to_arrow_table()
        if max_bytes is not None and table.nbytes > max_bytes:
            raise ValueError(
                f"result materialized to {table.nbytes:,} bytes, over "
                f"max_result_bytes={max_bytes:,}. Aggregate further, or "
                "reconstruct lazily with chunks=."
            )
        return table.schema, table.to_batches()
    if handle is not None:
        schema = handle.schema()
        names = list(schema.names)
        if max_bytes is None:
            return schema, handle.fetch({}, names)
        # fetch() may materialize the whole result inside the engine
        # before any batch surfaces (Polars collect()), which would
        # defeat the budget; enforce it on a true batch stream, or
        # refuse up front instead of erroring after the memory is spent.
        stream = getattr(handle, "stream", None)
        if stream is None:
            raise ValueError(
                "max_result_bytes cannot be enforced for "
                f"{type(result).__qualname__}: the result materializes "
                "fully before batches surface. Drop max_result_bytes=, "
                "or reconstruct lazily with chunks=."
            )
        return schema, _guarded(stream(names), max_bytes)
    raise TypeError(
        f"Cannot read an Arrow stream from {type(result).__qualname__}; "
        "expected a pyarrow Table/RecordBatch/RecordBatchReader, an object "
        "implementing __arrow_c_stream__, or an engine result exposing "
        "fetch_record_batch()/to_arrow_table()."
    )


def to_dataset(
    result: Any,
    dims: list[str] | None = None,
    template: xr.Dataset | None = None,
    sparsity: Sparsity = "result",
    fill_value: Any = np.nan,
    chunks: Mapping[str, int] | str | None = None,
    coords: Literal["discover", "template"] = "discover",
    max_result_bytes: int | None = None,
    spill: bool | str | os.PathLike = False,
) -> xr.Dataset:
    """Convert an engine's Arrow result into a labeled ``xr.Dataset``.

    The engine-agnostic counterpart of
    [XarrayDataFrame.to_dataset][xarray_sql.ds.XarrayDataFrame.to_dataset]: SQL in, array out, for engines
    xarray-sql does not wrap in a session of its own.

    Example (DuckDB)::

        con = duckdb.connect()
        xql.register(con, "era5", ds)
        rel = con.sql(
            "SELECT time, lat, lon, AVG(t2m) AS t2m FROM era5 "
            "GROUP BY time, lat, lon"
        )
        out = xql.to_dataset(rel, template=ds)

    Args:
        result: The engine's query result: a ``pyarrow.Table``,
            ``RecordBatch`` or ``RecordBatchReader``, any object
            implementing ``__arrow_c_stream__`` (DuckDB relations), or an
            object with ``fetch_record_batch()`` / ``to_arrow_table()``.
            The result is consumed once.
        dims: Result columns to use as Dataset dimensions. When ``None``,
            defaults to the ``template``'s dimensions that survive into
            the result columns (so aggregations that drop dims round-trip
            on the remaining ones). Either ``dims`` or ``template`` must
            be given.
        template: The source Dataset registered with the engine. Recovers
            metadata the tabular pivot strips (attrs, encoding, non-dim
            coordinates, dim-coord dtype), provides the ``dims``
            default, and sets each dimension's coordinate order (see
            the note below).
        sparsity: ``"result"`` (default) keeps only dim values present in
            the result. ``"template"`` reindexes to the template's full
            coord ranges, filling absent cells with ``fill_value``.
        fill_value: Fill for ``sparsity="template"``. Defaults to NaN.
        chunks: ``None`` (default) is lazy without a chunk manager, as
            with ``xr.open_dataset(chunks=None)``: each access
            re-executes the query narrowed to the selection and
            projected to the variable read, so ``.load()`` executes it
            once per variable. Dask is not required, and DuckDB
            relations work, since every access runs on the calling
            thread. Because reads re-execute, the connection must stay
            open while the result is used, later changes to the source
            show through, and a query whose rows vary between runs
            (``LIMIT`` without ``ORDER BY``, random sampling) should be
            read once with ``max_result_bytes=`` instead. One-shot
            streams (Arrow tables, readers, ADBC cursors) have nothing
            to re-execute and are read eagerly. A mapping
            (e.g. ``{"time": 100}``), ``"auto"``, or ``"inherit"``
            selects the lazy/chunked path: data variables are
            reconstructed window by window on access, each window
            re-executing the engine's query narrowed to its coordinate
            range (over a table registered through xarray-sql, that
            filter flows back into chunk pruning at the source).
            Requires a re-executable ``result`` — a Polars
            LazyFrame/DataFrame or a DataFusion DataFrame; DuckDB
            relations refuse the chunked path (add ``spill=True``).
        coords: How the lazy path learns each dimension's coordinate
            values. ``"discover"`` (default) runs one ``DISTINCT`` query
            per dim — correct for any query. ``"template"`` trusts the
            template's coord arrays instead, skipping discovery; only
            valid when the result spans the template's full extent (an
            unfiltered scan), and requires ``template=``.
        max_result_bytes: Optional budget for materializing the result.
            Setting it reads the result eagerly, in memory. Raises a
            clean ``ValueError`` (with the running size) as soon as the
            materializing result exceeds it — both while collecting the
            Arrow stream and before allocating the dense arrays —
            instead of exhausting memory. ``None`` (default) means
            unlimited. Results whose only surface is
            ``to_arrow_table()`` necessarily materialize in full before
            the budget can be checked (the check then runs on the
            materialized size); re-executable results stream instead,
            so the budget fires before full materialization.
        spill: Chunked reconstruction from a one-pass on-disk spill
            instead of per-window re-execution: the result is streamed
            *once* (bounded memory) into a temporary Parquet file, and
            windows re-execute against that file. This serves the two
            results the re-execution path cannot — DuckDB relations and
            one-shot Arrow streams — and trades per-window narrowness
            for a single full pass plus temporary disk. ``True`` spills
            to the system temp dir; a path spills into that directory.
            The file is removed when the returned Dataset is garbage
            collected. Requires Polars; only valid with ``chunks=``.

    Note:
        Each dimension sorts descending if ``template`` has a 1D monotonic
        decreasing coordinate for it, else ascending. Missing values
        (``NaN``, ``NaT``, SQL ``NULL``) sort last. This rule holds across
        all engines, ``chunks=`` settings, and result sizes, so SQL
        ``ORDER BY`` never changes a dimension's order.

        With ``sparsity="result"``, only the sort direction comes from
        ``template``, unless ``coords="template"`` is passed on a lazy
        path, which reuses the template's coordinates verbatim. With
        ``sparsity="template"``, the result reindexes to the template's
        exact coordinates. For any other order, call
        ``out.reindex_like(template)`` or ``.isel(...)``.
    Returns:
        An ``xr.Dataset`` with ``dims`` as dimensions and the remaining
        result columns as data variables: lazily indexed by default
        (in memory for one-shot streams or with ``max_result_bytes``), and
        lazily chunked when ``chunks`` is given.

    Raises:
        ValueError: When neither ``dims`` nor ``template`` resolves the
            dimension columns, a requested dim is missing from the result,
            or ``sparsity="template"`` is used without a template.
        TypeError: When ``result`` exposes no readable Arrow stream, or
            ``chunks`` is requested for a one-shot stream that cannot be
            re-executed.
    """
    if sparsity not in ("result", "template"):
        raise ValueError(
            f"sparsity must be 'result' or 'template', got {sparsity!r}"
        )
    if sparsity == "template" and template is None:
        raise ValueError("sparsity='template' requires template= to be given")
    if coords not in ("discover", "template"):
        raise ValueError(
            f"coords must be 'discover' or 'template', got {coords!r}"
        )
    if coords == "template" and template is None:
        raise ValueError("coords='template' requires template= to be given")
    if spill and chunks is None:
        raise ValueError(
            "spill= only applies to chunked reconstruction; pass chunks=."
        )

    if chunks is not None:
        if spill:
            return _to_dataset_spilled(
                result,
                dims,
                template,
                sparsity,
                fill_value,
                chunks,
                coords,
                spill,
            )
        return _to_dataset_lazy(
            result, dims, template, sparsity, fill_value, chunks, coords
        )
    if max_result_bytes is None:
        handle = resolve_lazy_handle(result)
        if handle is not None:
            return _to_dataset_lazy(
                result,
                dims,
                template,
                sparsity,
                fill_value,
                None,
                coords,
                _handle=handle,
            )

    schema, batches = _result_to_batches(result, max_result_bytes)
    field_names = [f.name for f in schema]
    field_types = {f.name: f.type for f in schema}

    dims = _resolve_dims(dims, template, field_names)

    if max_result_bytes is not None:
        _check_dense_size(
            batches, dims, field_names, field_types, max_result_bytes
        )
    ds = _dataset_from_batches(
        batches, dims, field_names, field_types, template
    )
    return _finish_dataset(
        ds, dims, template, sparsity, fill_value, None, field_types
    )


def _check_dense_size(
    batches: list[pa.RecordBatch],
    dims: list[str],
    field_names: list[str],
    field_types: dict[str, Any],
    max_bytes: int,
) -> None:
    """Error before allocating dense arrays larger than the budget.

    The dense grid is the coordinate product, which for sparse results
    can dwarf the Arrow input; check it against the same budget before
    a single output array is allocated.
    """
    sizes = []
    for d in dims:
        # Vectorized distinct count: a per-row Python set (to_pylist)
        # costs orders of magnitude more on wide results.
        arrays = [b.column(b.schema.names.index(d)) for b in batches]
        sizes.append(len(pc.unique(pa.chunked_array(arrays))) if arrays else 0)
    cells = int(np.prod(sizes)) if sizes else 0
    # Sparse eager integer results promote to float64 with NaN in
    # _scatter_batches_to_ndarray, so count them at float64's itemsize.
    sparse = sum(b.num_rows for b in batches) < cells
    total = 0
    for n in field_names:
        if n in dims:
            continue
        dt = np.dtype(field_types[n].to_pandas_dtype())
        itemsize = 8 if (sparse and dt.kind in ("i", "u")) else dt.itemsize
        total += cells * itemsize
    if total > max_bytes:
        raise ValueError(
            f"dense reconstruction needs {total:,} bytes "
            f"({cells:,} grid cells), over max_result_bytes="
            f"{max_bytes:,}. Aggregate further, or reconstruct lazily "
            "with chunks=."
        )


def _resolve_dims(
    dims: list[str] | None,
    template: xr.Dataset | None,
    field_names: list[str],
) -> list[str]:
    """Dimension columns, inferred from the template when not given."""
    if dims is None:
        if template is None:
            raise ValueError(
                "dims cannot be inferred without a template; pass "
                "dims=[...] or template=<the registered Dataset>."
            )
        dims = _result_dims(template, field_names)
        if not dims:
            raise ValueError(
                "dims cannot be inferred: no template dimension survives "
                "in the result columns. Pass dims=[...] explicitly."
            )
    missing = [d for d in dims if d not in field_names]
    if missing:
        raise ValueError(
            f"dims {missing} are not columns of the result {field_names}."
        )
    return dims


def _to_dataset_lazy(
    result: Any,
    dims: list[str] | None,
    template: xr.Dataset | None,
    sparsity: Sparsity,
    fill_value: Any,
    chunks: Mapping[str, int] | str | None,
    coords: Literal["discover", "template"],
    _handle: LazyResultHandle | None = None,
) -> xr.Dataset:
    """The lazy reconstruction behind ``to_dataset``.

    ``chunks=None`` returns lazily indexed variables without chunking
    them.
    """
    handle = _handle if _handle is not None else resolve_lazy_handle(result)
    if handle is None:
        raise TypeError(
            "Lazy reconstruction requires a re-executable engine result (a "
            "DuckDB relation, Polars LazyFrame/DataFrame, or DataFusion "
            "DataFrame); got "
            f"{type(result).__qualname__}, which is a one-shot stream. "
            "Pass the engine's lazy handle instead of a materialized "
            "result, add spill=True to reconstruct from a one-pass "
            "on-disk spill, or reconstruct eagerly (the default)."
        )
    schema = handle.schema()
    field_names = [f.name for f in schema]
    field_types = {f.name: f.type for f in schema}
    dims = _resolve_dims(dims, template, field_names)

    coord_arrays = None
    if coords == "template":
        assert template is not None
        missing = [d for d in dims if d not in template.coords]
        if missing:
            raise ValueError(
                f"coords='template' requires the template to carry coords "
                f"for every dim; missing {missing}."
            )
        coord_arrays = {d: np.asarray(template.coords[d].values) for d in dims}

    if chunks is None:
        # Lazily indexed and unchunked: every access runs on the calling
        # thread, so even handles that refuse chunking can serve it. A
        # small result is cheaper to read once than to discover lazily.
        batches = None
        if coord_arrays is None:
            batches, coord_arrays = _read_or_discover(
                handle, field_names, dims, template
            )
        if batches is not None:
            ds = _dataset_from_batches(
                batches, dims, field_names, field_types, template
            )
        else:
            ds = _build_lazy_scan(
                handle,
                dims,
                field_names,
                field_types,
                coord_arrays=coord_arrays,
                template=template,
            )
        return _finish_dataset(
            ds, dims, template, sparsity, fill_value, None, field_types
        )

    resolved = XarrayDataFrame._resolve_chunks(chunks, template, dims)
    if resolved is None:
        # "inherit" with no chunked source dimension to inherit from:
        # eager is the right execution, exactly as on the wrapper path.
        batches = handle.fetch({}, field_names)
        ds = _dataset_from_batches(
            batches, dims, field_names, field_types, template
        )
        return _finish_dataset(
            ds, dims, template, sparsity, fill_value, None, field_types
        )
    if not getattr(handle, "supports_chunked", True):
        raise NotImplementedError(
            "Chunked reconstruction is not supported for "
            f"{type(result).__qualname__}: re-executing a DuckDB "
            "relation from worker threads intermittently deadlocks in "
            "duckdb-python when the query scans a Python-backed table "
            "(see xarray_sql.lazyscan.DuckDBHandle.supports_chunked). "
            "Use chunks=None (lazy and unchunked: each access runs on the "
            "calling thread), add spill=True to reconstruct from a "
            "one-pass on-disk spill, or run the query through "
            "Polars (pl.scan_pyarrow_dataset(xql.arrow_dataset(ds))) "
            "or a DataFusion context."
        )
    ds = _build_lazy_scan(
        handle,
        dims,
        field_names,
        field_types,
        coord_arrays=coord_arrays,
        template=template,
    )
    return _finish_dataset(
        ds, dims, template, sparsity, fill_value, resolved, field_types
    )


def _to_dataset_spilled(
    result: Any,
    dims: list[str] | None,
    template: xr.Dataset | None,
    sparsity: Sparsity,
    fill_value: Any,
    chunks: Mapping[str, int] | str,
    coords: Literal["discover", "template"],
    spill: bool | str | os.PathLike,
) -> xr.Dataset:
    """Chunked reconstruction from a one-pass temporary Parquet spill.

    The result is streamed exactly once with bounded memory — through
    the engine handle where one exists (DuckDB spills on its dedicated
    engine thread; Polars uses its streaming sink), or straight from
    the Arrow stream for one-shot results — and the ordinary lazy
    reconstruction then runs against a Polars scan of the file, whose
    per-window predicates enjoy Parquet row-group pruning. The file is
    removed when the reconstruction handle is garbage collected.
    """
    import polars as pl

    directory = os.fspath(spill) if not isinstance(spill, bool) else None
    fd, path = tempfile.mkstemp(suffix=".parquet", dir=directory)
    os.close(fd)
    try:
        handle = resolve_lazy_handle(result)
        if handle is not None:
            handle.spill_parquet(path)
        else:
            _stream_to_parquet(result, path, template)
    except BaseException:
        os.unlink(path)
        raise
    spilled = PolarsHandle(pl.scan_parquet(path))
    weakref.finalize(spilled, _unlink_quietly, path)
    return _to_dataset_lazy(
        result,
        dims,
        template,
        sparsity,
        fill_value,
        chunks,
        coords,
        _handle=spilled,
    )


def _unlink_quietly(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


_MONTH_DAY_NANO = np.dtype(
    [("months", "<i4"), ("days", "<i4"), ("nanos", "<i8")]
)
_NANOS_PER_DAY = 86_400 * 10**9


def _as_durations(array: pa.Array) -> pa.Array:
    """Durations a database returned as intervals or text, as ``duration``.

    Databases without a duration type return month-day-nano intervals
    (DuckDB, PostgreSQL) or text such as ``'21600s'`` (MySQL, Trino).
    """
    if pa.types.is_interval(array.type):
        parts = np.frombuffer(
            array.buffers()[1],
            dtype=_MONTH_DAY_NANO,
            count=array.offset + len(array),
        )[array.offset :]
        valid = ~np.asarray(array.is_null())
        if parts["months"][valid].any():
            raise ValueError(
                "an interval spans calendar months, which have no fixed "
                "duration"
            )
        nanos = parts["days"].astype(np.int64) * _NANOS_PER_DAY + parts["nanos"]
        return pa.array(nanos, pa.duration("ns"), mask=~valid)
    return pa.array(pd.to_timedelta(array.to_pandas()), pa.duration("ns"))


def _as_timestamps(array: pa.Array) -> pa.Array:
    """Times a database returned as text (SQLite has no time type)."""
    # ISO8601 rather than an inferred format: SQLite text has a fraction
    # of a second only where there is one, so a column mixes both forms.
    times = pd.to_datetime(array.to_pandas(), format="ISO8601")
    return pa.array(times, pa.timestamp("ns"))


def _stream_to_parquet(
    result: Any, path: str, template: xr.Dataset | None = None
) -> None:
    """Write a one-shot Arrow result to Parquet, batch by batch.

    Coordinates the template holds as ``timedelta64`` or ``datetime64``
    but the database returned as intervals or text are written as
    durations and timestamps: Parquet cannot store month-day-nano
    intervals, and the windows the chunked reconstruction builds compare
    times, not text.
    """
    opened = _open_stream(result)
    if opened is None:
        raise TypeError(
            f"cannot spill {type(result).__qualname__}: no readable "
            "Arrow stream."
        )
    schema, batches = opened
    conversions = {}
    for i, field in enumerate(schema):
        if template is None or field.name not in template.coords:
            continue
        kind = template.coords[field.name].dtype.kind
        text = pa.types.is_string(field.type) or pa.types.is_large_string(
            field.type
        )
        if kind == "m" and (text or pa.types.is_interval(field.type)):
            conversions[i] = (_as_durations, pa.duration("ns"))
        elif kind == "M" and text:
            conversions[i] = (_as_timestamps, pa.timestamp("ns"))
    for i, (_, arrow_type) in conversions.items():
        schema = schema.set(i, schema.field(i).with_type(arrow_type))
    with pq.ParquetWriter(path, schema) as writer:
        for batch in batches:
            if conversions:
                columns = list(batch.columns)
                for i, (convert, _) in conversions.items():
                    columns[i] = convert(columns[i])
                batch = pa.RecordBatch.from_arrays(columns, schema=schema)
            writer.write_batch(batch)
