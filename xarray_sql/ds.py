"""Reconstruct xarray Datasets from SQL query results.

The inverse of the forward Dataset-to-table pivot done by
[xarray_sql.df.pivot][]. Internally defines an [XarrayDataFrame][xarray_sql.ds.XarrayDataFrame]
wrapper around the DataFusion ``DataFrame`` returned by
[Context.sql][xarray_sql.sql.Context.sql], with a [XarrayDataFrame.to_dataset][xarray_sql.ds.XarrayDataFrame.to_dataset]
method that round-trips a query result back to ``xr.Dataset``.

Reconstruction is controlled by the ``chunks`` argument to
[XarrayDataFrame.to_dataset][xarray_sql.ds.XarrayDataFrame.to_dataset] -- the xarray idiom for tuning how a
result is partitioned -- rather than by reflecting on the query plan:

* **Eager** (``chunks=None``, or the default ``"inherit"`` when the
  result keeps no multi-chunk source dimension): the plan executes
  exactly once via ``execute_stream`` and the result is scattered into a
  dense in-memory Dataset. This is the right default for reductions
  (aggregations), whose results are small, and it never re-executes.
* **Lazy / chunked** (``chunks`` is a mapping, ``"auto"``, or
  ``"inherit"`` over a multi-chunk source dimension): data variables are
  backed by [SQLBackendArray][xarray_sql.ds.SQLBackendArray] wrapped in
  ``xarray.core.indexing.LazilyIndexedArray`` and chunked via xarray's
  configured chunk manager (dask, cubed, ...). Each chunk maps onto the
  source partitions and reads its coordinate range on access by
  translating the indexer into a DataFusion ``filter`` expression, so only
  the requested partitions are materialized as Arrow ``RecordBatch`` es
  and scattered into numpy.

``.compute()`` materializes the whole Dataset in memory.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any, Literal, cast

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import xarray as xr

from .lazyscan import DataFusionHandle, DimSpec, LazyResultHandle

Sparsity = Literal["result", "template"]
"""Output coordinate extent for a filtered round-trip.

* ``"result"`` keeps only the dim values present in the query result, so
  the output is sparse and equal to whatever rows came back.
* ``"template"`` reindexes to the registered Dataset's full coord ranges
  and fills absent cells with ``fill_value``.
"""


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _result_dims(template: xr.Dataset, columns) -> list[str]:
    """The template's dims that survive into a result's *columns*.

    In the variables' axis order, not ``template.dims``'s name order. A
    mixed-dimension template has one order per group of variables, so
    the variables the result carries pick theirs: ``AVG(temperature) ...
    GROUP BY level`` keeps ``level`` although the template's first
    variable has none. A result carrying no template variable (only
    aliases such as ``wind``) may keep any template dim.
    """
    columns = set(columns)
    carried = [name for name in template.data_vars if name in columns]
    order: list = []
    for name in carried or list(template.data_vars):
        order.extend(d for d in template[name].dims if d not in order)
    if not order:
        order = list(template.dims)
    return [d for d in order if d in columns]


_TIMEDELTA_PARTS = (
    "weeks",
    "days",
    "hours",
    "minutes",
    "seconds",
    "milliseconds",
    "microseconds",
    "nanoseconds",
)


def _timedelta(value: Any) -> pd.Timedelta:
    """One duration a database returned as an interval or as text.

    Arrow's month-day-nano intervals (DuckDB, PostgreSQL) arrive as
    pandas ``DateOffset`` objects; MySQL and Trino return text such as
    ``'21600s'``.
    """
    if value is None:
        return pd.NaT
    if isinstance(value, pd.DateOffset):
        parts = value.kwds
        if parts.get("years") or parts.get("months"):
            raise ValueError(
                f"{value!r} spans calendar months, which have no fixed duration"
            )
        return pd.Timedelta(**{k: parts.get(k, 0) for k in _TIMEDELTA_PARTS})
    return pd.Timedelta(value)


def _as_dtype(coord: xr.DataArray, dtype: np.dtype) -> xr.DataArray:
    """*coord* cast to the template's *dtype*.

    Databases without a duration type hand timedeltas back as intervals
    or text, which numpy cannot cast; those are parsed first. (Integers
    need nothing: numpy reads them as counts of the template's unit,
    which is how durations are stored where no duration type exists.)
    """
    if dtype.kind == "m" and coord.dtype.kind in "OUS":
        values = np.array(
            [_timedelta(v) for v in coord.values], dtype="timedelta64[ns]"
        )
        return coord.copy(data=values.astype(dtype))
    return coord.astype(dtype)


_NARROWINGS = {("i", "b"), ("u", "b"), ("i", "u"), ("f", "f")}
"""(result kind, template kind) pairs a database may have widened."""


def _restore_dtype(var: xr.DataArray, template: xr.DataArray) -> xr.DataArray:
    """*var* as the *template* variable's dtype, when *var* is that variable.

    Databases without a type widen it: SQLite stores ``float32`` as
    ``float64`` and ``bool`` as an integer, MySQL ``bool`` as ``int8``, and
    databases without unsigned integers store them as signed ones. A plain
    ``SELECT`` of such a column is narrowed back.

    Whether the column is the variable is read from its dims, since the
    query itself is not available here: a plain select (filtered or not)
    keeps every dim of the variable, while an aggregate such as
    ``SUM(flag) AS flag`` reduces some away and keeps the result's dtype,
    whatever its values. The narrowing must also be exact, and only
    in-memory values can be checked, so a lazily reconstructed variable
    keeps the result's dtype too.
    """
    dtype = template.dtype
    # ``var.data`` would load a lazy variable; check without reading it.
    if var.dtype == dtype or not var.variable._in_memory:
        return var
    if set(var.dims) != set(template.dims):
        return var
    if (var.dtype.kind, dtype.kind) not in _NARROWINGS:
        return var
    values = var.values
    if dtype.kind == "u" and values.size and values.min() < 0:
        return var  # the cast would wrap negative values around
    narrowed = values.astype(dtype)
    if not np.array_equal(
        narrowed.astype(values.dtype), values, equal_nan=True
    ):
        return var
    return var.copy(data=narrowed)


def _apply_template(ds: xr.Dataset, template: xr.Dataset) -> xr.Dataset:
    """Recover metadata that the forward SQL pivot strips.

    Adds back, where unambiguous:

    * Data-variable ``attrs`` and ``encoding`` for vars present in
      ``template`` (aggregation aliases like ``air_avg`` get nothing).
      Dtype-bound encoding keys (``dtype``, ``_FillValue``,
      ``missing_value``) are intentionally dropped: SQL may have
      changed the column's dtype (e.g. ``int16`` -> ``float64`` after
      ``AVG`` or a null-introducing filter), and reattaching the
      source's packing would make a later ``ds.to_netcdf()`` write
      corrupt values.
    * Data-variable dtype, where the database widened it and every value
      survives the narrowing exactly (see ``_restore_dtype``).
    * Dim-coordinate dtype, where SQL upcasted (datetime is the
      canonical case).
    * Non-dim coordinates whose dims are all present in ``ds`` (scalar
      coords attach as-is; vector coords use ``.sel``).
    * Dataset-level ``attrs``.

    Skipped coords are warned about once per call.
    """
    out = ds.copy()

    # 1. Data-var dtype, attrs, and encoding for vars present in the
    #    template. Aggregation aliases absent from template inherit nothing.
    for name in list(out.data_vars):
        if name in template.data_vars:
            out[name] = _restore_dtype(out[name], template[name])
            out[name].attrs = dict(template[name].attrs)
            # Drop dtype-bound encoding keys; SQL may have changed dtype.
            enc = {
                k: v
                for k, v in template[name].encoding.items()
                if k not in {"dtype", "_FillValue", "missing_value"}
            }
            out[name].encoding = enc

    # 2. Restore dim-coordinate dtype when SQL changed it (e.g. datetime
    #    upcast through pyarrow / pandas) and copy the source's dim-coord
    #    attrs (``standard_name``, ``long_name``, ``units``, etc.).
    for d in list(out.dims):
        if d in template.coords:
            tdt = template.coords[d].dtype
            if out.coords[d].dtype != tdt:
                try:
                    out = out.assign_coords({d: _as_dtype(out.coords[d], tdt)})
                except (ValueError, TypeError):
                    pass  # incompatible cast; leave as-is
            out[d].attrs = dict(template.coords[d].attrs)

    # 3. Non-dim coordinates whose dims are all present in the result.
    out_dims = set(out.dims)
    skipped: list[str] = []
    for cname, coord in template.coords.items():
        if cname in template.dims:
            continue  # dim coord; already in out
        if not set(coord.dims) <= out_dims:
            continue  # spans dims the result lacks
        try:
            if not coord.dims:
                # Scalar coord (e.g. weather_dataset.reference_time).
                out = out.assign_coords({cname: coord})
            else:
                sel = {d: out.coords[d] for d in coord.dims}
                out = out.assign_coords({cname: coord.sel(sel)})
        except (KeyError, ValueError, TypeError):
            skipped.append(cname)

    # 4. Dataset-level attrs.
    out.attrs = dict(template.attrs)

    if skipped:
        warnings.warn(
            f"Could not re-attach non-dim coordinates from template: {skipped}",
            stacklevel=3,
        )
    return out


def _axis_numeric(values: np.ndarray) -> np.ndarray:
    """View an axis as float64 for affine position arithmetic."""
    if values.dtype.kind == "M":
        return values.astype("datetime64[ns]").view("int64").astype("float64")
    return values.astype("float64", copy=False)


def _affine_axis(requested: np.ndarray) -> tuple[float, float] | None:
    """``(origin, step)`` when *requested* is uniformly spaced, else None.

    Uniform spacing must hold exactly enough that ``rint((v - origin) /
    step)`` recovers every index: the deviation of each element from its
    affine prediction is checked against a quarter step. Non-numeric
    axes (strings, cftime objects) never qualify.
    """
    if requested.dtype.kind not in ("i", "u", "f", "M") or len(requested) < 2:
        return None
    numeric = _axis_numeric(requested)
    step = (numeric[-1] - numeric[0]) / (len(numeric) - 1)
    if step == 0 or not np.isfinite(step):
        return None
    predicted = numeric[0] + step * np.arange(len(numeric))
    # Written as a <= comparison so a NaN anywhere in the axis (e.g. a
    # NULL dim value in the result) fails the check and falls back to
    # the non-affine lookup, whose hash strategy matches NaN by value
    # equality (pandas index lookups treat NaN as equal to NaN).
    if not (np.abs(numeric - predicted) <= 0.25 * abs(step)).all():
        return None
    return float(numeric[0]), float(step)


class _CoordLookup:
    """Maps one dimension's coordinate values to their array positions.

    Built once per dimension per reconstruction, then probed with every
    batch's coordinate column. Three strategies, fastest applicable wins:

    * **Affine** — the axis is uniformly spaced (the norm for rasters and
      regular time steps, ascending or descending): the position is
      ``rint((value - origin) / step)``, a fused vector op with no per-row
      lookup at all.
    * **Hash** — irregular axes (station networks, arbitrary point sets)
      with unique values: a ``pd.Index`` built once; ``get_indexer``
      probes its persistent hash table per batch, O(1) amortized per
      row instead of a per-row binary search. Building the table once
      here, outside the batch loop, is what makes this fast, and it is
      only correct to reuse because the axis does not change between
      batches. The table holds roughly twice the transient memory of
      the sorted copy the search strategy needs; affine axes build
      neither.
    * **Sorted search** — axes the hash strategy cannot represent:
      duplicate values (a unique-key table has no single position per
      value) or dtypes ``pd.Index`` does not support (e.g. float16):
      ``np.argsort`` once, then ``np.searchsorted`` per batch (O(log n)
      per row). With duplicates, each value resolves to one of the
      positions holding it (which one is unspecified), and rows
      targeting the same cell overwrite in batch order — the scatter's
      last-write-wins semantics.

    Only the hash strategy can detect a probe value absent from the
    axis; ``positions_for`` then raises ``ValueError`` — a symptom of a
    filtered query whose coordinate discovery missed a value, which
    would otherwise scatter to a wrong cell. The affine strategy rounds
    such a value to the nearest grid position and the sorted strategy
    resolves it to a neighbor, both preserving their historical
    semantics.
    """

    def __init__(self, requested: np.ndarray) -> None:
        self._affine: tuple[float, float] | None = _affine_axis(requested)
        self._hash_index: pd.Index | None = None
        self._missing_pos: int | None = None
        self._sorted_idx: np.ndarray | None = None
        self._sorted_req: np.ndarray | None = None
        if self._affine is None:
            index: pd.Index | None
            try:
                index = pd.Index(requested)
            except (NotImplementedError, TypeError):
                # Dtypes pandas cannot index (e.g. float16) take the
                # sorted-search strategy, which only needs numpy
                # comparisons.
                index = None
            if index is not None and index.is_unique:
                self._hash_index = index
                na_positions = np.flatnonzero(pd.isna(requested))
                if len(na_positions) == 1:
                    self._missing_pos = int(na_positions[0])
            else:
                self._sorted_idx = np.argsort(requested)
                self._sorted_req = requested[self._sorted_idx]

    def positions_for(self, vals: np.ndarray, dim: str) -> np.ndarray:
        """Positions of ``vals`` within the axis, in axis order."""
        if self._affine is not None:
            origin, step = self._affine
            pos = np.rint((_axis_numeric(vals) - origin) / step).astype(np.intp)
            return cast(np.ndarray, pos)
        if self._hash_index is not None:
            pos = np.asarray(self._hash_index.get_indexer(vals))
            if (pos < 0).any():
                if self._missing_pos is not None:
                    # An object-dtype template may hold None while Arrow
                    # decodes a numeric NULL as NaN (or vice versa); map
                    # unmatched missing keys to the axis's missing slot.
                    unmatched_na = (pos < 0) & pd.isna(vals)
                    if unmatched_na.any():
                        pos = pos.copy()
                        pos[unmatched_na] = self._missing_pos
                if (pos < 0).any():
                    missing = vals[pos < 0]
                    raise ValueError(
                        f"result contains {len(missing)} value(s) for "
                        f"dimension {dim!r} not present in its coordinate "
                        f"array (first: {missing[0]!r}); the query result "
                        "does not match the reconstruction's coordinates."
                    )
            return cast(np.ndarray, pos)
        assert self._sorted_req is not None and self._sorted_idx is not None
        pos_in_sorted = np.searchsorted(self._sorted_req, vals)
        return cast(np.ndarray, self._sorted_idx[pos_in_sorted])


def _scatter_batches_to_ndarray(
    batches: list[pa.RecordBatch],
    dimension_columns: list[str],
    requested: dict[str, np.ndarray],
    var_name: str,
    out_shape: tuple[int, ...],
    dtype: np.dtype,
    drop_axes: list[int],
    lazy: bool = False,
) -> np.ndarray:
    """Convert filtered Arrow ``RecordBatch`` rows into a dense N-D numpy array.

    SQL query results arrive as flat rows; xarray expects N-D arrays.
    This bridges the two: each row carries the dim-coord values that
    identify its cell in the output cube plus the value to write there.
    We look up each row's N-D position within the caller's requested
    coord arrays (see ``_CoordLookup``), then scatter-write the value
    at that index.

    Missing combinations (sparse results from filtered queries) stay as
    ``NaN`` for floating-point outputs and ``NaT`` for datetime/timedelta
    outputs by pre-filling the buffer. Integer outputs (``dtype.kind in
    ("i", "u")``) track which cells were written: if any is missing, the
    eager result (``lazy=False``) is promoted to ``float64`` with ``NaN``
    in those cells, while a lazy chunk (``lazy=True``, whose dtype is
    already fixed) raises ``ValueError``. Fully covered integer outputs
    keep their dtype.
    """
    if np.issubdtype(dtype, np.floating):
        out = np.full(out_shape, np.nan, dtype=dtype)
    elif dtype.kind in ("M", "m"):
        out = np.full(out_shape, dtype.type("NaT"), dtype=dtype)
    else:
        out = np.empty(out_shape, dtype=dtype)

    is_int = dtype.kind in ("i", "u")
    written = np.zeros(out_shape, dtype=bool) if is_int else None

    lookups = {d: _CoordLookup(requested[d]) for d in dimension_columns}

    for batch in batches:
        if batch.num_rows == 0:
            continue
        schema_names = batch.schema.names
        # Build per-dim position arrays for this batch (positions within
        # the caller's requested coord order).
        positions = []
        for d in dimension_columns:
            col_arr = batch.column(schema_names.index(d))
            vals = col_arr.to_numpy(zero_copy_only=False)
            positions.append(lookups[d].positions_for(vals, dim=d))
        value_arr = batch.column(schema_names.index(var_name)).to_numpy(
            zero_copy_only=False
        )
        out[tuple(positions)] = value_arr.astype(dtype, copy=False)
        if written is not None:
            written[tuple(positions)] = True

    if written is not None and not written.all():
        if lazy:
            raise ValueError(
                f"integer variable {var_name!r} has cells with no result row "
                "in this chunk, which a lazy integer array cannot represent. "
                f"Use CAST({var_name} AS DOUBLE) in the query (or "
                "chunks=None for small eager results without a coordinate "
                "template, which promote to float64 with NaN)."
            )
        # Matches xarray.DataArray.reindex/where: int64/uint64 values above
        # 2**53 round to the nearest float64 when promoted to represent NaN.
        out = out.astype(np.float64)
        out[~written] = np.nan

    if drop_axes:
        out = np.squeeze(out, axis=tuple(drop_axes))
    return cast(np.ndarray, out)


class SQLBackendArray(xr.backends.BackendArray):
    """Read-only lazy N-D array view over a re-executable SQL result.

    Bridges xarray's lazy-indexing interface
    (``xarray.backends.BackendArray``) to an engine query result,
    so an xarray ``Dataset`` can present a SQL query as if it were a
    materialized N-D array without actually loading any data until the
    caller asks for it. This is the workhorse that lets
    [XarrayDataFrame.to_dataset][xarray_sql.ds.XarrayDataFrame.to_dataset] (and the engine-agnostic
    ``xql.to_dataset(chunks=...)``) return a Dataset cheaply.

    On each ``__getitem__`` call, the requested xarray indexer is
    translated into per-dimension coordinate windows and a column
    projection, executed through a
    [LazyResultHandle][xarray_sql.lazyscan.LazyResultHandle] (DataFusion, DuckDB,
    or Polars — each renders the windows with its own typed expression
    API). The resulting Arrow ``RecordBatch`` es are scattered into a
    preallocated numpy buffer, so only the requested data is
    materialized.

    Constraints and caveats:

    - Read-only: there is no write path; the backend exists to surface
      query results, not to round-trip writes into a SQL store.
    - The underlying engine object may hold non-picklable references
      (DataFusion's ``SessionContext``, a DuckDB connection). The class
      therefore overrides ``__copy__`` and ``__deepcopy__`` to return
      ``self`` -- this is safe because the backend is read-only.
    - ``IndexingSupport.OUTER``: ``BasicIndexer`` and ``OuterIndexer``
      are translated to filter predicates directly; ``VectorizedIndexer``
      paths through xarray's adapter to outer-then-gather and so still
      works, just less efficiently.

    Raises:
        ValueError, engine exceptions: propagated from the underlying
            filter/project/execute chain if a predicate refers to a
            missing column, the dtype of a literal is incompatible, or
            the execution itself fails.
        ValueError: from the coordinate lookup (``_CoordLookup``) when
            the result contains values for an irregular unique axis
            that are not present in the wrapper's pre-computed coord
            arrays -- usually a symptom of a filtered query whose coord
            discovery missed a value.
        ValueError: when an integer variable has cells with no result row
            in the requested chunk (a lazy integer array cannot represent
            missing values as ``NaN`` without changing its fixed dtype).

    Constructed by ``_build_lazy_scan``; users should not instantiate
    this class directly.
    """

    def __init__(
        self,
        handle: LazyResultHandle,
        var_name: str,
        dimension_columns: list[str],
        coord_arrays: dict[str, np.ndarray],
        shape: tuple[int, ...],
        dtype: np.dtype,
    ) -> None:
        self._handle = handle
        self._var_name = var_name
        self._dimension_columns = list(dimension_columns)
        self._coord_arrays = coord_arrays
        # Computed once per dim: whether the whole coordinate array is
        # strictly monotonic, the precondition for translating contiguous
        # positional windows into value ranges (see _dim_spec).
        self._monotonic = {
            d: _strictly_monotonic(coord_arrays[d]) for d in dimension_columns
        }
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)

    def __getitem__(self, key: Any) -> np.ndarray:
        return cast(
            np.ndarray,
            xr.core.indexing.explicit_indexing_adapter(
                key,
                self.shape,
                xr.core.indexing.IndexingSupport.OUTER,
                self._raw_getitem,
            ),
        )

    def __copy__(self) -> "SQLBackendArray":
        # The backend is read-only; the underlying DataFusion DataFrame
        # holds a non-picklable SessionContext reference, so sharing the
        # same backend across a copy is both safe and necessary.
        return self

    def __deepcopy__(self, memo: dict) -> "SQLBackendArray":
        return self

    # ------------------------------------------------------------------

    def _raw_getitem(self, key: tuple) -> np.ndarray:
        """Materialize the indexed region described by *key* via the engine.

        ``key`` is a tuple of ``int``/``slice``/1-D integer-array, one per
        dim, in ``_dimension_columns`` order.
        """
        requested: dict[str, np.ndarray] = {}
        # Per-dim windows for the engine. Dims whose indexer covers the
        # full extent are omitted entirely so the engine doesn't have to
        # evaluate a tautology.
        specs: dict[str, DimSpec] = {}
        drop_axes: list[int] = []
        for axis, (dim, k) in enumerate(
            zip(self._dimension_columns, key, strict=True)
        ):
            coord = self._coord_arrays[dim]
            contiguous = False
            if isinstance(k, slice):
                start = 0 if k.start is None else k.start
                stop = len(coord) if k.stop is None else k.stop
                step = 1 if k.step is None else k.step
                requested[dim] = np.asarray(coord[start:stop:step])
                contiguous = step == 1
                if start == 0 and stop >= len(coord) and step == 1:
                    continue
            elif isinstance(k, (int, np.integer)):
                requested[dim] = np.asarray([coord[int(k)]])
                drop_axes.append(axis)
            else:
                arr = np.asarray(k)
                requested[dim] = np.asarray(coord[arr])
                if (
                    len(arr) == len(coord)
                    and (arr == np.arange(len(coord))).all()
                ):
                    continue
                contiguous = len(arr) > 1 and bool((np.diff(arr) == 1).all())
            specs[dim] = _dim_spec(
                requested[dim], contiguous, self._monotonic[dim]
            )

        out_shape = tuple(len(requested[d]) for d in self._dimension_columns)
        if any(n == 0 for n in out_shape):
            empty = np.empty(out_shape, dtype=self.dtype)
            squeezed = (
                np.squeeze(empty, axis=tuple(drop_axes)) if drop_axes else empty
            )
            return cast(np.ndarray, squeezed)

        batches = self._handle.fetch(
            specs, self._dimension_columns + [self._var_name]
        )
        return _scatter_batches_to_ndarray(
            batches=batches,
            dimension_columns=self._dimension_columns,
            requested=requested,
            var_name=self._var_name,
            out_shape=out_shape,
            dtype=self.dtype,
            drop_axes=drop_axes,
            lazy=True,
        )


def _strictly_monotonic(coord: np.ndarray) -> bool:
    """Whether ``coord`` is strictly increasing or strictly decreasing.

    Strict monotonicity of the whole coordinate array is the
    precondition for translating a contiguous positional window into a
    value range: with duplicated or unsorted values, ``[min, max]`` of a
    window admits coordinate values at positions outside the window.
    NaN/NaT (whose comparisons are all false) and non-comparable object
    arrays report ``False``, which safely falls back to value lists.
    """
    if len(coord) < 2:
        return True
    head, tail = coord[:-1], coord[1:]
    try:
        return bool((tail > head).all() or (tail < head).all())
    except TypeError:
        return False


def _dim_spec(
    vals: np.ndarray, contiguous: bool, coord_monotonic: bool
) -> DimSpec:
    """The engine window for one dim's requested coordinate values.

    A contiguous run of positions over a strictly monotonic coordinate
    array is exactly the value range ``[min, max]`` — a two-literal
    predicate engines can push into range pruning. Monotonicity must
    hold for the *entire* coordinate array (``coord_monotonic``), not
    just the requested window: template coords are used verbatim, and
    over a non-monotonic array a window's ``[min, max]`` admits values
    at positions outside the window, which the scatter would then write
    to wrong cells. Anything else (stepped slices, fancy indexers,
    non-monotonic or duplicated coords) must be an explicit value list:
    a range would admit rows the scatter did not request.
    """
    if contiguous and coord_monotonic and len(vals) > 1:
        return ("range", vals.min(), vals.max())
    return ("values", vals, None)


def _c_order_grid(
    dim_cols: dict[str, np.ndarray],
    coord_arrays: dict[str, np.ndarray],
    dimension_columns: list[str],
    total_rows: int,
) -> bool:
    """Whether the result rows form the complete grid in C order.

    True iff the row count is exactly the coordinate product and every
    dimension column is its coordinates repeated/tiled in C order — the
    shape any unfiltered or bbox-windowed scan produces. When it holds,
    data variables are dense row-major arrays already and can be
    reshaped instead of scatter-written (one memcpy versus a per-row
    position lookup and write; see ``_CoordLookup``).
    """
    shape = tuple(len(coord_arrays[d]) for d in dimension_columns)
    if total_rows != int(np.prod(shape)) or total_rows == 0:
        return False
    for k, d in enumerate(dimension_columns):
        inner = int(np.prod(shape[k + 1 :]))
        outer = int(np.prod(shape[:k]))
        view = dim_cols[d].reshape(outer, shape[k], inner)
        if not (view == coord_arrays[d][None, :, None]).all():
            return False
    return True


def _dataset_from_batches(
    batches: list[pa.RecordBatch],
    dimension_columns: list[str],
    field_names: list[str],
    field_types: dict[str, Any],
    template: xr.Dataset | None = None,
) -> xr.Dataset:
    """Build a dense in-memory Dataset from Arrow ``RecordBatch`` es.

    The engine-agnostic core of the eager round-trip: derives the
    coordinates and every data variable from a single already-executed
    result, whichever engine produced it. ``field_types`` values only
    need a ``to_pandas_dtype()`` method (both ``pyarrow.DataType`` and
    DataFusion's Arrow type wrappers qualify).

    Complete grid-ordered results (unfiltered scans, bbox windows) are
    reshaped directly; anything else — sparse results from filtered
    queries, engine-reordered rows — falls back to the positional
    scatter, which handles arbitrary row order.
    """
    dim_cols: dict[str, np.ndarray] = {}
    coord_arrays: dict[str, np.ndarray] = {}
    for d in dimension_columns:
        if not batches:
            dim_cols[d] = np.asarray([])
            coord_arrays[d] = np.asarray([])
            continue
        vals = np.concatenate(
            [
                b.column(b.schema.names.index(d)).to_numpy(zero_copy_only=False)
                for b in batches
            ]
        )
        dim_cols[d] = vals
        coord_arrays[d] = np.asarray(pd.unique(vals))
    # The scatter below places values for any coordinate order.
    coord_arrays = {
        d: _ordered_like(v, template, d) for d, v in coord_arrays.items()
    }
    shape = tuple(len(coord_arrays[d]) for d in dimension_columns)
    total_rows = sum(b.num_rows for b in batches)

    grid_ordered = _c_order_grid(
        dim_cols, coord_arrays, dimension_columns, total_rows
    )

    data_vars: dict[str, xr.Variable] = {}
    for name in field_names:
        if name in dimension_columns:
            continue
        np_dtype = np.dtype(field_types[name].to_pandas_dtype())
        if grid_ordered:
            flat = np.concatenate(
                [
                    b.column(b.schema.names.index(name)).to_numpy(
                        zero_copy_only=False
                    )
                    for b in batches
                ]
            )
            dense = flat.astype(np_dtype, copy=False).reshape(shape)
        else:
            dense = _scatter_batches_to_ndarray(
                batches=batches,
                dimension_columns=dimension_columns,
                requested=coord_arrays,
                var_name=name,
                out_shape=shape,
                dtype=np_dtype,
                drop_axes=[],
            )
        data_vars[name] = xr.Variable(dimension_columns, dense)

    coords_arg = {d: coord_arrays[d] for d in dimension_columns}
    return xr.Dataset(data_vars=data_vars, coords=coords_arg)


_PURE_SCAN_NODES = {"Projection", "Sort", "TableScan", "SubqueryAlias"}


def _unfiltered_scan_table(inner_df: Any) -> str | None:
    """Return the scanned table name iff the query is a pure unfiltered scan.

    A pure scan only contains ``Projection``, ``Sort``, ``TableScan``,
    ``SubqueryAlias`` nodes and exactly one ``TableScan``. Anything else
    (``Filter``, ``Aggregate``, ``Join``, ``Union``, ``Limit``, multi-table
    joins, ...) returns ``None`` so the caller falls back to per-dim
    discovery. The returned name is the registered table the caller can
    look up to source coord arrays from.
    """
    try:
        lp = inner_df.logical_plan()
    except Exception:
        return None
    table_name: str | None = None
    stack = [lp]
    while stack:
        node = stack.pop()
        try:
            variant = node.to_variant()
        except Exception:
            return None
        cls = type(variant).__name__
        if cls not in _PURE_SCAN_NODES:
            return None
        if cls == "TableScan":
            try:
                this = variant.table_name()
            except (AttributeError, TypeError):
                return None
            if not isinstance(this, str):
                return None
            if table_name is not None and table_name != this:
                return None  # multi-table scan; not a single source
            table_name = this
        stack.extend(node.inputs())
    return table_name


def _maybe_template_coords(
    templates: dict[str, xr.Dataset] | None,
    dimension_columns: list[str],
    inner_df: Any,
    template: xr.Dataset | None = None,
) -> dict[str, np.ndarray] | None:
    """Use the scanned table's registered coord arrays directly when safe.

    Returns coord arrays sourced from the registered Dataset for the
    scanned table iff the query is an unfiltered scan over that single
    table and the registered Dataset carries all requested dims. Returns
    ``None`` otherwise so the caller falls back to per-dim discovery.
    Skipping discovery avoids one full plan execution per dim.

    Coord values come from the **scanned** registered Dataset, so the fast
    path stays correct when ``template`` differs from the query's source.
    They are always ordered using the resolved ``template`` (sorted,
    missing values last).
    """
    if not templates:
        return None
    table = _unfiltered_scan_table(inner_df)
    if table is None or table not in templates:
        return None
    source = templates[table]
    if not all(d in source.coords for d in dimension_columns):
        return None
    coords = {d: np.asarray(source.coords[d].values) for d in dimension_columns}
    return {d: _ordered_like(v, template, d) for d, v in coords.items()}


_ONE_PASS_BYTES = 64 * 2**20
"""Size up to which a lazy result that must discover its coordinates is
read in a single pass instead."""


def _read_or_discover(
    handle: LazyResultHandle,
    columns: list[str],
    dimension_columns: list[str],
    template: xr.Dataset | None = None,
) -> tuple[list[pa.RecordBatch] | None, dict[str, np.ndarray] | None]:
    """Execute the query once: the whole result if small, else its coordinates.

    A lazy result must know each dimension's coordinates before any data
    is read. One streamed pass serves both cases. A result that fits in
    ``_ONE_PASS_BYTES`` -- an aggregation, which no window filter can push
    below, or a narrow selection -- is returned whole, to be built in
    memory. Past the budget, the pass keeps going but keeps only each
    dimension's distinct values, so discovery executes the query once
    rather than once per dimension. Returns ``(None, None)`` for handles
    that cannot stream, which then discover one dimension at a time.
    """
    stream = getattr(handle, "stream", None)
    if stream is None:
        return None, None
    batches: list[pa.RecordBatch] = []
    total = 0
    distinct: dict[str, pa.Array] | None = None
    for batch in stream(columns):
        if distinct is None:
            total += batch.nbytes
            batches.append(batch)
            if total <= _ONE_PASS_BYTES:
                continue
            # Over budget: from here on, keep only distinct coordinates.
            distinct = {}
            pending, batches = batches, []
        else:
            pending = [batch]
        for b in pending:
            for d in dimension_columns:
                values = pc.unique(b.column(b.schema.names.index(d)))
                if d in distinct:
                    values = pc.unique(pa.concat_arrays([distinct[d], values]))
                distinct[d] = values
    if distinct is None:
        return batches, None
    return None, {
        d: _ordered_like(
            distinct[d].to_numpy(zero_copy_only=False), template, d
        )
        for d in dimension_columns
    }


def _template_is_descending(template: xr.Dataset | None, dim: str) -> bool:
    """Return True when ``template.coords[dim]`` is 1D and monotonic decreasing (not constant)."""
    if (
        template is None
        or dim not in template.coords
        or template.coords[dim].ndim != 1
    ):
        return False
    coord = template.coords[dim].values
    if coord.dtype == np.float16:  # pandas indexes do not support float16
        coord = coord.astype(np.float32)
    index = pd.Index(coord).dropna()
    return bool(
        index.is_monotonic_decreasing and not index.is_monotonic_increasing
    )


def _sort_present(
    present: np.ndarray, as_timedelta: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Sort non-missing coordinate values ascending, returning any extra missing."""
    if not as_timedelta:
        return np.sort(present), present[:0]
    keys = pd.to_timedelta(present)
    key_missing = pd.isna(keys)
    if key_missing.any():
        extra_missing = present[key_missing]
        valid_present = present[~key_missing]
        valid_keys = keys[~key_missing]
        return valid_present[np.argsort(valid_keys)], extra_missing
    return present[np.argsort(keys)], present[:0]


def _ordered_like(
    values: np.ndarray, template: xr.Dataset | None, dim: str
) -> np.ndarray:
    """Return distinct ``values`` sorted in ``template``'s direction for ``dim``.

    Sorts descending when ``template.coords[dim]`` is 1D and monotonic
    decreasing, else ascending. Missing values sort last in both directions.
    Unorderable values like DuckDB ``DateOffset`` intervals keep
    first-appearance order.
    """
    missing = pd.isna(values)
    present = values[~missing]
    # Arrow distinct/unique keeps NULL and IEEE NaN separate, which both
    # become NaN in NumPy; collapse to one missing coordinate to match
    # eager pd.unique().
    missing_vals = values[missing][:1]
    as_timedelta = (
        template is not None
        and dim in template.coords
        and template.coords[dim].ndim == 1
        and np.issubdtype(template.coords[dim].dtype, np.timedelta64)
        and present.dtype.kind in ("U", "S", "O")
    )
    try:
        ordered_present, extra_missing = _sort_present(present, as_timedelta)
    except (TypeError, ValueError):
        return cast(np.ndarray, np.concatenate([present, missing_vals]))
    if _template_is_descending(template, dim):
        ordered_present = ordered_present[::-1]
    if len(extra_missing):
        missing_vals = np.concatenate([missing_vals, extra_missing])
    return cast(np.ndarray, np.concatenate([ordered_present, missing_vals]))


def _build_lazy_scan(
    handle: LazyResultHandle,
    dimension_columns: list[str],
    field_names: list[str],
    field_types: dict[str, Any],
    coord_arrays: dict[str, np.ndarray] | None = None,
    template: xr.Dataset | None = None,
) -> xr.Dataset:
    """Build a lazy Dataset whose data vars are [SQLBackendArray][xarray_sql.ds.SQLBackendArray].

    Each data variable stays lazy: every access reads its coordinate range
    via a pushdown filter, either directly or, once wrapped by
    ``Dataset.chunk``, one chunk at a time. Coordinates come either from the
    caller (the scanned table's registered Dataset for unfiltered DataFusion
    scans -- see ``_maybe_template_coords`` -- or an explicitly trusted
    template) or from per-dim distinct queries through the handle; over a
    registered pushdown table the engine projects to that single coordinate
    column, so discovery reads coordinate values only (no data-variable I/O).
    Discovered values are sorted in ``template``'s direction, or ascending
    without one.
    """
    if coord_arrays is None:
        coord_arrays = {}
        for d in dimension_columns:
            coord_arrays[d] = _ordered_like(handle.distinct(d), template, d)
    shape = tuple(len(coord_arrays[d]) for d in dimension_columns)

    data_vars: dict[str, xr.Variable] = {}
    for name in field_names:
        if name in dimension_columns:
            continue
        np_dtype = field_types[name].to_pandas_dtype()
        backend = SQLBackendArray(
            handle=handle,
            var_name=name,
            dimension_columns=dimension_columns,
            coord_arrays=coord_arrays,
            shape=shape,
            dtype=np_dtype,
        )
        lazy = xr.core.indexing.LazilyIndexedArray(backend)
        data_vars[name] = xr.Variable(dimension_columns, lazy)

    coords_arg = {d: coord_arrays[d] for d in dimension_columns}
    return xr.Dataset(data_vars=data_vars, coords=coords_arg)


def _auto_chunk_target_bytes() -> int:
    """Byte target for ``chunks="auto"`` (the chunk manager's, else 128 MiB)."""
    try:
        import dask
        from dask.utils import parse_bytes

        return int(parse_bytes(dask.config.get("array.chunk-size")))
    except Exception:
        return 128 * 1024 * 1024


def _auto_chunks(
    template: xr.Dataset | None,
    dimension_columns: list[str],
    field_types: dict[str, Any],
) -> dict[str, int] | None:
    """Resolve ``chunks="auto"`` to a source-partition-aligned chunk spec.

    Sizes chunks to roughly the chunk manager's byte target (dask's
    ``array.chunk-size``, default 128 MiB) but snaps boundaries to whole source
    partitions, so every chunk is a union of source partitions -- no chunk splits
    a partition (which would make adjacent chunks re-read it). This is what makes
    ``"auto"`` useful for finely partitioned sources (e.g. ERA5
    ``chunks={"time": 1}``): it coarsens many tiny partitions into memory-sized,
    aligned chunks. Returns ``None`` when there is no resolvable source grid to
    align to, so the caller falls back to the chunk manager's own ``"auto"``.
    """
    if template is None:
        return None
    part = template.chunksizes  # dim -> tuple of source chunk lengths
    chunked_dims = [
        d for d in dimension_columns if d in part and len(part[d]) > 1
    ]
    if not chunked_dims:
        return None

    itemsizes = [
        np.dtype(t.to_pandas_dtype()).itemsize
        for name, t in field_types.items()
        if name not in dimension_columns
    ]
    itemsize = max(itemsizes) if itemsizes else 8

    # Bytes in one source-partition block: the nominal source chunk length per
    # dimension (``part[d][0]``) multiplied across all dims, times itemsize.
    block_bytes = itemsize
    for d in dimension_columns:
        if d in part:
            block_bytes *= int(part[d][0])
    # Number of source partitions to merge per chunk to approach the target.
    merge = max(1, _auto_chunk_target_bytes() // max(block_bytes, 1))

    # Absorb the coarsening into the most finely partitioned dimension; the rest
    # keep their source chunk length. xarray caps an oversize chunk at the dim
    # length, so an over-large merge simply yields a single chunk on that dim.
    primary = max(chunked_dims, key=lambda d: len(part[d]))
    return {
        d: int(part[d][0]) * (merge if d == primary else 1)
        for d in chunked_dims
    }


def _result_to_xarray(
    inner_df: Any,
    dimension_columns: list[str],
    template: xr.Dataset | None,
    sparsity: Sparsity,
    fill_value: Any,
    chunks: Mapping[str, int] | str | None,
    templates: dict[str, xr.Dataset] | None = None,
) -> xr.Dataset:
    """Reconstruct an ``xr.Dataset`` from a SQL result.

    ``chunks`` (already resolved by ``XarrayDataFrame._resolve_chunks``)
    selects the execution strategy:

    * ``None`` -> lazy, unchunked: the data variables are lazily indexed
      [SQLBackendArray][xarray_sql.ds.SQLBackendArray]s, so each access
      re-executes the query narrowed to the selection and projected to
      the variable read. No chunk manager is involved. A result whose
      coordinates must be discovered is first streamed in one pass, which
      keeps it in memory if small (``_read_or_discover``), so an
      aggregation executes once.
    * a mapping (or ``"auto"``) -> lazy/chunked: build [SQLBackendArray][xarray_sql.ds.SQLBackendArray]
      data variables (``_build_lazy_scan``) and wrap them with
      ``Dataset.chunk`` so each chunk reads its coordinate range via filter
      pushdown. The chunk grid maps onto the source partitions. Chunking goes
      through xarray's configured chunk manager (dask, cubed, ...), so no
      chunked-array backend is imported directly here.
    """
    if sparsity not in ("result", "template"):
        raise ValueError(
            f"sparsity must be 'result' or 'template', got {sparsity!r}"
        )
    if sparsity == "template" and template is None:
        raise ValueError(
            "sparsity='template' requires template= to be supplied"
        )

    schema = inner_df.schema()
    field_names = [f.name for f in schema]
    field_types = {f.name: f.type for f in schema}

    handle = DataFusionHandle(inner_df)
    coord_arrays = _maybe_template_coords(
        templates, dimension_columns, inner_df, template
    )
    batches = None
    if chunks is None and coord_arrays is None:
        batches, coord_arrays = _read_or_discover(
            handle, field_names, dimension_columns, template
        )
    if batches is not None:
        ds = _dataset_from_batches(
            batches, dimension_columns, field_names, field_types, template
        )
    else:
        ds = _build_lazy_scan(
            handle,
            dimension_columns,
            field_names,
            field_types,
            coord_arrays=coord_arrays,
            template=template,
        )
    return _finish_dataset(
        ds,
        dimension_columns,
        template,
        sparsity,
        fill_value,
        chunks,
        field_types,
    )


def _finish_dataset(
    ds: xr.Dataset,
    dimension_columns: list[str],
    template: xr.Dataset | None,
    sparsity: Sparsity,
    fill_value: Any,
    chunks: Mapping[str, int] | str | None,
    field_types: dict[str, Any],
) -> xr.Dataset:
    """Shared reconstruction tail: sparsity, template metadata, chunking."""
    if sparsity == "template":
        assert template is not None
        indexers = {
            d: template.coords[d].values
            for d in dimension_columns
            if d in template.coords and d in template.dims
        }
        if indexers:
            ds = ds.reindex(indexers, fill_value=fill_value)

    if template is not None:
        ds = _apply_template(ds, template)

    if chunks is not None:
        if chunks == "auto":
            # Snap the byte-budgeted "auto" sizing to source partition
            # boundaries; fall back to the chunk manager's own "auto" when there
            # is no source grid to align to.
            chunks = (
                _auto_chunks(template, dimension_columns, field_types) or "auto"
            )
        # Wrap the lazy data variables in the configured chunk manager (dask by
        # default). Each chunk reads its coordinate range via pushdown on access.
        ds = ds.chunk(chunks)
    return ds


# ---------------------------------------------------------------------------
# Public wrapper
# ---------------------------------------------------------------------------


class XarrayDataFrame:
    """Wrapper around a DataFusion ``DataFrame`` with xarray-aware helpers.

    Returned by [xarray_sql.Context.sql][]. Forwards every
    attribute it does not define itself to the wrapped DataFrame, so
    ``.collect()``, ``.schema()``, ``.show()``, ``.count()`` all work
    unchanged.

    Carries a private snapshot of the context's registered Datasets so
    ``to_dataset`` can default ``dims`` and recover metadata
    dropped by the forward pivot.

    Users should not construct this class directly; let
    [Context.sql][xarray_sql.sql.Context.sql] produce it.
    """

    def __init__(
        self,
        inner: Any,
        templates: dict[str, xr.Dataset] | None = None,
    ) -> None:
        """Construct a wrapper.

        Args:
            inner: The underlying ``datafusion.DataFrame`` returned by
                [Context.sql][xarray_sql.sql.Context.sql].
            templates: Snapshot of the registered Datasets on the producing
                context, keyed by the SQL identifier each was registered
                under. Used by ``to_dataset`` to recover metadata that
                the forward pivot strips. ``None`` means no metadata
                recovery is possible from registrations alone; callers may
                still pass ``template=`` to ``to_dataset`` explicitly.
        """
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_templates", dict(templates or {}))

    def to_pandas(self) -> pd.DataFrame:
        """Materialize the result as a ``pd.DataFrame`` (DataFusion API)."""
        return self._inner.to_pandas()

    def to_dataset(
        self,
        dims: list[str] | None = None,
        template: xr.Dataset | str | None = None,
        sparsity: Sparsity = "result",
        fill_value: Any = np.nan,
        chunks: Mapping[str, int] | str | None = "inherit",
    ) -> xr.Dataset:
        """Convert the result to an ``xr.Dataset``.

        Args:
            dims: Result columns to use as Dataset dimensions. When
                ``None``, defaults to a registered Dataset's dimensions that
                survive into the result columns, so an aggregation that drops
                dims (e.g. ``GROUP BY time`` over a ``(time, lat, lon)`` grid)
                round-trips on the remaining dim. Raises when no dimension
                survives, or when several registered Datasets imply different
                dims (pass ``dims`` explicitly then).
            template: Source to recover metadata (attrs, encoding, non-dim
                coordinates, dim-coord dtype) and each dimension's
                coordinate order from (see ``xarray_sql.to_dataset``).
                Either an ``xr.Dataset`` used directly, or the name of a
                registered table (e.g. ``"era5.surface"``) whose Dataset
                is looked up. When ``None`` and exactly one Dataset is
                registered, that one is used.
            sparsity: ``"result"`` (default) keeps only dim values
                present in the result. ``"template"`` reindexes to the
                template's full coord ranges, filling absent cells with
                ``fill_value``; requires a template.
            fill_value: Used when ``sparsity="template"`` reindexes
                to a wider extent. Defaults to ``np.nan``.
            chunks: Output chunking, controlling laziness (an xarray idiom).

                * ``"inherit"`` (default): reuse the source Dataset's chunk
                  sizes, but only for dimensions that were genuinely split into
                  multiple chunks in the input -- so the output chunk grid maps
                  onto the source partitions. A reduction that drops the chunked
                  dimension (e.g. a global aggregation) inherits nothing, and
                  neither does a result with no resolvable source Dataset;
                  both are returned as with ``None``.
                * ``None``: lazy without a chunk manager, as with
                  ``xr.open_dataset(chunks=None)``. Each access re-executes
                  the query narrowed to the selection and projected to the
                  variable read, so ``.load()`` executes it once per
                  variable. Dask is not required. The context must stay
                  usable while the result is read.
                * a mapping (e.g. ``{"time": 100}``): chunk explicitly. Each
                  chunk reads its coordinate range lazily via filter pushdown on
                  access, through xarray's configured chunk manager (dask,
                  cubed, ...).
                * ``"auto"``: size chunks to the chunk manager's byte target but
                  snap boundaries to whole source partitions, so each chunk is a
                  union of source partitions. Useful for finely partitioned
                  sources (e.g. ERA5 ``chunks={"time": 1}``), coarsening many
                  tiny partitions into memory-sized, aligned chunks.

        Returns:
            An ``xr.Dataset`` with ``dims`` as dimensions and the
            remaining result columns as data variables.

        Raises:
            ValueError: ``dims`` cannot be inferred, names a missing
                column, or the result has duplicate dim tuples;
                ``template`` names an unknown registered table; or
                ``sparsity="template"`` is requested without a
                resolvable template.
        """
        if not isinstance(template, xr.Dataset):
            # ``template`` is a registered-table name or None; look it up.
            template = self._resolve_template(template)
        if dims is None:
            dims = self._infer_dimension_columns(preferred_template=template)
        resolved_chunks = self._resolve_chunks(chunks, template, dims)
        return _result_to_xarray(
            inner_df=self._inner,
            dimension_columns=dims,
            template=template,
            sparsity=sparsity,
            fill_value=fill_value,
            chunks=resolved_chunks,
            templates=self._templates,
        )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_chunks(
        chunks: Mapping[str, int] | str | None,
        template: xr.Dataset | None,
        dimension_columns: list[str],
    ) -> Mapping[str, int] | str | None:
        """Resolve the ``chunks`` argument to a concrete spec or ``None``.

        ``None`` selects the lazy, unchunked path; anything else selects the
        chunked path. ``"inherit"`` reuses the source Dataset's chunk sizes --
        but only for dimensions actually split into more than one chunk in the
        input (a single full chunk is not "chunked"), so reductions that drop
        the chunked dimension resolve to ``None`` automatically. Mappings
        pass through unchanged; ``"auto"`` passes through here and is snapped to
        source partition boundaries later (see ``_auto_chunks``).
        """
        if chunks is None:
            return None
        if chunks == "inherit":
            if template is None:
                return None
            sizes = template.chunksizes  # dim -> tuple of chunk lengths
            inherited = {
                d: sizes[d][0]
                for d in dimension_columns
                if d in sizes and len(sizes[d]) > 1
            }
            return inherited or None
        return chunks

    def _resolve_template(self, name: str | None) -> xr.Dataset | None:
        """Pick a template Dataset for metadata recovery by registered name.

        Priority:
          1. The named registered table (``name``).
          2. If exactly one Dataset is registered on the context, use it.
          3. None.
        """
        templates = self._templates
        if name is not None:
            if name not in templates:
                raise ValueError(
                    f"template={name!r} is not a registered table on this "
                    f"context. Registered: {list(templates)}"
                )
            return templates[name]
        if len(templates) == 1:
            return next(iter(templates.values()))
        return None

    def _infer_dimension_columns(
        self, preferred_template: xr.Dataset | None = None
    ) -> list[str]:
        """Pick a default ``dimension_columns`` from the registry, or raise.

        A registered Dataset's dims that survive into the result columns
        become the dimensions, so aggregations that drop dims (e.g.
        ``GROUP BY time`` over a ``(time, lat, lon)`` grid) round-trip on the
        surviving dim(s). Uses the data variable's dim order (via
        ``_result_dims``) so the original axis order is preserved.
        """
        result_cols = set(self._result_columns())

        def surviving(template: xr.Dataset) -> list[str]:
            # Template dims still present in the result, in var axis order.
            return _result_dims(template, result_cols)

        if preferred_template is not None:
            preferred = surviving(preferred_template)
            if preferred:
                return preferred
        if not self._templates:
            raise ValueError(
                "dims cannot be inferred (no registered "
                "Dataset on this result); pass dims=[...] "
                "explicitly."
            )
        candidates = {tuple(surviving(t)) for t in self._templates.values()}
        candidates.discard(())  # templates with no surviving dim
        if len(candidates) == 1:
            return list(next(iter(candidates)))
        if not candidates:
            raise ValueError(
                "dims cannot be inferred: no registered Dataset "
                "dimension survives in the result columns. Pass "
                "dims=[...] explicitly."
            )
        raise ValueError(
            "dims cannot be inferred unambiguously: multiple "
            "registered Datasets are compatible with the result. Pass "
            "dims=[...] explicitly."
        )

    def _result_columns(self) -> list[str]:
        """Return the result's column names without materializing rows."""
        return [field.name for field in self._inner.schema()]

    def __getattr__(self, name: str) -> Any:
        # Runs only when ``name`` is not found via normal lookup, so this
        # safely forwards anything we have not overridden.
        return getattr(self._inner, name)

    def __repr__(self) -> str:
        return repr(self._inner)
