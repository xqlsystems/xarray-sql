"""Coordinate orientation contract for ``to_dataset``.

Each dimension sorts descending when the template's coordinate is
monotonic decreasing, else ascending. The rule is the same on every
execution path and engine, so ``chunks=``, result size, and row order
never change the result's orientation.
"""

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import xarray as xr

import xarray_sql as xql
from xarray_sql import XarrayContext

GROUP_BY = "SELECT lat, lon, MAX(temp) AS temp FROM w GROUP BY lat, lon"


@pytest.fixture
def grid() -> xr.Dataset:
    rng = np.random.default_rng(0)
    return xr.Dataset(
        {"temp": (("time", "lat", "lon"), rng.random((20, 8, 4)))},
        coords={
            "time": pd.date_range("2024-01-01", periods=20),
            "lat": np.arange(8) * 10.0,
            "lon": np.arange(4) * 10.0 + 100.0,
        },
    )


@pytest.fixture
def north_up(grid) -> xr.Dataset:
    return grid.isel(lat=slice(None, None, -1))


def _duckdb(ds: xr.Dataset):
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect()
    xql.register(con, "w", ds)
    return con


@pytest.mark.parametrize("which", ["grid", "north_up"])
def test_unordered_duckdb_result_follows_template_every_run(which, request):
    ds = request.getfixturevalue(which)
    con = _duckdb(ds)
    expected = ds.max("time")
    for _ in range(10):
        out = xql.to_dataset(con.sql(GROUP_BY), template=ds)
        xr.testing.assert_allclose(out.compute(), expected)


def test_unordered_duckdb_result_without_template_is_ascending(north_up):
    con = _duckdb(north_up)
    for _ in range(10):
        out = xql.to_dataset(con.sql(GROUP_BY), dims=["lat", "lon"])
        assert (np.diff(out.lat.values) > 0).all()
        assert (np.diff(out.lon.values) > 0).all()


def test_unordered_datafusion_result_follows_registered_dataset(north_up):
    ctx = XarrayContext()
    ctx.from_dataset("w", north_up, chunks={"time": 5})
    out = ctx.sql(GROUP_BY).to_dataset(chunks=None)
    xr.testing.assert_allclose(out.compute(), north_up.max("time"))


@pytest.mark.parametrize(
    "chunks,budget",
    [(None, None), (None, 0), ({"time": 5}, None)],
    ids=["in-memory", "over-budget", "chunked"],
)
def test_descending_template_on_every_path(
    north_up, chunks, budget, monkeypatch
):
    pl = pytest.importorskip("polars")
    if budget is not None:
        # No public knob forces the over-budget path without allocating >64 MiB.
        monkeypatch.setattr("xarray_sql.ds._ONE_PASS_BYTES", budget)
    flat = pl.from_pandas(north_up.to_dataframe().reset_index()).lazy()
    shuffled = flat.sort(["lon", "lat", "time"])
    out = xql.to_dataset(shuffled, template=north_up, chunks=chunks)
    xr.testing.assert_allclose(out.compute(), north_up)


def test_order_by_desc_without_template_is_ascending(grid):
    con = _duckdb(grid)
    rel = con.sql(
        "SELECT lat, AVG(temp) AS temp FROM w GROUP BY lat ORDER BY lat DESC"
    )
    out = xql.to_dataset(rel, dims=["lat"])
    xr.testing.assert_allclose(out.compute(), grid.mean(["time", "lon"]))


def test_unfiltered_registered_scan_follows_explicit_template(grid, north_up):
    ctx = XarrayContext()
    ctx.from_dataset("w", grid, chunks={"time": 5})
    query = "SELECT time, lat, lon, temp FROM w"
    whole = ctx.sql(query).to_dataset(template=north_up, chunks=None)
    filtered = ctx.sql(query + " WHERE lon > 0").to_dataset(
        template=north_up, chunks=None
    )
    xr.testing.assert_allclose(whole.compute(), north_up)
    np.testing.assert_array_equal(filtered.lat.values, north_up.lat.values)


def test_multi_registered_unfiltered_scan_matches_filtered(north_up, grid):
    ctx = XarrayContext()
    ctx.from_dataset("w", north_up, chunks={"time": 5})
    ctx.from_dataset("other", grid)
    whole = ctx.sql("SELECT time, lat, lon, temp FROM w").to_dataset(
        dims=["time", "lat", "lon"], chunks=None
    )
    filtered = ctx.sql(
        "SELECT time, lat, lon, temp FROM w WHERE lon > 0"
    ).to_dataset(dims=["time", "lat", "lon"], chunks=None)
    xr.testing.assert_identical(whole.compute(), filtered.compute())
    assert (np.diff(whole.lat.values) > 0).all()


def test_non_monotonic_template_gives_ascending(grid):
    shuffled = grid.isel(lat=[3, 0, 7, 1, 6, 2, 5, 4])
    out = xql.to_dataset(_duckdb(grid).sql(GROUP_BY), template=shuffled)
    assert (np.diff(out.lat.values) > 0).all()


@pytest.mark.parametrize(
    "coords,vals,expected_coords,expected_vals",
    [
        (
            [2.0, 5.0, 1.0],
            [20.0, 50.0, 10.0],
            [1.0, 2.0, 5.0],
            [10.0, 20.0, 50.0],
        ),
        (
            [np.nan, 3.0, 2.0, 1.0],
            [99.0, 30.0, 20.0, 10.0],
            [3.0, 2.0, 1.0, np.nan],
            [30.0, 20.0, 10.0, 99.0],
        ),
    ],
    ids=["non-monotonic", "descending-nan"],
)
def test_unfiltered_registered_scan_matches_filtered(
    coords, vals, expected_coords, expected_vals
):
    ds = xr.Dataset({"v": (("lat",), vals)}, coords={"lat": coords})
    ctx = XarrayContext()
    ctx.from_dataset("w", ds)
    whole = ctx.sql("SELECT * FROM w").to_dataset()
    filtered = ctx.sql("SELECT * FROM w WHERE v > 0").to_dataset()
    xr.testing.assert_identical(whole.compute(), filtered.compute())
    np.testing.assert_array_equal(whole.lat.values, expected_coords)
    np.testing.assert_array_equal(whole.v.values, expected_vals)


def test_non_1d_template_coord_falls_back_to_ascending():
    curvilinear = xr.Dataset(
        {"temp": (("y", "x"), [[1.0, 2.0], [3.0, 4.0]])},
        coords={"lat": (("y", "x"), [[30.0, 20.0], [10.0, 40.0]])},
    )
    table = pa.table(
        {"lat": [30.0, 10.0, 20.0, 40.0], "temp": [3.0, 1.0, 2.0, 4.0]}
    )
    out = xql.to_dataset(table, template=curvilinear, dims=["lat"])
    np.testing.assert_array_equal(out.lat.values, [10.0, 20.0, 30.0, 40.0])

    scalar = xr.Dataset(
        {"temp": (("x",), [1.0, 2.0])},
        coords={"x": [0, 1], "level": 500},
    )
    table_scalar = pa.table({"level": [1000, 500], "temp": [2.0, 1.0]})
    out_scalar = xql.to_dataset(table_scalar, template=scalar, dims=["level"])
    np.testing.assert_array_equal(out_scalar.level.values, [500, 1000])


def test_nullable_string_coord_sorts_with_null_last():
    table = pa.table({"city": ["b", None, "a"], "v": [2, 99, 1]})
    asc = xql.to_dataset(table, dims=["city"])
    assert list(asc.city.values) == ["a", "b", None]
    np.testing.assert_array_equal(asc.v.values, [1, 2, 99])

    template = xr.Dataset(
        coords={"city": np.array(["c", "b", "a"], dtype=object)}
    )
    desc = xql.to_dataset(table, template=template)
    assert list(desc.city.values) == ["b", "a", None]
    np.testing.assert_array_equal(desc.v.values, [2, 1, 99])


def test_text_timedelta_coord_sorts_chronologically():
    td = pd.to_timedelta(["1h", "6h", "24h"])
    template = xr.Dataset(coords={"lead": td})
    table = pa.table({"lead": ["21600s", "3600s", "86400s"], "v": [6, 1, 24]})
    out = xql.to_dataset(table, template=template)
    np.testing.assert_array_equal(out.lead.values, td.values)
    np.testing.assert_array_equal(out.v.values, [1, 6, 24])
