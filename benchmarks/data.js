window.BENCHMARK_DATA = {
  "lastUpdate": 1798758278677,
  "repoUrl": "https://github.com/xqlsystems/xarray-sql",
  "entries": {
    "Python benchmarks (pytest-benchmark)": [
      {
        "commit": {
          "author": {
            "email": "ekgto445@gmail.com",
            "name": "Dave Bunten",
            "username": "d33bs"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "b7748127e79d307a148227445a2885a62e2479fe",
          "message": "Track benchmarks over time in CI, starting with one (#306)\n\nTimes a group-by mean over an in-memory Dataset with pytest-benchmark on every push to main, and stores the history on gh-pages with github-action-benchmark. Every PR runs the benchmark once, untimed, as a test.\n\nCloses #298.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\nClaude-Session: https://claude.ai/code/session_01NyN7idACeDMh94qrnFMu6h",
          "timestamp": "2026-11-19T08:55:50-08:00",
          "tree_id": "adba5a62d73ec7c7662a2c0d960f02da42fc754a",
          "url": "https://github.com/xqlsystems/xarray-sql/commit/b7748127e79d307a148227445a2885a62e2479fe"
        },
        "date": 1795110688994,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/test_benchmarks.py::test_groupby_mean_over_time",
            "value": 333.40981609943645,
            "unit": "iter/sec",
            "range": "stddev: 0.0001509981587069901",
            "extra": "mean: 2.9993118130084064 msec\nrounds: 123"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "brown.andrewg@gmail.com",
            "name": "Andrew Gene Brown",
            "username": "brownag"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "8333e0f995e0d9603ec0521146edc71b01befffc",
          "message": "fix!: sort to_dataset coordinates by template direction, else ascending    (#330)\n\n`to_dataset()` now sorts every dimension the same way on every engine,\nchunk setting, and result size.\n\nFixes #276 (an attempt, using proposed contract from\nhttps://github.com/xqlsystems/xarray-sql/issues/276#issuecomment-7592086558)\n\n✨ Gemini Neon\n\nIf `template` has a 1D monotonic decreasing coordinate for a dimension,\nthat dimension sorts descending. Otherwise it sorts ascending. Missing\ncoordinate values (`NaN`, `NaT`, SQL `NULL`) sort last in both\ndirections. Unorderable values like DuckDB intervals keep\nfirst-appearance order.\n\n`ORDER BY` sorts SQL rows only (and can act as a reshape speed hint); it\ndoes not set Dataset orientation.\n  \n## Why\n\nInferring orientation from row order breaks on parallel scans, causing\nunordered queries to flip between runs.\n\nTaking only the sort direction from `template` keeps axes monotonic.\nThat preserves `[min, max]` range pushdown and costs one sort over\ndistinct axis values. Chunked results have sorted ascending since 0.4.0\nand results over 64 MiB since 0.6.0, so `ORDER BY ... DESC` was already\ninconsistent across paths.\n  \n## Breaking changes\n  \n- Unchunked queries that relied on `ORDER BY ... DESC` now return\nascending coordinates unless `template` is descending. Pass a descending\n`template` or call `.sortby(dim, ascending=False)`.\n- With `sparsity=\"result\"` (the default), non-monotonic template orders\nare not copied. Call `out.reindex_like(template)` when you need a custom\norder.\n  \n## Changes\n  \n- `tests/`: add orientation contract tests in\n`test_coord_orientation.py` (including non-1D template coords and\nnullable string dims) and update existing roundtrip and backend tests.\n- `xarray_sql/ds.py`: add `_ordered_like()` and apply it to eager\nbatches, lazy discovery, over-budget discovery, and unfiltered\nregistered-table scans.\n- `xarray_sql/roundtrip.py`: thread `template` through eager and lazy\npaths and update the `to_dataset()` docstring (including\n`sparsity=\"result\"` vs. `sparsity=\"template\"`).\n- `docs/learn.md`, `docs/examples.md`: document the sorting rule, `ORDER\nBY` as a reshape hint, and `.reindex_like(template)`.\n  \n  \n\n<!-- This is an auto-generated comment: release notes by coderabbit.ai\n-->\n<!-- coderabbit-ai-generated:v1 -->\n\n## Summary by CodeRabbit\n\n* **New Features**\n* Reconstructed datasets now follow a supplied template’s direction for\nmonotonic, one-dimensional coordinates. Other coordinates default to\nascending order, and missing values sort last, regardless of SQL\nordering.\n* Use `.sortby(...)` or `.reindex_like(...)` to change coordinate\nordering.\n* Values that cannot be ordered retain their first-appearance order;\ntext values for timedelta coordinates are sorted appropriately.\n* **Documentation**\n* Clarified coordinate ordering across reconstruction modes and noted\nthat ordering query results by dimensions can speed up rebuilding large\nqueries.\n<!-- end of auto-generated comment: release notes by coderabbit.ai -->",
          "timestamp": "2026-12-31T13:56:12-08:00",
          "tree_id": "90790e6ce6cc0e283b24063915ea7029640c5594",
          "url": "https://github.com/xqlsystems/xarray-sql/commit/8333e0f995e0d9603ec0521146edc71b01befffc"
        },
        "date": 1798754621980,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/test_benchmarks.py::test_groupby_mean_over_time",
            "value": 430.4799036694615,
            "unit": "iter/sec",
            "range": "stddev: 0.00023740676216390811",
            "extra": "mean: 2.3229888119651623 msec\nrounds: 117"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "brown.andrewg@gmail.com",
            "name": "Andrew Gene Brown",
            "username": "brownag"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "1b97ab96e0b43f5954adc58fab172b2b0b76faaa",
          "message": "fix(duckdb): only check current database before mirroring schema views (#334)\n\n✨ Gemini Neon\n\nScope DuckDB schema-mirror checks and DDL to `current_database()` so\nattaching file-backed databases no longer disables dotted views in an\nin-memory session.\n\n## Summary\n\n`_is_in_memory()` previously checked `PRAGMA database_list` and required\n*every* attached database to have `path IS NULL`. In an in-memory DuckDB\nsession where a user `ATTACH`es a local file-backed database to query\nalongside a registered multi-group dataset, the active database is still\nin-memory, so mirroring the dimension groups as dotted views\n(`<name>.<group>`) cannot persist anything to disk. Previously,\nattaching any file-backed DB caused `xql.register(...)` to warn and skip\nmirroring.\n\nThis replaces `_is_in_memory()` with `_mirror_catalog()`, which checks\nonly `current_database()` via `duckdb_databases()` (using ASCII-only\ncase folding to match DuckDB's identifier semantics) and returns its\nstored catalog name when it is a writable, memory-backed DuckDB catalog\n(`type = 'duckdb'`, `path IS NULL`, `NOT readonly`), or `None`\notherwise. Requiring `type = 'duckdb'` also guards against remote or\nextension-backed catalogs that report no local file path when selected\nwith `USE`.\n\n## Changes\n\n- **In-memory current DB + attached file DB:** `xql.register(...)` now\ncreates dotted schema views (`<name>.<group>`) in `current_database()`.\n- **Qualified DDL & conflict checks:** `CREATE SCHEMA`, `CREATE OR\nREPLACE VIEW`, and the `duckdb_tables()` conflict check are scoped to\n`current_database()`, so an attached DB's matching schema/table or a\ncustom `search_path` cannot block or redirect the mirror.\n- **File-backed, remote, or read-only current DB:** Mirroring is skipped\nwith the existing `RuntimeWarning`, and flat tables remain registered.\n- **Documentation:** Updated `docs/limitations.md` to document that\n`current_database()` (checked via `duckdb_databases()`) decides whether\nmirroring runs, and attached databases do not.\n\n## Testing\n\n- Added 6 tests in `tests/test_duckdb_backend.py` covering attached file\nDBs, same-named schemas in attached DBs, custom `search_path`, `USE\n<attached>`, ASCII case-insensitive `USE` on an attached memory DB (`M2`\n/ `m2`), and distinct Unicode catalog names (`\"ä\"` vs `\"Ä\"`).\n- `uv run --no-project pytest -q . -m \"not integration\"\n--benchmark-disable --ignore=tests/test_ml_demos.py` (624 passed)\n- `uvx pre-commit run --all-files --verbose` (all hooks passed,\nincluding `mypy` and `ruff-format`)",
          "timestamp": "2026-12-31T14:59:09-08:00",
          "tree_id": "4f0b5509ebdafc531cc015a6d319bbd480f54c6f",
          "url": "https://github.com/xqlsystems/xarray-sql/commit/1b97ab96e0b43f5954adc58fab172b2b0b76faaa"
        },
        "date": 1798758145771,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/test_benchmarks.py::test_groupby_mean_over_time",
            "value": 237.0976360533327,
            "unit": "iter/sec",
            "range": "stddev: 0.0003933399455881685",
            "extra": "mean: 4.21767174336171 msec\nrounds: 113"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "email": "brown.andrewg@gmail.com",
            "name": "Andrew Gene Brown",
            "username": "brownag"
          },
          "committer": {
            "email": "noreply@github.com",
            "name": "GitHub",
            "username": "web-flow"
          },
          "distinct": true,
          "id": "1ec0045ef99aa6fcae86e948d65c0a4b2b0c628f",
          "message": "fix(ds): stop exposing uninitialized memory in sparse integer to_dataset results (#337)\n\nFor #336\n\nWe ran into this when turning filtered `GROUP BY` queries with integer\ncounts (like `COUNT(clay)`) back into grids with `to_dataset()`. Missing\npixels were coming back as random garbage numbers from uninitialized\n`np.empty` memory instead of `NaN` or an error, which made\n`to_dataset()` unsafe to use for sparse integer results.\n\n## Summary\n- Track written cells for integer dtypes (`dtype.kind in (\"i\", \"u\")`,\nexcluding `timedelta64`) in `_scatter_batches_to_ndarray`.\n- Pre-fill `datetime64` and `timedelta64` buffers (`dtype.kind in (\"M\",\n\"m\")`) with `NaT` so sparse temporal/duration results stay typed and\ndefined on both eager and lazy paths.\n- When integer cells are missing:\n- Eager materialization (`lazy=False`, e.g. small `chunks=None` results\nwithout a coordinate template) promotes the variable to `float64` with\n`NaN` in unwritten cells. As with `xarray.DataArray.reindex`/`where`,\n`int64`/`uint64` values beyond `2**53` round to the nearest `float64`.\n- Lazy/chunked reads (`lazy=True`, `SQLBackendArray`) raise `ValueError`\nrecommending `CAST(<var> AS DOUBLE)` (or `chunks=None` for small eager\nresults without a coordinate template).\n- Update `_check_dense_size` in `xarray_sql/roundtrip.py` to budget\nsparse eager integer columns at `float64` item size (8 bytes).\n- Dense integer results keep their original integer dtype on both paths.\n- Other dtypes (e.g. `bool`, object/string) are unchanged.\n\n## Tests\n- Added unit tests in `tests/test_ds.py` covering sparse eager integer\npromotion to `float64` with `NaN`, sparse lazy `ValueError`, dense\n`int64`/`uint32` dtype preservation through the scatter path (eager and\nlazy), and sparse `timedelta64` `NaT` fill (eager and lazy).\n- Added `test_max_result_bytes_accounts_for_sparse_int_promotion` in\n`tests/test_lazy_roundtrip.py`.\n- Verified with `ruff format --check`, `mypy --ignore-missing-imports\nxarray_sql/ds.py xarray_sql/roundtrip.py`, and `pytest` (`669 passed,\n341 skipped, 0 failed`).\n\n<!-- This is an auto-generated comment: release notes by coderabbit.ai\n-->\n\n<!-- coderabbit-ai-generated:v1 -->\n\n## Summary by CodeRabbit\n\n* **Bug Fixes**\n* Sparse results now represent missing floating-point values as `NaN`\nand missing date or time values as `NaT`.\n* Sparse integer results use `NaN` in eager mode; lazy access raises an\nerror when missing values cannot be represented. Fully populated results\nretain their integer types.\n* Dense reconstruction size limits now account for the larger memory\nneeded when sparse integer results contain missing values.\n\n<!-- end of auto-generated comment: release notes by coderabbit.ai -->",
          "timestamp": "2026-12-31T15:02:21-08:00",
          "tree_id": "8c0b5ed7c6b5a3f03f666f8ce6e8846458442f07",
          "url": "https://github.com/xqlsystems/xarray-sql/commit/1ec0045ef99aa6fcae86e948d65c0a4b2b0c628f"
        },
        "date": 1798758278120,
        "tool": "pytest",
        "benches": [
          {
            "name": "tests/test_benchmarks.py::test_groupby_mean_over_time",
            "value": 238.30334794661414,
            "unit": "iter/sec",
            "range": "stddev: 0.0002121721068441944",
            "extra": "mean: 4.196332148149361 msec\nrounds: 81"
          }
        ]
      }
    ]
  }
}