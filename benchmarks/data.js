window.BENCHMARK_DATA = {
  "lastUpdate": 1798754622877,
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
      }
    ]
  }
}