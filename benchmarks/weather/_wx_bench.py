"""Shared CLI, timing, numerical verification, and reporting for weather demos."""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from _wx_hosts import HOSTS, Host, make_host


def cli(description: str, *, default_hosts: Sequence[str] | None = None):
    """Build the shared command line for weather forecast demos."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--hosts",
        nargs="+",
        default=list(default_hosts or HOSTS),
        choices=list(HOSTS),
        help="engines to run on (default: %(default)s)",
    )
    parser.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "woof", "cpu"],
        help="accelerator integration for the 'accelerated' host (default: auto)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="fail if the accelerated host declines a bound GPU kernel",
    )
    parser.add_argument(
        "--check-accelerated",
        action="store_true",
        help="run DataFusion SQL beside the bound GPU kernel and report diff",
    )
    parser.add_argument(
        "--reps",
        type=int,
        default=1,
        help="timed repetitions per step; the median is reported",
    )
    parser.add_argument("--csv", help="also write the results table here")
    return parser


def hosts(
    names: Sequence[str], *, backend: str = "auto", strict: bool = False
) -> list[Host]:
    """Instantiate each requested host."""
    return [make_host(name, backend=backend, strict=strict) for name in names]


def assert_close(
    name: str, got, want, *, rtol: float = 1e-9, atol: float = 1e-9
) -> float:
    """Assert two arrays match, NaN for NaN; return max relative error."""
    got = np.asarray(got, dtype=np.float64)
    want = np.asarray(want, dtype=np.float64)
    np.testing.assert_allclose(
        got, want, rtol=rtol, atol=atol, equal_nan=True, err_msg=name
    )
    finite = np.isfinite(want)
    scale = float(np.max(np.abs(want[finite]), initial=0.0)) or 1.0
    return float(np.max(np.abs(got - want)[finite], initial=0.0) / scale)


@dataclass
class Report:
    """Results table: one row per step, host, and grid configuration."""

    demo: str
    reps: int = 1
    rows: list[dict] = field(default_factory=list)
    unexpected: list[str] = field(default_factory=list)

    def time(
        self, step: str, host: Host, grid: str, run: Callable, *args, **kwargs
    ):
        times = []
        result = None
        for _ in range(self.reps):
            start = time.perf_counter()
            result = run(*args, **kwargs)
            times.append(time.perf_counter() - start)
        med = statistics.median(times)
        self.rows.append(
            {
                "demo": self.demo,
                "step": step,
                "host": host.summary(),
                "grid": grid,
                "seconds": med,
                "check": "",
            }
        )
        print(
            f"  {step:<28} {host.summary():<26} {grid:<12} {med:8.3f}s",
            flush=True,
        )
        return result

    def attempt(
        self,
        step: str,
        host: Host,
        grid: str,
        run: Callable,
        *args,
        known: Mapping[str, str] | None = None,
        **kwargs,
    ):
        try:
            return self.time(step, host, grid, run, *args, **kwargs)
        except host.refusals as exc:
            reason = str(exc).splitlines()[0]
            expected = (known or {}).get(host.name)
            if expected is None or not reason.startswith(expected):
                self.unexpected.append(f"{step} on {host.name}: {reason}")
            print(
                f"  {step:<28} {host.summary():<26} refused: {reason}",
                flush=True,
            )
            self.skip(step, host, grid, f"refused: {reason}")
            return None

    def check(self, error: float) -> None:
        self.rows[-1]["check"] = f"ok ({error:.1e})"

    def check_note(self, text: str) -> None:
        self.rows[-1]["check"] = text

    def skip(self, step: str, host: Host, grid: str, why: str) -> None:
        self.rows.append(
            {
                "demo": self.demo,
                "step": step,
                "host": host.summary(),
                "grid": grid,
                "seconds": None,
                "check": why,
            }
        )

    def note(self, key: str, value) -> None:
        self.rows[-1][key] = value

    def finish(self, csv_path: str | None = None) -> None:
        columns = list(dict.fromkeys(k for row in self.rows for k in row))
        print(f"\n| {' | '.join(columns)} |")
        print(f"|{'|'.join('---' for _ in columns)}|")
        for row in self.rows:
            cells = [_cell(row.get(c)) for c in columns]
            print(f"| {' | '.join(cells)} |")
        if csv_path:
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=columns)
                writer.writeheader()
                writer.writerows(self.rows)
            print(f"\nwrote {csv_path}", file=sys.stderr)
        if self.unexpected:
            sys.exit(
                "refused unexpectedly:\n"
                + "\n".join(f"  {r}" for r in self.unexpected)
            )


def _cell(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)
