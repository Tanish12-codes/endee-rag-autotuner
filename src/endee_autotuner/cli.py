"""Command line entry point."""

import argparse
import sys
from collections.abc import Sequence

import requests
from endee import EndeeException

from endee_autotuner.config import ConfigError, load_settings
from endee_autotuner.smoke import run_smoke
from endee_autotuner.store import EndeeStore


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="endee-autotune", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("smoke", help="check the Endee connection with a temporary collection")
    parser.parse_args(argv)

    try:
        return _smoke()
    except (ConfigError, EndeeException, requests.RequestException) as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 1


def _smoke() -> int:
    report = run_smoke(EndeeStore(load_settings()))
    if report.bm25_rejection:
        print(f"endee_bm25 rejected ({report.bm25_rejection})")
    print(f"sparse mode: {report.sparse_mode.value}")
    for name, ok, detail in report.checks:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
