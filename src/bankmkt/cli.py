"""Command line entry point."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from bankmkt import audit_2024


def _audit(args: argparse.Namespace) -> None:
    findings = audit_2024.run_audit(args.notebooks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(audit_2024.render(findings), encoding="utf-8")
    print(f"Wrote {len(findings)} findings to {args.output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bankmkt", description=__doc__)
    commands = parser.add_subparsers(required=True)

    audit = commands.add_parser("audit-2024", help="check the saved 2024 notebook results")
    audit.add_argument("--notebooks", type=Path, default=Path("notebooks/archive"))
    audit.add_argument("--output", type=Path, default=Path("reports/audit_2024.md"))
    audit.set_defaults(run=_audit)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.run(args)
