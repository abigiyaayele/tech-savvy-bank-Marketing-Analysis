"""Command line entry point."""

import argparse
import logging
import os
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from bankmkt import audit_2024, experiment
from bankmkt.phone import data, model, pipeline
from bankmkt.telegram import data as telegram_data
from bankmkt.telegram import effect, store
from bankmkt.telegram import pipeline as telegram_pipeline

DEFAULT_DATABASE = "sqlite:///data/marketing.db"


def _audit(args: argparse.Namespace) -> None:
    findings = audit_2024.run_audit(args.notebooks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(audit_2024.render(findings), encoding="utf-8")
    print(f"Wrote {len(findings)} findings to {args.output}")


def _phone(args: argparse.Namespace) -> None:
    frame = data.load(data.download(args.data))
    test = pipeline.run(frame, args.reports, args.models)["test_2010"]
    lift = test["sales_lift"]
    print(
        f"Tested on {test['customers']:,} customers from 2010. Calling the top 20% found "
        f"{lift['simple rule']['value']:.2f}x the sales of a random 20% with the simple rule "
        f"and {lift['model']['value']:.2f}x with the model. Results are in {args.reports}."
    )


def _rank(args: argparse.Namespace) -> None:
    customers = pd.read_csv(args.customers)
    if args.method == "rule":
        ranked = model.rank_by_rule(customers)
    else:
        ranked = model.rank_customers(args.model, customers)
    ranked.to_csv(args.output, index=False)
    print(f"Ranked {len(ranked):,} customers by {args.method} in {args.output}")


def _plan(args: argparse.Namespace) -> None:
    size = experiment.customers_per_group(args.baseline, args.uplift, args.power)
    print(
        f"Contact {size:,} randomly chosen customers and leave {size:,} others alone to detect a "
        f"rise from {args.baseline:.1%} to {args.baseline + args.uplift:.1%} "
        f"{args.power:.0%} of the time."
    )


def _telegram(args: argparse.Namespace) -> None:
    folder = telegram_data.download(args.data)
    results = telegram_pipeline.run(folder, args.reports, store.connect(args.database))
    print(f"Analysed {results['ads']} ads. Results are in {args.reports}.")


def _record(args: argparse.Namespace) -> None:
    day = store.record_total(store.connect(args.database), args.metric, args.total)
    print(f"Recorded {args.total:,} {args.metric} for {day}")


def _effect(args: argparse.Namespace) -> None:
    engine = store.connect(args.database)
    gain = effect.daily_gain(store.load_totals(engine, args.metric))
    ads = store.load_ads(engine)
    own = ads.loc[ads["bank"] == args.bank, "posted_at"].dt.tz_convert(telegram_data.ETHIOPIA)
    result = effect.ad_day_effect(gain, own.dt.tz_localize(None).dt.normalize().tolist())
    print(
        f"Days with a recent ad gained {result.difference:+,.1f} more {args.metric} "
        f"(p = {result.p_value:.2f}, {result.ad_days} ad days out of {result.days}). "
        "This is a comparison of days, not proof that ads caused the gain."
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bankmkt", description=__doc__)
    commands = parser.add_subparsers(required=True)

    audit = commands.add_parser("audit-2024", help="check the saved 2024 notebook results")
    audit.add_argument("--notebooks", type=Path, default=Path("notebooks/archive"))
    audit.add_argument("--output", type=Path, default=Path("reports/audit_2024.md"))
    audit.set_defaults(run=_audit)

    database = argparse.ArgumentParser(add_help=False)
    database.add_argument(
        "--database",
        default=os.environ.get("DATABASE_URL", DEFAULT_DATABASE),
        help="database address (default: DATABASE_URL, or a local SQLite file)",
    )

    telegram = commands.add_parser(
        "telegram", parents=[database], help="run the Telegram ad analysis"
    )
    telegram.add_argument("--data", type=Path, default=Path("data"))
    telegram.add_argument("--reports", type=Path, default=Path("reports/telegram"))
    telegram.set_defaults(run=_telegram)

    record = commands.add_parser(
        "record", parents=[database], help="store today's app installs or channel subscribers"
    )
    record.add_argument("metric", choices=store.METRICS)
    record.add_argument("total", type=int)
    record.set_defaults(run=_record)

    ad_effect = commands.add_parser(
        "ad-effect", parents=[database], help="compare recorded daily gains with ad days"
    )
    ad_effect.add_argument("metric", choices=store.METRICS)
    ad_effect.add_argument("--bank", default="Bank of Abyssinia")
    ad_effect.set_defaults(run=_effect)

    phone = commands.add_parser("phone", help="run the phone campaign analysis")
    phone.add_argument("--data", type=Path, default=Path("data"))
    phone.add_argument("--reports", type=Path, default=Path("reports/phone"))
    phone.add_argument("--models", type=Path, default=Path("models"))
    phone.set_defaults(run=_phone)

    rank = commands.add_parser("rank", help="put a CSV of customers in calling order")
    rank.add_argument("customers", type=Path)
    rank.add_argument("output", type=Path)
    rank.add_argument("--method", choices=("rule", "model"), default="rule")
    rank.add_argument("--model", type=Path, default=Path("models") / pipeline.MODEL_FILE)
    rank.set_defaults(run=_rank)

    plan = commands.add_parser("plan-test", help="size a marketing test with a control group")
    plan.add_argument("--baseline", type=float, required=True, help="usual rate, such as 0.05")
    plan.add_argument("--uplift", type=float, required=True, help="rise to detect, such as 0.01")
    plan.add_argument("--power", type=float, default=0.8)
    plan.set_defaults(run=_plan)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (ValueError, OSError) as error:
        parser.exit(1, f"error: {error}\n")
