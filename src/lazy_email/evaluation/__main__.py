"""Read-only Gmail export, isolated rebuild, labeled benchmark, and comparison CLI."""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import ollama

from lazy_email.config import get_settings
from lazy_email.evaluation.benchmark import benchmark_report, quality_report, unknown_audit
from lazy_email.evaluation.comparison import compare_trackers
from lazy_email.evaluation.dataset import load_dataset, snapshot_store, write_json, write_jsonl
from lazy_email.evaluation.runner import load_stored_run, run_pipeline, write_rebuild_outputs
from lazy_email.gmail.client import GmailClient
from lazy_email.llm.extractor import JobApplicationExtractor, LLMExtractorError
from lazy_email.state.applications import ApplicationStore


def _date_argument(value: str) -> str:
    """Validate an ISO date before submitting a Gmail history query."""
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected a valid YYYY-MM-DD date") from exc


def _positive_integer(value: str) -> int:
    """Reject zero/negative export limits rather than widening the corpus."""
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def _parser() -> argparse.ArgumentParser:
    """Build a command interface that never defaults to a production state path."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="Read Gmail history (Primary, Updates, Sent) into local JSONL")
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--since", type=_date_argument)
    export.add_argument("--until", type=_date_argument)
    export.add_argument("--max-results", type=_positive_integer)
    export.add_argument("--label-template", action="store_true", help="Include null truth fields for manual labeling")
    snapshot = commands.add_parser("snapshot", help="Read-only private copy of a persisted audit")
    snapshot.add_argument("--database", type=Path, required=True)
    snapshot.add_argument("--snapshot-db", type=Path, required=True)
    snapshot.add_argument("--output", type=Path, required=True)
    snapshot.add_argument("--manifest", type=Path, required=True)
    rebuild = commands.add_parser("rebuild", help="Reconstruct a NEW SQLite database and output directory")
    rebuild.add_argument("--database", type=Path, required=True)
    rebuild.add_argument("--output-dir", type=Path, required=True)
    benchmark = commands.add_parser("benchmark", help="Score a manually labeled corpus in isolated memory")
    benchmark.add_argument("--output", type=Path, required=True)
    for command in (rebuild, benchmark):
        command.add_argument("--input", type=Path, required=True, help="EmailMessage JSONL or synthetic JSON fixture envelope")
        model = command.add_mutually_exclusive_group()
        model.add_argument("--rules-only", action="store_true", help="Offline deterministic extraction; no model access")
        model.add_argument("--model", help="Ollama model name; defaults to configured current model")
        if command is benchmark:
            model.add_argument("--baseline-db", type=Path,
                               help="Score original persisted audit without Ollama")
        command.add_argument("--host", help="Ollama host; defaults to configured host")
    audit = commands.add_parser("audit-unknown", help="Read-only UNKNOWN classification audit")
    audit.add_argument("--database", type=Path, required=True)
    audit.add_argument("--output", type=Path, required=True)
    quality = commands.add_parser("quality", help="Read-only full-corpus structural quality report")
    quality.add_argument("--database", type=Path, required=True)
    quality.add_argument("--output", type=Path, required=True)
    compare = commands.add_parser("compare", help="Read old CSV and a reconstructed output bundle")
    compare.add_argument("--old-csv", type=Path, required=True)
    compare.add_argument("--new-dir", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    return parser


def _extractor(args: argparse.Namespace) -> tuple[JobApplicationExtractor, dict[str, Any]]:
    """Instantiate the same pipeline, failing if a requested model is unavailable."""
    settings = get_settings()
    model = args.model or settings.ollama_model
    host = args.host or settings.ollama_host
    if not args.rules_only:
        try:
            ollama.Client(host=host).show(model)
        except Exception as exc:
            raise RuntimeError(
                f"Requested Ollama model {model!r} at {host!r} is unavailable; "
                "model benchmark is unmeasured. Use --rules-only explicitly for offline evaluation."
            ) from exc
    return (
        JobApplicationExtractor(model=model, host=host, rules_only=args.rules_only),
        {
            "extractor": "rules-only" if args.rules_only else "rules-plus-ollama",
            "model": None if args.rules_only else model,
            "host": None if args.rules_only else host,
            "ordering": "received_at UTC, then message_id",
        },
    )


def _ensure_new(path: Path) -> None:
    """Reject existing paths and symlinks before authentication or reconstruction."""
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing path: {path}")


def _export(args: argparse.Namespace) -> dict[str, Any]:
    """Fetch through the existing Gmail client with the same scope as normal runs."""
    _ensure_new(args.output)
    if args.since and args.until and args.since >= args.until:
        raise ValueError("--since must be earlier than exclusive --until")
    emails = GmailClient().fetch_messages(
        since_date=args.since, until_date=args.until, max_results=args.max_results,
    )
    rows: list[dict[str, Any]] = []
    for email in emails:
        row = email.model_dump(mode="json")
        if args.label_template:
            row.update({
                "is_application_event": None, "true_company": None, "true_role": None,
                "true_event": None, "true_requisition_id": None,
                "true_application_id": None, "true_status": None,
            })
        rows.append(row)
    args.output.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    write_jsonl(args.output, rows)
    return {
        "output": str(args.output.resolve()), "emails": len(rows),
        "scope": "Primary, Updates, and Sent (existing GmailClient query behavior)",
        "since": args.since, "until_exclusive": args.until,
        "max_results": args.max_results, "gmail_mutated": False, "spreadsheet_mutated": False,
        "labeling": "Set is_application_event to true/false; label true_company, true_role, "
        "true_event, true_requisition_id and a consistent human-chosen true_application_id "
        "across each application's emails. Delete truth fields you cannot label; explicit "
        "null company/role/requisition means known missing. "
        "Optional true_status is the FINAL state of that application over this corpus.",
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Execute one evaluation operation and print a machine-readable summary."""
    args = _parser().parse_args(argv)
    try:
        if args.command == "export":
            report = _export(args)
        elif args.command == "snapshot":
            report = snapshot_store(args.database, args.snapshot_db, args.output, args.manifest)
        elif args.command == "compare":
            _ensure_new(args.output)
            report = compare_trackers(args.old_csv, args.new_dir)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.output, report)
        elif args.command in {"quality", "audit-unknown"}:
            _ensure_new(args.output)
            report = quality_report(args.database) if args.command == "quality" else unknown_audit(args.database)
            args.output.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            if args.command == "quality":
                write_json(args.output, report)
            else:
                write_jsonl(args.output, report)
                report = {"database": str(args.database.resolve()), "output": str(args.output.resolve()),
                          "unknown_count": len(report), "database_mutated": False}
        else:
            if args.command == "rebuild":
                _ensure_new(args.database)
                _ensure_new(args.output_dir)
                if str(args.database) == ":memory:":
                    raise ValueError("Rebuild requires an explicit separate SQLite file, not :memory:")
                if args.database.resolve() == args.input.resolve():
                    raise ValueError("Rebuild database cannot be the input file")
                if args.output_dir.resolve() == args.database.resolve() or args.output_dir.resolve() in args.database.resolve().parents:
                    raise ValueError("Keep the rebuild database outside the new output directory")
            else:
                _ensure_new(args.output)
            dataset = load_dataset(args.input, require_labels=args.command == "benchmark")
            if args.command == "benchmark" and args.baseline_db is not None:
                if args.host:
                    raise ValueError("--baseline-db is mutually exclusive with --host")
                result = load_stored_run(args.baseline_db, dataset)
                report = benchmark_report(dataset, result, configuration={
                    "extractor": "stored-baseline", "database": str(args.baseline_db.resolve()),
                    "ordering": "persisted received_at UTC, then message_id",
                })
                args.output.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
                write_json(args.output, report)
                report = {key: value for key, value in report.items() if key != "predictions"}
                print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
                return 0
            extractor, configuration = _extractor(args)
            if args.command == "rebuild":
                args.database.parent.mkdir(parents=True, exist_ok=True)
                # Exclusive reservation closes the exists/open race without overwriting any state.
                with args.database.open("xb"):
                    pass
                store = ApplicationStore(args.database)
            else:
                store = ApplicationStore(":memory:")
            try:
                result = run_pipeline(dataset, extractor, store)
            finally:
                store.close()
            if args.command == "rebuild":
                report = write_rebuild_outputs(
                    args.output_dir, dataset, result,
                    database=args.database, configuration=configuration,
                )
            else:
                report = benchmark_report(dataset, result, configuration=configuration)
                args.output.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
                write_json(args.output, report)
                report = {key: value for key, value in report.items() if key != "predictions"}
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
        return 0
    except (OSError, ValueError, RuntimeError, sqlite3.Error, LLMExtractorError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
