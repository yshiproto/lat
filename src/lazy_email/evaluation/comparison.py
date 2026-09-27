"""Compare old tracker CSV rows with reconstructed, source-linked applications."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from lazy_email.models.email import ApplicationStatus as LegacyStatus
from lazy_email.models.email import JobApplication
from lazy_email.models.recruiting import ApplicationStatus, EmailType, canonical_company

LEGACY_STATUS_MAP: dict[LegacyStatus, ApplicationStatus] = {
    LegacyStatus.SUBMITTED: ApplicationStatus.SUBMITTED,
    LegacyStatus.REJECTED: ApplicationStatus.REJECTED,
    LegacyStatus.INTERVIEW: ApplicationStatus.INTERVIEW,
    LegacyStatus.OA_INVITE: ApplicationStatus.ASSESSMENT,
    LegacyStatus.NA: ApplicationStatus.UNKNOWN,
}


def _column(row: dict[str, str], *names: str) -> str:
    """Find explicit supported CSV headers, tolerating whitespace/capitalization."""
    normalized = {key.strip().lower().replace(" ", "_"): value for key, value in row.items() if key}
    return next((normalized[name] for name in names if normalized.get(name)), "")


def _message_ids(row: dict[str, str]) -> set[str]:
    """Read direct IDs or Gmail URL fragment IDs; never join on guessed company."""
    explicit = _column(row, "source_message_ids", "message_id", "gmail_message_id")
    if explicit:
        return {value.strip() for value in explicit.split(";") if value.strip()}
    link = _column(row, "email_link", "source_email", "most_recent_email", "link_to_job_email")
    match = re.search(r"mail\.google\.com/[^\s]*#[^\s/]*/([A-Za-z0-9_-]+)", link)
    return {match.group(1)} if match else set()


def _legacy_status(row: dict[str, str]) -> str | None:
    """Interpret the preserved legacy model instead of inventing status aliases."""
    status = _column(row, "application_status", "current_status", "status")
    try:
        legacy = JobApplication(
            company_name=_column(row, "company_name", "company"),
            role=_column(row, "role"),
            status=LegacyStatus(status),
            date_submitted=_column(row, "date_submitted", "date_applied"),
            email_link=_column(row, "email_link"),
        )
        return LEGACY_STATUS_MAP[legacy.status].value
    except (ValueError, ValidationError):
        try:
            return ApplicationStatus(status).value
        except ValueError:
            return None


def compare_trackers(old_csv: Path, new_directory: Path) -> dict[str, Any]:
    """Report only differences supported by exact message identity and audit data.

    Counts of corrections cannot be inferred from row-count differences. Rows
    without a source ID or absent from the processed corpus remain unclassified.
    Existing files are read only, including the original tracker export.
    """
    manifest_path = new_directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, expected in manifest["artifacts_sha256"].items():
        if Path(name).name != name:
            raise ValueError("Manifest artifact names must be local basenames")
        observed = hashlib.sha256((new_directory / name).read_bytes()).hexdigest()
        if observed != expected:
            raise ValueError(f"Rebuild artifact checksum mismatch: {name}")
    with old_csv.open(encoding="utf-8-sig", newline="") as stream:
        old_rows = list(csv.DictReader(stream))
    with (new_directory / "applications.csv").open(encoding="utf-8", newline="") as stream:
        new_rows = list(csv.DictReader(stream))
    applications = {row["application_id"]: row for row in new_rows}
    source_map = {message_id: row["application_id"] for row in new_rows for message_id in _message_ids(row)}
    decisions = {}
    # Same LF-only rule as load_dataset: evidence strings may contain U+2028/9.
    for line in (new_directory / "decisions.jsonl").read_text(encoding="utf-8").split("\n"):
        if line.strip():
            decision = json.loads(line)
            decisions[decision["classification"]["message_id"]] = decision
    matched_rows: Counter[str] = Counter()
    repeated_source: Counter[str] = Counter()
    examples: list[dict[str, Any]] = []
    normalized_companies = 0
    company_changes = 0
    status_changes = 0
    non_application_removed = 0
    unsupported = 0
    ambiguous = 0
    updated: set[str] = set()
    for row_number, old in enumerate(old_rows, 2):
        sources = _message_ids(old)
        matched = {source_map[source] for source in sources if source in source_map}
        example: dict[str, Any] = {"old_csv_line": row_number, "message_ids": sorted(sources)}
        if len(matched) == 1:
            application_id = next(iter(matched))
            new = applications[application_id]
            matched_rows[application_id] += 1
            for source in sources & source_map.keys():
                repeated_source[source] += 1
            company = _column(old, "company_name", "company")
            current = _legacy_status(old)
            changes: dict[str, Any] = {}
            if company != new["company"]:
                changes["company"] = {"old": company, "new": new["company"]}
                if canonical_company(company) == canonical_company(new["company"]):
                    normalized_companies += 1
                else:
                    company_changes += 1
            if current is not None and current != new["current_status"]:
                changes["status"] = {"old": current, "new": new["current_status"]}
                status_changes += 1
            if changes:
                updated.add(application_id)
                example.update(application_id=application_id, changes=changes)
                examples.append(example)
        elif len(matched) > 1:
            ambiguous += 1
            example["unresolved"] = "Old row source IDs map to multiple reconstructed applications"
            examples.append(example)
        elif sources and all(source in decisions for source in sources):
            classifications = [decisions[source]["classification"] for source in sorted(sources)]
            if all(
                classification["email_type"] not in {EmailType.APPLICATION_EVENT.value, EmailType.UNKNOWN.value}
                for classification in classifications
            ):
                non_application_removed += 1
                example["classification_evidence"] = classifications
                example["interpretation"] = "Excluded by new classifier; not independently verified ground truth"
                examples.append(example)
            else:
                unsupported += 1
        else:
            unsupported += 1
    consolidated = sum(max(count - 1, 0) for count in matched_rows.values())
    return {
        "provenance": {
            "old_csv": str(old_csv.resolve()),
            "old_csv_sha256": hashlib.sha256(old_csv.read_bytes()).hexdigest(),
            "new_manifest": str(manifest_path.resolve()),
            "new_dataset": manifest["dataset"],
            "join": "Exact Gmail message ID from explicit ID columns or Gmail email links only",
        },
        "counts": {
            "old_rows": len(old_rows),
            "new_unique_applications": len(applications),
            "raw_row_count_difference": len(old_rows) - len(applications),
            "source_linked_old_rows": sum(matched_rows.values()),
            "duplicate_rows_removed": consolidated,
            "repeated_message_source_rows": sum(max(count - 1, 0) for count in repeated_source.values()),
            "non_application_rows_removed": non_application_removed,
            "companies_normalized": normalized_companies,
            "other_company_differences": company_changes,
            "status_differences": status_changes,
            "statuses_corrected": None,
            "applications_updated": len(updated),
            "review_required_records": sum(row["review_required"].lower() == "true" for row in new_rows),
            "review_queue_entries": manifest["counts"]["reviews"],
            "old_rows_unexplained_or_uncovered": unsupported,
            "old_rows_with_ambiguous_source_links": ambiguous,
        },
        "definitions": {
            "duplicate_rows_removed": "Excess old rows linked to the same new application; "
            "this is application projection consolidation, not proof every old row was erroneous.",
            "non_application_rows_removed": "Old rows whose source emails were processed, unassigned, "
            "and classified explicitly non-application (UNKNOWN excluded). Classifier output is not gold truth.",
            "companies_normalized": "Source-linked old rows whose changed company strings agree under canonical normalization.",
            "statuses_corrected": "Unmeasurable without independent final-state labels; status_differences "
            "are observed differences and may reflect later events rather than past errors.",
            "applications_updated": "Distinct source-linked applications with at least one company/status difference.",
            "unexplained": "Never infer a removal reason from an unmatched old row or a smaller output count.",
        },
        "examples": examples[:20],
        "example_count_available": len(examples),
        "spreadsheet_mutated": False,
    }
