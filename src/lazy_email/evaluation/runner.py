"""Execute the shared pipeline into isolated state and auditable local artifacts."""

from __future__ import annotations

import csv
import hashlib
import os
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lazy_email.evaluation.dataset import (
    Dataset,
    confidence_bins,
    readonly_database,
    write_json,
    write_jsonl,
)
from lazy_email.llm.extractor import EventExtractor
from lazy_email.models.recruiting import Application, ExtractionDecision, RecruitingEvent
from lazy_email.state.applications import ApplicationStore


@dataclass(frozen=True)
class PipelineRun:
    """Materialized predictions and directly observed execution measurements."""

    applications: list[Application]
    events: list[RecruitingEvent]
    reviews: list[dict[str, Any]]
    decisions: dict[str, ExtractionDecision]
    application_ids: dict[str, str]
    latencies_seconds: list[float]
    wall_seconds: float | None
    process_cpu_seconds: float | None
    chat_attempt_count: int | None = None
    match_audit: dict[str, dict[str, Any]] = field(default_factory=dict)


def run_pipeline(dataset: Dataset, extractor: EventExtractor, store: ApplicationStore) -> PipelineRun:
    """Replay unique emails chronologically without modifying Gmail or Sheets.

    Mapping is resolved from final application provenance, not intermediate IDs:
    deterministic store replay may change a provisional application identity when
    stronger evidence arrives later in the history.
    """
    started = time.perf_counter()
    cpu_started = time.process_time()
    decisions: dict[str, ExtractionDecision] = {}
    latencies: list[float] = []
    for record in dataset.records:
        email = record.email
        before = time.perf_counter()
        context = store.context(email.thread_id) if email.thread_id else None
        decision = extractor.extract_from_email(email, context=context)
        store.ingest(email, decision)
        decisions[email.message_id] = decision
        latencies.append(time.perf_counter() - before)
    applications = store.applications()
    events = store.events()
    reviews = store.reviews()
    assignments = {
        message_id: application.application_id
        for application in applications
        for message_id in application.source_message_ids
    }
    match_audit = store.match_audit()
    return PipelineRun(
        applications=applications,
        events=events,
        reviews=reviews,
        decisions=decisions,
        application_ids=assignments,
        latencies_seconds=latencies,
        wall_seconds=time.perf_counter() - started,
        process_cpu_seconds=time.process_time() - cpu_started,
        chat_attempt_count=getattr(extractor, "chat_attempt_count", None),
        match_audit=match_audit,
    )


def load_stored_run(database: Path, dataset: Dataset) -> PipelineRun:
    """Score saved predictions against the labeled IDs without replay or model calls.

    Projected applications retain their full historical status/source IDs; decisions,
    events and reviews are limited to the labeled corpus for comparable counts.
    Historic match scores were never stored and must remain unmeasured.
    """
    ids = {record.email.message_id for record in dataset.records}
    with readonly_database(database) as connection:
        messages = connection.execute("SELECT message_id, decision_json FROM messages").fetchall()
        decisions = {
            row["message_id"]: ExtractionDecision.model_validate_json(row["decision_json"])
            for row in messages if row["message_id"] in ids
        }
        if set(decisions) != ids:
            missing = sorted(ids - set(decisions))
            raise ValueError(f"Baseline is missing {len(missing)} labeled message IDs: {missing[:5]}")
        event_rows = connection.execute(
            "SELECT message_id, event_json, application_id FROM events ORDER BY received_at, message_id"
        ).fetchall()
        events = [
            RecruitingEvent.model_validate_json(row["event_json"])
            for row in event_rows if row["message_id"] in ids
        ]
        persisted_events = {event.message_id: event for event in events}
        decisions = {
            message_id: decision.model_copy(update={"event": persisted_events.get(message_id)})
            for message_id, decision in decisions.items()
        }
        assignments = {
            row["message_id"]: row["application_id"]
            for row in event_rows if row["message_id"] in ids and row["application_id"] is not None
        }
        applications = [
            Application.model_validate_json(row["application_json"])
            for row in connection.execute("SELECT application_json FROM applications")
        ]
        applications = [
            application for application in applications
            if any(message_id in ids for message_id in application.source_message_ids)
        ]
        reviews = [
            {"message_id": row["message_id"], "reason": row["reason"]}
            for row in connection.execute("SELECT message_id, reason FROM reviews")
            if row["message_id"] in ids
        ]
    return PipelineRun(
        applications, events, reviews, decisions, assignments, [], None, None,
        chat_attempt_count=None,
    )


def application_rows(applications: list[Application]) -> list[dict[str, Any]]:
    """Return CSV-friendly application projection with source-message provenance."""
    rows: list[dict[str, Any]] = []
    for application in applications:
        row = application.model_dump(mode="json")
        row["source_message_ids"] = ";".join(application.source_message_ids)
        rows.append(row)
    return rows


def write_rebuild_outputs(
    directory: Path,
    dataset: Dataset,
    result: PipelineRun,
    *,
    database: Path,
    configuration: dict[str, Any],
) -> dict[str, Any]:
    """Write a separate projection/event/review/decision bundle and hash manifest."""
    directory.mkdir(parents=True, mode=0o700, exist_ok=False)
    rows = application_rows(result.applications)
    fd = os.open(directory / "applications.csv", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(Application.model_fields))
        writer.writeheader()
        writer.writerows(rows)
    write_jsonl(
        directory / "events.jsonl",
        [
            {
                **event.model_dump(mode="json"),
                "application_id": result.application_ids.get(event.message_id),
                "match": result.match_audit.get(event.message_id, {
                    "source": None, "score": None,
                    "application_id": result.application_ids.get(event.message_id),
                }),
            }
            for event in result.events
        ],
    )
    write_jsonl(directory / "reviews.jsonl", result.reviews)
    write_jsonl(
        directory / "decisions.jsonl",
        [
            {
                **decision.model_dump(mode="json"),
                "application_id": result.application_ids.get(message_id),
            }
            for message_id, decision in result.decisions.items()
        ],
    )
    artifact_names = ("applications.csv", "events.jsonl", "reviews.jsonl", "decisions.jsonl")
    manifest: dict[str, Any] = {
        "dataset": {
            "path": dataset.source,
            "sha256": dataset.sha256,
            "provenance": dataset.provenance,
            "emails": len(dataset.records),
        },
        "database": str(database.resolve()),
        "configuration": configuration,
        "counts": {
            "applications": len(result.applications),
            "events": len(result.events),
            "reviews": len(result.reviews),
        },
        "confidence_distributions": {
            "relevance": confidence_bins([
                decision.classification.confidence for decision in result.decisions.values()
            ]),
            "event": confidence_bins([
                decision.event.event_confidence if decision.event else None
                for decision in result.decisions.values()
            ]),
            "employer": confidence_bins([
                decision.event.employer_confidence if decision.event and decision.event.employer else None
                for decision in result.decisions.values()
            ]),
            "role": confidence_bins([
                decision.event.role_confidence if decision.event and decision.event.role else None
                for decision in result.decisions.values()
            ]),
            "match": confidence_bins([
                result.match_audit.get(event.message_id, {}).get("score")
                for event in result.events
            ]),
        },
        "match_source_counts": dict(sorted(Counter(
            (audit.get("source") or "unassigned") for audit in result.match_audit.values()
        ).items())),
        "wall_seconds": result.wall_seconds,
        "chat_attempt_count": result.chat_attempt_count,
        "process_cpu_seconds": result.process_cpu_seconds,
        "artifacts_sha256": {
            name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in artifact_names
        },
        "spreadsheet_mutated": False,
    }
    write_json(directory / "manifest.json", manifest)
    return manifest
