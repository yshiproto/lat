"""Read real or explicitly synthetic email datasets without inventing labels."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, StrictBool

from lazy_email.models.email import EmailMessage
from lazy_email.models.recruiting import ApplicationStatus, EventType


class TruthLabels(BaseModel):
    """Human-provided labels; absent fields are not silently counted as correct.

    ``true_status`` is the final application state over the entire dataset, not
    the state immediately after this email. Repeat it consistently for an entity
    or provide it on just one of that entity's rows. Null means unmeasurable for
    status/application identity, and means known missing for company/role/requisition.
    """

    model_config = ConfigDict(extra="forbid")

    is_application_event: StrictBool
    true_company: str | None = None
    true_role: str | None = None
    true_event: EventType | None = None
    true_requisition_id: str | None = None
    true_application_id: str | None = None
    true_status: ApplicationStatus | None = None


@dataclass(frozen=True)
class DatasetRecord:
    """An email and its optional independent human labels."""

    email: EmailMessage
    labels: TruthLabels | None = None


@dataclass(frozen=True)
class Dataset:
    """Input data with content-addressed provenance for reproducible comparisons."""

    records: list[DatasetRecord]
    sha256: str
    source: str
    provenance: str


def email_timestamp(email: EmailMessage) -> datetime:
    """Return a stable UTC ordering key, accepting legacy date_sent fixtures."""
    stamp = email.received_at or email.date_sent
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.astimezone(timezone.utc)


def load_dataset(path: Path, *, require_labels: bool = False) -> Dataset:
    """Read EmailMessage JSONL (flat or nested) or a fixture JSON envelope.

    JSON fixtures use ``{"provenance": "synthetic...", "records": [...]}``.
    JSONL records may include truth fields beside email fields, or an ``email``
    object and a ``labels`` object. Duplicate identities are rejected so repeated
    input rows cannot inflate accuracy denominators. Production replay idempotency
    belongs to ApplicationStore, not dataset sampling.
    """
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig")
    provenance = "unverified input; label provenance supplied by the operator"
    if path.suffix.lower() == ".json":
        envelope = json.loads(text)
        if not isinstance(envelope, dict) or not isinstance(envelope.get("records"), list):
            raise ValueError("JSON input requires an object with a records array")
        rows = envelope["records"]
        provenance = str(envelope.get("provenance", provenance))
    else:
        # JSONL records are LF-delimited: str.splitlines() would also split on
        # U+2028/U+2029/U+0085 that legitimately appear inside email bodies.
        rows = [json.loads(line) for line in text.split("\n") if line.strip()]
    records: list[DatasetRecord] = []
    seen: set[str] = set()
    label_fields = set(TruthLabels.model_fields)
    email_fields = set(EmailMessage.model_fields)
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"Record {index}: expected a JSON object")
        email_data = row.get("email", {key: row[key] for key in email_fields if key in row})
        email = EmailMessage.model_validate(email_data)
        if "email" in row and row.get("message_id", email.message_id) != email.message_id:
            raise ValueError(f"Record {index}: wrapper and email message_id differ")
        if email.message_id in seen:
            raise ValueError(f"Duplicate dataset message_id: {email.message_id}")
        seen.add(email.message_id)
        label_data = row.get("labels")
        if not isinstance(label_data, dict):
            label_data = {key: row[key] for key in label_fields if key in row}
        labels = None
        if label_data and label_data.get("is_application_event") is not None:
            labels = TruthLabels.model_validate(label_data)
            if labels.true_application_id and not labels.is_application_event:
                raise ValueError(f"Record {index}: irrelevant email has a true_application_id")
            if labels.true_status and not labels.true_application_id:
                raise ValueError(f"Record {index}: true_status requires true_application_id")
        if require_labels and labels is None:
            raise ValueError(f"Record {index}: manually label is_application_event true or false")
        records.append(DatasetRecord(email, labels))
    records.sort(key=lambda record: (email_timestamp(record.email), record.email.message_id))
    return Dataset(records, hashlib.sha256(raw).hexdigest(), str(path.resolve()), provenance)


def write_json(path: Path, value: Any) -> None:
    """Exclusively create a private JSON artifact without replacing existing data."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Exclusively create a private line-delimited audit artifact."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


@contextmanager
def readonly_database(path: Path):
    """Open an existing SQLite audit without allowing schema or row changes."""
    if not path.is_file():
        raise FileNotFoundError(f"Database does not exist: {path}")
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        yield connection


def confidence_bins(values: list[float | None]) -> dict[str, int]:
    """Count mutually exclusive, half-open confidence intervals plus exact one."""
    bins = {"[0,.6)": 0, "[.6,.8)": 0, "[.8,.95)": 0, "[.95,1]": 0, "missing": 0}
    for value in values:
        if value is None:
            bins["missing"] += 1
        elif value < 0.6:
            bins["[0,.6)"] += 1
        elif value < 0.8:
            bins["[.6,.8)"] += 1
        elif value < 0.95:
            bins["[.8,.95)"] += 1
        else:
            bins["[.95,1]"] += 1
    return bins


def snapshot_store(
    database: Path, snapshot_db: Path, output: Path, manifest: Path
) -> dict[str, Any]:
    """Copy a live audit read-only and export the identical immutable email set."""
    paths = (database.resolve(), snapshot_db.resolve(), output.resolve(), manifest.resolve())
    if len(set(paths)) != len(paths) or not database.is_file():
        raise ValueError("Snapshot source must exist and all paths must be distinct")
    created: list[Path] = []
    try:
        source_uri = database.resolve().as_uri() + "?mode=ro"
        for destination in (snapshot_db, output, manifest):
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(f"Refusing to overwrite existing path: {destination}")
        with closing(sqlite3.connect(source_uri, uri=True)) as source:
            fd = os.open(snapshot_db, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            os.close(fd)
            created.append(snapshot_db)
            with closing(sqlite3.connect(snapshot_db)) as frozen:
                source.backup(frozen)
        with closing(sqlite3.connect(snapshot_db.resolve().as_uri() + "?mode=ro", uri=True)) as frozen:
            rows = frozen.execute(
                "SELECT message_id, email_json, decision_json FROM messages "
                "ORDER BY received_at, message_id"
            ).fetchall()
            counts = {
                "messages": len(rows),
                "events": frozen.execute("SELECT COUNT(*) FROM events").fetchone()[0],
                "applications": frozen.execute("SELECT COUNT(*) FROM applications").fetchone()[0],
                "reviews": frozen.execute("SELECT COUNT(*) FROM reviews").fetchone()[0],
            }
        if not rows:
            raise ValueError("Snapshot source contains no messages")
        classifications: dict[str, int] = {}
        ids: list[str] = []
        fd = os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        created.append(output)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            for message_id, email_json, decision_json in rows:
                ids.append(message_id)
                email = json.loads(email_json)
                classification = json.loads(decision_json)["classification"]["email_type"]
                classifications[classification] = classifications.get(classification, 0) + 1
                stream.write(json.dumps(email, ensure_ascii=False, allow_nan=False) + "\n")
        report = {
            "source_database": str(database.resolve()),
            "source_file_sha256": hashlib.sha256(database.read_bytes()).hexdigest(),
            "snapshot_database": str(snapshot_db.resolve()),
            "output": str(output.resolve()),
            "message_ids": ids,
            "counts": counts,
            "classifications": classifications,
            "dataset_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "snapshot_sha256": hashlib.sha256(snapshot_db.read_bytes()).hexdigest(),
        }
        fd = os.open(manifest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        created.append(manifest)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        return report
    except BaseException:
        for path in reversed(created):
            path.unlink(missing_ok=True)
        raise
