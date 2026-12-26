"""Compute explicit-denominator accuracy metrics from independent human labels."""

from __future__ import annotations

import math
import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from sqlite3 import Connection
from typing import Any

from lazy_email.evaluation.dataset import Dataset, TruthLabels, confidence_bins, readonly_database
from lazy_email.evaluation.runner import PipelineRun
from lazy_email.llm.rules import validate_extracted_fields
from lazy_email.models.email import EmailMessage
from lazy_email.models.recruiting import (
    Application,
    EmailType,
    ExtractionDecision,
    RecruitingEvent,
    canonical_company,
    normalized_role,
)
from lazy_email.state.applications import EVENT_STATUS, TERMINAL_STATUSES, _role_relation


def rate(numerator: int, denominator: int, definition: str) -> dict[str, Any]:
    """Represent undefined metrics as null, never as artificial perfect accuracy."""
    return {
        "value": numerator / denominator if denominator else None,
        "numerator": numerator,
        "denominator": denominator,
        "definition": definition,
    }


def _pairs(count: int) -> int:
    """Count unordered pairs without materializing a quadratic pair list."""
    return count * (count - 1) // 2


def _field_accuracy(
    labels: dict[str, TruthLabels],
    result: PipelineRun,
    field: str,
    predicted_field: str,
    normalizer: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Score every explicitly labeled relevant email, including extraction misses."""
    correct = 0
    total = 0
    for message_id, truth in labels.items():
        if not truth.is_application_event or field not in truth.model_fields_set:
            continue
        total += 1
        event = result.decisions[message_id].event
        if event is None:
            continue
        expected = getattr(truth, field)
        actual = getattr(event, predicted_field)
        if normalizer is not None:
            expected = normalizer(expected) if expected is not None else None
            actual = normalizer(actual) if actual is not None else None
        correct += actual == expected
    return rate(
        correct,
        total,
        f"Correct {predicted_field} / relevant emails explicitly labeled {field}; "
        "missing extraction is incorrect; explicit null is known missing.",
    )


def _matching_metrics(
    labels: dict[str, TruthLabels], result: PipelineRun
) -> dict[str, Any]:
    """Measure clustering without assuming predicted IDs equal arbitrary gold IDs."""
    truth_counts: Counter[str] = Counter()
    assigned_truth_counts: Counter[str] = Counter()
    predicted_counts: Counter[str] = Counter()
    joint_counts: Counter[tuple[str, str]] = Counter()
    predicted_by_truth: dict[str, set[str]] = defaultdict(set)
    gold_statuses: dict[str, str] = {}
    for message_id, truth in labels.items():
        truth_id = truth.true_application_id
        if not truth.is_application_event or truth_id is None:
            continue
        truth_counts[truth_id] += 1
        if truth.true_status is not None:
            status = truth.true_status.value
            if truth_id in gold_statuses and gold_statuses[truth_id] != status:
                raise ValueError(f"Conflicting final true_status labels for {truth_id}")
            gold_statuses[truth_id] = status
        predicted_id = result.application_ids.get(message_id)
        if predicted_id is not None:
            assigned_truth_counts[truth_id] += 1
            predicted_counts[predicted_id] += 1
            joint_counts[(truth_id, predicted_id)] += 1
            predicted_by_truth[truth_id].add(predicted_id)
    true_positive = sum(_pairs(count) for count in joint_counts.values())
    predicted_positive = sum(_pairs(count) for count in predicted_counts.values())
    expected_positive = sum(_pairs(count) for count in truth_counts.values())
    assigned_pairs = _pairs(sum(assigned_truth_counts.values()))
    assigned_expected_positive = sum(_pairs(count) for count in assigned_truth_counts.values())
    true_negative = assigned_pairs - assigned_expected_positive - predicted_positive + true_positive
    statuses = {application.application_id: application.current_status.value for application in result.applications}
    wrong_statuses = sum(
        len(predicted_by_truth[truth_id]) != 1
        or any(statuses[predicted_id] != expected for predicted_id in predicted_by_truth[truth_id])
        for truth_id, expected in gold_statuses.items()
    )
    return {
        "application_matching_accuracy": rate(
            true_positive + true_negative,
            _pairs(sum(truth_counts.values())),
            "Correct same/different assignments / all pairs of relevant emails with gold "
            "application IDs. Any pair with an unassigned email is incorrect; includes true negatives.",
        ),
        "application_matching_precision": rate(
            true_positive, predicted_positive,
            "Correct same-application pairs / predicted same-application pairs among labeled emails.",
        ),
        "application_matching_recall": rate(
            true_positive, expected_positive,
            "Correct same-application pairs / gold same-application pairs; abstentions reduce recall.",
        ),
        "application_assignment_coverage": rate(
            sum(assigned_truth_counts.values()), sum(truth_counts.values()),
            "Assigned relevant emails / relevant emails with gold application IDs.",
        ),
        "duplicate_application_rate": rate(
            sum(max(len(ids) - 1, 0) for ids in predicted_by_truth.values()),
            sum(len(ids) for ids in predicted_by_truth.values()),
            "Excess predicted applications per gold entity / predicted entity memberships; "
            "only gold-identified relevant emails are measurable. Merges are scored by matching precision.",
        ),
        "wrong_status_rate": rate(
            wrong_statuses, len(gold_statuses),
            "Gold applications missing a unique prediction or having wrong final status / "
            "gold applications with explicit consistent final true_status labels. "
            "No status labels means unmeasurable, not zero errors.",
        ),
    }


def benchmark_report(
    dataset: Dataset, result: PipelineRun, *, configuration: dict[str, Any]
) -> dict[str, Any]:
    """Return metrics, prediction evidence, and observed—not estimated—resources."""
    if any(record.labels is None for record in dataset.records):
        raise ValueError("Benchmark requires manual relevance labels for every email")
    labels = {
        record.email.message_id: record.labels
        for record in dataset.records
        if record.labels is not None
    }
    relevant = {message_id for message_id, label in labels.items() if label.is_application_event}
    predicted = {
        message_id for message_id, decision in result.decisions.items()
        if decision.classification.email_type == EmailType.APPLICATION_EVENT
    }
    true_positive = len(relevant & predicted)
    measurable_applications = [
        application for application in result.applications
        if application.source_message_ids
        and all(message_id in labels for message_id in application.source_message_ids)
    ]
    false_applications = [
        application for application in measurable_applications
        if all(not labels[message_id].is_application_event for message_id in application.source_message_ids)
    ]
    negative_messages = set(labels) - relevant
    unknown_ids = {
        message_id for message_id, decision in result.decisions.items()
        if decision.classification.email_type == EmailType.UNKNOWN
    }
    metrics = {
        "relevance_precision": rate(
            true_positive, len(predicted), "True application-event classifications / all predicted application-event classifications.",
        ),
        "relevance_recall": rate(
            true_positive, len(relevant), "True application-event classifications / all gold application-event emails.",
        ),
        "relevance_f1": rate(
            2 * true_positive, len(relevant) + len(predicted),
            "2 * true application-event classifications / (gold application-event emails + predicted application-event emails); undefined when both sets are empty.",
        ),
        "unknown_false_negative_rate": rate(
            len(relevant & unknown_ids), len(relevant),
            "Gold application-event emails classified UNKNOWN / all gold application-event emails in this labeled sample.",
        ),
        "unknown_review_yield": rate(
            len(relevant & unknown_ids), len(unknown_ids),
            "Gold application-event emails / all UNKNOWN classifications in this labeled sample.",
        ),
        "review_rate": rate(
            len({review["message_id"] for review in result.reviews} & set(labels)),
            len(labels), "Reviewed labeled emails / all labeled emails.",
        ),
        "company_exact_accuracy": _field_accuracy(labels, result, "true_company", "employer"),
        "company_normalized_accuracy": _field_accuracy(
            labels, result, "true_company", "employer",
            lambda value: canonical_company(value).casefold(),
        ),
        "role_exact_accuracy": _field_accuracy(labels, result, "true_role", "role"),
        "role_normalized_accuracy": _field_accuracy(labels, result, "true_role", "role", normalized_role),
        "event_accuracy": _field_accuracy(labels, result, "true_event", "event_type"),
        "requisition_accuracy": _field_accuracy(
            labels, result, "true_requisition_id", "requisition_id",
            lambda value: value.strip().casefold(),
        ),
        "duplicate_event_rate": rate(
            len(result.events) - len({event.message_id for event in result.events}), len(result.events),
            "Excess event records sharing message_id / persisted event records (not a count of repeated input rows).",
        ),
        "false_application_creation_rate": rate(
            len(false_applications), len(measurable_applications),
            "Applications supported exclusively by irrelevant emails / applications with fully labeled provenance.",
        ),
        "irrelevant_email_attachment_rate": rate(
            len(negative_messages & set(result.application_ids)), len(negative_messages),
            "Irrelevant emails assigned to any application / gold irrelevant emails; includes contamination of real applications.",
        ),
        **_matching_metrics(labels, result),
    }
    latencies = sorted(result.latencies_seconds)
    predictions: list[dict[str, Any]] = []
    for message_id, truth in labels.items():
        decision = result.decisions[message_id]
        predictions.append({
            "message_id": message_id,
            "truth": truth.model_dump(mode="json", exclude_unset=True),
            "prediction": decision.model_dump(mode="json"),
            "application_id": result.application_ids.get(message_id),
        })
    return {
        "dataset": {
            "path": dataset.source, "sha256": dataset.sha256,
            "provenance": dataset.provenance, "emails": len(dataset.records),
            "gold_relevant": len(relevant), "gold_irrelevant": len(negative_messages),
        },
        "configuration": configuration,
        "metrics": metrics,
        "counts": {"applications": len(result.applications), "events": len(result.events), "reviews": len(result.reviews)},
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
                result.match_audit.get(event.message_id, {}).get("score") for event in result.events
            ]),
        },
        "performance": {
            "wall_seconds": result.wall_seconds,
            "process_cpu_seconds": result.process_cpu_seconds,
            "emails_per_second": len(dataset.records) / result.wall_seconds if result.wall_seconds else None,
            "ollama_chat_attempts": result.chat_attempt_count,
            "latency_seconds": {
                "scope": "unmeasured from persisted audit" if result.wall_seconds is None
                else "per email: context lookup, extraction, and store ingest/replay",
                "samples": len(latencies) if result.wall_seconds is not None else None,
                "mean": statistics.mean(latencies) if latencies else None,
                "median": statistics.median(latencies) if latencies else None,
                "p95": latencies[max(math.ceil(len(latencies) * 0.95) - 1, 0)] if latencies else None,
            },
            "input_tokens": None, "output_tokens": None,
            "gpu_memory_bytes": None, "gpu_runtime_seconds": None,
            "model_server_cpu_seconds": None, "cost_usd": None,
            "unmeasured_reason": (
                "Historic runtime and request counts were not persisted; token and device telemetry "
                "were also not recorded." if result.wall_seconds is None else
                "No token billing or device telemetry is available; client CPU excludes the Ollama server."
            ),
        },
        "predictions": predictions,
        "false_applications": [application.application_id for application in false_applications],
        "interpretation": "Rates describe only the independently labeled sample, not the full population. "
        "Synthetic fixtures are contract evidence, not historical accuracy; operator label provenance "
        "must be verified separately. Compare models only on identical dataset SHA-256 and corpus scope; "
        "review/abstention is not success.",
    }


def unknown_audit(database: Path) -> list[dict[str, Any]]:
    """Read every persisted UNKNOWN without disclosing email body or model prompts."""
    with readonly_database(database) as connection:
        rows = connection.execute(
            "SELECT email_json, decision_json FROM messages ORDER BY received_at, message_id"
        )
        audit = []
        for row in rows:
            decision = ExtractionDecision.model_validate_json(row["decision_json"])
            if decision.classification.email_type != EmailType.UNKNOWN:
                continue
            email = EmailMessage.model_validate_json(row["email_json"])
            audit.append({
                "message_id": email.message_id,
                "sender": email.sender,
                "subject": email.subject,
                "final_reason": decision.review_reason or decision.classification.reason,
                "model_relevance_confidence": decision.provenance.model_relevance_confidence,
                "source": decision.classification.source,
                "normalization_reason": decision.provenance.confidence_normalizations or None,
            })
    return audit


def quality_report(database: Path) -> dict[str, Any]:
    """Describe all persisted observations and structural risks without altering them."""
    with readonly_database(database) as connection:
        return _quality_from_connection(connection, database)


def _quality_from_connection(connection: Connection, database: Path) -> dict[str, Any]:
    message_rows = connection.execute(
        "SELECT message_id, email_json, decision_json FROM messages ORDER BY received_at, message_id"
    ).fetchall()
    event_rows = connection.execute(
        "SELECT message_id, application_id, event_json FROM events ORDER BY received_at, message_id"
    ).fetchall()
    application_rows = connection.execute("SELECT application_json FROM applications").fetchall()
    review_count = connection.execute("SELECT COUNT(*) FROM reviews").fetchone()[0]
    events = {
        row["message_id"]: RecruitingEvent.model_validate_json(row["event_json"])
        for row in event_rows
    }
    applications = [
        Application.model_validate_json(row["application_json"]) for row in application_rows
    ]
    classifications: Counter[str] = Counter()
    field_failures: Counter[str] = Counter()
    explicit_failures: Counter[str] = Counter()
    sentence_failures: Counter[str] = Counter()
    relevance: list[float | None] = []
    event_scores: list[float | None] = []
    employer_scores: list[float | None] = []
    role_scores: list[float | None] = []
    for row in message_rows:
        decision = ExtractionDecision.model_validate_json(row["decision_json"])
        classifications[decision.classification.email_type.value] += 1
        relevance.append(decision.classification.confidence)
        event = events.get(row["message_id"])
        event_scores.append(event.event_confidence if event else None)
        employer_scores.append(event.employer_confidence if event and event.employer else None)
        role_scores.append(event.role_confidence if event and event.role else None)
        provenance = decision.provenance
        for field in ("employer", "role"):
            if getattr(provenance, f"rejected_{field}_candidate", None):
                explicit_failures[field] += 1
        if event is None:
            continue
        email = EmailMessage.model_validate_json(row["email_json"])
        validated = validate_extracted_fields(email, decision.model_copy(update={"event": event}))
        for field in ("employer", "role", "requisition_id"):
            candidate = getattr(event, field)
            if not candidate or (validated.event and getattr(validated.event, field)):
                continue
            field_failures[field] += 1
            confidence = getattr(event, f"{field}_confidence", None)
            # A high-confidence rejected prose span is a structural red flag,
            # not an independently established ground-truth label.
            if (field in {"employer", "role"} and confidence is not None
                    and confidence >= 0.8 and (
                        len(candidate.split()) >= 8 or re.search(
                            r"\b(?:you|your|we|our|by|please|following|at any time|interest in)\b",
                            candidate, re.IGNORECASE,
                        )
                    )):
                sentence_failures[field] += 1
    by_identity: dict[tuple[str, str], set[str]] = defaultdict(set)
    for application in applications:
        if application.role:
            by_identity[
                (canonical_company(application.company).casefold(), normalized_role(application.role))
            ].add(application.application_id)
    roles_by_application: dict[str, list[str]] = defaultdict(list)
    terminal_by_application: dict[str, set[str]] = defaultdict(set)
    for row in event_rows:
        if not row["application_id"]:
            continue
        event = events[row["message_id"]]
        if event.role:
            roles_by_application[row["application_id"]].append(event.role)
        status = EVENT_STATUS.get(event.event_type)
        if status in TERMINAL_STATUSES:
            terminal_by_application[row["application_id"]].add(status.value)
    incompatible = sum(
        any(_role_relation(left, right) == "conflict"
            for index, left in enumerate(roles) for right in roles[index + 1:])
        for roles in roles_by_application.values()
    )
    return {
        "database": str(database.resolve()),
        "database_mutated": False,
        "counts": {
            "messages": len(message_rows),
            "classifications": dict(sorted(classifications.items())),
            "events": len(event_rows),
            "applications": len(applications),
            "reviews": review_count,
        },
        "null_fields": {
            "event_employer": rate(sum(event.employer is None for event in events.values()), len(events),
                                   "Events with no employer / all persisted events."),
            "event_role": rate(sum(event.role is None for event in events.values()), len(events),
                               "Events with no role / all persisted events."),
            "application_role": rate(sum(app.role is None for app in applications), len(applications),
                                     "Applications with no role / all projected applications."),
            "application_employer": rate(sum(not app.company for app in applications), len(applications),
                                         "Applications with no company / all projected applications."),
        },
        "validator_failures": {
            "explicit_rejected_candidates": dict(explicit_failures),
            "posthoc_invalid_persisted_fields": dict(field_failures),
            "posthoc_denominator": len(events),
            "high_confidence_sentence_like_invalid": dict(sentence_failures),
            "interpretation": "Post-hoc validation of old persisted fields is an inference, "
            "not evidence that the old extractor explicitly rejected a candidate.",
        },
        "structural_conflicts": {
            "distinct_terminal_outcomes_in_one_application": sum(
                len(statuses) > 1 for statuses in terminal_by_application.values()
            ),
            "same_normalized_employer_role_split_across_ids": sum(
                len(ids) > 1 for ids in by_identity.values()
            ),
            "incompatible_roles_in_one_application": incompatible,
        },
        "confidence_distributions": {
            "relevance": confidence_bins(relevance),
            "event": confidence_bins(event_scores),
            "employer": confidence_bins(employer_scores),
            "role": confidence_bins(role_scores),
            "match": confidence_bins([None] * len(event_rows)),
            "match_note": "Match source/score is transient, exported in rebuild events.jsonl; "
            "old and new persisted SQLite audits do not retain per-event match scores.",
        },
    }
