"""Durable email audit, conservative entity resolution, and chronological replay.

Every ingestion is a SQLite transaction: immutable messages and one-event-per-ID
facts are inserted before applications and review items are rebuilt. SQLite's
writer lock serializes independent processes; a local lock also protects a shared
connection. No spreadsheet or network side effect belongs in this transaction.
"""

import json
import logging
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parseaddr
from pathlib import Path
from threading import RLock
from uuid import NAMESPACE_URL, uuid5

from lazy_email.llm.rules import validate_extracted_fields
from lazy_email.models.email import EmailMessage
from lazy_email.models.recruiting import (
    Application,
    ApplicationStatus,
    EmailType,
    EventType,
    ExtractionDecision,
    RecruitingEvent,
    canonical_company,
    normalized_role,
)

logger = logging.getLogger(__name__)

MIN_CONFIDENCE = 0.60
MIN_MATCH_CONFIDENCE = 0.75
MATCH_MARGIN = 0.12
SOLE_EMPLOYER_AUDIT_CONFIDENCE = 0.70
ROLE_MATCH_WINDOW = timedelta(days=180)
CYCLE_WINDOW = timedelta(days=270)
ASSESSMENT_WINDOW = timedelta(days=60)
IDENTIFIED_CYCLE_WINDOW = timedelta(days=366)
NEW_CYCLE_AFTER_TERMINAL = timedelta(days=30)
#: Messages about an application already in progress; they often omit its title.
STAGE_EVENTS = frozenset(
    {EventType.INTERVIEW_INVITED, EventType.INTERVIEW_SCHEDULED, EventType.INTERVIEW_COMPLETED,
     EventType.FINAL_ROUND_INVITED, EventType.FINAL_ROUND_COMPLETED, EventType.OFFER,
     EventType.OFFER_ACCEPTED, EventType.OFFER_DECLINED, EventType.WITHDRAWN,
     EventType.CANDIDATE_UPDATE}
)
SUBMISSION_EVENTS = frozenset(
    {EventType.APPLICATION_SUBMITTED, EventType.APPLICATION_RECEIVED}
)
TERMINAL_STATUSES = frozenset(
    {ApplicationStatus.ACCEPTED, ApplicationStatus.DECLINED, ApplicationStatus.REJECTED,
     ApplicationStatus.WITHDRAWN, ApplicationStatus.CLOSED}
)
EVENT_STATUS: dict[EventType, ApplicationStatus] = {
    EventType.APPLICATION_SUBMITTED: ApplicationStatus.SUBMITTED,
    EventType.APPLICATION_RECEIVED: ApplicationStatus.SUBMITTED,
    # Being under review, or asked to fill in a form, is not progress to a new stage.
    EventType.SCREENING: ApplicationStatus.SUBMITTED,
    EventType.QUESTIONNAIRE: ApplicationStatus.SUBMITTED,
    EventType.ASSESSMENT_INVITED: ApplicationStatus.ASSESSMENT,
    EventType.ASSESSMENT_COMPLETED: ApplicationStatus.ASSESSMENT,
    EventType.RECRUITER_SCREEN_INVITED: ApplicationStatus.RECRUITER_SCREEN,
    EventType.RECRUITER_SCREEN_SCHEDULED: ApplicationStatus.RECRUITER_SCREEN,
    EventType.INTERVIEW_INVITED: ApplicationStatus.INTERVIEW,
    EventType.INTERVIEW_SCHEDULED: ApplicationStatus.INTERVIEW,
    EventType.INTERVIEW_COMPLETED: ApplicationStatus.INTERVIEW,
    EventType.FINAL_ROUND_INVITED: ApplicationStatus.FINAL_ROUND,
    EventType.FINAL_ROUND_COMPLETED: ApplicationStatus.FINAL_ROUND,
    EventType.OFFER: ApplicationStatus.OFFER,
    EventType.OFFER_ACCEPTED: ApplicationStatus.ACCEPTED,
    EventType.OFFER_DECLINED: ApplicationStatus.DECLINED,
    EventType.REJECTED: ApplicationStatus.REJECTED,
    EventType.WITHDRAWN: ApplicationStatus.WITHDRAWN,
    EventType.APPLICATION_CLOSED: ApplicationStatus.CLOSED,
}
STATUS_RANK: dict[ApplicationStatus, int] = {
    ApplicationStatus.UNKNOWN: 0,
    ApplicationStatus.SUBMITTED: 1,
    ApplicationStatus.ASSESSMENT: 2,
    ApplicationStatus.RECRUITER_SCREEN: 3,
    ApplicationStatus.INTERVIEW: 4,
    ApplicationStatus.FINAL_ROUND: 5,
    ApplicationStatus.OFFER: 6,
}
_CYCLE_TOKENS = re.compile(r"\b(?:20\d{2}|spring|summer|fall|autumn|winter)\b")
#: Employers add or drop the country freely; it does not distinguish two jobs.
_COUNTRY_TOKENS = frozenset({"us", "usa"})
_GENERIC_ROLE_TOKENS = frozenset(
    {"intern", "internship", "recruiter", "general", "opportunities", "position",
     "role", "job", "program", "student"}
)


def _event_key(event: RecruitingEvent) -> tuple[datetime, str]:
    """Break equal timestamps by immutable Gmail ID, never insertion order."""
    return event.received_at, event.message_id


def _key(value: str | None) -> str:
    """Compare identifiers without inventing aliases or discarding punctuation."""
    return " ".join((value or "").casefold().split())


def _company_key(value: str | None) -> str:
    """Use the shared alias registry for case-insensitive employer identity."""
    return canonical_company(value or "").casefold()


def _same_words(first: set[str], second: set[str]) -> bool:
    """Treat a one-letter slip in a long word ("Fransisco") as the same word."""
    left, right = sorted(first - second), sorted(second - first)
    return len(left) == len(right) and all(
        len(a) == len(b) >= 8 and sum(x != y for x, y in zip(a, b, strict=True)) == 1
        for a, b in zip(left, right, strict=True)
    )


def _role_relation(left: str | None, right: str | None) -> str:
    """Return exact/compatible/unknown/conflict without collapsing role tracks.

    Token-order variants and a missing year/season are compatible. Explicitly
    different years, seasons, levels, locations or specialist tracks never are.
    Deliberately avoid unrestricted fuzzy string matching of long job titles.
    """
    if not left or not right:
        return "unknown"
    first, second = normalized_role(left), normalized_role(right)
    if first == second:
        return "exact"
    first_cycles, second_cycles = set(_CYCLE_TOKENS.findall(first)), set(
        _CYCLE_TOKENS.findall(second)
    )
    for pattern in (r"20\d{2}", r"spring|summer|fall|autumn|winter"):
        first_parts = {token for token in first_cycles if re.fullmatch(pattern, token)}
        second_parts = {token for token in second_cycles if re.fullmatch(pattern, token)}
        # "2026/2027" overlaps "2027"; only disjoint cycles contradict each other.
        if first_parts and second_parts and not first_parts & second_parts:
            return "conflict"
    first_base = set(_CYCLE_TOKENS.sub("", first).split()) - _COUNTRY_TOKENS
    second_base = set(_CYCLE_TOKENS.sub("", second).split()) - _COUNTRY_TOKENS
    # "2027 Summer Internship" names no job, so it can neither match nor contradict one.
    if not first_base - _GENERIC_ROLE_TOKENS or not second_base - _GENERIC_ROLE_TOKENS:
        return "unknown"
    # A refinement (missing cycle, reordered tokens, location qualifier) is
    # compatible; keyless submission receipts with a merely compatible title
    # are kept apart by _match so a variant title seeds its own application.
    if first_base and second_base and (first_base <= second_base
                                       or second_base <= first_base):
        return "compatible"
    return "compatible" if _same_words(first_base, second_base) else "conflict"


def _has_identity(event: RecruitingEvent) -> bool:
    """Require a specific role or explicit identifier, not an employer alone."""
    role_tokens = set(_CYCLE_TOKENS.sub("", normalized_role(event.role or "")).split())
    return bool(event.requisition_id or event.ats_application_id
                or role_tokens - _GENERIC_ROLE_TOKENS)


def _received_at(email: EmailMessage) -> datetime:
    """Use Gmail internalDate; date_sent is solely the legacy-fixture fallback."""
    timestamp = email.received_at or email.date_sent
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return timestamp.astimezone(timezone.utc)


@dataclass
class _Group:
    """An in-memory candidate assembled from compatible, evidenced identities."""

    company: str
    events: list[RecruitingEvent] = field(default_factory=list)
    match_confidences: list[float] = field(default_factory=list)

    @property
    def application_id(self) -> str:
        """Derive a reproducible ID from the earliest associated source message."""
        first = min(self.events, key=_event_key)
        return "APP-" + uuid5(NAMESPACE_URL, "lazy-email:application:" + first.message_id).hex

    def identity(self, attribute: str) -> str | None:
        """Choose an evidenced value, preferring the most complete known role."""
        sources = sorted(self.events, key=_event_key)
        values: list[str] = [getattr(event, attribute) for event in sources
                            if getattr(event, attribute)]
        if attribute == "role" and values:
            def specificity(value: str) -> tuple[int, int]:
                tokens = normalized_role(value).split()
                named = set(_CYCLE_TOKENS.sub("", " ".join(tokens)).split())
                return len(named - _GENERIC_ROLE_TOKENS), len(tokens)

            return max(values, key=specificity)
        return values[0] if values else None

    def has_thread(self, thread_id: str | None) -> bool:
        """A shared thread is evidence only after other identities are checked."""
        return bool(thread_id and any(event.thread_id == thread_id for event in self.events))


@dataclass
class _Review:
    """A review references groups until their final deterministic IDs are known."""

    reason: str
    candidates: list[_Group] = field(default_factory=list)


class ApplicationStore:
    """Persist source facts and rebuild deterministic application projections.

    A valid email is processed exactly once, including exclusions and abstentions.
    Re-ingestion returns its current association; changed received_at or thread
    metadata raises instead of overwriting history. Original email and extraction
    JSON remain in ``messages`` for audit; ``events`` includes unassigned/reviewed
    observations as well as accepted ones. Public readers return detached models.

    Identity-rich observations are matched chronologically before sparse replies,
    allowing a later confirmation to supply earlier thread context. Every group's
    state is then reduced in true chronological order. IDs are independent of
    input order for the same history; adding an earlier source can change an ID.
    """

    def __init__(self, path: Path | str) -> None:
        """Open an isolated memory store or durable SQLite file with writer locking."""
        database = str(path)
        if database != ":memory:":
            database_path = Path(database).expanduser()
            database_path.parent.mkdir(parents=True, exist_ok=True)
            database = str(database_path)
        self._lock = RLock()
        self._connection = sqlite3.connect(
            database, timeout=30.0, isolation_level=None, check_same_thread=False
        )
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._connection.execute("PRAGMA busy_timeout = 30000")
        if database != ":memory:":
            self._connection.execute("PRAGMA journal_mode = WAL")
        # Rebuilt in memory from source facts; never persisted as a second audit truth.
        self._match_audit: dict[str, dict[str, str | float | None]] = {}
        self._connection.execute("PRAGMA synchronous = FULL")
        self._connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS messages (
                message_id TEXT PRIMARY KEY,
                received_at TEXT NOT NULL,
                thread_id TEXT,
                email_json TEXT NOT NULL,
                decision_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS applications (
                application_id TEXT PRIMARY KEY,
                application_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS events (
                message_id TEXT PRIMARY KEY REFERENCES messages(message_id),
                received_at TEXT NOT NULL,
                thread_id TEXT,
                event_json TEXT NOT NULL,
                application_id TEXT REFERENCES applications(application_id)
            );
            CREATE TABLE IF NOT EXISTS reviews (
                message_id TEXT PRIMARY KEY REFERENCES messages(message_id),
                reason TEXT NOT NULL,
                candidate_application_ids_json TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS events_chronology ON events(received_at, message_id);
            CREATE INDEX IF NOT EXISTS events_thread ON events(thread_id);
            CREATE TRIGGER IF NOT EXISTS immutable_message_metadata
            BEFORE UPDATE OF message_id, received_at, thread_id ON messages
            BEGIN
                SELECT RAISE(ABORT, 'Gmail message identity is immutable');
            END;
            CREATE TRIGGER IF NOT EXISTS immutable_event_metadata
            BEFORE UPDATE OF message_id, received_at, thread_id, event_json ON events
            BEGIN
                SELECT RAISE(ABORT, 'Recruiting event metadata is immutable');
            END;
            """
        )

    def close(self) -> None:
        """Release this store's connection; persisted observations remain durable."""
        with self._lock:
            self._connection.close()

    def reset(self) -> None:
        """Delete every stored message, event, review, and application projection.

        Clears all audit state atomically so a later run re-ingests from scratch;
        the schema itself is preserved. Callers must accept that the next
        projection sync legitimately rewrites (or clears) the sheet.
        """
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                self._connection.execute("DELETE FROM events")
                self._connection.execute("DELETE FROM reviews")
                self._connection.execute("DELETE FROM applications")
                self._connection.execute("DELETE FROM messages")
            except Exception:
                self._connection.execute("ROLLBACK")
                raise
            self._connection.execute("COMMIT")
            self._match_audit = {}

    def is_processed(self, message_id: str) -> bool:
        """Include reviewed and excluded messages in the idempotency boundary."""
        with self._lock:
            return self._connection.execute(
                "SELECT 1 FROM messages WHERE message_id = ?", (message_id,)
            ).fetchone() is not None

    def applications(self) -> list[Application]:
        """Return one detached, validated projection per resolved application."""
        with self._lock:
            rows = self._connection.execute(
                "SELECT application_json FROM applications ORDER BY application_id"
            ).fetchall()
        applications = [Application.model_validate_json(row[0]) for row in rows]
        return sorted(applications, key=lambda app: (app.date_applied or app.last_updated,
                                                     app.application_id))

    def events(self) -> list[RecruitingEvent]:
        """Return complete extracted history, including unassigned reviewed events."""
        with self._lock:
            rows = self._connection.execute(
                "SELECT event_json FROM events ORDER BY received_at, message_id"
            ).fetchall()
        return [RecruitingEvent.model_validate_json(row[0]) for row in rows]

    def reviews(self) -> list[dict[str, object]]:
        """Return current abstentions/conflicts with evidence and candidate IDs."""
        with self._lock:
            rows = self._connection.execute(
                """SELECT r.*, m.received_at, m.decision_json, e.event_json
                   FROM reviews r JOIN messages m USING(message_id)
                   LEFT JOIN events e USING(message_id)
                   ORDER BY m.received_at, m.message_id"""
            ).fetchall()
        return [
            {"message_id": row["message_id"], "received_at": row["received_at"],
             "reason": row["reason"], "review_required": True,
             "candidate_application_ids": json.loads(row["candidate_application_ids_json"]),
             "classification": json.loads(row["decision_json"])["classification"],
             "event": json.loads(row["event_json"]) if row["event_json"] else None}
            for row in rows
        ]

    def match_audit(self) -> dict[str, dict[str, str | float | None]]:
        """Return detached per-event match evidence from the last in-process rebuild.

        A reopened database has no transient scores until another ingest replays it.
        Unassigned events have null application_id, source, and score.
        """
        with self._lock:
            return {message_id: entry.copy() for message_id, entry in self._match_audit.items()}

    def context(self, thread_id: str | None) -> list[RecruitingEvent]:
        """Expose accepted same-thread facts, never another employer's guess."""
        if not thread_id:
            return []
        with self._lock:
            rows = self._connection.execute(
                """SELECT event_json FROM events WHERE thread_id = ?
                   AND application_id IS NOT NULL ORDER BY received_at, message_id""",
                (thread_id,),
            ).fetchall()
        return [RecruitingEvent.model_validate_json(row[0]) for row in rows]

    def ingest(self, email: EmailMessage, decision: ExtractionDecision) -> str | None:
        """Atomically audit an email and replay state; never update old source facts.

        Metadata inconsistencies raise ``ValueError`` and roll back completely.
        A duplicate's newly suggested classification is intentionally ignored,
        preserving the original audit rather than silently reinterpreting history.
        """
        timestamp = _received_at(email).isoformat(timespec="microseconds")
        if not email.message_id or decision.classification.message_id != email.message_id:
            raise ValueError("Classification message_id does not match source email")
        decision = validate_extracted_fields(email, decision)
        event = self._validate_event(email, decision)
        if event is None and "SENT" in email.labels:
            # Personal correspondence is read once and never kept.
            email = email.model_copy(update={"subject": "", "content": "", "recipient": ""})
        with self._lock:
            previous_audit = self._match_audit
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                previous = self._connection.execute(
                    "SELECT received_at, thread_id FROM messages WHERE message_id = ?",
                    (email.message_id,),
                ).fetchone()
                if previous is not None:
                    if previous["received_at"] != timestamp:
                        raise ValueError("A message_id cannot have multiple received_at timestamps")
                    if previous["thread_id"] != email.thread_id:
                        raise ValueError("A message_id cannot change its Gmail thread_id")
                    result = self._association(email.message_id)
                else:
                    self._connection.execute(
                        "INSERT INTO messages VALUES (?, ?, ?, ?, ?)",
                        (email.message_id, timestamp, email.thread_id, email.model_dump_json(),
                         decision.model_dump_json()),
                    )
                    if event is not None:
                        self._connection.execute(
                            "INSERT INTO events VALUES (?, ?, ?, ?, NULL)",
                            (event.message_id, timestamp, event.thread_id, event.model_dump_json()),
                        )
                    self._rebuild()
                    result = self._association(email.message_id)
                self._connection.execute("COMMIT")
                return result
            except BaseException:
                self._connection.execute("ROLLBACK")
                self._match_audit = previous_audit
                raise

    def _association(self, message_id: str) -> str | None:
        """Look up one event's current association inside the caller's transaction."""
        row = self._connection.execute(
            "SELECT application_id FROM events WHERE message_id = ?", (message_id,)
        ).fetchone()
        return None if row is None else row[0]

    @staticmethod
    def _validate_event(
        email: EmailMessage, decision: ExtractionDecision
    ) -> RecruitingEvent | None:
        """Bind extraction to actual email identity, not model-generated metadata."""
        if not email.message_id or decision.classification.message_id != email.message_id:
            raise ValueError("Classification message_id does not match source email")
        event = decision.event
        if event is None:
            return None
        if decision.classification.email_type != EmailType.APPLICATION_EVENT:
            raise ValueError("A non-application classification cannot contain a recruiting event")
        if event.message_id != email.message_id or event.received_at != _received_at(email):
            raise ValueError("Recruiting event message_id/received_at does not match source email")
        if event.thread_id is not None and event.thread_id != email.thread_id:
            raise ValueError("Recruiting event thread_id does not match source email")
        if event.raw_subject and event.raw_subject != email.subject:
            raise ValueError("Recruiting event subject does not match source email")
        if event.email_link and event.email_link != email.email_link:
            raise ValueError("Recruiting event email_link does not match source email")
        _, address = parseaddr(email.sender)
        if event.sender_email and address and _key(event.sender_email) != _key(address):
            raise ValueError("Recruiting event sender_email does not match source email")
        domain = address.rpartition("@")[2].casefold() if "@" in address else None
        if event.sender_domain and domain and _key(event.sender_domain) != domain:
            raise ValueError("Recruiting event sender_domain does not match source email")
        return event.model_copy(update={
            "thread_id": email.thread_id,
            "employer": canonical_company(event.employer or "") or None,
            "raw_company": event.raw_company or event.employer,
            "role": event.role if event.role_confidence >= MIN_CONFIDENCE else None,
            "raw_subject": email.subject,
            "email_link": email.email_link,
        })

    def _rebuild(self) -> None:
        """Recompute all associations from immutable facts, independent of arrival."""
        rows = self._connection.execute(
            """SELECT m.message_id, m.decision_json, e.event_json FROM messages m
               LEFT JOIN events e USING(message_id) ORDER BY m.received_at, m.message_id"""
        ).fetchall()
        audit: dict[str, dict[str, str | float | None]] = {
            row["message_id"]: {"application_id": None, "source": None, "score": None}
            for row in rows if row["event_json"] is not None
        }
        matched: dict[str, tuple[_Group, str, float]] = {}
        pending: list[RecruitingEvent] = []
        accepted: list[RecruitingEvent] = []
        reviews: dict[str, _Review] = {}
        classifications: dict[str, float] = {}
        for row in rows:
            decision = ExtractionDecision.model_validate_json(row["decision_json"])
            classification = decision.classification
            classifications[row["message_id"]] = classification.confidence
            if decision.review_reason:
                reviews[row["message_id"]] = _Review(decision.review_reason)
                continue
            if classification.email_type != EmailType.APPLICATION_EVENT:
                if classification.email_type == EmailType.UNKNOWN:
                    reviews[row["message_id"]] = _Review("Uncertain email relevance")
                continue
            event = RecruitingEvent.model_validate_json(row["event_json"]) \
                if row["event_json"] else None
            if classification.confidence < MIN_CONFIDENCE:
                reviews[row["message_id"]] = _Review("Low application relevance confidence")
            elif event is None:
                reviews[row["message_id"]] = _Review("Application email has no reliable event")
            elif event.event_confidence < MIN_CONFIDENCE:
                reviews[event.message_id] = _Review("Low recruiting event confidence")
            elif event.employer and event.employer_confidence < MIN_CONFIDENCE:
                reviews[event.message_id] = _Review("Low employer confidence")
            elif event.employer and _has_identity(event):
                accepted.append(event)
            else:
                pending.append(event)

        groups: list[_Group] = []
        by_company: dict[str, list[_Group]] = {}
        for event in accepted:
            self._assign(event, groups, by_company, reviews, matched, allow_create=True)
        # Sparse concrete stages can establish an unknown-role application, but
        # cannot merge on employer alone or invent an employer from thin air.
        for event in sorted(pending, key=lambda source: source.employer is None):
            if not event.employer:
                candidates = [group for group in groups if group.has_thread(event.thread_id)]
                companies = {_company_key(group.company) for group in candidates}
                if len(companies) != 1:
                    reviews[event.message_id] = _Review(
                        "Missing employer without unique thread context", candidates
                    )
                    continue
                event = event.model_copy(update={
                    "employer": candidates[0].company,
                    "employer_confidence": min(
                        source.employer_confidence
                        for group in candidates for source in group.events if source.employer
                    ),
                })
                self._assign(event, groups, by_company, reviews, matched,
                             allow_create=False, source_override="thread")
            else:
                self._assign(event, groups, by_company, reviews, matched, allow_create=True)

        self._connection.execute("UPDATE events SET application_id = NULL")
        self._connection.execute("DELETE FROM applications")
        self._connection.execute("DELETE FROM reviews")
        for group in groups:
            application = self._project(group, classifications, reviews)
            self._connection.execute(
                "INSERT INTO applications VALUES (?, ?)",
                (application.application_id, application.model_dump_json()),
            )
            self._connection.executemany(
                "UPDATE events SET application_id = ? WHERE message_id = ?",
                [(application.application_id, event.message_id) for event in group.events],
            )
        self._connection.executemany(
            "INSERT INTO reviews VALUES (?, ?, ?)",
            [(message_id, review.reason,
              json.dumps(sorted({group.application_id for group in review.candidates})))
             for message_id, review in sorted(reviews.items())],
        )
        for message_id, (group, source, score) in matched.items():
            audit[message_id] = {
                "application_id": group.application_id, "source": source, "score": score,
            }
        self._match_audit = audit

    @classmethod
    def _assign(
        cls, event: RecruitingEvent, groups: list[_Group],
        by_company: dict[str, list[_Group]], reviews: dict[str, _Review],
        matched: dict[str, tuple[_Group, str, float]], *, allow_create: bool,
        source_override: str | None = None,
    ) -> None:
        """Associate a unique strong match, seed a supported identity, or abstain."""
        candidates = by_company.get(_company_key(event.employer), [])
        scored: list[tuple[float, _Group, str]] = []
        plausible: list[_Group] = []
        conflicts: list[_Group] = []
        for group in candidates:
            score, conflict, source = cls._match(event, group)
            if conflict:
                conflicts.append(group)
            elif score > 0:
                plausible.append(group)
            if score >= MIN_MATCH_CONFIDENCE and source is not None:
                scored.append((score, group, source))
        scored.sort(key=lambda item: (-item[0], item[1].application_id))
        if conflicts:
            reviews[event.message_id] = _Review("Conflicting application identity evidence", conflicts)
            return
        if scored:
            exact = [entry for entry in scored
                     if _role_relation(event.role, entry[1].identity("role")) == "exact"]
            if len(exact) == 1 and exact[0][0] == scored[0][0]:
                scored = exact
            if len(scored) > 1 and scored[0][0] - scored[1][0] < MATCH_MARGIN:
                furthest = cls._furthest_along([group for _, group, _ in scored], event)
                if furthest is not None:
                    cls._join(event, furthest, "furthest_stage", matched)
                    return
                reviews[event.message_id] = _Review(
                    "Ambiguous application match", [group for _, group, _ in scored]
                )
                return
            score, group, source = scored[0]
            group.events.append(event)
            group.match_confidences.append(score)
            matched[event.message_id] = (group, source_override or source, score)
            logger.debug("[MATCH] message=%s application=%s source=%s confidence=%.2f",
                         event.message_id, group.application_id, source_override or source, score)
            return
        sole_candidate = bool(candidates) and len(candidates) == len(plausible) == 1
        furthest = cls._furthest_along(plausible, event)
        if furthest is not None and (event.employer and (
            not _has_identity(event) or event.event_type in STAGE_EVENTS
        )):
            cls._join(event, furthest, "furthest_stage", matched)
            return
        if event.event_type is EventType.CANDIDATE_UPDATE and sole_candidate:
            cls._join(event, plausible[0], "sole_employer", matched)
            return
        if not allow_create or (event.event_type in {
            EventType.FOLLOW_UP, EventType.OTHER_APPLICATION_EVENT, EventType.CANDIDATE_UPDATE,
        } and not (sole_candidate and not _has_identity(event))):
            reviews[event.message_id] = _Review("No sufficiently evidenced application match", candidates)
            return
        untitled_receipt = (not _has_identity(event)
                            and event.event_type in SUBMISSION_EVENTS)
        if untitled_receipt:
            home = cls._receipt_home(event, candidates)
            if home is not None:
                cls._join(event, home, "untitled_receipt", matched)
                return
        if not _has_identity(event) and event.event_type in {
            EventType.ASSESSMENT_INVITED, EventType.ASSESSMENT_COMPLETED,
        }:
            still_open = cls._open_at(event, candidates, ASSESSMENT_WINDOW)
            if still_open:
                # Assessments follow promptly, so the latest activity is what they test for.
                cls._join(event, min(still_open, key=lambda entry: entry[0])[1],
                          "latest_activity", matched)
                return
        if not _has_identity(event) and candidates and not untitled_receipt:
            # A status without a role or identifier can join a sole employer
            # only when the normal matcher finds no conflict or cycle gap.
            # A new submission or a second application needs more evidence.
            # The score is an audit label only: it never passes the scored
            # gate, which this branch reaches only when that gate is empty.
            if (sole_candidate
                    and min(source.received_at for source in plausible[0].events)
                    <= event.received_at):
                cls._join(event, plausible[0], "sole_employer", matched)
                return
            if event.event_type in {EventType.REJECTED, EventType.APPLICATION_CLOSED}:
                undecided = cls._open_at(event, candidates, ROLE_MATCH_WINDOW)
                if len(undecided) == 1:
                    cls._join(event, undecided[0][1], "sole_open_application", matched)
                    return
            reviews[event.message_id] = _Review("Employer alone cannot identify an application", candidates)
            return
        compatible = [group for group in candidates
                      if _role_relation(event.role, group.identity("role")) in {"exact", "compatible"}
                      and not cls._distinct_identifiers(event, group)
                      and not (event.location and group.identity("location")
                               and _key(event.location) != _key(group.identity("location")))]
        if compatible and event.event_type not in SUBMISSION_EVENTS:
            reviews[event.message_id] = _Review("Possible prior hiring cycle; identity is uncertain", compatible)
            return
        group = _Group(company=event.employer or "", events=[event], match_confidences=[1.0])
        matched[event.message_id] = (group, "seed", 1.0)
        groups.append(group)
        by_company.setdefault(_company_key(group.company), []).append(group)
        logger.debug("[MATCH] created application=%s message=%s", group.application_id, event.message_id)

    @classmethod
    def _receipt_home(cls, event: RecruitingEvent, groups: list[_Group]) -> _Group | None:
        """Choose the application a receipt that names no job most likely confirms.

        Titled mail is grouped first, so what is known about the employer decides:
        a receipt starts the next application that lacks one, and otherwise repeats
        an application still open at that time. Untitled applications come first
        because nothing contradicts them. With neither, the receipt is a new one.
        """
        when = event.received_at
        unstarted = [
            (min(source.received_at for source in group.events), group) for group in groups
            if not any(source.event_type in SUBMISSION_EVENTS for source in group.events)
        ]
        unstarted = [(first, group) for first, group in unstarted
                     if timedelta(0) <= first - when <= ROLE_MATCH_WINDOW]
        if unstarted:
            return min(unstarted, key=lambda entry: entry[0])[1]
        still_open = cls._open_at(event, groups, ROLE_MATCH_WINDOW)
        if still_open:
            return min(still_open, key=lambda entry: (entry[1].identity("role") is not None,
                                                      entry[0]))[1]
        return None

    @classmethod
    def _open_at(cls, event: RecruitingEvent, groups: list[_Group],
                 window: timedelta) -> list[tuple[timedelta, _Group]]:
        """List applications undecided when an event arrived, with their idle time."""
        result: list[tuple[timedelta, _Group]] = []
        for group in groups:
            earlier = [source for source in sorted(group.events, key=_event_key)
                       if source.received_at <= event.received_at]
            status = ApplicationStatus.UNKNOWN
            for source in earlier:
                status = cls._next_status(status, source)
            if earlier and status not in TERMINAL_STATUSES:
                idle = event.received_at - earlier[-1].received_at
                if idle <= window:
                    result.append((idle, group))
        return result

    @staticmethod
    def _join(event: RecruitingEvent, group: _Group, source: str,
              matched: dict[str, tuple[_Group, str, float]]) -> None:
        """Attach an event on circumstantial evidence, at the audit-only confidence."""
        group.events.append(event)
        group.match_confidences.append(SOLE_EMPLOYER_AUDIT_CONFIDENCE)
        matched[event.message_id] = (group, source, SOLE_EMPLOYER_AUDIT_CONFIDENCE)
        logger.debug("[MATCH] message=%s application=%s source=%s",
                     event.message_id, group.application_id, source)

    @staticmethod
    def _next_status(status: ApplicationStatus, event: RecruitingEvent) -> ApplicationStatus:
        """Advance a status by one event; reminders never move it backwards."""
        incoming = EVENT_STATUS.get(event.event_type, ApplicationStatus.UNKNOWN)
        if status in TERMINAL_STATUSES:
            # An employer that still extends an offer has reopened the application.
            reopened = incoming is ApplicationStatus.OFFER and status not in {
                ApplicationStatus.ACCEPTED, ApplicationStatus.DECLINED,
            }
            return incoming if reopened else status
        if incoming in TERMINAL_STATUSES or STATUS_RANK[incoming] > STATUS_RANK[status]:
            return incoming
        return status

    @classmethod
    def _furthest_along(cls, groups: list[_Group], event: RecruitingEvent) -> _Group | None:
        """Pick the one open application an interview or offer message can be about.

        Such messages often omit the exact title. They concern an application that
        has already progressed, so a unique leader past submission identifies it;
        a tie stays ambiguous.
        """
        if event.event_type not in STAGE_EVENTS:
            return None
        ranked: list[tuple[int, _Group]] = []
        for group in groups:
            status = ApplicationStatus.UNKNOWN
            for source in sorted(group.events, key=_event_key):
                if source.received_at <= event.received_at:
                    status = cls._next_status(status, source)
            if status not in TERMINAL_STATUSES:
                ranked.append((STATUS_RANK[status], group))
        best = max((rank for rank, _ in ranked), default=0)
        leaders = [group for rank, group in ranked if rank == best]
        submitted = STATUS_RANK[ApplicationStatus.SUBMITTED]
        return leaders[0] if best > submitted and len(leaders) == 1 else None

    @staticmethod
    def _distinct_identifiers(event: RecruitingEvent, group: _Group) -> bool:
        """Explicitly different requisitions or application IDs imply separation."""
        return any(getattr(event, attribute) and group.identity(attribute)
                   and _key(getattr(event, attribute)) != _key(group.identity(attribute))
                   for attribute in ("requisition_id", "ats_application_id"))

    @classmethod
    def _match(
        cls, event: RecruitingEvent, group: _Group
    ) -> tuple[float, bool, str | None]:
        """Score employer/role/ID/thread/time evidence after hard conflict checks.

        Employer contributes .20 but can never reach the .75 threshold alone.
        Exact role and thread contribute .58 each, compatible role .52, exact
        requisition .65 and ATS application ID .70; proximity contributes .05.
        Distinct IDs, explicit role tracks/years and locations prevent merging.
        """
        req = bool(event.requisition_id and
                   _key(event.requisition_id) == _key(group.identity("requisition_id")))
        ats = bool(event.ats_application_id and
                   _key(event.ats_application_id) == _key(group.identity("ats_application_id")))
        thread = group.has_thread(event.thread_id)
        distinct_ids = cls._distinct_identifiers(event, group)
        relations = [_role_relation(event.role, source.role) for source in group.events
                     if source.role]
        relation = ("conflict" if "conflict" in relations else
                    "exact" if "exact" in relations else
                    "compatible" if "compatible" in relations else "unknown")
        location_conflict = bool(event.location and group.identity("location") and
                                 _key(event.location) != _key(group.identity("location")))
        if distinct_ids:
            # A globally explicit application ID cannot refer to two requisitions.
            return 0.0, ats, None
        if relation == "conflict" or location_conflict:
            return 0.0, req or ats, None
        timestamps = [source.received_at for source in group.events]
        distance = min(abs(event.received_at - timestamp) for timestamp in timestamps)
        span = max(*timestamps, event.received_at) - min(*timestamps, event.received_at)
        if not ats and span > (IDENTIFIED_CYCLE_WINDOW if req or thread else CYCLE_WINDOW):
            return 0.0, False, None
        if not (req or ats or thread) and distance > ROLE_MATCH_WINDOW:
            return 0.0, False, None
        # A fresh receipt naming a variant title is evidence of a new application
        # unless a job key ties it to the earlier one, even in a shared thread:
        # Gmail threads identical receipts for different jobs together.
        if event.event_type in SUBMISSION_EVENTS and not (req or ats) and relation == "compatible":
            return 0.0, False, None
        if event.event_type in SUBMISSION_EVENTS and not (req or ats or thread):
            terminal_dates = [source.received_at for source in group.events
                              if EVENT_STATUS.get(source.event_type) in TERMINAL_STATUSES
                              and source.received_at < event.received_at]
            if terminal_dates and event.received_at - max(terminal_dates) > NEW_CYCLE_AFTER_TERMINAL:
                return 0.0, False, None
        score = 0.20 + 0.65 * req + 0.70 * ats + 0.58 * thread
        role_match = relation in {"exact", "compatible"} and _has_identity(event)
        if role_match:
            score += 0.58 if relation == "exact" else 0.52
        if distance <= ROLE_MATCH_WINDOW:
            score += 0.05
        source = ("exact_ats_application_id" if ats else "exact_requisition_id" if req
                  else "role" if role_match else "thread" if thread else None)
        return min(score, 0.99), False, source

    @staticmethod
    def _project(
        group: _Group, classifications: dict[str, float], reviews: dict[str, _Review]
    ) -> Application:
        """Reduce chronology without letting reminders overwrite progress or dates."""
        events = sorted(group.events, key=_event_key)
        status = ApplicationStatus.UNKNOWN
        applied: datetime | None = None
        status_message_id: str | None = None
        for event in events:
            if event.event_type in SUBMISSION_EVENTS and applied is None:
                applied = event.received_at
            incoming = EVENT_STATUS.get(event.event_type, ApplicationStatus.UNKNOWN)
            advanced = ApplicationStore._next_status(status, event)
            if (status in TERMINAL_STATUSES and incoming in TERMINAL_STATUSES
                    and incoming != status):
                reviews[event.message_id] = _Review("Conflicting terminal application outcomes", [group])
            if advanced != status:
                logger.debug("[STATE] application=%s %s -> %s", group.application_id, status.value, advanced.value)
                status = advanced
                status_message_id = event.message_id
        confidence = min(
            min(classifications[event.message_id], event.employer_confidence, event.event_confidence)
            for event in events
        )
        confidence = min(confidence, *group.match_confidences)
        return Application(
            application_id=group.application_id,
            company=group.company,
            role=group.identity("role"),
            requisition_id=group.identity("requisition_id"),
            ats_application_id=group.identity("ats_application_id"),
            location=group.identity("location"),
            date_applied=applied,
            current_status=status,
            last_updated=events[-1].received_at,
            latest_event=events[-1].event_type,
            source_message_ids=[event.message_id for event in events],
            status_message_id=status_message_id,
            confidence=confidence,
            review_required=any(event.message_id in reviews for event in events),
        )
