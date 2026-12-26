"""Behavioral recruiting contracts using explicitly synthetic, non-user email data."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import ollama
import pytest
from pydantic import ValidationError

from lazy_email.evaluation.__main__ import main as evaluation_main
from lazy_email.evaluation.benchmark import benchmark_report
from lazy_email.evaluation.comparison import compare_trackers
from lazy_email.evaluation.dataset import Dataset, DatasetRecord, TruthLabels, load_dataset
from lazy_email.evaluation.runner import PipelineRun, run_pipeline, write_rebuild_outputs
from lazy_email.llm.extractor import JobApplicationExtractor
from lazy_email.models.email import EmailMessage
from lazy_email.models.recruiting import (
    ApplicationStatus,
    EmailClassification,
    EmailType,
    EventType,
    ExtractionDecision,
    RecruitingEvent,
    canonical_company,
    normalized_role,
)
from lazy_email.state.applications import ApplicationStore

FIXTURE = Path(__file__).parent / "fixtures" / "recruiting_synthetic.json"
# The fixture is intentionally untracked (private corpus-derived scenarios);
# skip the whole module on machines where it is absent.
pytestmark = pytest.mark.skipif(
    not FIXTURE.exists(),
    reason="synthetic recruiting fixture not present on this machine (untracked by design)",
)
BASE_DATE = datetime(2026, 1, 1, 9, tzinfo=timezone.utc)


def _email(message_id: str, day: int = 0, *, thread: str | None = "thread-acme", **fields: Any) -> EmailMessage:
    """Create an independent immutable synthetic source identity."""
    return EmailMessage(
        message_id=message_id,
        date_sent=BASE_DATE + timedelta(days=day),
        received_at=BASE_DATE + timedelta(days=day),
        email_link=f"https://mail.google.com/mail/u/0/#inbox/{message_id}",
        thread_id=thread,
        subject=fields.pop("subject", "Acme | Software Engineer Intern application update"),
        content=fields.pop("content", "Employer: Acme\nRole: Software Engineer Intern"),
        sender=fields.pop("sender", "Acme Recruiting <recruiting@acme.example>"),
        **fields,
    )


def _decision(
    email: EmailMessage,
    event_type: EventType,
    *,
    company: str | None = "Acme",
    role: str | None = "Software Engineer Intern",
    requisition_id: str | None = None,
    ats_application_id: str | None = None,
    confidence: float = 0.99,
) -> ExtractionDecision:
    """Provide trusted extraction facts to isolate application-state behavior."""
    return ExtractionDecision(
        classification=EmailClassification(
            message_id=email.message_id, email_type=EmailType.APPLICATION_EVENT,
            confidence=0.99, reason="Explicit synthetic recruiting event",
        ),
        event=RecruitingEvent(
            message_id=email.message_id, thread_id=email.thread_id,
            employer=company, employer_confidence=confidence,
            role=role, role_confidence=0.99 if role else 0.0,
            requisition_id=requisition_id, ats_application_id=ats_application_id,
            event_type=event_type, event_confidence=0.99,
            received_at=email.received_at or email.date_sent,
            raw_subject=email.subject, email_link=email.email_link,
            evidence=["Explicit synthetic recruiting event"],
        ),
    )


@pytest.fixture
def store() -> Iterator[ApplicationStore]:
    """Give each test isolated durable semantics without production state writes."""
    state = ApplicationStore(":memory:")
    try:
        yield state
    finally:
        state.close()


@pytest.fixture(scope="module")
def synthetic_dataset() -> Dataset:
    """Load only the openly labeled synthetic acceptance corpus."""
    return load_dataset(FIXTURE, require_labels=True)


@pytest.fixture(scope="module")
def synthetic_run(synthetic_dataset: Dataset) -> PipelineRun:
    """Exercise the actual offline extractor and entity pipeline together."""
    state = ApplicationStore(":memory:")
    try:
        return run_pipeline(synthetic_dataset, JobApplicationExtractor(rules_only=True), state)
    finally:
        state.close()


def test_required_email_scenarios(synthetic_dataset: Dataset, synthetic_run: PipelineRun) -> None:
    """Confirmations, providers, Adobe title, assessment, rejection, and offer extract correctly."""
    for record in synthetic_dataset.records:
        truth = record.labels
        assert truth is not None
        prediction = synthetic_run.decisions[record.email.message_id]
        if not truth.is_application_event:
            assert prediction.event is None, record.email.message_id
            assert record.email.message_id not in synthetic_run.application_ids
            continue
        assert prediction.classification.email_type == EmailType.APPLICATION_EVENT, record.email.message_id
        assert prediction.event is not None, record.email.message_id
        assert prediction.event.employer == truth.true_company, record.email.message_id
        assert prediction.event.role == truth.true_role, record.email.message_id
        assert prediction.event.event_type == truth.true_event, record.email.message_id
    assert synthetic_run.decisions["synthetic-etched"].event.platform == "Ashby"
    assert synthetic_run.decisions["synthetic-blackstone"].event.platform == "pymetrics"


def test_labeled_entities_and_final_statuses(synthetic_dataset: Dataset, synthetic_run: PipelineRun) -> None:
    """Same-role updates coalesce while distinct Capital One and Google roles stay separate."""
    expected_groups: dict[str, set[str]] = {}
    for record in synthetic_dataset.records:
        truth = record.labels
        if truth is not None and truth.true_application_id:
            expected_groups.setdefault(truth.true_application_id, set()).add(record.email.message_id)
    actual_groups = {frozenset(application.source_message_ids) for application in synthetic_run.applications}
    assert actual_groups == {frozenset(group) for group in expected_groups.values()}
    applications = {application.application_id: application for application in synthetic_run.applications}
    for record in synthetic_dataset.records:
        truth = record.labels
        if truth is not None and truth.true_status:
            application = applications[synthetic_run.application_ids[record.email.message_id]]
            assert application.current_status == truth.true_status
    capital = applications[synthetic_run.application_ids["synthetic-capital-offer"]]
    assert capital.date_applied == datetime(2026, 1, 7, 9, tzinfo=timezone.utc)
    assert capital.last_updated == datetime(2026, 1, 10, 9, tzinfo=timezone.utc)
    assert applications[synthetic_run.application_ids["synthetic-l3harris"]].date_applied is None

def test_cross_thread_rejection_joins_role_while_seasons_stay_distinct(
    store: ApplicationStore,
) -> None:
    """Structured body titles connect a rejection, never two explicit hiring cycles."""
    emails = [
        _email("roblox-submit", 0, thread="roblox-submit", subject="Thank you for applying to Roblox",
               sender="Roblox Recruiting <recruiting@roblox.example>",
               content="We received your application for the [Summer 2027] Software Engineer Intern role."),
        _email("figma-winter", 1, thread="figma-winter",
               subject="Thank you for your application to Figma",
               content="We received your application for Software Engineer Intern (Winter 2027), "
                       "and we are delighted.", sender="Figma Recruiting <recruiting@figma.example>"),
        _email("roblox-rejected", 2, thread="roblox-decision",
               subject="[Update] Your Roblox Job Application",
               content="Thank you for applying to our [Summer 2027] Software Engineer Intern role. "
                       "We've made the difficult decision to not move forward with your candidacy.",
               sender="Roblox Recruiting <recruiting@roblox.example>"),
        _email("figma-winter-rejected", 3, thread="figma-winter-decision",
               subject="Update from Figma",
               content="We have decided not to move forward with your application for the "
                       "Software Engineer Intern (Winter 2027) role.",
               sender="Figma Recruiting <recruiting@figma.example>"),
        _email("figma-summer", 4, thread="figma-summer",
               subject="Thank you for your application to Figma",
               content="We received your application for Software Engineer Intern (Summer 2027), "
                       "and we are delighted.", sender="Figma Recruiting <recruiting@figma.example>"),
    ]
    extractor = JobApplicationExtractor(rules_only=True)
    for email in emails:
        store.ingest(email, extractor.extract_from_email(email))
    groups = {frozenset(app.source_message_ids): app for app in store.applications()}
    assert set(groups) == {
        frozenset({"roblox-submit", "roblox-rejected"}),
        frozenset({"figma-winter", "figma-winter-rejected"}),
        frozenset({"figma-summer"}),
    }
    assert groups[frozenset({"roblox-submit", "roblox-rejected"})].current_status == ApplicationStatus.REJECTED
    assert groups[frozenset({"figma-winter", "figma-winter-rejected"})].current_status == ApplicationStatus.REJECTED
    assert groups[frozenset({"figma-summer"})].current_status == ApplicationStatus.SUBMITTED

def test_unambiguous_outcomes_survive_distinct_message_templates() -> None:
    """Current recruiting actions beat prior stages, but hypothetical prose does not."""
    extractor = JobApplicationExtractor(rules_only=True)
    emails = {
        "rejection": _email(
            "alternate-rejection", subject="Your Acme application update",
            content="Employer: Acme\nRole: Software Engineer Intern\n"
                    "We reviewed your application and decided to move\n   forward with "
                    "candidates whose qualifications more closely align with this position.",
        ),
        "wrapped_rejection": _email(
            "wrapped-candidate", subject="Thank you for your interest in Acme",
            content="Employer: Acme\nWe reviewed your resume and have determined that "
                    "there is another candidate\n  that may be a better fit for this position.",
        ),
        "closed": _email(
            "alternate-closed", subject="Your Acme application update",
            content="Employer: Acme\nRole: Software Engineer Intern\n"
                    "Unfortunately, we are no longer hiring for this position.",
        ),
        "season_closed": _email(
            "specific-season-closed", subject="Your Acme application status",
            content="Employer: Acme\nOur intern recruiting season is now complete. "
                    "This email is only intended to address the status of your "
                    "application for REQ123 Software Engineer Intern.",
        ),
        "receipt": _email(
            "embedded-role-receipt", subject="Thank you for your interest",
            content="Employer: Acme\nWe want to confirm that your application for "
                    "the Software Engineer Intern role has been received.",
        ),
        "assessment": _email(
            "provider-completed", subject="Engineering Skills - Submission Confirmation",
            sender="Acme Talent Acquisition <support@hackerrankforwork.com>",
            content="Thanks for completing the Engineering Skills Test. "
                    "We've sent your submission to Acme.",
        ),
        "named_assessment": _email(
            "named-assessment", subject="Engineering Skills - Submission Confirmation",
            content="Thank you for your interest in Acme and for completing the "
                    "Engineering Skills assessment. We received your submission.",
        ),
        "hypothetical": _email(
            "hypothetical-rejection", subject="Acme application guide",
            content="Possible explanations include: the hiring team has decided to "
                    "move forward with candidates whose qualifications align more closely. "
                    "This is an example, not your application status.",
        ),
        "season_newsletter": _email(
            "season-newsletter", subject="Acme recruiting news",
            content="Our intern recruiting season is now complete. "
                    "Follow our career blog for new opportunities next year.",
        ),
    }
    expected = {
        "rejection": EventType.REJECTED,
        "wrapped_rejection": EventType.REJECTED,
        "closed": EventType.APPLICATION_CLOSED,
        "season_closed": EventType.APPLICATION_CLOSED,
        "receipt": EventType.APPLICATION_RECEIVED,
        "assessment": EventType.ASSESSMENT_COMPLETED,
        "named_assessment": EventType.ASSESSMENT_COMPLETED,
    }
    for name, event_type in expected.items():
        decision = extractor.extract_from_email(emails[name])
        assert decision.event is not None, name
        assert decision.event.event_type == event_type, name
    assert extractor.extract_from_email(emails["hypothetical"]).event is None
    assert extractor.extract_from_email(emails["season_newsletter"]).event is None


def test_decision_outweighs_prior_receipt_and_preserves_position_title(
    store: ApplicationStore,
) -> None:
    """A current hiring denial and a possessive employer title remain independent facts."""
    extractor = JobApplicationExtractor(rules_only=True)
    denial = _email(
        "decision-after-receipt", subject="Acme Application Status Update",
        content="Thank you for applying to the FY26 Software Engineer I (Intern) - United States "
                "(Req. 2000454) position at Acme. Currently, we have a large pool of "
                "candidates and are unable to move you forward to the next step in "
                "the recruiting process.",
    )
    possessive = _email(
        "possessive-role", 1, thread="possessive",
        subject="Thank you for applying to Acme",
        content="Thank you for applying to Acme's Software Engineer, Intern "
                "(Summer 2027) - US position! We've received your application.",
    )
    hypothetical = _email(
        "possible-outcome", 2, thread="hypothetical",
        subject="Thank you for applying to Acme",
        content="We received your application for Data Engineer Intern. "
                "If we are unable to move you forward, we will contact you.",
    )
    decisions = [extractor.extract_from_email(email) for email in (denial, possessive, hypothetical)]
    assert [decision.event.event_type for decision in decisions if decision.event] == [
        EventType.REJECTED, EventType.APPLICATION_SUBMITTED, EventType.APPLICATION_SUBMITTED,
    ]
    assert decisions[0].event is not None
    assert decisions[0].event.role == "FY26 Software Engineer I (Intern) - United States"
    assert decisions[0].event.requisition_id == "2000454"
    assert decisions[1].event is not None
    assert decisions[1].event.role == "Software Engineer, Intern (Summer 2027) - US"
    for email, decision in zip((denial, possessive, hypothetical), decisions, strict=True):
        store.ingest(email, decision)
    applications = {app.source_message_ids[0]: app for app in store.applications()}
    assert applications["decision-after-receipt"].current_status == ApplicationStatus.REJECTED
    assert applications["possessive-role"].role == "Software Engineer, Intern (Summer 2027) - US"
    assert applications["possible-outcome"].current_status == ApplicationStatus.SUBMITTED


def test_invisible_subject_suffix_does_not_split_same_application(
    store: ApplicationStore,
) -> None:
    """An ATS subject's recipient suffix cannot become part of the employer."""
    messages = [
        _email(
            "suffix-receipt", subject="Your application for Software Engineer Intern "
            "at Acme was received", thread="first",
            sender="ATS <notice@greenhouse.io>",
            content="We received your application for Software Engineer Intern at Acme.",
        ),
        _email(
            "suffix-closure", 8, subject="Your application for Software Engineer Intern "
            "at Acme \u200b - Alex Test", thread="second",
            sender="ATS <notice@greenhouse.io>",
            content="The position has now been filled.",
        ),
    ]
    extractor = JobApplicationExtractor(rules_only=True)
    for message in messages:
        store.ingest(message, extractor.extract_from_email(message))
    applications = store.applications()
    assert len(applications) == 1
    assert applications[0].company == "Acme"
    assert applications[0].current_status == ApplicationStatus.CLOSED
    assert set(applications[0].source_message_ids) == {"suffix-receipt", "suffix-closure"}



def test_subject_clause_and_department_cannot_become_employers() -> None:
    """Subject grammar and ATS departments never outrank a bounded first-party identity."""
    extractor = JobApplicationExtractor(rules_only=True)
    messages = (
        (_email("clause", subject="Your application for Software Engineer Intern at Acme is underway",
                sender="campus@acme.example",
                content="We received your application for Software Engineer Intern at Acme."), "Acme"),
        (_email("abbreviation", subject="Your application to the A. B. Sample group",
                content="We received your application to the A. B. Sample group."), "the A. B. Sample group"),
        (_email("vocative", subject="Thank you for your application to Acme, Alex",
                content="Hello Alex, your application has been received."), "Acme"),
        (_email("department", subject="Thank you for applying to Events/University Recruiting",
                sender="no-reply@ibm.com",
                content="We received your application for Software Engineer Intern."), "IBM"),
        (_email("program", subject="Thank you for applying to Campus Undergraduate Summer "
                "Internship Program - 2027 Software Engineer",
                sender="Amex Careers <careers@recruitment.americanexpress.com>",
                content="Hello Alex, your application was received. Thank you for exploring "
                        "opportunities with American Express (Amex)."), "American Express"),
        (_email("aspiration", subject="Thank you for applying to become a SuperAcmer!",
                sender="Acme <no-reply@ashbyhq.com>",
                content="Your application for Software Engineer Intern at Acme was received."), "Acme"),
    )
    for email, expected in messages:
        decision = extractor.extract_from_email(email)
        assert decision.event is not None, email.message_id
        assert decision.event.employer == expected, email.message_id


def test_subject_headlines_and_body_clauses_cannot_become_roles() -> None:
    """A role in the projection is a bounded job title, not a page label or prose."""
    extractor = JobApplicationExtractor(rules_only=True)
    messages = (
        (_email("generic-headline", subject="Your Acme Application: Next Steps",
                content="Your application has been received."), None),
        (_email("css-value", subject="Thank you for applying to Acme",
                content="Position: relative\nWe received your application."), None),
        (_email("determiner", subject="Thank you for applying to Acme",
                content="We received your application for the following position."), None),
        (_email("brand-headline", subject="Your Acme Careers Application Is In!",
                content="We received your application."), None),
        (_email("year-brand", subject="Thank you for applying to Acme",
                content="We are reviewing your application for 2027 Acme."), None),
        (_email("possessive-title", subject="Thank you for applying to Acme",
                content="We received your application for our Summer 2027 Software "
                        "Engineering Intern role."), "Summer 2027 Software Engineering Intern"),
        (_email("invitation-clause", subject="Thank you for applying to Acme",
                content="We received your application for the Summer 2027: Software "
                        "Engineering Intern - Full Stack role and are excited to invite "
                        "you to complete an online assessment."),
         "Summer 2027: Software Engineering Intern - Full Stack"),
        (_email("within-company", subject="Thank you for applying to Acme",
                content="We received your application for the Backend Software Engineer "
                        "Intern role within Acme."), "Backend Software Engineer Intern"),
        (_email("compact-employer", subject="Your CVS Health Application Is In!",
                sender="Colleague Zone <cvshealth@myworkday.com>",
                content="We have received your CVS Health application."), None),
        (_email("parent-employer", subject="We've Got Your Activision Blizzard King Application",
                sender="ABK Workday <activision@myworkday.com>",
                content="We received your application at Activision Blizzard King."), None),
        (_email("abbreviated-level", subject="Thank you for applying to Acme",
                content="We've received your application for the Jr. Software Engineer "
                        "Intern role."), "Jr. Software Engineer Intern"),
        (_email("job-posting", subject="Thank you for applying to Acme",
                content="Thank you for applying to the Backend Engineer Intern (Spring Co-Op) "
                        "posting. Your application was received."),
         "Backend Engineer Intern (Spring Co-Op)"),
    )
    for email, expected in messages:
        decision = extractor.extract_from_email(email)
        assert decision.event is not None, email.message_id
        assert decision.event.role == expected, email.message_id

def test_multistage_application_and_idempotent_reopen(tmp_path: Path) -> None:
    """One application and four immutable events survive reruns and SQLite reopening."""
    path = tmp_path / "isolated.sqlite"
    events = [EventType.APPLICATION_SUBMITTED, EventType.ASSESSMENT_INVITED, EventType.INTERVIEW_INVITED, EventType.OFFER]
    emails = [_email(f"stage-{index}", index) for index in range(len(events))]
    state = ApplicationStore(path)
    for email, event_type in zip(emails, events, strict=True):
        state.ingest(email, _decision(email, event_type))
    before = [application.model_dump(mode="json") for application in state.applications()]
    state.close()
    state = ApplicationStore(path)
    try:
        for email, event_type in zip(emails, events, strict=True):
            state.ingest(email, _decision(email, event_type))
        assert [application.model_dump(mode="json") for application in state.applications()] == before
        assert len(state.events()) == 4
        assert len(state.applications()) == 1
        application = state.applications()[0]
        assert application.current_status == ApplicationStatus.OFFER
        assert application.date_applied == BASE_DATE
        assert application.last_updated == BASE_DATE + timedelta(days=3)
    finally:
        state.close()


def test_one_message_cannot_be_reinterpreted_into_two_applications(store: ApplicationStore) -> None:
    """A repeated rejected email cannot become a contradictory second submitted row."""
    email = _email("one-message")
    store.ingest(email, _decision(email, EventType.REJECTED))
    store.ingest(email, _decision(email, EventType.APPLICATION_SUBMITTED, company="Other Employer"))
    assert len(store.events()) == len(store.applications()) == 1
    assert store.applications()[0].company == "Acme"
    assert store.applications()[0].current_status == ApplicationStatus.REJECTED


def test_message_timestamp_conflict_rolls_back(store: ApplicationStore) -> None:
    """One message ID cannot acquire a second received date or partially change state."""
    email = _email("immutable-date")
    store.ingest(email, _decision(email, EventType.APPLICATION_SUBMITTED))
    altered = _email("immutable-date", 90)
    with pytest.raises(ValueError):
        store.ingest(altered, _decision(altered, EventType.OFFER))
    assert store.events()[0].received_at == BASE_DATE
    assert store.applications()[0].current_status == ApplicationStatus.SUBMITTED
    with pytest.raises(ValidationError):
        email.message_id = "different-message"


def test_foreign_event_metadata_is_rejected_without_processing(store: ApplicationStore) -> None:
    """A stale previous-email decision cannot steal a new email's metadata."""
    old = _email("old-email")
    new = _email("new-email", 2)
    with pytest.raises(ValueError):
        store.ingest(new, _decision(old, EventType.OFFER))
    assert not store.is_processed(new.message_id)
    assert store.events() == []
    assert store.applications() == []


@pytest.mark.parametrize("terminal", [EventType.REJECTED, EventType.OFFER, EventType.OFFER_ACCEPTED, EventType.WITHDRAWN])
def test_late_low_stage_messages_cannot_regress_status(store: ApplicationStore, terminal: EventType) -> None:
    """Later acknowledgments/assessments cannot undo a terminal or offered state."""
    submitted, offered, final, late = [_email(f"terminal-{index}", index) for index in range(4)]
    store.ingest(submitted, _decision(submitted, EventType.APPLICATION_SUBMITTED))
    store.ingest(offered, _decision(offered, EventType.OFFER))
    store.ingest(final, _decision(final, terminal))
    expected = store.applications()[0].current_status
    store.ingest(late, _decision(late, EventType.ASSESSMENT_INVITED))
    assert len(store.applications()) == 1
    assert store.applications()[0].current_status == expected
    assert store.applications()[0].date_applied == BASE_DATE


def test_out_of_order_replay_has_same_projection() -> None:
    """History arrival order cannot change entity IDs, applied date, or final state."""
    emails = [_email("chronology-submit"), _email("chronology-interview", 2), _email("chronology-reject", 4)]
    decisions = [_decision(email, event_type) for email, event_type in zip(emails, [EventType.APPLICATION_SUBMITTED, EventType.INTERVIEW_INVITED, EventType.REJECTED], strict=True)]
    projections = []
    for indices in ([0, 1, 2], [2, 0, 1]):
        state = ApplicationStore(":memory:")
        try:
            for index in indices:
                state.ingest(emails[index], decisions[index])
            projections.append([application.model_dump(mode="json") for application in state.applications()])
        finally:
            state.close()
    assert projections[0] == projections[1]
    assert projections[0][0]["current_status"] == "REJECTED"


@pytest.mark.parametrize("identifier", ["requisition_id", "ats_application_id"])
def test_conflicting_explicit_ids_keep_same_roles_separate(store: ApplicationStore, identifier: str) -> None:
    """Different requisitions/application IDs trump employer, same role, and shared thread."""
    first = _email("identity-first", content="Employer: Acme\nRole: Software Engineer Intern\nReq ID: R-101\nApplication ID: R-101")
    second = _email("identity-second", 1, content="Employer: Acme\nRole: Software Engineer Intern\nReq ID: R-202\nApplication ID: R-202")
    store.ingest(first, _decision(first, EventType.APPLICATION_SUBMITTED, **{identifier: "R-101"}))
    store.ingest(second, _decision(second, EventType.APPLICATION_SUBMITTED, **{identifier: "R-202"}))
    assert {frozenset(application.source_message_ids) for application in store.applications()} == {frozenset([first.message_id]), frozenset([second.message_id])}


def test_unknown_role_is_not_fabricated_and_ambiguous_match_is_reviewed(store: ApplicationStore) -> None:
    """Sparse events do not merge by employer alone or acquire invented SWE roles."""
    first = _email("role-a", thread="role-a", content="Employer: Acme\nRole: Cybersecurity Internship")
    second = _email("role-b", thread="role-b", content="Employer: Acme\nRole: Technology Internship Program")
    sparse = _email("role-unknown", 2, thread=None)
    store.ingest(first, _decision(first, EventType.APPLICATION_SUBMITTED, role="Cybersecurity Internship"))
    store.ingest(second, _decision(second, EventType.APPLICATION_SUBMITTED, role="Technology Internship Program"))
    result = store.ingest(sparse, _decision(sparse, EventType.REJECTED, role=None))
    assert result is None
    assert len(store.applications()) == 2
    assert all(application.current_status == ApplicationStatus.SUBMITTED for application in store.applications())
    assert store.events()[-1].role is None
    assert any(review["message_id"] == sparse.message_id for review in store.reviews())


def test_low_confidence_employer_is_reviewed_not_committed(store: ApplicationStore) -> None:
    """An explicit confidence gate prevents uncertain employers from contaminating output."""
    email = _email("uncertain-employer")
    assert store.ingest(email, _decision(email, EventType.APPLICATION_SUBMITTED, confidence=0.2)) is None
    assert store.applications() == []
    assert store.reviews()[0]["message_id"] == email.message_id
    assert store.is_processed(email.message_id)


def test_quoted_old_confirmation_is_not_a_new_submission() -> None:
    """A recruiter's current reply cannot replay the quoted old application event."""
    email = _email(
        "quoted-reply", subject="Re: Thank you for applying to Acme",
        content="Thanks, I will check and get back to you.\n\nOn Monday, Acme wrote:\nThank you for applying to Acme. We have received your application for the Software Engineer Intern role.",
    )
    prediction = JobApplicationExtractor(rules_only=True).extract_from_email(email)
    assert prediction.event is None or prediction.event.event_type not in {EventType.APPLICATION_SUBMITTED, EventType.APPLICATION_RECEIVED}


def test_calendar_update_is_not_an_interview_invitation() -> None:
    """Rescheduled follow-up appointments cannot create a new interview stage."""
    email = _email(
        "calendar-update", subject="Updated invitation: Post Interview Follow up",
        content="This event has been updated\nChanged: time\nPost Interview Follow up\n"
                "Powered by Google Calendar appointment scheduling.",
    )
    decision = JobApplicationExtractor(rules_only=True).extract_from_email(email)
    assert decision.classification.email_type == EmailType.CALENDAR_EVENT
    assert decision.event is None

def test_campaign_preheader_does_not_hide_scheduled_interview() -> None:
    """A campaign's leading separator is not the candidate's signature."""
    email = _email(
        "scheduled-campaign", subject="Your interview with Acme is scheduled",
        content="Here's what you need to know.\n--\n[Acme | Recruiting]\n"
                "Hi Candidate,\nYour final-round interview is scheduled with Acme.",
    )
    decision = JobApplicationExtractor(rules_only=True).extract_from_email(email)
    assert decision.event is not None
    assert decision.event.event_type == EventType.INTERVIEW_SCHEDULED


def test_interview_reminder_does_not_invent_an_invitation() -> None:
    """Meeting-details updates are follow-ups, not first-time invitations."""
    email = _email(
        "interview-reminder", subject="Your interview with Acme is tomorrow",
        content="Best wishes and good luck!\n--\n[Acme | Recruiting]\n"
                "Your schedule now includes Zoom details, interview preparation, and a map.",
    )
    decision = JobApplicationExtractor(rules_only=True).extract_from_email(email)
    assert decision.event is not None
    assert decision.event.event_type == EventType.FOLLOW_UP


def test_questionnaire_hypothetical_does_not_invent_interview() -> None:
    """Soliciting answers about possible interviews is a questionnaire, not an invitation."""
    email = _email(
        "questionnaire", subject="Acme application under review [REPLY REQUESTED]",
        content="Thank you for applying to Acme. Please copy and paste the\n"
                " questions below and your answers. Are there any pending deadlines\n"
                " we need to be aware of for scheduling interviews? (Yes/No)",
    )
    decision = JobApplicationExtractor(rules_only=True).extract_from_email(email)
    assert decision.event is not None
    assert decision.event.event_type == EventType.QUESTIONNAIRE


def test_soft_wrapped_role_and_recommendation_footer_preserve_current_action() -> None:
    """Wrapped job titles stay intact; optional job recommendations do not mask rejection."""
    receipt = _email(
        "wrapped-title", content="Thank you for your application.\n"
        "We have received your application for the Software\n"
        " Engineer Intern position.",
    )
    rejection = _email(
        "rejection-footer", subject="Acme application status",
        content="We regret to inform you that you were not selected for this position.\n"
        "Join our talent community to receive job recommendations.",
    )
    extractor = JobApplicationExtractor(rules_only=True)
    receipt_result = extractor.extract_from_email(receipt)
    rejection_result = extractor.extract_from_email(rejection)
    assert receipt_result.event is not None
    assert receipt_result.event.role == "Software Engineer Intern"
    assert rejection_result.event is not None
    assert rejection_result.event.event_type == EventType.REJECTED

def test_recipient_vocative_is_not_part_of_employer() -> None:
    """A personalized greeting in a structured subject cannot become a company alias."""
    email = _email(
        "vocative-brand", subject="Thank You for Applying to Acme, Alex!",
        content="We received your application for the Software Engineer Intern position at Acme.",
    )
    decision = JobApplicationExtractor(rules_only=True).extract_from_email(email)
    assert decision.event is not None
    assert decision.event.employer == "Acme"

def test_recruitment_newsletter_prose_is_not_a_job_title() -> None:
    """A current receipt can retain its employer without treating footer prose as a role."""
    email = _email(
        "prose-title", subject="Thanks for your application to Acme",
        content="Thank you for applying to Acme. Sign up for our Horizon newsletter to stay "
                "on top of future career opportunities.We look forward to reviewing your role.",
    )
    decision = JobApplicationExtractor(rules_only=True).extract_from_email(email)
    assert decision.event is not None
    assert decision.event.employer == "Acme"
    assert decision.event.role is None

@pytest.mark.parametrize(
    ("text", "event_type"),
    [("I accept the offer for the Software Engineer Intern role at Acme.", EventType.OFFER_ACCEPTED),
     ("I decline the offer for the Software Engineer Intern role at Acme.", EventType.OFFER_DECLINED),
     ("I withdraw my application for the Software Engineer Intern role at Acme.", EventType.WITHDRAWN)],
)
def test_explicit_sent_actions_are_meaningful(text: str, event_type: EventType) -> None:
    """Sent acceptance/decline/withdrawal are supported exceptions to outbound filtering."""
    email = _email("sent-action", content=text, labels=["SENT"], sender="Candidate <candidate@example.test>")
    context_email = _email("earlier-offer", -1)
    context_event = _decision(context_email, EventType.OFFER).event
    assert context_event is not None
    prediction = JobApplicationExtractor(rules_only=True).extract_from_email(email, context=[context_event])
    assert prediction.event is not None
    assert prediction.event.event_type == event_type


def test_strong_nonapplication_exclusions_never_contact_model(
    monkeypatch: pytest.MonkeyPatch, synthetic_dataset: Dataset, store: ApplicationStore,
) -> None:
    """Career events, recommendations, newsletters and OTPs never need Ollama."""
    def unavailable_client(*args: Any, **kwargs: Any) -> None:
        raise AssertionError(f"Unexpected Ollama access: {args!r} {kwargs!r}")

    monkeypatch.setattr(ollama, "Client", unavailable_client)
    excluded = {"synthetic-code", "synthetic-linkedin", "synthetic-fidelity-webinar",
                "synthetic-newsletter"}
    records = [record for record in synthetic_dataset.records
               if record.email.message_id in excluded]
    result = run_pipeline(Dataset(records, "synthetic", "memory", "synthetic"), JobApplicationExtractor(), store)
    assert {message_id for message_id, decision in result.decisions.items()
            if decision.event is None} == excluded
    assert result.applications == []


def test_invalid_model_output_abstains_without_stale_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    """Contradictory multiple-event JSON cannot reuse a previous successful extraction."""
    extractor = JobApplicationExtractor()
    good = _email("good-message", subject="Thank you for applying to Acme", content="We have received your application for the Software Engineer Intern role.")
    first = extractor.extract_from_email(good)
    assert first.event is not None
    ambiguous = _email("ambiguous-message", 1, content="Could we discuss the next steps?", sender="Recruiter <person@example.test>")
    monkeypatch.setattr(extractor, "_call_llm", lambda _prompt: '[{"event_type":"OFFER"},{"event_type":"REJECTED"}]')
    result = extractor.extract_from_email(ambiguous)
    assert result.event is None
    assert result.review_reason
    assert result.classification.message_id == ambiguous.message_id


def test_strict_event_schema_rejects_freeform_and_multiple_events() -> None:
    """Invalid enum vocabulary and parallel events never cross the schema boundary."""
    email = _email("schema")
    decision = _decision(email, EventType.APPLICATION_SUBMITTED).model_dump(mode="json")
    decision["event"]["event_type"] = "sort of offered maybe"
    with pytest.raises(ValidationError):
        ExtractionDecision.model_validate(decision)
    decision = _decision(email, EventType.APPLICATION_SUBMITTED).model_dump(mode="json")
    decision["events"] = [decision["event"], decision["event"]]
    with pytest.raises(ValidationError):
        ExtractionDecision.model_validate(decision)


def test_normalization_preserves_distinct_roles_and_cycles() -> None:
    """Aliases coalesce spelling, never separate roles, tracks, or internship years."""
    assert canonical_company("CapitalOne") == "Capital One"
    assert canonical_company("L3 Harris") == "L3Harris"
    assert canonical_company("JPMorgan Chase & Co.") == "JPMorgan Chase"
    assert canonical_company("cvshealth") == "CVS Health"
    assert canonical_company("Activision") == "Activision Blizzard King"
    assert canonical_company("Amex") == "American Express"
    assert normalized_role("SWE Intern 2027") != normalized_role("SWE Intern 2026")
    assert normalized_role("Google STEP Intern") != normalized_role("Google SWE Intern")
    assert normalized_role("Cybersecurity Internship") != normalized_role("Technology Internship Program")


def test_legal_suffix_cannot_resurrect_a_placeholder_employer() -> None:
    """'N/A, Inc' is a template artifact, not a company; it must canonicalize empty."""
    assert canonical_company("N/A, Inc") == ""
    assert canonical_company("None LLC") == ""
    assert canonical_company("Acme, Inc") == "Acme"


def test_benchmark_undefined_denominators_are_null(store: ApplicationStore) -> None:
    """A negative-only corpus cannot claim perfect extraction/matching/status accuracy."""
    email = _email("negative-only", subject="Weekly newsletter", content="Our newsletter covers career tips. Unsubscribe here.")
    dataset = Dataset([DatasetRecord(email, TruthLabels(is_application_event=False))], "synthetic", "memory", "synthetic")
    run = run_pipeline(dataset, JobApplicationExtractor(rules_only=True), store)
    report = benchmark_report(dataset, run, configuration={"extractor": "rules-only"})
    for name in ("relevance_precision", "relevance_recall", "company_exact_accuracy", "role_exact_accuracy", "event_accuracy", "application_matching_accuracy", "duplicate_application_rate", "wrong_status_rate"):
        assert report["metrics"][name]["value"] is None
        assert report["metrics"][name]["denominator"] == 0
    assert report["performance"]["gpu_memory_bytes"] is None
    assert report["performance"]["cost_usd"] is None


def test_benchmark_measures_missed_and_false_applications() -> None:
    """Bad predictions visibly lose recall and score false application creation."""
    positive, negative = _email("gold-positive"), _email("gold-negative", 1)
    dataset = Dataset([
        DatasetRecord(positive, TruthLabels(is_application_event=True, true_company="Acme", true_role="Software Engineer Intern", true_event=EventType.OFFER, true_application_id="gold-acme", true_status=ApplicationStatus.OFFER)),
        DatasetRecord(negative, TruthLabels(is_application_event=False)),
    ], "synthetic", "memory", "synthetic")
    rejected = ExtractionDecision(classification=EmailClassification(message_id=positive.message_id, email_type=EmailType.UNRELATED, confidence=0.99, reason="Intentionally wrong prediction"))
    state = ApplicationStore(":memory:")
    try:
        false_decision = _decision(negative, EventType.APPLICATION_SUBMITTED)
        state.ingest(positive, rejected)
        state.ingest(negative, false_decision)
        application = state.applications()[0]
        run = PipelineRun(state.applications(), state.events(), state.reviews(), {positive.message_id: rejected, negative.message_id: false_decision}, {negative.message_id: application.application_id}, [0.1, 0.1], 0.2, 0.01)
        report = benchmark_report(dataset, run, configuration={})
    finally:
        state.close()
    assert report["metrics"]["relevance_recall"]["value"] == 0.0
    assert report["metrics"]["company_exact_accuracy"]["value"] == 0.0
    assert report["metrics"]["false_application_creation_rate"]["value"] == 1.0
    assert report["metrics"]["wrong_status_rate"]["value"] == 1.0


def test_exported_gmail_labels_do_not_conflict_with_truth_labels(tmp_path: Path) -> None:
    """Flat JSONL supports Gmail SENT labels beside independently authored truth fields."""
    email = _email("sent-labels", labels=["SENT"])
    path = tmp_path / "labeled.jsonl"
    row = email.model_dump(mode="json")
    row["is_application_event"] = False
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    dataset = load_dataset(path, require_labels=True)
    assert "SENT" in dataset.records[0].email.labels
    assert dataset.records[0].labels is not None
    assert not dataset.records[0].labels.is_application_event


def test_jsonl_bodies_keep_unicode_line_separators(tmp_path: Path) -> None:
    """Real Gmail bodies embed U+2028/U+2029/U+0085; JSONL framing is LF-only."""
    email = _email("unicode-separators", content="Line\u2028one\u2029two\u0085three")
    path = tmp_path / "real-ish.jsonl"
    path.write_text(json.dumps(email.model_dump(mode="json")) + "\n", encoding="utf-8")
    dataset = load_dataset(path)
    assert len(dataset.records) == 1
    assert dataset.records[0].email.content == email.content


def test_comparison_links_legacy_link_to_job_email_header(
    tmp_path: Path, synthetic_dataset: Dataset, synthetic_run: PipelineRun,
) -> None:
    """The shipped tracker exports 'Link to Job Email'; those rows must join, not go unexplained."""
    output = tmp_path / "comparison-input"
    write_rebuild_outputs(output, synthetic_dataset, synthetic_run, database=tmp_path / "unused.sqlite", configuration={})
    old = tmp_path / "old.csv"
    with old.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Company Name", "Application Status", "Role", "Date Submitted", "Link to Job Email", "Notes"])
        writer.writerow(["CapitalOne", "Submitted Application - Pending Response", "Technology Internship Program", "2026-01-07", "https://mail.google.com/mail/u/0/#inbox/synthetic-capital-submitted", ""])
    comparison = compare_trackers(old, output)
    assert comparison["counts"]["source_linked_old_rows"] == 1
    assert comparison["counts"]["old_rows_unexplained_or_uncovered"] == 0


def test_offline_rebuild_and_benchmark_refuse_overwrite(tmp_path: Path) -> None:
    """Executable commands produce isolated artifacts and protect existing SQLite state."""
    database = tmp_path / "new.sqlite"
    output = tmp_path / "reconstructed"
    arguments = ["rebuild", "--input", str(FIXTURE), "--database", str(database), "--output-dir", str(output), "--rules-only"]
    assert evaluation_main(arguments) == 0
    before = database.read_bytes()
    assert evaluation_main(arguments) == 1
    assert database.read_bytes() == before
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["spreadsheet_mutated"] is False
    assert manifest["dataset"]["provenance"].startswith("SYNTHETIC")
    report_path = tmp_path / "benchmark.json"
    assert evaluation_main(["benchmark", "--input", str(FIXTURE), "--output", str(report_path), "--rules-only"]) == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["dataset"]["sha256"] == manifest["dataset"]["sha256"]
    assert report["metrics"]["relevance_recall"]["denominator"] == 22




def test_private_snapshot_copies_audit_without_mutating_source(tmp_path: Path) -> None:
    """Frozen export and DB contain the same immutable IDs and original decisions."""
    source = tmp_path / "existing.sqlite"
    email = _email("snapshot-source")
    state = ApplicationStore(source)
    state.ingest(email, _decision(email, EventType.APPLICATION_SUBMITTED))
    state.close()
    original = source.read_bytes()
    frozen = tmp_path / "frozen.sqlite"
    output = tmp_path / "history.jsonl"
    manifest = tmp_path / "manifest.json"
    args = ["snapshot", "--database", str(source), "--snapshot-db", str(frozen),
            "--output", str(output), "--manifest", str(manifest)]
    assert evaluation_main(args) == 0
    assert source.read_bytes() == original
    assert [json.loads(line)["message_id"] for line in output.read_text().splitlines()] == [email.message_id]
    report = json.loads(manifest.read_text())
    assert report["message_ids"] == [email.message_id]
    assert report["counts"] == {"messages": 1, "events": 1, "applications": 1, "reviews": 0}
    assert evaluation_main(args) == 1
    assert source.read_bytes() == original


def test_comparison_does_not_invent_unmatched_removal_reasons(
    tmp_path: Path, synthetic_dataset: Dataset, synthetic_run: PipelineRun,
) -> None:
    """Comparison distinguishes source-proven consolidation from unknown old rows."""
    output = tmp_path / "comparison-input"
    write_rebuild_outputs(output, synthetic_dataset, synthetic_run, database=tmp_path / "unused.sqlite", configuration={})
    old = tmp_path / "old.csv"
    with old.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["Company Name", "Application Status", "Role", "Date Submitted", "Email Link"])
        writer.writeheader()
        for message_id in ("synthetic-capital-submitted", "synthetic-capital-submitted", "synthetic-linkedin", "not-in-corpus"):
            writer.writerow({"Company Name": "CapitalOne", "Application Status": "Submitted Application - Pending Response", "Role": "Technology Internship Program", "Date Submitted": "2026-01-07", "Email Link": f"https://mail.google.com/mail/u/0/#inbox/{message_id}"})
    original = old.read_bytes()
    comparison = compare_trackers(old, output)
    assert old.read_bytes() == original
    assert comparison["counts"]["duplicate_rows_removed"] == 1
    assert comparison["counts"]["non_application_rows_removed"] == 1
    assert comparison["counts"]["old_rows_unexplained_or_uncovered"] == 1
    assert comparison["counts"]["statuses_corrected"] is None


@pytest.mark.parametrize(
    ("assignments", "accuracy", "precision", "recall", "duplicates"),
    [
        ({"match-a": "predicted-one", "match-b": "predicted-one", "match-c": "predicted-two"}, 1.0, 1.0, 1.0, 0.0),
        ({"match-a": "predicted-one", "match-b": "predicted-two", "match-c": "predicted-three"}, 2 / 3, None, 0.0, 1 / 3),
        ({"match-a": "predicted-one", "match-b": "predicted-one", "match-c": "predicted-one"}, 1 / 3, 1 / 3, 1.0, 0.0),
    ],
)
def test_matching_metrics_detect_splits_and_merges(
    assignments: dict[str, str], accuracy: float, precision: float | None,
    recall: float, duplicates: float,
) -> None:
    """Arbitrary ID names are irrelevant; mistaken splits and merges remain measurable."""
    emails = [_email("match-a"), _email("match-b", 1), _email("match-c", 2)]
    truth_ids = ["gold-one", "gold-one", "gold-two"]
    records = [
        DatasetRecord(email, TruthLabels(is_application_event=True, true_application_id=truth_id))
        for email, truth_id in zip(emails, truth_ids, strict=True)
    ]
    dataset = Dataset(records, "synthetic", "memory", "synthetic")
    decisions = {email.message_id: _decision(email, EventType.APPLICATION_SUBMITTED) for email in emails}
    run = PipelineRun([], [], [], decisions, assignments, [0.1] * 3, 0.3, 0.01)
    metrics = benchmark_report(dataset, run, configuration={})["metrics"]
    assert metrics["application_matching_accuracy"]["value"] == pytest.approx(accuracy)
    assert metrics["application_matching_precision"]["value"] == (
        None if precision is None else pytest.approx(precision)
    )
    assert metrics["application_matching_recall"]["value"] == pytest.approx(recall)
    assert metrics["duplicate_application_rate"]["value"] == pytest.approx(duplicates)


def test_store_reset_clears_audit_and_projection(store: ApplicationStore) -> None:
    """reset() deletes every message, event, review, and application row."""
    submitted = _email("reset-submit")
    sparse = _email("reset-review", thread=None)
    store.ingest(submitted, _decision(submitted, EventType.APPLICATION_SUBMITTED))
    store.ingest(
        sparse,
        ExtractionDecision(
            classification=EmailClassification(
                message_id=sparse.message_id, email_type=EmailType.APPLICATION_EVENT,
                confidence=0.99, reason="Explicit synthetic recruiting event",
            ),
            review_reason="Missing employer identity",
        ),
    )
    assert store.applications() and store.reviews()

    store.reset()

    assert store.is_processed(submitted.message_id) is False
    assert store.applications() == []
    assert store.events() == []
    assert store.reviews() == []
    # A cleared store re-ingests the same immutable message without conflict.
    store.ingest(submitted, _decision(submitted, EventType.APPLICATION_SUBMITTED))
    assert len(store.applications()) == 1


def test_ashby_subject_beats_generic_application_prose(store: ApplicationStore) -> None:
    """The provider subject carries an employer and tracked title, unlike narrative body prose."""
    email = _email(
        "ashby-subject", subject="Snowflake | Software Engineer Intern (Core Engineering/Security)",
        sender="Ashby <notifications@ashbyhq.com>",
        content=("Thank you for your interest in pursuing a career with Snowflake. "
                 "We've received your application for Software Engineer Intern (Core Engineering/Security)."),
    )
    decision = JobApplicationExtractor(rules_only=True).extract_from_email(email)
    assert decision.event is not None
    assert decision.event.employer == "Snowflake"
    assert decision.event.role == "Software Engineer Intern (Core Engineering/Security)"
    assert decision.event.platform == "Ashby"
    assert store.ingest(email, decision) is not None


def test_workday_sender_not_profile_instruction(store: ApplicationStore) -> None:
    """A branded provider sender and labeled role outrank an application-help sentence."""
    email = _email(
        "workday-brand", subject="Thank you for your application!",
        sender="Mastercard Recruiting <mastercard@myworkday.com>",
        content=("We have received your application.\nRole: Software Engineer Intern, Summer 2027\n"
                 "View your application at any time by logging into your Workday profile."),
    )
    decision = JobApplicationExtractor(rules_only=True).extract_from_email(email)
    assert decision.event is not None
    assert decision.event.employer == "Mastercard"
    assert decision.event.role == "Software Engineer Intern, Summer 2027"
    assert decision.event.platform == "Workday"
    assert store.ingest(email, decision) is not None


def test_ripplematch_role_at_company_is_not_company_title() -> None:
    """The subject syntax independently identifies Plaid and its cycle-specific title."""
    email = _email(
        "ripplematch-role", subject="Thank you for applying to Software Engineering Intern, Summer 2027 at Plaid",
        sender="RippleMatch <notification@ripplematch.com>",
        content="Thank you for applying to Software Engineering Intern, Summer 2027 at Plaid.",
    )
    decision = JobApplicationExtractor(rules_only=True).extract_from_email(email)
    assert decision.event is not None
    assert decision.event.employer == "Plaid"
    assert decision.event.role == "Software Engineering Intern, Summer 2027"
    assert decision.event.platform == "RippleMatch"


def test_hypothetical_rejection_cannot_replace_current_receipt() -> None:
    """A list of possible explanations is not a rejection of this application."""
    email = _email(
        "possible-explanations", subject="Thank you for your application!",
        sender="Microsoft Careers <donotreply@email.careers.microsoft.com>",
        content=("Thank you for your application. We have received your application for the Software Engineer role.\n"
                 "Possible explanations: the position is no longer open, you withdrew your application, "
                 "or you were not selected."),
    )
    decision = JobApplicationExtractor(rules_only=True).extract_from_email(email)
    assert decision.event is not None
    assert decision.event.event_type == EventType.APPLICATION_RECEIVED


def test_current_roblox_rejection_outweighs_past_assessment() -> None:
    """A past assessment stage cannot mask the affirmed current terminal decision."""
    email = _email(
        "past-assessment", subject="[Update] Your Roblox Job Application",
        sender="Roblox Recruiting <no-reply@roblox.com>",
        content=("Thank you for taking the time to complete our assessments. "
                 "We've made the difficult decision to not move forward with your application."),
    )
    decision = JobApplicationExtractor(rules_only=True).extract_from_email(email)
    assert decision.event is not None
    assert decision.event.event_type == EventType.REJECTED


def test_questionnaire_withdrawal_instruction_does_not_withdraw() -> None:
    """A requested reply describing withdrawal is not the candidate's completed act."""
    email = _email(
        "withdrawal-instruction", subject="TIP Application Under Review [REPLY REQUESTED]",
        sender="Capital One Recruiter <recruiting@capitalone.com>",
        content=("Please complete the candidate questionnaire. If you are no longer interested, "
                 "reply stating that you have withdrawn your application."),
    )
    decision = JobApplicationExtractor(rules_only=True).extract_from_email(email)
    assert decision.event is not None
    assert decision.event.event_type == EventType.QUESTIONNAIRE


def test_direct_invalid_employer_keeps_event_but_cannot_seed_row(store: ApplicationStore) -> None:
    """Store-bound validation holds even when a caller bypasses both extractors."""
    email = _email(
        "unsafe-direct", content=("Role: Software Engineer Intern\n"
                                  "View your application at any time by logging into your Workday profile."),
        sender="Workday <notification@myworkday.com>",
    )
    result = store.ingest(email, _decision(
        email, EventType.APPLICATION_RECEIVED,
        company="at any time by logging into your Workday profile",
    ))
    assert result is None
    assert store.applications() == []
    assert store.events()[0].employer is None
    assert store.reviews()[0]["reason"] == "Employer candidate failed organization-name validation"


def test_old_persisted_decision_loads_with_default_provenance() -> None:
    """The new audit fields cannot require migrating existing SQLite decisions."""
    email = _email("legacy-decision")
    stored = _decision(email, EventType.APPLICATION_RECEIVED).model_dump(mode="json")
    stored.pop("provenance", None)
    stored["classification"].pop("source", None)
    stored["event"].pop("raw_role", None)
    stored["event"].pop("normalized_role", None)
    restored = ExtractionDecision.model_validate(stored)
    assert restored.event is not None
    assert restored.event.role == "Software Engineer Intern"
    assert restored.provenance.model_relevance_confidence is None
    assert restored.classification.source is None

@pytest.mark.parametrize("second_role,expected_groups,expected_reviewed", [
    ("Software Engineer Intern", 1, False),
    ("Data Engineer Intern", 2, True),
])
def test_sole_employer_event_attaches_only_to_a_unique_company(
    store: ApplicationStore, second_role: str, expected_groups: int, expected_reviewed: bool,
) -> None:
    """An employer-only event joins the lone application for that company."""
    first = _email("identity-seed", thread="identity-seed",
                   content="Employer: Acme\nRole: Software Engineer Intern")
    second = _email("second-cycle", 1, thread="second-cycle",
                    content=f"Employer: Acme\nRole: {second_role}")
    update = _email("status-update", 2, thread="status-update",
                    content="Employer: Acme\nRole: Software Engineer Intern")
    store.ingest(first, _decision(first, EventType.APPLICATION_SUBMITTED,
                                  role="Software Engineer Intern"))
    store.ingest(second, _decision(second, EventType.APPLICATION_SUBMITTED,
                                   role=second_role))
    result = store.ingest(update, _decision(update, EventType.REJECTED, role=None))
    assert len(store.applications()) == expected_groups
    status_reviewed = any(review["message_id"] == update.message_id
                          for review in store.reviews())
    assert status_reviewed == expected_reviewed
    if not expected_reviewed:
        assert result is not None
        attached = {app.application_id: app for app in store.applications()}[result]
        assert attached.current_status == ApplicationStatus.REJECTED
        assert "identity-seed" in set(attached.source_message_ids)
        assert "status-update" in set(attached.source_message_ids)

def test_invalid_role_with_valid_employer_stays_projectable(store: ApplicationStore) -> None:
    """A failed title candidate nulls the field but the store still groups the event."""
    email = _email(
        "invalid-role", subject="Update on your application",
        content=("Thank you for your interest in the joining our team role at Acme. "
                 "We have received your application."),
    )
    decision = JobApplicationExtractor(rules_only=True).extract_from_email(email)
    assert decision.event is not None
    assert decision.event.employer == "Acme"
    assert decision.event.role is None
    assert decision.provenance.rejected_role_candidate == "joining our team"
    assert decision.review_reason is None
    assert store.ingest(email, decision) is not None


def test_invalid_requisition_with_valid_employer_stays_projectable(store: ApplicationStore) -> None:
    """A failed requisition candidate nulls the field without vetoing the event."""
    email = _email(
        "invalid-requisition", subject="Update on your application",
        content=("Job application: Software Engineer Internship | R123456 Summer 2027 "
                 "Software Engineer Intern (A778899) on behalf of Acme. "
                 "We have received your application."),
    )
    decision = JobApplicationExtractor(rules_only=True).extract_from_email(email)
    assert decision.event is not None
    assert decision.event.employer == "Acme"
    assert decision.event.role == "Summer 2027 Software Engineer Intern"
    assert decision.event.requisition_id is None
    assert decision.provenance.rejected_requisition_candidate == "R123456"
    assert decision.review_reason is None
    assert store.ingest(email, decision) is not None


def test_interest_in_role_at_company_extracts_dotted_brand() -> None:
    """The interest-in template captures role and a dotted employer brand verbatim."""
    email = _email(
        "dotted-brand", subject="Thank you for applying at Binance.US",
        sender="Binance.US <no-reply@ashbyhq.com>",
        content=("Thank you for your interest in the Software Engineering Intern position "
                 "at Binance.US. We have successfully received your application."),
    )
    decision = JobApplicationExtractor(rules_only=True).extract_from_email(email)
    assert decision.event is not None
    assert decision.event.employer == "Binance.US"
    assert decision.event.role == "Software Engineering Intern"


def test_interview_results_follow_up_joins_named_program(store: ApplicationStore) -> None:
    """A results-discussion follow-up attaches to the named program, not the sibling application."""
    tip = _email("tip-assessment", thread="tip-assessment",
                 content="Employer: Capital One\nRole: Technology Internship Program - Summer 2027")
    cyber = _email("cyber-rejection", 1, thread="cyber-rejection",
                   content="Employer: Capital One\nRole: Cyber Security Internship Program")
    follow_up = _email(
        "results-follow-up", 2, thread="results-follow-up",
        subject="TIP Interview Results Discussion",
        sender="Capital One Recruiter <recruiting@capitalone.com>",
        content=("Your interview results for the Technology Internship Program have been "
                 "processed, and I would like to schedule a call to discuss your results."),
    )
    store.ingest(tip, _decision(tip, EventType.APPLICATION_SUBMITTED,
                                company="Capital One",
                                role="Technology Internship Program - Summer 2027"))
    store.ingest(cyber, _decision(cyber, EventType.REJECTED, company="Capital One",
                                  role="Cyber Security Internship Program"))
    decision = JobApplicationExtractor(rules_only=True).extract_from_email(follow_up)
    assert decision.event is not None
    assert decision.event.role == "Technology Internship Program"
    result = store.ingest(follow_up, decision)
    assert result is not None
    attached = {app.application_id: app for app in store.applications()}[result]
    assert "tip-assessment" in set(attached.source_message_ids)
    assert store.match_audit()["results-follow-up"]["source"] == "role"
    siblings = [app for app in store.applications()
                if "cyber-rejection" in set(app.source_message_ids)]
    assert len(siblings) == 1 and siblings[0].application_id != attached.application_id


def test_offer_signature_email_joins_the_existing_application(store: ApplicationStore) -> None:
    """A signing request belongs to its employer, and job numbers never split a role."""
    sender = "Acme Talent Acquisition <talent@acme.example>"
    emails = [
        _email("applied", 0, thread="a", sender=sender,
               subject="Your Acme Application for the position 445566 - Intern Application Developer",
               content="Thank you for applying to Acme."),
        _email("offer", 9, thread="b", sender=sender,
               subject="Congratulations! Acme Offer Awaiting your Signature - Sam Lee - 445566 - "
                       "Intern Application Developer",
               content="Your offer letter and next steps are available through the link below."),
    ]
    extractor = JobApplicationExtractor(rules_only=True)
    for email in emails:
        store.ingest(email, extractor.extract_from_email(email, store.context(email.thread_id)))

    (application,) = store.applications()
    assert application.company == "Acme"
    assert application.role == "Intern Application Developer"
    assert application.current_status == ApplicationStatus.OFFER


def test_requisition_prose_is_not_an_identifier() -> None:
    """"requisition you applied to" must not yield the ID "you"."""
    email = _email("prose", subject="Thank you for applying to Acme",
                   content="Thank you for applying. Track the requisition you applied to online.")
    decision = JobApplicationExtractor(rules_only=True).extract_from_email(email)
    assert decision.event is not None
    assert decision.event.requisition_id is None


def _ingest_all(store: ApplicationStore, *emails: EmailMessage) -> None:
    extractor = JobApplicationExtractor(rules_only=True)
    for email in emails:
        store.ingest(email, extractor.extract_from_email(email, store.context(email.thread_id)))


def _sent(message_id: str, day: int, content: str, **fields: Any) -> EmailMessage:
    """Mail the candidate wrote, in a new thread to a recruiter at Acme."""
    return _email(message_id, day, thread=fields.pop("thread", message_id), labels=["SENT"],
                  sender="Sam Lee <sam@candidate.example>", subject=fields.pop("subject", "Hello"),
                  recipient="Pat Doe <pat@acme.example>", content=content, **fields)


_RECEIPT = {"subject": "Thank you for applying to Acme",
            "content": "We received your application for the Software Engineer Intern role at Acme."}
_INTERVIEW = {"subject": "Interview with Acme",
              "content": "We would like to invite you to interview for the Software Engineer Intern role."}


@pytest.mark.parametrize(("text", "status"), [
    ("Hi Pat,\n\nI have officially accepted the offer from Acme.", ApplicationStatus.ACCEPTED),
    ("Hi Pat,\n\nThank you for the offer from Acme. I must\nrespectfully decline this opportunity.",
     ApplicationStatus.DECLINED),
    ("Hi Pat,\n\nAs I accepted an offer elsewhere, I would like to respectfully\nwithdraw from the "
     "Acme interview on Monday.", ApplicationStatus.WITHDRAWN),
    ("Hi Pat,\n\nI hope to accept the offer from Acme, but might need more time.",
     ApplicationStatus.INTERVIEW),
])
def test_sent_decisions_set_the_status(
    store: ApplicationStore, text: str, status: ApplicationStatus,
) -> None:
    """Real decision emails are hard-wrapped, start new threads, and name no title."""
    _ingest_all(store, _email("receipt", 0, thread="r", **_RECEIPT),
                _email("invite", 5, thread="i", **_INTERVIEW), _sent("decision", 9, text))

    (application,) = store.applications()
    assert application.current_status == status


def test_offer_after_withdrawal_reopens_and_can_be_declined(store: ApplicationStore) -> None:
    """The candidate's latest decision wins when an employer comes back with an offer."""
    offer = {"subject": "Your Acme offer", "content":
             "Congratulations again on your offer for the Software Engineer Intern role at Acme."}
    _ingest_all(
        store, _email("receipt", 0, thread="r", **_RECEIPT),
        _email("other", 1, thread="o", subject="Thank you for applying to Acme",
               content="We received your application for the Data Analyst Intern role at Acme."),
        _email("invite", 5, thread="i", **_INTERVIEW),
        _sent("withdraw", 6, "Hi Pat,\n\nThanks for the Acme update, but I respectfully decline."),
        _email("offer", 8, thread="f", **offer),
        _sent("decline", 9, "Hi Pat,\n\nI must respectfully decline this opportunity at Acme."),
    )

    statuses = {app.role: app.current_status for app in store.applications()}
    assert statuses == {"Software Engineer Intern": ApplicationStatus.DECLINED,
                        "Data Analyst Intern": ApplicationStatus.SUBMITTED}


def test_untitled_receipt_starts_the_application_it_precedes(store: ApplicationStore) -> None:
    """A receipt without a title supplies the applied date of its later interview."""
    receipt = _email("receipt", 0, thread="r", subject="Thank you for applying to Acme",
                     content="Thank you for applying to Acme.")
    _ingest_all(store, receipt, _email("invite", 5, thread="i", **_INTERVIEW))

    (application,) = store.applications()
    assert application.date_applied == receipt.received_at
    assert application.current_status == ApplicationStatus.INTERVIEW


def test_unrelated_sent_mail_is_not_retained(tmp_path: Path) -> None:
    """Personal mail is marked processed without keeping its text on disk."""
    path = tmp_path / "store.sqlite"
    state = ApplicationStore(path)
    _ingest_all(state, _sent("personal", 0, "Dinner at eight, private-detail", subject="private-subject"))
    assert state.is_processed("personal")
    assert state.applications() == []
    state.close()
    assert b"private-" not in path.read_bytes()


def test_receipt_describing_later_stages_stays_submitted(store: ApplicationStore) -> None:
    """A receipt that outlines the interview process is not an interview."""
    _ingest_all(store, _email(
        "outline", subject="Acme - Application Received", sender="Acme Recruiting <jobs@acme.example>",
        content="We received your application for the Software Engineer Intern position. Selected "
                "candidates get an invitation from Acme for the final round.",
    ))
    (application,) = store.applications()
    assert application.current_status == ApplicationStatus.SUBMITTED


@pytest.mark.parametrize(("sender", "subject", "company"), [
    ("no-reply@acmehq.example", "Thanks for applying, Sam!", "Acme"),
    ("HackerRank for Acme <support@hackerrankforwork.com>", "Thanks for applying!", "Acme"),
    ("CodeSignal <no-reply@codesignal.com>", "Assessment completed: Acme Coding Assessment", "Acme"),
])
def test_employer_is_named_from_the_sender(sender: str, subject: str, company: str) -> None:
    """Receipts that never state the employer in a template still identify it."""
    email = _email("brand", sender=sender, subject=subject,
                   content="Thank you for applying. You have completed your assessment. The Acme team")
    decision = JobApplicationExtractor(rules_only=True).extract_from_email(email)
    assert decision.event is not None
    assert decision.event.employer == company


@pytest.mark.parametrize("content", [
    "Thank you for your interest. Your application for the Software Engineer Intern is currently under review.",
    "You have successfully submitted your application for the Software Engineer Intern role. Interviews are "
    "planned to take place anywhere from 60 to 120 days after assessments are completed.",
    "Thank you for applying for the Software Engineer Intern role. If your application stands out, you'll "
    "receive an invitation to complete an online assessment. The results help determine who will be invited "
    "to interviews with the team.",
    "Thank you for applying for the Software Engineer Intern role. Selected candidates will be invited to "
    "complete an online assessment.",
    "Your recruiter has some questions about your application for the Software Engineer Intern role.",
])
def test_confirmations_are_not_later_stages(store: ApplicationStore, content: str) -> None:
    """Review notices, forms, and process outlines leave an application merely submitted."""
    _ingest_all(store, _email("receipt", subject="Your application to Acme", content=content,
                              sender="Acme Recruiting <jobs@acme.example>"))
    (application,) = store.applications()
    assert application.role == "Software Engineer Intern"
    assert application.current_status == ApplicationStatus.SUBMITTED


def test_real_assessment_invitation_still_advances(store: ApplicationStore) -> None:
    """The stricter wording rules must keep genuine invitations."""
    _ingest_all(store, _email(
        "invite", subject="Next steps with Acme", sender="Acme Recruiting <jobs@acme.example>",
        content="Thank you for applying for the Software Engineer Intern role. We would like to invite "
                "you to complete an online assessment within 7 days.",
    ))
    (application,) = store.applications()
    assert application.current_status == ApplicationStatus.ASSESSMENT


def test_status_points_to_the_email_that_set_it(store: ApplicationStore) -> None:
    """An assessment receipt after an interview invite must not be offered as its proof."""
    _ingest_all(
        store, _email("receipt", 0, thread="r", **_RECEIPT), _email("invite", 5, thread="i", **_INTERVIEW),
        _email("assessed", 7, thread="a", subject="Thanks for taking the Acme assessment",
               content="Thank you for completing the assessment for the Software Engineer Intern role."),
    )
    (application,) = store.applications()
    assert application.source_message_ids[-1] == "assessed"
    assert application.status_message_id == "invite"


def test_threaded_receipts_for_variant_titles_stay_separate(store: ApplicationStore) -> None:
    """Gmail threads identical receipts, but each names its own job."""
    _ingest_all(store, *(
        _email(f"receipt-{index}", index, thread="shared", subject="Thank you for applying to Acme",
               content=f"Your application has been received for {title}. We will review it soon.")
        for index, title in enumerate(("Software Engineer, Intern", "Software Engineer, Thrive Intern"))
    ))
    assert {app.role for app in store.applications()} == {
        "Software Engineer, Intern", "Software Engineer, Thrive Intern",
    }


def _receipt(message_id: str, day: int) -> EmailMessage:
    return _email(message_id, day, thread=message_id, subject="Thank you for applying to Acme",
                  content="Thanks for applying to Acme. If your application seems like a good fit "
                          "for the position we will contact you soon.")


def _rejection(message_id: str, day: int, role: str) -> EmailMessage:
    return _email(message_id, day, thread=message_id, subject="Acme Application Update",
                  content=f"Thank you for your interest in the {role} position at Acme. "
                          "We have decided not to move forward with your application.")


def test_untitled_receipts_merge_until_mail_tells_them_apart(store: ApplicationStore) -> None:
    """Receipts naming no job are one application until later mail names two."""
    _ingest_all(store, _receipt("one", 0), _receipt("two", 10))
    (application,) = store.applications()
    assert application.role is None
    assert len(application.source_message_ids) == 2

    _ingest_all(store, _rejection("no-dev", 1, "Software Developer Intern"),
                _rejection("no-platform", 15, "Platform Engineer Intern"))
    assert {app.role: app.source_message_ids for app in store.applications()} == {
        "Software Developer Intern": ["one", "no-dev"],
        "Platform Engineer Intern": ["two", "no-platform"],
    }


def test_untitled_receipt_after_a_rejection_is_a_new_application(store: ApplicationStore) -> None:
    """Applying again after a decision must not vanish into the decided application."""
    _ingest_all(store, _receipt("first", 0), _rejection("no", 12, "Software Developer Intern"),
                _receipt("again", 50))
    assert sorted(app.current_status.value for app in store.applications()) == [
        "REJECTED", "SUBMITTED",
    ]


def test_untitled_assessment_joins_the_latest_application(store: ApplicationStore) -> None:
    """An assessment names no job but follows the application it tests for."""
    _ingest_all(
        store, _email("older", 0, thread="o", subject="Thank you for applying to Acme",
                      content="We received your application for the Data Analyst Intern role at Acme."),
        _email("newer", 20, thread="n", **_RECEIPT),
        _email("test", 24, thread="t", subject="Your Acme HackerRank Invitation",
               sender="Acme Hiring Team <support@hackerrankforwork.com>",
               content="We would like to invite you to complete an online assessment."),
    )
    assert {app.role: app.current_status for app in store.applications()} == {
        "Data Analyst Intern": ApplicationStatus.SUBMITTED,
        "Software Engineer Intern": ApplicationStatus.ASSESSMENT,
    }


@pytest.mark.parametrize(("subject", "content", "status"), [
    ("You are invited to an On-Demand Interview with Acme",
     "You are invited to complete an on-demand interview for the Software Engineer Intern role.",
     ApplicationStatus.ASSESSMENT),
    ("Interview with Acme", "You are invited to interview for the Software Engineer Intern role "
     "with two of our engineers.", ApplicationStatus.INTERVIEW),
    ("Acme Application Update", "Thanks for applying for the Software Engineer Intern role. We've "
     "reviewed your application and at this time we don't have a match.", ApplicationStatus.REJECTED),
    ("Thank you for applying to Acme", "We are no longer hiring for 2026 Software Engineer Interns "
     "at this time. If you applied for additional roles, we will reach out separately.",
     ApplicationStatus.REJECTED),
    ("Update on your Acme application", "We will not be moving forward with your application for the "
     "role Software Engineer Intern (Ads) - 2027 Summer .\u200bIf you're in the process of other "
     "applications at Acme, stay tuned.", ApplicationStatus.REJECTED),
])
def test_outcome_wording(
    store: ApplicationStore, subject: str, content: str, status: ApplicationStatus,
) -> None:
    """Recorded interviews are assessments, and soft rejections are rejections."""
    _ingest_all(store, _email("mail", subject=subject, content=content,
                              sender="Acme Recruiting <jobs@acme.example>"))
    (application,) = store.applications()
    assert application.current_status == status
    assert application.role is not None and "Software Engineer Intern" in application.role


def test_untitled_rejection_closes_the_only_open_application(store: ApplicationStore) -> None:
    """With earlier applications already decided, a bare rejection has one possible target."""
    _ingest_all(
        store, _receipt("first", 0), _rejection("no", 12, "Software Developer Intern"),
        _receipt("again", 50),
        _email("bare", 60, thread="bare", subject="Your Application to Acme",
               content="After reviewing your application to Acme, we have decided not to move forward."),
    )
    assert [app.current_status for app in store.applications()] == [ApplicationStatus.REJECTED] * 2


def test_calendar_reminder_is_not_an_interview_invitation() -> None:
    """Google Calendar's own domain must not become the employer."""
    email = _email("reminder", subject="Reminder: Interview with Acme @ Mon 10:40am",
                   sender='"pat@acme.example (Google Calendar)" <calendar-notification@google.com>',
                   content="You have an upcoming appointment. Interview invitation.")
    decision = JobApplicationExtractor(rules_only=True).extract_from_email(email)
    assert decision.classification.email_type == EmailType.CALENDAR_EVENT
    assert decision.event is None


def test_it_roles_are_not_mistaken_for_the_pronoun() -> None:
    """"IT Solutions Intern" is a title although "it ..." starts ordinary prose."""
    email = _rejection("it-role", 0, "IT Solutions Intern")
    decision = JobApplicationExtractor(rules_only=True).extract_from_email(email)
    assert decision.event is not None
    assert decision.event.role == "IT Solutions Intern"
