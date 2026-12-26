"""Validated recruiting facts and conservative identity normalization.

Email classifications are not applications. A recruiting event is one immutable
observation; an application is a replayable projection of associated observations.
Unknown identity fields remain ``None`` and confidence never substitutes for proof.
"""

import re
import unicodedata
from datetime import datetime, timezone
from enum import Enum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator

Confidence = Annotated[float, Field(ge=0.0, le=1.0, strict=True)]
Identifier = Annotated[StrictStr, Field(min_length=1, pattern=r"\S")]


class EmailType(str, Enum):
    """The finite relevance vocabulary accepted by the recruiting pipeline."""

    APPLICATION_EVENT = "APPLICATION_EVENT"
    CAREER_EVENT = "CAREER_EVENT"
    JOB_RECOMMENDATION = "JOB_RECOMMENDATION"
    NEWSLETTER = "NEWSLETTER"
    CALENDAR_EVENT = "CALENDAR_EVENT"
    MARKETING = "MARKETING"
    PERSONAL_EMAIL = "PERSONAL_EMAIL"
    UNRELATED = "UNRELATED"
    UNKNOWN = "UNKNOWN"


class EventType(str, Enum):
    """One observable recruiting action, never an invented free-form status."""

    APPLICATION_SUBMITTED = "APPLICATION_SUBMITTED"
    APPLICATION_RECEIVED = "APPLICATION_RECEIVED"
    SCREENING = "SCREENING"
    QUESTIONNAIRE = "QUESTIONNAIRE"
    ASSESSMENT_INVITED = "ASSESSMENT_INVITED"
    ASSESSMENT_COMPLETED = "ASSESSMENT_COMPLETED"
    RECRUITER_SCREEN_INVITED = "RECRUITER_SCREEN_INVITED"
    RECRUITER_SCREEN_SCHEDULED = "RECRUITER_SCREEN_SCHEDULED"
    INTERVIEW_INVITED = "INTERVIEW_INVITED"
    INTERVIEW_SCHEDULED = "INTERVIEW_SCHEDULED"
    INTERVIEW_COMPLETED = "INTERVIEW_COMPLETED"
    FINAL_ROUND_INVITED = "FINAL_ROUND_INVITED"
    FINAL_ROUND_COMPLETED = "FINAL_ROUND_COMPLETED"
    OFFER = "OFFER"
    OFFER_ACCEPTED = "OFFER_ACCEPTED"
    OFFER_DECLINED = "OFFER_DECLINED"
    REJECTED = "REJECTED"
    WITHDRAWN = "WITHDRAWN"
    APPLICATION_CLOSED = "APPLICATION_CLOSED"
    FOLLOW_UP = "FOLLOW_UP"
    CANDIDATE_UPDATE = "CANDIDATE_UPDATE"
    OTHER_APPLICATION_EVENT = "OTHER_APPLICATION_EVENT"


class ApplicationStatus(str, Enum):
    """Human-facing application states independent of spreadsheet labels."""

    UNKNOWN = "UNKNOWN"
    SUBMITTED = "SUBMITTED"
    ASSESSMENT = "ASSESSMENT"
    RECRUITER_SCREEN = "RECRUITER_SCREEN"
    INTERVIEW = "INTERVIEW"
    FINAL_ROUND = "FINAL_ROUND"
    OFFER = "OFFER"
    ACCEPTED = "ACCEPTED"
    DECLINED = "DECLINED"
    REJECTED = "REJECTED"
    WITHDRAWN = "WITHDRAWN"
    CLOSED = "CLOSED"


_UNKNOWN_VALUES = frozenset(
    {"", "unknown", "n/a", "na", "none", "null", "not specified", "not available",
     "not provided", "not mentioned", "not found", "swe default", "default (input manually)"}
)

COMPANY_ALIASES: dict[str, str] = {
    "capitalone": "Capital One",
    "jpmorganchase": "JPMorgan Chase",
    "jpmorganchaseco": "JPMorgan Chase",
    "jpmorganchaseandco": "JPMorgan Chase",
    "jpmorgan": "JPMorgan Chase",
    "l3harris": "L3Harris",
    "l3harristechnologies": "L3Harris",
    "northropgrumman": "Northrop Grumman",
    "thedeshawgroup": "D. E. Shaw",
    "deshawgroup": "D. E. Shaw",
    "deshaw": "D. E. Shaw",
    "cvshealth": "CVS Health",
    "activision": "Activision Blizzard King",
    "amex": "American Express",
    "thebose": "Bose",
    "thewikimediafoundation": "Wikimedia Foundation",
    "charlesschwabcorporation": "Charles Schwab",
    "chicagotradingcompanyctc": "Chicago Trading Company",
    "ctccampus": "Chicago Trading Company",
    "ctc": "Chicago Trading Company",
    "riotgames": "Riot Games",
    "ngc": "Northrop Grumman",
    "att": "AT&T",
    "rivianautomotive": "Rivian",
    "andurilindustries": "Anduril",
    "skhynixmemorysolutionsamerica": "SK hynix",
    "deltaairlines": "Delta",
    "goldmansachs": "Goldman Sachs",
    "pncbank": "PNC",
    "truistbank": "Truist",
    "snap": "Snap",
    "tmobile": "T-Mobile",
    "sbdinc": "Stanley Black & Decker",
    "tdwilliamson": "T.D. Williamson",
    "freddiemac": "Freddie Mac",
    "sonyglobal": "Sony",
    "sonyinteractiveentertainment": "Sony",
    "medtronic": "Medtronic",
    "nike": "Nike",
    "hersheys": "The Hershey Company",
}
_LEGAL_SUFFIX = re.compile(
    r"(?:,?\s+)(?:incorporated|corporation|limited|inc|llc|ltd|corp|gmbh|plc)\.?$",
    re.IGNORECASE,
)


def canonical_company(name: str) -> str:
    """Canonicalize an already identified employer; never infer one from a domain.

    Alias lookup tolerates punctuation and spacing. Only terminal legal suffixes
    are removed for unknown employers; their spelling and capitalization survive.
    """
    cleaned = " ".join(unicodedata.normalize("NFKC", name).split()).strip(" ,")
    if cleaned.casefold() in _UNKNOWN_VALUES:
        return ""
    while _LEGAL_SUFFIX.search(cleaned):
        cleaned = _LEGAL_SUFFIX.sub("", cleaned).rstrip(" ,")
    if cleaned.casefold() in _UNKNOWN_VALUES:
        return ""
    key = re.sub(r"[^\w]", "", cleaned.casefold())
    return COMPANY_ALIASES.get(key, cleaned)


def normalized_role(name: str) -> str:
    """Normalize spelling, not identity: preserve years, seasons, levels and tracks.

    SWE and software engineering are common title variants, while STEP, AI,
    cybersecurity, C++, C#, and recruiting-cycle years remain distinguishing facts.
    The returned value is a comparison key, not a fabricated display title.
    """
    normalized = unicodedata.normalize("NFKC", name).casefold().strip()
    if normalized in _UNKNOWN_VALUES:
        return ""
    normalized = normalized.replace("c++", " cpp ").replace("c#", " csharp ")
    normalized = re.sub(r"\bswe\b", "software engineer", normalized)
    normalized = re.sub(r"\bse intern\b", "software engineer intern", normalized)
    normalized = re.sub(r"\bsde\b", "software development engineer", normalized)
    normalized = re.sub(r"\bdev engineer\b", "development engineer", normalized)
    normalized = re.sub(r"\bsoftware engineering\b", "software engineer", normalized)
    normalized = re.sub(r"\binternship\b", "intern", normalized)
    normalized = normalized.replace("&", " and ")
    return " ".join(re.sub(r"[^\w]+", " ", normalized).split())


def _utc(value: datetime) -> datetime:
    """Reject ambiguous naive timestamps and normalize aware timestamps to UTC."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Recruiting timestamps must include a timezone")
    return value.astimezone(timezone.utc)


class _RecruitingModel(BaseModel):
    """Reject unexpected fields and prohibit reassignment of validated facts."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class EmailClassification(_RecruitingModel):
    """A relevance decision tied to exactly one source message."""

    message_id: Identifier
    email_type: EmailType
    confidence: Confidence
    reason: StrictStr
    source: StrictStr | None = None


class RecruitingEvent(_RecruitingModel):
    """One immutable observation and its source metadata, including uncertain facts."""

    message_id: Identifier
    thread_id: StrictStr | None = None
    employer: StrictStr | None = None
    employer_confidence: Confidence = 0.0
    role: StrictStr | None = None
    raw_role: StrictStr | None = None
    normalized_role: StrictStr | None = None
    role_confidence: Confidence = 0.0
    requisition_id: StrictStr | None = None
    ats_application_id: StrictStr | None = None
    location: StrictStr | None = None
    event_type: EventType
    event_confidence: Confidence
    received_at: datetime
    sender_name: StrictStr | None = None
    sender_email: StrictStr | None = None
    sender_domain: StrictStr | None = None
    platform: StrictStr | None = None
    evidence: list[StrictStr] = Field(default_factory=list, strict=True)
    raw_subject: StrictStr = ""
    email_link: StrictStr = ""
    raw_company: StrictStr | None = None

    @field_validator(
        "thread_id", "employer", "role", "raw_role", "normalized_role",
        "requisition_id", "ats_application_id",
        "location", "sender_name", "sender_email", "sender_domain", "platform", "raw_company",
    )
    @classmethod
    def preserve_unknown(cls, value: str | None) -> str | None:
        """Represent blank/placeholder identities as absent rather than matchable."""
        if value is None:
            return None
        value = value.strip()
        return None if value.casefold() in _UNKNOWN_VALUES else value

    @field_validator("received_at")
    @classmethod
    def received_in_utc(cls, value: datetime) -> datetime:
        """Use one comparable UTC timestamp for each immutable message identity."""
        return _utc(value)


class ExtractionProvenance(_RecruitingModel):
    """Field-level evidence and parser adjustments retained with each decision."""

    event_source: StrictStr | None = None
    event_evidence: StrictStr | None = None
    employer_source: StrictStr | None = None
    employer_evidence: StrictStr | None = None
    role_source: StrictStr | None = None
    role_evidence: StrictStr | None = None
    requisition_source: StrictStr | None = None
    requisition_evidence: StrictStr | None = None
    model_relevance_confidence: Confidence | None = None
    confidence_normalizations: list[StrictStr] = Field(default_factory=list)
    discarded_non_application_fields: list[StrictStr] = Field(default_factory=list)
    rejected_employer_candidate: StrictStr | None = None
    rejected_role_candidate: StrictStr | None = None
    rejected_requisition_candidate: StrictStr | None = None


class ExtractionDecision(_RecruitingModel):
    """Classification plus at most one event, or an explicit abstention reason."""

    classification: EmailClassification
    event: RecruitingEvent | None = None
    review_reason: StrictStr | None = None
    provenance: ExtractionProvenance = Field(default_factory=ExtractionProvenance)


class Application(_RecruitingModel):
    """Deterministic application projection derived from accepted source events."""

    application_id: Identifier
    company: Identifier
    role: StrictStr | None = None
    requisition_id: StrictStr | None = None
    ats_application_id: StrictStr | None = None
    location: StrictStr | None = None
    date_applied: datetime | None = None
    current_status: ApplicationStatus = ApplicationStatus.UNKNOWN
    last_updated: datetime
    latest_event: EventType
    source_message_ids: list[Identifier] = Field(default_factory=list, strict=True)
    status_message_id: Identifier | None = None
    confidence: Confidence = 0.0
    review_required: bool = Field(default=False, strict=True)

    @field_validator("last_updated", "date_applied")
    @classmethod
    def dates_in_utc(cls, value: datetime | None) -> datetime | None:
        """Keep application chronology independent of local timezone settings."""
        return None if value is None else _utc(value)
