"""Find the job title an email states, whatever sentence it is wrapped in.

Employers phrase receipts differently, but a title is recognizable by three
things together: it follows wording such as "apply to" or "your interest in",
it starts like a name, and it contains a job noun ("Intern", "Engineer").
"""

import re
from dataclasses import dataclass

#: Posting numbers as employers write them: 01234567, R123456, REQ123456, 123456BR.
_ID = r"(?:REQ-?|RQ-?|JR-?|R-?)?\d{5,}(?:[A-Z]{1,2})?"
_LEADING_ID = re.compile(rf"^\s*(?:the\s+)?\(?\s*({_ID})\b\s*(?:[-–—:,]\s*)?(?=\S)")
_TRAILING_ID = re.compile(rf"(?:\s*[,–—-]\s*|\s+)({_ID}|\d{{4}}-\d{{5,}})\s*$")
_TRAILING_NOTE = re.compile(
    r"\s*\((?:open|evergreen|clone|"
    r"(?:job\s*(?:id|number)|id|requisition)\s*[:#]*\s*#?\w[\w-]*|[A-Z]?-?\d{5,})\)?\s*$",
    re.IGNORECASE,
)

_LEAD = re.compile(
    r"\b(?i:appl(?:y|ied|ying|ication)\s+(?:to|for)(?:\s+job)?|submission\s+(?:to|for)|"
    r"interest(?:ed)?\s+in|consideration\s+for|candidacy\s+for|received\s+for|"
    r"exploring|regarding|hiring\s+for|(?:position|role)\s+of|open\s+position|submitted\s+to|"
    r"following\s+(?:role|position)s?|following\s+applications?|status\s+for|update\s+for|"
    r"assessments?\s+for|a\s+good\s+fit\s+for|team\s+at\s+[\w&.' -]{2,40}?\s+as|"
    r"job\s+application:\s*[^¶–—-]{3,60}[–—-])"
    r"\s*(?::\s*¶?|\()?\s*['\"]?\s*(?i:(?:the|our|an|a)\s+(?!following\b))?"
    r"(?i:(?:role|position)(?:\s+of)?\s*(?::\s*|\s))?"
)
#: Where a title ends. Case matters: "at Acme" ends one, "at" inside prose does not.
_STOP = re.compile(
    r"\s*(?:"
    r"\b(?:role|position|opening|opportunit(?:y|ies)|posting|job|event)\b|"
    r"\b(?:at|with)\s+(?:[A-Z]|us\b)|\bhere\s+at\b|\bat\s+this\s+time\b|"
    r"\b(?:has|have|had|was|were|is|are)\b|"
    r"\band\s+(?:for|your|we|are|have|will)\b|"
    r"\b(?:Thank|Thanks|Dear|Hi|Hello|We|We've|We're|You|Your|If|Please|What|Our|Due|This)\b|"
    r"\b(?:we|you|if|please|for\s+which|which|that|within|via|because)\b|"
    r"(?<!\bJr)(?<!\bSr)(?<!\bInc)(?<!\b[A-Z])[.](?=\s*[A-Z]|\s*$|\s*¶)|"
    r"[!?;¶]|['\"](?=[\s.,]|$)|"
    r"\bon\s+(?:\d|[A-Z][a-z]+\s+\d)|\bClick\b|$)"
)
JOB_NOUN = re.compile(
    r"\b(?:intern(?:ship)?s?|co-?ops?|engineers?|developers?|analysts?|scientists?|"
    r"designers?|researchers?|architects?|associates?|apprentice(?:ship)?)\b",
    re.IGNORECASE,
)
_EMPLOYER_PREFIX = re.compile(
    r"^(?:[A-Z][\w&.' -]{1,40}?'s\s+|[A-Z][\w&. -]{1,40},\s+Inc\.\s+|"
    r"[A-Z][\w&.]*(?:\s+[A-Z][\w&.]*){0,3}\s+and\s+the\s+|"
    r"[A-Z][\w&. -]{2,60}\s+(?:Site|Portal|Page)\s+for\s+the\s+)"
)
_MAX_WORDS = 20


@dataclass(frozen=True)
class FoundTitle:
    """A stated title, the wording around it, and the posting number beside it."""

    title: str
    evidence: str
    posting_id: str | None


def strip_posting_ids(value: str) -> str:
    """Remove posting numbers and status notes written around a title."""
    while True:
        cleaned = _LEADING_ID.sub("", value, count=1)
        cleaned = _TRAILING_NOTE.sub("", cleaned)
        cleaned = _TRAILING_ID.sub("", cleaned).strip(" \t,")
        if cleaned.count(")") > cleaned.count("(") and cleaned.endswith(")"):
            cleaned = cleaned[:-1].rstrip()
        if cleaned == value or not cleaned:
            return cleaned or value
        value = cleaned


def _posting_id(value: str) -> str | None:
    match = (_LEADING_ID.search(value) or _TRAILING_ID.search(value)
             or re.search(r"\((?:[^()]*?[:#]\s*)?(\d{5,})\)", value))
    return match.group(1) if match else None


def _as_title(raw: str, evidence: str) -> FoundTitle | None:
    title = _EMPLOYER_PREFIX.sub("", strip_posting_ids(raw.strip(" \t:-–—|'\"")))
    title = strip_posting_ids(title)
    if (not re.match(r"[A-Z0-9\[(]", title) or len(title.split()) > _MAX_WORDS
            or not JOB_NOUN.search(title) or re.match(r"\(\w+\)\s*$", title)):
        return None
    return FoundTitle(title, " ".join(evidence.split()), _posting_id(raw))


def find_titles(subject: str, body: str) -> list[FoundTitle]:
    """Return stated titles, body sentences first, in reading order.

    Args:
        subject: Email subject.
        body: Newest visible message text.
    """
    found: list[FoundTitle] = []
    # Only a blank line separates paragraphs; single breaks are hard wraps.
    text = re.sub(r"\s+", " ", re.sub(r"\n\s*\n", " ¶ ", body))
    for source in (text, subject):
        for lead in _LEAD.finditer(source):
            stop = _STOP.search(source, lead.end())
            end = stop.start() if stop else len(source)
            title = _as_title(source[lead.end():end], source[lead.start():end])
            if title:
                found.append(title)
    # Subjects also list the title as its own segment: "Status Update - R123 Title".
    segments = re.split(r"\s+[-–—|]\s+", subject)
    for index in range(1, len(segments)):
        title = _as_title(" - ".join(segments[index:]), subject)
        if title and JOB_NOUN.search(segments[index]):
            found.append(title)
            break
    return found
