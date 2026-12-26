"""Conservative, evidence-based recruiting rules over the newest message only."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from email.utils import parseaddr
from functools import lru_cache
from html import unescape
from html.parser import HTMLParser
from urllib.parse import urlsplit

from lazy_email.llm.titles import JOB_NOUN, find_titles, strip_posting_ids
from lazy_email.models.email import EmailMessage
from lazy_email.models.recruiting import (
    EmailClassification,
    EmailType,
    EventType,
    ExtractionDecision,
    ExtractionProvenance,
    RecruitingEvent,
    canonical_company,
    normalized_role,
)

# Providers describe delivery infrastructure, not the employer receiving an application.
PROVIDER_DOMAINS: dict[str, str] = {
    "ashbyhq.com": "Ashby",
    "myworkday.com": "Workday",
    "myworkdayjobs.com": "Workday",
    "workday.com": "Workday",
    "greenhouse.io": "Greenhouse",
    "greenhouse-mail.io": "Greenhouse",
    "lever.co": "Lever",
    "hire.lever.co": "Lever",
    "eu-mails.lever.co": "Lever",
    "yello.co": "Yello",
    "ripplematch.com": "RippleMatch",
    "pymetrics.com": "pymetrics",
    "hackerrank.com": "HackerRank",
    "hackerrankforwork.com": "HackerRank",
    "modernhire.com": "ModernHire",
    "successfactors.com": "SuccessFactors",
    "successfactors.eu": "SuccessFactors",
    "smartrecruiters.com": "SmartRecruiters",
    "qualtrics.com": "Qualtrics",
    "eightfold.ai": "Eightfold",
    "codesignal.com": "CodeSignal",
    "codility.com": "Codility",
    "hirevue.com": "HireVue",
    "icims.com": "iCIMS",
}
EMPLOYER_DOMAINS: dict[str, str] = {
    "ibm.com": "IBM",
    "capitalone.com": "Capital One",
    "jpmorgan.com": "JPMorgan Chase",
    "jpmchase.com": "JPMorgan Chase",
    "l3harris.com": "L3Harris",
    "northropgrumman.com": "Northrop Grumman",
    "coinbase.com": "Coinbase",
    "micron.com": "Micron",
    "att.com": "AT&T",
    "blackstone.com": "Blackstone",
    "roblox.com": "Roblox",
    "google.com": "Google",
    "imc.com": "IMC",
    "deshaw.com": "D. E. Shaw",
    "godaddy.com": "GoDaddy",
    "hudson-trading.com": "Hudson River Trading",
    "honeywell.com": "Honeywell",
    "sony.com": "Sony",
    "chicagotrading.com": "Chicago Trading Company",
    "intelligencecareers.gov": "National Security Agency",
    "americanexpress.com": "American Express",
    "amazon.com": "Amazon",
    "amazon.jobs": "Amazon",
    "gs.com": "Goldman Sachs",
}
MIN_CONFIDENCE = 0.60
_TEXT_LIMIT = 20000


def _search(pattern: str, text: str) -> re.Match[str] | None:
    """Search case-insensitively without crossing paragraph boundaries implicitly."""
    return re.search(pattern, text, re.IGNORECASE)


def _domain_value(domain: str | None, registry: dict[str, str]) -> str | None:
    """Resolve an exact domain or its subdomain, never a misleading suffix."""
    if domain:
        for suffix, value in registry.items():
            if domain == suffix or domain.endswith("." + suffix):
                return value
    return None


def _link_domain(link: str) -> str | None:
    """Treat malformed untrusted link targets as missing identity evidence."""
    try:
        return urlsplit(link).hostname
    except ValueError:
        return None


def provider_name(company: str) -> str | None:
    """Recognize provider brands when validating employer candidates."""
    key = re.sub(r"[^a-z0-9]", "", company.casefold())
    return _PROVIDER_NAMES.get(key)


_PROVIDER_NAMES = {
    re.sub(r"[^a-z0-9]", "", name.casefold()): name
    for name in PROVIDER_DOMAINS.values()
}
_PROVIDER_NAMES.update({
    re.sub(r"[^a-z0-9]", "", name.casefold()): name
    for name in ("Docusign", "DocuSign", "SignNow", "Adobe Sign", "Criteria",
                 "Talview", "Willo", "SparkHire", "Alva Labs", "CodinGame")
})


class _NewestHTML(HTMLParser):
    """Extract visible text while discarding quoted history and HTML signatures."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.links: list[str] = []
        self._stack: list[tuple[str, bool]] = []
        self._hidden = 0
        self._terminated = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Track excluded containers and preserve readable block boundaries."""
        attributes = dict(attrs)
        marker = " ".join((attributes.get("class") or "", attributes.get("id") or ""))
        if _search(r"divRplyFwdMsg|appendonsend", marker):
            self._terminated = True
        hidden = tag in {"blockquote", "script", "style", "head"} or bool(
            _search(r"gmail_quote|yahoo_quoted|gmail_signature|moz-signature|divRplyFwdMsg", marker)
        )
        if tag not in {"br", "img", "hr", "meta", "link", "input", "wbr"}:
            self._stack.append((tag, hidden))
            self._hidden += int(hidden)
        if self._hidden or self._terminated:
            return
        if tag in {"p", "div", "br", "li", "tr", "hr"}:
            self.parts.append("\n")
        if tag == "a" and attributes.get("href"):
            self.links.append(attributes["href"] or "")

    def handle_endtag(self, tag: str) -> None:
        """Leave a container without leaking nested quoted content."""
        for index in range(len(self._stack) - 1, -1, -1):
            if self._stack[index][0] == tag:
                self._hidden -= sum(int(hidden) for _, hidden in self._stack[index:])
                del self._stack[index:]
                break
        if not self._hidden and tag in {"p", "div", "li", "tr"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        """Retain text only from the current visible message."""
        if not self._hidden and not self._terminated:
            self.parts.append(data)


def _visible(text: str) -> str:
    """Replace zero-width spacers, which otherwise glue sentences together."""
    return re.sub(r"[\u200c-\u200f\ufeff]", "", text.replace("\u200b", " "))


@lru_cache(maxsize=256)
def newest_content(content: str) -> tuple[str, tuple[str, ...]]:
    """Strip quotations, signatures, and legal footers before recognizing events."""
    links: list[str] = []
    if _search(r"</?(?:html|body|div|p|br|blockquote|table|a)\b", content):
        parser = _NewestHTML()
        parser.feed(content)
        parser.close()
        content = "".join(parser.parts)
        links = parser.links
    # Invisible spacers separate or pad words; none of them carries meaning.
    content = _visible(unescape(content))
    content = content.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    content = content.replace("’", "'").replace("‘", "'")
    lines: list[str] = []
    source_lines = content.splitlines()
    for index, line in enumerate(source_lines):
        stripped = line.strip()
        if _search(
            r"^(?:On .{3,300}wrote:|[-_]{2,}\s*(?:Original|Forwarded) Message|"
            r"Begin forwarded message:|From:\s*.+(?:@|<)|Sent from my |"
            r"This (?:email|message) (?:and any attachments )?(?:is confidential|contains confidential)|"
            r"Confidentiality notice|You (?:are receiving|received) this (?:email|message) because)",
            stripped,
        ):
            links.clear()
            break
        if stripped == "--":
            if (index < 3 and index + 1 < len(source_lines)
                    and re.fullmatch(r"\[[^\]\n]{2,80}\]", source_lines[index + 1].strip())):
                continue
            links.clear()
            break
        if _search(
            r"^(?:Best(?: regards)?|Kind regards|Regards|Sincerely|Warm regards|Cheers|Thanks)[,!]?$", stripped
        ):
            links.clear()
            break
        if stripped.startswith(">"):
            continue
        lines.append(line)
    text = "\n".join(lines).strip()[:_TEXT_LIMIT]
    # HTML link targets are retained only as supporting identity evidence, never event text.
    links.extend(re.findall(r"https?://[^\s<>\"')]+", text))
    return text, tuple(dict.fromkeys(links))


@dataclass(frozen=True)
class PreparedEmail:
    """Immutable, inexpensive inputs shared by classifier and event extraction."""

    subject: str
    body: str
    event_text: str
    sender_name: str | None
    sender_email: str | None
    sender_domain: str | None
    platform: str | None
    links: tuple[str, ...]
    sent: bool
    recipient: str = ""


def prepare_email(email: EmailMessage) -> PreparedEmail:
    """Separate sender/provider identity and prevent reply subjects replaying old events."""
    body, links = newest_content(email.content)
    name, address = parseaddr(email.sender)
    domain = address.rsplit("@", 1)[1].casefold() if "@" in address else None
    subject = " ".join(_visible(email.subject).replace("’", "'").split())
    reply = bool(_search(r"^\s*(?:re|fw|fwd)\s*:", subject))
    platform = _domain_value(domain, PROVIDER_DOMAINS)
    if not platform:
        for link in links:
            platform = _domain_value(_link_domain(link), PROVIDER_DOMAINS)
            if platform:
                break
    if not platform:
        for brand in dict.fromkeys(PROVIDER_DOMAINS.values()):
            if _search(r"\b" + re.escape(brand) + r"\b", body):
                platform = brand
                break
    return PreparedEmail(
        subject=subject,
        body=body,
        event_text=body if reply else subject + "\n" + body,
        sender_name=name or None,
        sender_email=address or None,
        sender_domain=domain,
        platform=platform,
        links=links,
        sent="SENT" in email.labels,
        recipient=email.recipient,
    )


def received_at(email: EmailMessage) -> datetime:
    """Use immutable Gmail time, with UTC normalization for legacy date-only fixtures."""
    timestamp = email.received_at or email.date_sent
    return timestamp.replace(tzinfo=timezone.utc) if timestamp.tzinfo is None else timestamp


@dataclass(frozen=True)
class EventSignal:
    """One affirmed current action, with the matcher that supplied its evidence."""

    event_type: EventType
    confidence: float
    evidence: str
    source: str | None = None


_EVENT_PATTERNS: tuple[tuple[str, EventType, str], ...] = (
    ("EVENT_OFFER_ACCEPTED", EventType.OFFER_ACCEPTED, r"(?:your (?:acceptance of (?:our|the) offer|offer acceptance)|you have accepted (?:our|the) offer|we're so glad you'd like to join us)"),
    ("EVENT_OFFER_DECLINED", EventType.OFFER_DECLINED, r"(?:you (?:have )?declined (?:our|the) offer|confirm.{0,30}your decision to decline)"),
    ("EVENT_EXPLICIT_WITHDRAWAL", EventType.WITHDRAWN, r"(?:your application (?:has been|was) withdrawn|you have withdrawn your application)"),
    ("EVENT_EXPLICIT_REJECTION", EventType.REJECTED, r"(?:we(?: have|'ve)? (?:decided|regret) not to (?:move forward|proceed)|we(?: have|'ve)? made the (?:difficult )?decision (?:not to|to not) (?:move forward|proceed)|we (?:will not|won't|are unable to) (?:be )?(?:mov(?:e|ing) forward|proceed(?:ing)?) (?:with|in)|will not be moving forward with your (?:application|candidacy)|you (?:are|were|will) not (?:be |being )?(?:selected|considered)|your (?:application|candidacy) (?:was|has been|is) (?:unsuccessful|rejected)|not being considered further|(?:we have|we've) (?:(?:decided|chosen) to (?:proceed|move forward) with|selected) other candidates|decided to (?:proceed|move forward) with other candidates|(?:this|the) (?:role|position) (?:wasn't|was not|isn't|is not) the right fit for you|we (?:don't|do not) have a match for your (?:particular )?skill set)"),
    ("EVENT_NO_MATCH", EventType.REJECTED,
     r"(?:\bat this time,? we (?:don't|do not) have a match\b|"
     r"\bwe are no longer hiring for (?:our |the )?20\d{2} [^.!?\n]{3,80} at this time\b)"),
    ("EVENT_ALTERNATE_REJECTION", EventType.REJECTED,
     r"(?:(?:we|and) have determined that there is another candidate[\s\S]{0,80}\b(?:better fit|closer match)\b|"
     r"we (?:have )?received other applications that are a closer match|"
     r"we regret that we cannot progress (?:you|your (?:application|candidacy))|"
     r"(?:we|the (?:hiring )?team) (?:have |has )?(?:reviewed your application and )?"
     r"decided to move\s+forward\s+(?:in\s+(?:a\s+different\s+direction|the\s+process\s+with\s+"
     r"candidates\s+whose)|with\s+(?:other\s+)?(?:candidates|applicants)\s+whose)|"
     r"(?:we are|we're) moving\s+forward with other candidates\b|"
     r"(?:we are|we're|the (?:hiring )?team is) considering other candidates whose|"
     r"we(?: have|'ve) reviewed your application.{0,90}\bit is not a match for (?:this|the) "
     r"(?:particular )?role|this position would not be the best fit for your talents|"
     r"we (?:aren't|are not) moving\s+forward with your (?:application|candidacy))"),
    ("EVENT_UNABLE_TO_ADVANCE", EventType.REJECTED,
     r"\bwe (?:(?:are|were) unable|[^.!?;\n]{0,110}\band are unable)"
     r" to move you forward\b"),
    ("EVENT_PURSUED_OTHER_APPLICANTS", EventType.REJECTED,
     r"\bwe (?:have |'ve )?(?:chosen|decided) to pursue other "
     r"(?:applicants|candidates)\b"),
    ("EVENT_APPLICATION_CLOSED", EventType.APPLICATION_CLOSED, r"(?:(?:this|the) (?:position|requisition|role) (?:has been|was|is now|was recently) (?:filled|closed|cancelled|canceled)|your application (?:has been|was) closed)"),
    ("EVENT_NO_LONGER_HIRING", EventType.APPLICATION_CLOSED,
     r"(?:we are no longer hiring for this position|"
     r"(?:this|the) position (?:of [^.\n]{4,100} )?has been (?:canceled|cancelled)|"
     r"(?:this|the) position has now been filled)"),
    ("EVENT_EXPLICIT_OFFER", EventType.OFFER, r"(?:congratulations (?:again )?on your (?:job |employment )?offer|(?:review|sign|attached is|enclosed is|your) (?:your |the )?(?:job |employment )?offer letter|we(?: are|'re) (?:pleased|delighted|excited|thrilled) to offer you (?:the |a |an )?(?:(?:position|role|job|employment)\b|[^.!;\n]{1,100}\b(?:role|position|internship)\b)|respond to your [\w&.' -]{2,40} offer summary)"),
    ("EVENT_FINAL_ROUND_COMPLETED", EventType.FINAL_ROUND_COMPLETED, r"(?:thank(?:s| you) for (?:attending|completing|participating in) (?:your |the |our )?(?:final[- ]round|power day)|you (?:have )?completed (?:your |the )?(?:final[- ]round|power day))"),
    ("EVENT_FINAL_ROUND_INVITE", EventType.FINAL_ROUND_INVITED, r"(?:(?:invite|invited|inviting|invitation|schedule|scheduled|scheduling|selected|advance|advancing).{0,90}(?:final[- ]round|power day|superday)|(?:final[- ]round|power day|superday).{0,60}(?:invitation|invite|scheduling))"),
    ("EVENT_ASSESSMENT_COMPLETED", EventType.ASSESSMENT_COMPLETED, r"(?:thank(?:s| you) for completing (?:your |the |our )?(?:online |technical |coding |pre-employment )?assessment|thanks? for completing.{0,120}\bassessment|you(?:'ve| have)? completed (?:your |the )?(?:[\w&'-]+ ){0,5}assessments?|(?:assessment|test) (?:results|submission) (?:have been |were )?received)"),
    ("EVENT_NAMED_ASSESSMENT_COMPLETED", EventType.ASSESSMENT_COMPLETED,
     r"thank(?:s| you) for (?:your interest in [^.\n]{0,70} and for )?"
     r"completing [^.!?\n]{4,140}\bassessment\b"),
    ("EVENT_ASSESSMENT_INVITE", EventType.ASSESSMENT_INVITED, r"(?:\b(?:complete|take(?! place)|invited to|invite you to|invitation to|please begin)\b[^.!?\n]{0,65}\b(?:assessments?(?! of\b)|coding (?:challenge|test)|pymetrics|hackerrank|codesignal)|\b(?:assessments?|coding challenge|coding test|hackerrank|codesignal)\b.{0,50}\b(?:invitation|invite|due|deadline))"),
    ("EVENT_RECRUITER_SCREEN_SCHEDULED", EventType.RECRUITER_SCREEN_SCHEDULED, r"(?:(?:recruiter (?:screen|interview)|phone screen|recruiting call).{0,60}(?:scheduled|confirmed)|(?:scheduled|confirmed).{0,60}(?:recruiter (?:screen|interview)|phone screen))"),
    ("EVENT_RECRUITER_SCREEN_INVITE", EventType.RECRUITER_SCREEN_INVITED, r"(?:(?:invite|invited|invitation|schedule|availability).{0,70}(?:recruiter (?:screen|interview)|phone screen|recruiting call)|(?:recruiter (?:screen|interview)|phone screen).{0,50}(?:invitation|availability))"),
    ("EVENT_INTERVIEW_COMPLETED", EventType.INTERVIEW_COMPLETED, r"(?:thank(?:s| you) for (?:interviewing|attending (?:your |the |our )?interview)|you (?:have )?completed (?:your |the )?interview)"),
    ("EVENT_INTERVIEW_SUBMITTED", EventType.INTERVIEW_COMPLETED,
     r"(?:your (?:pre-recorded|recorded|one-way) interview has been submitted|"
     r"(?:we(?: have|'ve)? |we )received your (?:recorded interview\b|interview for [^.\n]{4,120}))"),
    ("EVENT_INTERVIEW_SCHEDULED", EventType.INTERVIEW_SCHEDULED, r"(?:your (?:(?:technical|video|onsite|on-site|final[- ]round) )?interview (?:is |has been )?(?:scheduled|confirmed)|(?:interview confirmation|confirmed interview)|we have scheduled your interview)"),
    ("EVENT_INTERVIEW_INVITE", EventType.INTERVIEW_INVITED, r"(?:(?:invite|invited|invitation|availability).{0,75}(?:interview)|(?:schedule|scheduling)\s+(?:a |an |your |the )?(?:technical |video |onsite |on-site )?interview|(?:interview).{0,60}(?:invitation|availability|invite)|complete (?:a |your |the )?(?:one-way|recorded|video) interview)"),
    ("EVENT_ADVANCED_TO_INTERVIEW", EventType.INTERVIEW_INVITED,
     r"(?:your application has advanced to selected for (?:round \d+ |the first round )?interview|"
     r"you are moving forward to the interview stage)"),
    ("EVENT_QUESTIONNAIRE", EventType.QUESTIONNAIRE, r"(?:complete|submit|fill out).{0,45}(?:application |candidate |recruiting )?questionnaire|copy and paste\s+(?:the|these|your)\s+questions"),
    ("EVENT_RECRUITER_QUESTIONS", EventType.QUESTIONNAIRE,
     r"your recruiter has some questions about your application"),
    ("EVENT_SCREENING", EventType.SCREENING, r"your application (?:is|has been placed) (?:currently )?(?:under|in) review|we (?:are|'re) (?:currently )?reviewing your application|your profile has successfully passed the initial screening"),
    ("EVENT_ROLE_UNDER_REVIEW", EventType.SCREENING,
     r"your application for [^.!?;]{4,150}\s+is\s+currently\s+under\s+review"),
    ("EVENT_CANDIDACY_UNDER_REVIEW", EventType.SCREENING,
     r"your candidacy is still under consideration"),
    ("EVENT_APPLICATION_SUBMITTED", EventType.APPLICATION_SUBMITTED, r"(?:thank(?:s| you) for applying|thank you for taking.{0,100}\bby applying\b|your application (?:has been|was) (?:successfully )?submitted|application submitted successfully|you have successfully submitted your (?:[\w&.'-]+ ){0,4}application)"),
    ("EVENT_APPLICATION_CONFIRMATION", EventType.APPLICATION_RECEIVED, r"(?:(?:we (?:have |just )?|we've )?received your (?:job )?application|we (?:just |have )?received your resume for (?:the following )?role|your application (?:has been|was) received|application received|thank you for your application|you have successfully applied)"),
    ("EVENT_CONTEXTUAL_RECEIPT", EventType.APPLICATION_RECEIVED,
     r"(?:(?:we want to confirm that )?your application for [^.\n!;]{4,150} "
     r"(?:role )?has been received|thank you for your job application|"
     r"we(?: have|'ve) received your (?:[\w&.'-]+ ){1,4}application|"
     r"your (?:[\w&.'-]+ ){0,4}application is in\b|"
     r"thank you for your interest in [^.!?\n]{2,90} and for applying to\b|"
     r"your application will be taken into (?:careful )?consideration)"),
    ("EVENT_SPECIFIC_APPLYING_ACK", EventType.APPLICATION_RECEIVED,
     r"thanks so much for applying to [^.!?\n]{4,100}\brole at [^.!?\n]{2,80}"),
    ("EVENT_APPLICATION_STARTED", EventType.OTHER_APPLICATION_EVENT, r"(?:you(?:'ve| have) started your job application|thanks? for starting your application)"),
    ("EVENT_POST_OFFER_ONBOARDING", EventType.OTHER_APPLICATION_EVENT, r"(?:start your [\w -]{1,45}onboarding process|complete your post-offer action items)"),
    ("EVENT_APPLICATION_VERIFICATION", EventType.OTHER_APPLICATION_EVENT, r"verify your email address and move to the next application step"),
    ("EVENT_INTERVIEW_FOLLOW_UP", EventType.FOLLOW_UP, r"(?:your interview with [^.\n]{2,80}? is (?:tomorrow|just around the corner)|we(?:'re| are) \d+ days? away from your interview|your interview results\s+for [^.\n]{3,90} (?:have been|were) processed|we are unable to expedite your recruitment process)"),
)
_SENT_OFFER = r"(?:my|your|the|this) (?:job |employment |internship )?offer\b"
_SENT_PATTERNS: tuple[tuple[str, EventType, str], ...] = (
    ("EVENT_SENT_WITHDRAWAL", EventType.WITHDRAWN, r"\bI(?:(?: have|'ve)? withdrawn| (?:hereby |have decided to |am writing to )?withdraw) (?:my|the) application\b"),
    ("EVENT_SENT_POLITE_WITHDRAWAL", EventType.WITHDRAWN,
     r"\bI (?:would like to |must |have to |have decided to )?(?:respectfully |formally )?withdraw "
     r"(?:my (?:application|candidacy)|from (?:the|this|your|further|consideration)\b)"),
    ("EVENT_SENT_OFFER_ACCEPTED", EventType.OFFER_ACCEPTED,
     r"\bI(?:(?: have|'ve)?(?: just)?(?: officially| formally)?(?: signed and)? accepted|"
     r" (?:hereby |am (?:pleased|happy|delighted|excited|thrilled) to |have decided to |am writing to )?accept) "
     + _SENT_OFFER),
    ("EVENT_SENT_OFFER_DECLINED", EventType.OFFER_DECLINED, r"\bI(?:(?: have|'ve)? declined| (?:hereby |have decided to |must |am writing to )?decline) " + _SENT_OFFER),
    ("EVENT_SENT_POLITE_DECLINE", EventType.OFFER_DECLINED,
     r"\bI (?:must |have to |would like to |have decided to )?respectfully decline "
     r"(?:your|the|this) (?:offer|opportunity)\b"),
    ("EVENT_SENT_DECLINED_CONSIDERATION", EventType.WITHDRAWN,
     r"\bI (?:must |have to |would like to |have decided to )?(?:respectfully decline(?=\s*[.,;!])|"
     r"(?:respectfully )?decline (?:your|the|this) (?:interview|invitation)\b)"),
    ("EVENT_SENT_INTERVIEW_COMPLETED", EventType.INTERVIEW_COMPLETED,
     r"\bI(?: have|'ve)?(?: just)? (?:finished|completed) (?:both of |all of )?my "
     r"(?:[\w-]+ ){0,3}interviews?\b"),
    ("EVENT_SENT_INTERVIEW_SCHEDULED", EventType.INTERVIEW_SCHEDULED,
     r"(?:\bI(?: have|'ve) (?:scheduled|booked|confirmed) my (?:[\w-]+ ){0,3}(?:interviews?|power day|superday)\b|"
     r"\baccept the scheduled interview\b|"
     r"\bable to accommodate the updated interview schedule\b)"),
    ("EVENT_SENT_INTERVIEW_AVAILABILITY", EventType.CANDIDATE_UPDATE,
     r"\bmy availability for (?:the|my|our|an) (?:[\w-]+ ){0,3}interviews?\b"),
    ("EVENT_SENT_STATUS_UPDATE", EventType.CANDIDATE_UPDATE,
     r"(?:\bupdate (?:regarding|on|about) my application\b|"
     r"\bissue I experienced while completing my (?:[\w-]+ ){0,3}interview\b|"
     r"\bdiscuss my interview results\b)"),
)
_TERMINAL_ACTIONS = {
    EventType.REJECTED, EventType.APPLICATION_CLOSED, EventType.OFFER,
    EventType.OFFER_ACCEPTED, EventType.OFFER_DECLINED, EventType.WITHDRAWN,
}


def _clause(text: str, start: int, end: int) -> tuple[str, str]:
    """Find local governing language, without carrying a prior sentence's condition."""
    left = max(text.rfind("\n", 0, start), text.rfind(".", 0, start),
               text.rfind("!", 0, start), text.rfind("?", 0, start), text.rfind(";", 0, start))
    right = min((pos for delimiter in "\n.!?;" if (pos := text.find(delimiter, end)) >= 0),
                default=len(text))
    return text[left + 1:start], text[end:right]


def _current_action(text: str, match: re.Match[str], event_type: EventType, sent: bool) -> bool:
    prefix, suffix = _clause(text, match.start(), match.end())
    before = prefix.casefold()
    after = suffix.casefold()
    if event_type in _TERMINAL_ACTIONS:
        paragraph = text[max(0, match.start() - 300):match.start()].rsplit("\n\n", 1)[-1]
        if _search(r"\bpossible explanations?\b", paragraph):
            return False
    if _search(r"\b(?:are|is|have|has|do|did|can|could|should|will|would)\s+"
               r"(?:you|we|there)\b", before) and "?" in after:
        return False
    if event_type != EventType.QUESTIONNAIRE and _search(
        r"\b(?:yes/no|yes or no)\b", text[match.end():match.end() + 160]
    ) and (
        "?" in text[match.end():match.end() + 160]
    ):
        return False
    if _search(r"\b(?:did|do|could|would|should|can|have)\s+(?:you|we)\b", before) and (
        "?" in text[match.end():match.end() + 160]
    ):
        return False
    # A preceding stage, hypothetical explanation, questionnaire instruction, or
    # reported quotation cannot turn a keyword into an action in this message.
    if _search(r"\b(?:possible explanations?|examples?|reasons? (?:include|such as)|"
               r"if|unless|whether|in case|assuming|suppose|hypothetically|"
               r"you (?:may|might|could) (?:have|be)|you(?:'ll| will) know|"
               r"(?:please |to )?(?:reply|respond|answer|select|choose|indicate|state|stating|"
               r"tell us|let us know|confirm) (?:\w+\s+){0,7}(?:that|if|whether))\b", before):
        return False
    # Receipts outline what may follow; an outline is not an invitation.
    if event_type in {
        EventType.ASSESSMENT_INVITED, EventType.INTERVIEW_INVITED, EventType.INTERVIEW_SCHEDULED,
        EventType.RECRUITER_SCREEN_INVITED, EventType.FINAL_ROUND_INVITED,
    } and _search(
        r"\b(?:(?:selected|successful|qualified|chosen) (?:candidates|applicants)|"
        r"candidates (?:who|will|may)|who will|(?:may|might|could|will typically) (?:be|include|receive|involve)|"
        r"(?:hiring|interview|recruitment|application) process (?:may|typically|usually|includes|consists))\b",
        before,
    ):
        return False
    if _search(r"\b(?:if|unless|whether|in case|for example|e\.g\.)\b", after[:45]):
        return False
    if event_type == EventType.WITHDRAWN and _search(
        r"(?:\b(?:reply|respond|answer|select|choose|indicate|state|stating|"
        r"tell us|let us know|confirm)\b|(?:^|[,:\s])(?:if|whether|should|can|could)\b)", before
    ):
        return False
    if event_type in {
        EventType.ASSESSMENT_INVITED, EventType.ASSESSMENT_COMPLETED,
        EventType.INTERVIEW_INVITED, EventType.INTERVIEW_COMPLETED,
        EventType.FINAL_ROUND_INVITED, EventType.FINAL_ROUND_COMPLETED,
    } and _search(r"\b(?:previously|earlier|already|prior to|after|once|when|"
                  r"having|following|since)\b", before):
        return False
    # Courteous phrasing around a stated decision is not a hypothetical.
    stated = re.sub(r"(?i)\bwould like to (?=(?:respectfully |formally )?(?:withdraw|decline)\b)",
                    "", before + " " + match.group())
    return not (sent and _search(
        r"\b(?:would like|hope|considering|might|may|could)\b", stated,
    ))


def _affirmed_signals(prepared: PreparedEmail) -> list[EventSignal]:
    # Mail clients hard-wrap sent text; a line break there never ends a clause.
    text = (re.sub(r"(?<!\n)\n(?!\n)", " ", prepared.body) if prepared.sent
            else prepared.event_text)
    signals: list[EventSignal] = []
    for source, event_type, pattern in (_SENT_PATTERNS if prepared.sent else _EVENT_PATTERNS):
        for match in re.finditer(pattern, text, re.IGNORECASE):
            if not _current_action(text, match, event_type, prepared.sent):
                continue
            if event_type in {EventType.REJECTED, EventType.APPLICATION_CLOSED, EventType.QUESTIONNAIRE} and not _search(
                r"\b(?:application|candidacy|candidates?|position|role|interview|hiring|recruiting|recruitment)\b",
                text + "\n" + (prepared.sender_name or ""),
            ):
                continue
            confidence = 0.99 if event_type in _TERMINAL_ACTIONS else (
                0.97 if event_type in {EventType.APPLICATION_RECEIVED, EventType.APPLICATION_SUBMITTED}
                else 0.95
            )
            signals.append(EventSignal(event_type, confidence, match.group(0), source))
    if not prepared.sent and prepared.platform in {
        "HackerRank", "pymetrics", "CodeSignal", "Codility",
    }:
        confirmation = _search(
            r"thank(?:s| you) for completing pymetrics\b|"
            r"thanks? for completing [^.\n]{4,150}\.\s*"
            r"we(?: have|'ve) sent your submission to\b",
            text,
        )
        if confirmation and _current_action(
            text, confirmation, EventType.ASSESSMENT_COMPLETED, prepared.sent
        ):
            signals.insert(0, EventSignal(
                EventType.ASSESSMENT_COMPLETED, 0.95, confirmation.group(0),
                "EVENT_PROVIDER_ASSESSMENT_CONFIRMED",
            ))
    if not prepared.sent and _search(
        r"this email is only intended to address the status of your application for\b",
        prepared.body,
    ):
        closed_season = _search(
            r"\b(?:intern|campus|graduate)?\s*recruiting season is now complete\b",
            prepared.body,
        )
        if closed_season and _current_action(
            text, closed_season, EventType.APPLICATION_CLOSED, False
        ):
            signals.insert(0, EventSignal(
                EventType.APPLICATION_CLOSED, 0.99, closed_season.group(0),
                "EVENT_APPLICATION_SPECIFIC_SEASON_CLOSED",
            ))
    return signals


def _conflicting_actions(signals: list[EventSignal]) -> bool:
    terminals = {signal.event_type for signal in signals if signal.event_type in _TERMINAL_ACTIONS}
    return len(terminals) > 1 and terminals != {EventType.OFFER, EventType.OFFER_ACCEPTED}


_RECORDED_AS = {
    EventType.INTERVIEW_INVITED: EventType.ASSESSMENT_INVITED,
    EventType.INTERVIEW_SCHEDULED: EventType.ASSESSMENT_INVITED,
    EventType.INTERVIEW_COMPLETED: EventType.ASSESSMENT_COMPLETED,
}


def event_signal(prepared: PreparedEmail) -> EventSignal | None:
    """Choose the strongest affirmed current action, never a hypothetical hit."""
    signals = _affirmed_signals(prepared)
    if prepared.sent:
        return None if _conflicting_actions(signals) else next(iter(signals), None)
    receipt = _search(
        r"\bapplication (?:received|confirmation)\b|\bcompleting your application\b|"
        r"^complete your .{2,80} application\b", prepared.subject,
    )
    if receipt:
        # Receipts outline the hiring process; those stages have not happened yet.
        outcome = (EventType.OTHER_APPLICATION_EVENT
                   if _search(r"^complete your", prepared.subject)
                   else EventType.APPLICATION_RECEIVED)
        signals = [
            replace(signal, event_type=outcome)
            if signal.event_type in {
                EventType.INTERVIEW_INVITED, EventType.FINAL_ROUND_INVITED, EventType.SCREENING,
            }
            else signal
            for signal in signals
        ]
    if signals and signals[0].event_type == EventType.SCREENING:
        # "Thanks for applying, we are reviewing it" is still the receipt.
        signals.sort(key=lambda signal: signal.event_type not in {
            EventType.APPLICATION_SUBMITTED, EventType.APPLICATION_RECEIVED,
        })
    if _conflicting_actions(signals):
        return None
    signal = next(iter(signals), None)
    if signal and signal.event_type in _RECORDED_AS and _search(
        r"\b(?:on-demand|one-way|pre-?recorded|recorded|asynchronous)\s+(?:\w+\s+){0,2}interview\b|"
        r"\binterview, powered by hirevue\b", prepared.event_text,
    ):
        # Answering a camera alone is a screening exercise, not a conversation.
        return replace(signal, event_type=_RECORDED_AS[signal.event_type])
    return signal


def _specific_application(text: str) -> bool:
    """Require recipient-specific application language to override broad exclusions."""
    return bool(_search(
        r"\b(?:your (?:[\w&.'-]+ ){0,4}(?:application|candidacy)|thank(?:s| you) for applying|"
        r"your (?:job |employment )offer|your offer letter|we (?:just |have )?received your resume|"
        r"your (?:technical )?interview (?:is|has been)|"
        r"we(?: are|'re) (?:pleased|delighted) to offer you (?:the |a )?(?:position|role|job))\b",
        text,
    ))


def classify_prepared(email: EmailMessage, prepared: PreparedEmail) -> EmailClassification:
    """Exclude leads/events before extraction, allowing explicit active-application exceptions."""
    text = prepared.event_text
    signals = _affirmed_signals(prepared)
    signal = None if _conflicting_actions(signals) else next(iter(signals), None)
    if _conflicting_actions(signals):
        return EmailClassification(message_id=email.message_id, email_type=EmailType.UNKNOWN,
                                   confidence=1.0, reason="Conflicting current terminal recruiting actions",
                                   source="EVENT_CONFLICTING_TERMINAL")
    if (prepared.sender_email or "").startswith("calendar-notification@"):
        return EmailClassification(message_id=email.message_id, email_type=EmailType.CALENDAR_EVENT,
                                   confidence=0.99, reason="Calendar reminder, not a new recruiting action",
                                   source="EXCLUSION_CALENDAR_REMINDER")
    if _search(r"^(?:updated|canceled|cancelled) invitation:", prepared.subject) and _search(
        r"\bthis event has been updated\b|\bpowered by Google Calendar\b", prepared.body,
    ):
        return EmailClassification(message_id=email.message_id, email_type=EmailType.CALENDAR_EVENT,
                                   confidence=0.99, reason="Calendar update, not a new recruiting action",
                                   source="EXCLUSION_CALENDAR_UPDATE")
    if prepared.sent:
        if signal:
            return EmailClassification(message_id=email.message_id,
                                       email_type=EmailType.APPLICATION_EVENT,
                                       confidence=signal.confidence,
                                       reason=f"Explicit candidate action: {signal.evidence}",
                                       source=signal.source)
        return EmailClassification(message_id=email.message_id, email_type=EmailType.PERSONAL_EMAIL,
                                   confidence=0.99, reason="Sent message states no recruiting decision or update",
                                   source="SENT_CONTEXT_ONLY")
    exclusions: tuple[tuple[EmailType, str], ...] = (
        (EmailType.UNRELATED, r"(?:verification|security|one[- ]time|authentication) (?:code|password)|verify (?:your )?(?:email|identity)|\bOTP\b"),
        (EmailType.JOB_RECOMMENDATION, r"job (?:alert|recommendation|matches)|jobs (?:picked|recommended|for you)|this job is a match|matched (?:positions|jobs)|careerconnect|\d+ connections?\b|positions? (?:matched|matching) (?:to |for )?you"),
        (EmailType.CAREER_EVENT, r"career fair|webinar|speaker series|info(?:rmation)? session|virtual (?:event|series)|(?:student|sophomore) showcase|resume workshop|networking event|career summit|office hours|talent community event|career[- ]development|rise\s*&\s*thrive|why .{2,40}\?[^\n]*(?:starts|reminder)|campus recruiting event"),
        (EmailType.NEWSLETTER, r"\bnewsletter\b|weekly (?:digest|roundup)|job digest|career digest"),
        (EmailType.CALENDAR_EVENT, r"calendar (?:reminder|invitation)|(?:accepted|declined):|(?:event|meeting) reminder|starts in \d+ (?:minutes?|hours?)"),
        (EmailType.MARKETING, r"limited[- ]time offer|special offer|discount|promo code|unsubscribe|marketing campaign|sale ends|save \d+%"),
    )
    for email_type, pattern in exclusions:
        match = _search(pattern, text)
        if match and not (signal and (
            _specific_application(text) or (
                text.find(signal.evidence) < match.start()
                and text.find(signal.evidence) < 750
            )
        )):
            return EmailClassification(message_id=email.message_id, email_type=email_type,
                                       confidence=0.98, reason=f"Excluded non-application content: {match.group(0)}",
                                       source=f"EXCLUSION_{email_type.value}")
    if signal:
        return EmailClassification(message_id=email.message_id, email_type=EmailType.APPLICATION_EVENT,
                                   confidence=signal.confidence, reason=f"Explicit current recruiting action: {signal.evidence}",
                                   source=signal.source)
    return EmailClassification(message_id=email.message_id, email_type=EmailType.UNKNOWN,
                               confidence=0.0, reason="No unambiguous current application event",
                               source="EVENT_NO_CURRENT_ACTION")


def _clean_company(value: str) -> str | None:
    """Trim only suffix context, leaving the raw capture available for audit."""
    value = re.sub(r"[\u200b-\u200d\ufeff]", "", value)
    value = re.split(r"[!;\n]|(?<![A-Z])\.(?=\s+[A-Z])|\s+[|–—-]\s+", value, maxsplit=1)[0]
    value = re.split(r"\s+(?:for (?:the |a |our )?|as (?:a |an )?|regarding |"
                     r"and (?:we|your|the) |where |which |"
                     r"(?:is|are|has|was|were)\s+(?=\w))", value, maxsplit=1, flags=re.IGNORECASE)[0]
    value = re.sub(r"\s+(?:Hiring Team|Talent Acquisition|Recruiting(?: Team)?|"
                   r"Careers|Recruitment(?: Team)?)$", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s+and its (?:subsidiaries|affiliates)$", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s+\([A-Z&]{2,6}\)$", "", value)
    value = value.strip(" \t.,:!?\"'")
    return value[1:-1].strip() if value.startswith("(") and value.endswith(")") else value or None


def _clean_role(value: str, recipient: str | None = None) -> str | None:
    """Strip labeled ID annotations, not the cycle, track, punctuation or title."""
    value = re.sub(r"[\u200b-\u200f\u202f\ufeff]", "", value)
    value = re.sub(r"^\s*(?:final )?confirmation\s*\|\s*", "", value, flags=re.IGNORECASE)
    if recipient:
        value = re.sub(r"\s+[-–—]\s*" + re.escape(recipient) + r"(?:\s+[A-Z][\w'-]+)?\s*$", "", value)
    value = strip_posting_ids(value)
    value = re.sub(r"(?<=\w)[ \t]*\n[ \t]+(?=[A-Za-z-])", " ", value)
    value = re.sub(r"^(?i:position|role)(?:(?i:\s+of)\s+|\s+(?=[A-Z0-9\[(]))", "", value)
    value = re.sub(r"^our\s+", "", value, flags=re.IGNORECASE)
    # A bare labeled-free leading numeric ID is a requisition token, never
    # part of a title (e.g. "300697 - 2027 Software Engineering Internship").
    value = re.sub(r"^\s*\d{4,}\s*[-:–—]\s+", "", value)
    # Delivery templates prefix the recipient's own name onto the title; any
    # greeting/vocative name can appear here, not one hardcoded mailbox owner.
    if recipient:
        value = re.sub(r"^\s*" + re.escape(recipient) +
                       r"\s*[\u200b\u200e\u202f]?\s*[-–—]\s+", "", value)
    value = re.split(r"\s+at\s+|[!;\n]|(?<!Jr)(?<!Sr)(?<!\bU)(?<!\bU\.S)\.(?=\s|[A-Z]|$)|"
                     r"\s*(?:\(|[-–—|,])\s*(?:req(?:uisition)?|job\s*id)\b",
                     value, maxsplit=1, flags=re.IGNORECASE)[0]
    value = re.split(r"\s+(?:has been|was received|is being|and (?:we|will|are)|"
                     r"role within|to (?:join|work))\b", value, maxsplit=1, flags=re.IGNORECASE)[0]
    value = re.sub(r"\s*(?:\(|[-–—|,]\s*|\s+)R-?\d{4,}\)?\s*$", "",
                   value, flags=re.IGNORECASE)
    # Job numbers around a title ("position 445566 - Title", "Title - 445566")
    # identify the posting; they are not part of its name.
    value = re.sub(r"^\s*(?:the\s+)?(?:position\s+)?\d{5,}\s*[-–—]\s+", "", value,
                   flags=re.IGNORECASE)
    value = strip_posting_ids(value)
    value = re.split(r"\s+(?=We're\s)", value, maxsplit=1)[0]
    value = re.sub(r"\s+opportunity\s*$", "", value)
    value = value.strip(" \t.,:!?\"'")
    value = re.sub(r"\s+(?:role|position|job)\s*$", "", value, flags=re.IGNORECASE)
    value = re.sub(r"^(?:the|a|an)\s+", "", value, flags=re.IGNORECASE)
    # A trailing " - City, ST" clause stays in the title: it is part of the
    # posted job name, and location-qualified variants already merge as
    # compatible subsets while distinct locations conflict on their own.
    return value[1:-1].strip() if value.startswith("(") and value.endswith(")") else value or None


def _literal_fragment(value: str, text: str) -> bool:
    return bool(_search(r"(?<!\w)" + r"\s+".join(map(re.escape, value.split())) + r"(?!\w)", text))


def _spans_sentences(value: str) -> bool:
    """A title never crosses a sentence boundary or carries clause glue."""
    # Abbreviation periods (Jr., Sr., Inc., Co., U.S.) stay inside a title.
    body = re.sub(r"\b(?:Jr|Sr|Mr|Mrs|Ms|Dr|Inc|Co|Corp|Ltd|St|vs|U\.S|Ph\.D)\.",
                  lambda m: m.group(0).replace(".", ""), value)
    if re.search(r"[.!?]\s+[A-Z][a-z]", body[:-1].rstrip() + " x"):
        return True
    return len(re.split(r"\s+(?:and|but|which|that|while|where)\s+", value,
                        flags=re.IGNORECASE)) > 2


def validate_employer(candidate: str, evidence: str | None, source: str | None,
                      prepared: PreparedEmail) -> str | None:
    """Require a bounded organization name supported by its claimed evidence."""
    vocative = re.search(r",\s+([A-Z][a-z]{2,25})[!.]?$", prepared.subject)
    greeting = re.search(r"\b(?:dear|hi|hello)\s+([A-Z][a-z]{2,25})\b", prepared.body,
                         re.IGNORECASE)
    if (source == "EMPLOYER_SUBJECT_APPLICATION" and vocative
            and candidate.rstrip().endswith(", " + vocative.group(1))
            and (prepared.subject.endswith("!") or (
                greeting and greeting.group(1).casefold() == vocative.group(1).casefold()
            ))):
        candidate = candidate.rsplit(",", 1)[0]
    value = _clean_company(candidate)
    if not value or len(value) > 90 or len(value.split()) > 10 or _search(
        r"https?://|www\.|@|/|\b(?:application|assessment|interview|opportunities?|"
        r"campus program|associate program|internships?|workday profile|career (?:with|at)|interest in|"
        r"position|job|software engineer(?:ing)? intern)\b|"
        r"^(?:the )?(?:software|data|product|business|mechanical|electrical|"
        r"quantitative)\s+(?:engineer(?:ing)?|scientist|analyst|manager|designer|intern)\b|"
        r"^(?:our|your|a|an|any|this|us|you|team|company|position|role|"
        r"unknown|recruiter|default|applying|applied|become|the (?:role|position|team))\b|"
        r"^(?:recent|new|latest)\s+(?:job|application|role|position)\b|"
        r"^the\s+[A-Z]$|"
        r"\b(?:have|has|is|are|was|were|would|could|should|please|login|logging|"
        r"pursuing|received|submitted|withdrawn)\b", value
    ):
        return None
    if source == "SENT_RECIPIENT":
        return value
    if source == "WORKDAY_LOCAL_BRAND":
        local = (prepared.sender_email or "").partition("@")[0]
        return value if canonical_company(local.title()) == value else None
    if (provider_name(value) and source != "SENDER_DISPLAY_BRAND"
            and not first_party_provider(value, prepared)):
        return None
    text = "\n".join((prepared.subject, prepared.body, prepared.sender_name or "",
                      prepared.sender_email or "", *prepared.links))
    if source == "THREAD_IDENTITY":
        return value
    if (source == "EMPLOYER_SENDER_DOMAIN"
            and _domain_value(prepared.sender_domain, EMPLOYER_DOMAINS) == value):
        return value
    if source == "EMPLOYER_CAREERS_URL" and any(
        _domain_value(_link_domain(link), EMPLOYER_DOMAINS) == value
        and _search(r"careers|jobs|recruit", link) for link in prepared.links
    ):
        return value
    if not _literal_fragment(value, text):
        return None
    if evidence and not (evidence.startswith(("Known employer sender domain:", "Employer careers URL:",
                                               "Identity supported by consistent earlier"))
                         or _literal_fragment(value, evidence)
                         or _literal_fragment(evidence, text)):
        return None
    if source == "EMPLOYER_SENDER_BRAND" and not (
        _literal_fragment(value, prepared.subject + "\n" + prepared.body) or
        re.sub(r"[^a-z0-9]", "", value.casefold()) in
        re.sub(r"[^a-z0-9]", "", prepared.sender_domain or "") or
        re.sub(r"[^a-z0-9]", "", value.casefold()) ==
        re.sub(r"[^a-z0-9]", "", (prepared.sender_email or "").partition("@")[0])
    ):
        return None
    # A lone body assertion cannot create an employer for model/prose captures.
    if source in {"OLLAMA", "EMPLOYER_GENERIC_BODY", "EMPLOYER_APPLICATION_BODY"} and not (
        _literal_fragment(value, prepared.subject) or
        _literal_fragment(value, prepared.sender_name or "") or
        _literal_fragment(value, prepared.sender_email or "") or
        sum(1 for _ in re.finditer(re.escape(value), prepared.body, re.IGNORECASE)) > 1 or
        _search(r"(?:^|\n)\s*(?:company|employer)\s*:\s*" + re.escape(value) + r"\b", prepared.body)
    ):
        return None
    return value


def validate_role(candidate: str, evidence: str | None, source: str | None,
                  prepared: PreparedEmail) -> str | None:
    """Reject prose masquerading as a title without requiring a title lexicon."""
    vocative = re.search(r",\s+([A-Z][a-z]{2,25})[!.]?$", prepared.subject)
    greeting = re.search(r"\b(?:dear|hi|hello)\s+([A-Z][a-z]{2,25})\b", prepared.body,
                         re.IGNORECASE)
    recipient = ((greeting.group(1) if greeting and vocative and
                  greeting.group(1).casefold() == vocative.group(1).casefold()
                  else vocative.group(1) if vocative else None)
                 or (greeting.group(1) if greeting else None))
    value = _clean_role(candidate, recipient)
    if not value or len(value) > 180 or len(value.split()) > 24 or _search(
        r"https?://|www\.|@|\bR[- ]?\d{4,}\b|^(?:your|our|the|a|an|this)\s+"
        r"(?:interest|application|team|opportunity|company|digital interview)\b|"
        r"^(?:this|that|(?-i:it)|applying|applied|joining|received|thank|please|"
        r"we|you|job|invitation|instructions?|assessment|position with)\b|"
        r"\b(?:have|has|was|were|would|could|should|helps?|learn|your|"
        r"submitted|received|withdrawn|logging into|click here|"
        r"pursuing a career|campus program|for your application|"
        r"newsletter|to stay|look forward|is appreciated|are thrilled|"
        r"look forward to learning)\b|"
        r"\bcareers?$|\bupdate$|^outcome$|^(?:additional|multiple)\s|^\d+$", value
    ) or (value.casefold() == "internship" and source != "STATED_TITLE") or value.casefold() in {
        "position", "role", "job", "recruiter", "n/a",
        "unknown", "not specified", "general opportunities", "swe default",
        "the", "a", "an", "following", "relative", "next steps", "application",
    } or _spans_sentences(value):
        return None
    text = prepared.subject + "\n" + prepared.body
    if source != "THREAD_IDENTITY" and not _literal_fragment(value, text):
        return None
    if evidence and source != "THREAD_IDENTITY" and not (
        _literal_fragment(value, evidence) or _literal_fragment(evidence, text)
    ):
        return None
    return value


def _role_is_employer(role: str, employer: str) -> bool:
    """Never turn an employer headline (optionally year-prefixed) into a title."""
    title = re.sub(r"^20\d{2}\s+", "", role)
    title_key = re.sub(r"[^a-z0-9]", "", canonical_company(title).casefold())
    employer_key = re.sub(r"[^a-z0-9]", "", canonical_company(employer).casefold())
    return title_key == employer_key


def validate_requisition(candidate: str, evidence: str | None, source: str | None,
                         prepared: PreparedEmail) -> str | None:
    """Accept only a literal, labeled job identifier, never a guessed number."""
    if not re.fullmatch(r"(?=[^\d]*\d)[A-Za-z0-9][A-Za-z0-9_-]{2,39}", candidate):
        return None
    if source == "THREAD_IDENTITY":
        return candidate
    if source == "TITLE_POSTING_ID":
        return candidate if evidence and _literal_fragment(candidate, evidence) else None
    label = r"\b(?:requisition(?:\s*(?:id|number|no\.?))?\b|" \
            r"req(?:uisition)?(?:\s*(?:id|number|no\.?))?(?:[.#]|\b)|" \
            r"job\s*(?:id|number|no\.?)|position of)\s*[:#.-]?\s*"
    labeled = label + re.escape(candidate) + r"\b|\(ID:\s*" + re.escape(candidate) + r"\)"
    # Subject templates delimit the requisition as "Employer - <id> - Role";
    # the dash-delimited slot is the label, never a bare number in prose.
    labeled += r"|\b(?:applying to|application for|application status)\b" \
               r"[^.!;\n]{0,60}?[-–—|]\s*" + re.escape(candidate) + r"\s*[-–—|]"
    # ATS title templates also put an R-prefixed ID before a title or in
    # parentheses immediately before "role"; unrelated numbers remain invalid.
    if re.fullmatch(r"R\d{5,}", candidate, re.IGNORECASE):
        labeled += (r"|\bapply(?:ing)? to (?:the|a)\s+" + re.escape(candidate)
                    + r"\s+[^.!;\n]{3,140}?\s+role\b"
                    + r"|\(" + re.escape(candidate) + r"\)\s+(?:role|position)\b")
    if re.fullmatch(r"R-\d{4,}", candidate, re.IGNORECASE):
        labeled += r"|\b" + re.escape(candidate) + r"\b"
    text = prepared.subject + "\n" + prepared.body
    return candidate if _search(labeled, text) and (
        not evidence or _literal_fragment(candidate, evidence) or _literal_fragment(evidence, text)
    ) else None


@dataclass(frozen=True)
class Identity:
    """Independently extracted application identity and its auditable supporting evidence."""

    employer: str | None = None
    employer_confidence: float = 0.0
    raw_company: str | None = None
    role: str | None = None
    role_confidence: float = 0.0

    requisition_id: str | None = None
    ats_application_id: str | None = None
    location: str | None = None
    evidence: tuple[str, ...] = ()
    employer_source: str | None = None
    employer_evidence: str | None = None
    role_source: str | None = None
    role_evidence: str | None = None
    requisition_source: str | None = None
    requisition_evidence: str | None = None
    rejected_employer_candidate: str | None = None
    rejected_role_candidate: str | None = None


def first_party_provider(company: str, prepared: PreparedEmail) -> bool:
    """Allow a provider as employer only when explicit first-party hiring says so."""
    brand = provider_name(company)
    if not brand:
        return True
    aliases = (company, brand, "Ashby HQ") if brand == "Ashby" else (company, brand)
    return any(_search(
        r"(?:applying (?:to|at)|application (?:to|at)|role of [^.!?\n]{3,80} at|"
        r"(?:join|joining) (?:the team at )?)\s+"
        + re.escape(alias) + r"(?:\b|[!.])",
        prepared.body + "\n" + prepared.subject,
    ) for alias in aliases)


#: Mail infrastructure whose domain never names the hiring employer.
_MAILER_DOMAINS = frozenset(
    {"gmail", "google", "oracle", "oraclecloud", "workflow", "criteriacorp", "glider", "indeed",
     "linkedin", "panpowered", "brassring", "rippling", "invalidemail", "tal", "ns2cloud"}
)
_GENERIC_TEAMS = frozenset(
    {"workday", "talent", "campus", "university", "early", "global", "us", "student programs",
     "talent acquisition", "early careers", "campus recruiting"}
)
_SENDER_DISPLAY_PATTERNS = (
    r"^(?:HackerRank for|MyWorkday|(?:Recruiting|Talent Acquisition) at|Careers)\s+(.+)$",
    r"^(.+?)\s+@\s+icims$",
    r"^(.+?)\s+via\s+(?:Codility|HackerRank|CodeSignal)$",
    r"^\w+ Admin \((.+)\)$",
    r"^(.+?)\s+(?:Workday Notifications?|HR(?: - Workday)?|Human Resources|People Team|"
    r"Candidate Assessment|Assessments?|Submittals|Careers \[.+\]|Recruiting|Hiring Team)$",
)


def _domain_brand(address: str, text: str) -> str | None:
    """Find the organization a corporate domain names, spelled as the message spells it."""
    labels = address.rpartition("@")[2].casefold().split(".")
    if len(labels) < 2 or labels[-2] in _MAILER_DOMAINS or _domain_value(
        ".".join(labels), PROVIDER_DOMAINS
    ):
        return None
    stem = re.sub(r"[^a-z0-9]", "", labels[-2])
    keys = {stem, re.sub(r"(?:hq|hr|inc|careers|holdings|group|corp|jobs)$", "", stem)}
    words = re.findall(r"[^\s|,;:!?()\[\]\"]+", text[:4000])
    for index, first in enumerate(words):
        if not first[0].isupper():
            continue
        for size in (1, 2, 3, 4):
            phrase = " ".join(words[index:index + size]).rstrip(".")
            phrase = re.sub(r"'s$", "", phrase)
            if len(phrase) > 2 and re.sub(r"[^a-z0-9]", "", phrase.casefold()) in keys:
                return phrase
    return None


def _sender_employers(prepared: PreparedEmail) -> list[tuple[str, float, str, str]]:
    """Name the employer from the sender when no subject or body template did."""
    found: list[tuple[str, float, str, str]] = []
    name = (prepared.sender_name or "").strip()
    address = prepared.sender_email or ""
    for pattern in _SENDER_DISPLAY_PATTERNS:
        match = _search(pattern, name)
        if match and match.group(1).casefold() not in _GENERIC_TEAMS:
            found.append((match.group(1), 0.84, "SENDER_DISPLAY_BRAND", name))
            break
    if name and _domain_value(prepared.sender_domain, PROVIDER_DOMAINS) in {
        "iCIMS", "HireVue", "ModernHire",
    } and _search(r"\+autoreply@|^interviews@|^noreply@mail\.modernhire", address) and not _search(
        r"invitation|hirevue|submittals|@", name
    ):
        found.append((name, 0.83, "SENDER_DISPLAY_BRAND", name))
    if name and (prepared.sender_domain or "") == "ats.rippling.com":
        found.append((name, 0.83, "SENDER_DISPLAY_BRAND", name))
    for pattern in (
        r"\b[Tt]hank(?:s| you) for applying to ([A-Z][\w&.' -]{1,50}?)[.!](?:\s|$)",
        r"\bconsider(?:ed|ing)? ([A-Z][\w&.' -]{1,50}?) (?:as )?an employer\b",
    ):
        match = re.search(pattern, prepared.body)
        if match and not JOB_NOUN.search(match.group(1)):
            found.append((match.group(1), 0.79, "EMPLOYER_RECEIPT_BODY", match.group(0)))
    for pattern in (
        r"^(?!action needed|reminder)(.{2,50}?) (?:invited you to take|invites you to|is inviting you to)\b",
        r"^([A-Z][\w&' .-]{2,40}?):\s+thank you for your (?:job )?application\b",
        r"^(?:action needed|reminder):\s*(.{2,40}?) is inviting you\b",
        r"^assessment completed:\s*(.{2,40}?)\s+(?:20\d{2}\s+)?(?:coding )?assessment\b",
        r"\bcomplete your assessment for\s+(.{2,40}?)[!.]?$",
        r"\bapplying at\s+(.{2,60}?)[!.]?$",
        r"^thanks for your interest in\s+(.{2,40}?)[!.]",
        r"\binterview with\s+(.{2,40}?)[!.]?$",
        r"\baction requested:\s*(.{2,40}?) application\b",
    ):
        match = _search(pattern, prepared.subject.strip())
        if match:
            found.append((match.group(1), 0.82, "EMPLOYER_SUBJECT_INVITATION", match.group(0)))
    brand = _domain_brand(address, "\n".join((prepared.subject, name, prepared.body)))
    if brand:
        found.append((brand, 0.80, "EMPLOYER_DOMAIN_MENTION", brand))
    local = address.partition("@")[0]
    known_local = canonical_company(local) != local
    if prepared.sender_domain == "myworkday.com" and re.fullmatch(r"[A-Za-z]+", local) and (
        known_local or len(local) >= 5
    ) and (
        local.casefold() not in {"workday", "globalhr", "noreply", "notifications"}
    ):
        found.append((canonical_company(local.title()), 0.76, "WORKDAY_LOCAL_BRAND", address))
    return found


def _sent_identity(prepared: PreparedEmail) -> Identity:
    """Identify whom the candidate is writing to; the sender is never the employer."""
    _, address = parseaddr(prepared.recipient)
    body = re.sub(r"(?<!\n)\n(?!\n)", " ", prepared.body)
    text = prepared.subject + "\n" + body
    greeting = _search(
        r"^\s*(?:hi|hello|dear)\s+(.{2,50}?)\s+(?:hiring|recruiting|campus recruiting|"
        r"university programs|talent acquisition)\s+team\b", body,
    )
    employer = (
        _domain_value(address.rpartition("@")[2].casefold(), EMPLOYER_DOMAINS)
        or (greeting.group(1) if greeting else None)
        or _domain_brand(address, text)
    )
    employer = validate_employer(employer, None, "SENT_RECIPIENT", prepared) if employer else None
    role = None
    match = _search(
        r"\b(?:update regarding my application for|consideration for|offer for)\s+the\s+"
        r"([^.!?\n]{3,120}?)(?=\s+(?:(?:role|position)\s+)?(?:at|in)\s+[A-Z]|[.!?\n]|$)", body,
    )
    if match:
        role = validate_role(match.group(1), match.group(0), "SENT_APPLICATION_BODY",
                             replace(prepared, body=body))
    return Identity(
        employer=canonical_company(employer) if employer else None,
        employer_confidence=0.92 if employer else 0.0, raw_company=employer,
        role=role, role_confidence=0.90 if role else 0.0,
        employer_source="SENT_RECIPIENT" if employer else None,
        employer_evidence=address if employer else None,
        role_source="SENT_APPLICATION_BODY" if role else None,
        role_evidence=match.group(0) if role and match else None,
        evidence=(address,) if employer else (),
    )


def is_assessment_vendor(prepared: PreparedEmail) -> bool:
    """Recognize testing services, whose mail names the test rather than the job."""
    return _domain_value(prepared.sender_domain, PROVIDER_DOMAINS) in {
        "HackerRank", "CodeSignal", "Codility", "pymetrics",
    }


def extract_identity(prepared: PreparedEmail) -> Identity:
    """Rank independently evidenced company, title and job ID candidates."""
    if prepared.sent:
        return _sent_identity(prepared)
    employers: list[tuple[str, float, str, str]] = _sender_employers(prepared)
    roles: list[tuple[str, float, str, str]] = []
    subject = prepared.subject.strip()
    body = prepared.body
    provider = prepared.platform

    if provider == "Ashby":
        match = _search(
            r"^\s*(?:(?:your )?application (?:to|at)\s+|application received:\s*|"
            r"thank(?:s| you) for applying to\s+)?(.+?)\s+[|]\s+(.+?)(?:\s+[|]\s+.*)?$", subject,
        )
        if match:
            employers.append((match.group(1), 0.98, "ASHBY_SUBJECT_TEMPLATE", match.group(0)))
            segments = [part.strip() for part in subject.split("|")]
            title = (segments[-1] if len(segments) > 2 and _search(
                r"^(?:hackerrank|assessment|instructions?|next steps?|action required)\b",
                segments[1],
            ) else match.group(2))
            roles.append((title, 0.98, "ASHBY_SUBJECT_TEMPLATE", subject))
    # Employer captures span dotted brands ("Binance.US"); a period only ends
    # the capture when it ends a sentence, and clause separators end it always.
    employer_fragment = r"([A-Z](?:(?![.!?](?:\s|$))[^|;,\n]){2,90})"
    if provider == "RippleMatch":
        match = _search(r"\bapplying to\s+(.{3,160}?)\s+at\s+" + employer_fragment, subject)
        if match:
            roles.append((match.group(1), 0.98, "RIPPLEMATCH_SUBJECT_APPLY_AT", match.group(0)))
            employers.append((match.group(2), 0.98, "RIPPLEMATCH_SUBJECT_APPLY_AT", match.group(0)))

    # Role-first subjects are useful beyond one provider: never interpret the
    # job title between "for" and "at" as the organization.
    for match in re.finditer(
        r"\b(?:application for|applied for|applying (?:for|to))\s+"
        r"(?:the |a |an )?(.{3,160}?)\s+(?:at|with)\s+" + employer_fragment,
        subject, re.IGNORECASE,
    ):
        roles.append((match.group(1), 0.95, "ROLE_SUBJECT_APPLY_AT", match.group(0)))
        employers.append((match.group(2), 0.95, "EMPLOYER_SUBJECT_APPLY_AT", match.group(0)))
    for match in re.finditer(
        r"\b(?:submitting your )?application to be (?:a |an |the )?"
        r"([^.!;\n]{3,160}?)\s+(?:at|with|for)\s+" + employer_fragment,
        body, re.IGNORECASE,
    ):
        roles.append((match.group(1), 0.90, "ROLE_APPLICATION_BODY", match.group(0)))
        employers.append((match.group(2), 0.92, "EMPLOYER_APPLICATION_BODY", match.group(0)))
    for match in re.finditer(
        r"\b(?:your interest|their interest)\s+in\s+the\s+"
        r"([^.!?;|]{3,160}?)\s+(?:role|position|opportunity)\s+at\s+" + employer_fragment,
        body, re.IGNORECASE,
    ):
        roles.append((match.group(1), 0.85, "ROLE_APPLICATION_BODY", match.group(0)))
        employers.append((match.group(2), 0.90, "EMPLOYER_APPLICATION_BODY", match.group(0)))
    for pattern, source in (
        (r"^(.+?)\s+Careers\s*:\s*thank you for applying\b", "EMPLOYER_CAREERS_SUBJECT"),
        (r"^(?:application )?update from\s+([A-Z][\w&.' -]{1,65})$", "EMPLOYER_UPDATE_SUBJECT"),
    ):
        match = _search(pattern, subject)
        if match:
            employers.append((match.group(1), 0.95, source, match.group(0)))
    for pattern in (
        r"^(?:thank(?:s| you) for your interest in)\s+([A-Z][\w&.' -]{1,65})[!.]?$",
        r"^([A-Z][\w&.' -]{1,65}?)\s*[|–—-]\s*"
        r"(?:your application|application (?:status|update)|"
        r"action required:\s*complete your application|please complete|reminder\b|update:)",
    ):
        match = _search(pattern, subject)
        if match:
            employers.append((match.group(1), 0.90, "EMPLOYER_SUBJECT_BRAND", match.group(0)))

    for text, confidence, source in (
        (subject, 0.94, "EMPLOYER_SUBJECT_APPLICATION"),
        (body, 0.55, "EMPLOYER_GENERIC_BODY"),
    ):
        for pattern in (
            r"\b(?:thank you for applying to|applying to|application (?:with|to|at))\s+([^!;\n]{2,110})",
            r"\bapplication for [^\n;!]{1,150}?\s+(?:at|with)\s+([^!;\n]{2,110})",
            # "Application Developer" is a title, not the end of "your X application".
            r"\byour\s+([A-Z][\w&.' -]{1,65}?)\s+application\b(?!\s+(?:developer|engineer|analyst))",
            r"\b(?:offer letter from|(?:pre-employment )?assessment with|on behalf of)\s+([^!;\n.]{2,110})",
        ):
            for match in re.finditer(pattern, text, re.IGNORECASE):
                employers.append((match.group(1), confidence, source, match.group(0)))
    for match in re.finditer(
        r"\binterest in\s+([A-Z][\w&.' -]{2,65}?)\s+by applying to\b",
        body, re.IGNORECASE,
    ):
        employers.append((match.group(1), 0.85, "EMPLOYER_RECRUITING_BODY",
                          match.group(0)))
    for match in re.finditer(
        r"\b(?:[Aa]|[Yy]our)\s+([A-Z][\w&.']+(?:\s+[A-Z][\w&.']+){0,4})"
        r"\s+[Rr]ecruiter\b", body,
    ):
        employers.append((match.group(1), 0.85, "EMPLOYER_RECRUITING_BODY",
                          match.group(0)))
    for match in re.finditer(
        r"\bjoin(?:ing)?\s+(?:the\s+)?([A-Z][\w&.']+"
        r"(?:\s+[A-Z][\w&.']+){0,3})\s+team\b", body,
    ):
        employers.append((match.group(1), 0.85, "EMPLOYER_RECRUITING_BODY",
                          match.group(0)))
    # Labeled ATS fields have structural authority regardless of which
    # registered provider delivered the message.
    for match in re.finditer(
        r"(?:^|\n)\s*(?:company|employer)\s*:\s*([^\n;]{2,110})", body, re.IGNORECASE,
    ):
        employers.append((match.group(1), 0.95, "EMPLOYER_LABELED_BODY", match.group(0)))
    for match in re.finditer(
        r"(?:^|\n)\s*(?:job title|position title|role|position)\s*:\s*([^\n;]+)",
        body, re.IGNORECASE,
    ):
        roles.append((match.group(1), 0.95,
                      "WORKDAY_ROLE_TEMPLATE" if provider == "Workday" else "ROLE_LABELED_FIELD",
                      match.group(0)))
    condensed = " ".join(body.split())
    structured_id: str | None = None
    structured_id_evidence: str | None = None
    for pattern in (
        r"\bapplication for the following position:\s*(R-\d{4,})\s+"
        r"(.+?)(?=\s+We appreciate\b|[.!;]|$)",
        r"\bby applying to\s+Req\.?\s*(\d{3,})\s*[-–:]\s+"
        r"(.+?)(?=\s+position\b|[.!;]|$)",
        r"\bapply(?:ing)? to the\s+(R\d{5,})\s+"
        r"(.+?)\s+role\b",
        r"\bjob application:\s*[^\n!?;]{3,60}?[-–—|]\s*(R\d{5,})\s+"
        r"((?:[^!;?\n]|\n[ \t]*){3,150}?)(?=\s*\((?:[A-Z]\d{3,})\)|\s+on\s+[A-Z])",
    ):
        match = _search(pattern, condensed)
        if match:
            structured_id, structured_id_evidence = match.group(1), match.group(0)
            roles.append((match.group(2), 0.95, "ROLE_POSITION_ID_TEMPLATE",
                          match.group(0)))
            break
    match = _search(
        r"\b(?:your offer|interview stage|interview logistics|interview) for the (?:role of\s+)?"
        r"([^.!?;\n]{3,120}?)(?=\s+(?:role|position)\b|\.(?:\s|$))", condensed,
    )
    if match:
        roles.append((match.group(1), 0.90, "ROLE_STAGE_BODY", match.group(0)))
    for pattern in (
        r"\byour interest in the\s+([^!;\n]{3,150}?)\s+position\s+at\b",
        r"\bdiscuss the\s+((?:[^!?;\n]|\n[ \t]*){3,150}?)\s+role\s+further\b",
        r"\bapplication for the (?:role|position)\s*:\s*([^\n.!;]{3,180})",
        r"\bapplication for the (?:role|position) of\s+"
        r"((?:[^!?;\n]|\n[ \t]*){3,180}?)"
        r"(?=\s+(?:and|at)\b|[.;](?:\s|$)|\n\s*\n|$)",
        r"\b(?:we (?:have )?received|we've received) your application for\s+the\s+"
        r"position of\s+((?:[^!?;\n]|\n[ \t]*){3,180}?)"
        r"(?=\s+(?:and|at)\b|[.;](?:\s|$)|\n\s*\n|$)",
        r"\b(?:we (?:have )?received|we've received) your application for\s+"
        r"((?:[^!?;\n]|\n[ \t]*){3,180}?)"
        r"(?=\s*(?:,?\s+and\b|(?<!(?:Jr|Sr))\.(?:\s|$)|\n\s*\n|$))",
        r"\b(?:thank you for taking the time to apply to|time to apply to)\s+"
        r"(?:the |a |an )?([^.!?\n]{3,150}?)\s+role\s+at\b",
        r"\b(?:thank you for )?applying to (?:the |our )?"
        r"([^!;\n]{3,150}?)\s+(?:position|role)\s+at\b",
        r"\b(?:thank you for )?applying to\s+"
        r"[A-Z][\w&.' -]{1,65}?'s\s+(.+?)\s+(?:position|role)\b",
        r"\b(?:thank you for )?applying to the\s+(.+?)\s+posting\b",
        r"\bthank you for applying to (?:our |the )?"
        r"([^.!;\n]{3,150}?)\s+role\b",
    ):
        match = _search(pattern, body)
        if match:
            roles.append((match.group(1), 0.90, "ROLE_APPLICATION_BODY",
                          match.group(0)))

    if prepared.sender_name:
        match = _search(
            r"^(.+?)\s+(?:Hiring Team|Talent Acquisition|Talent Team|Talent|"
            r"Recruiting(?: Team)?|Recruitment(?: Team)?|Careers)$", prepared.sender_name,
        )
        if match:
            employers.append((match.group(1), 0.92, "EMPLOYER_SENDER_BRAND", match.group(0)))
        if (provider in {"Ashby", "Workday", "pymetrics", "Lever", "Greenhouse",
                         "SmartRecruiters", "iCIMS", "Eightfold", "SuccessFactors"} and not match
                and _domain_value(prepared.sender_domain, PROVIDER_DOMAINS) == provider):
            display = re.sub(r"\s+(?:via|on behalf of)\s+" + re.escape(provider) + r"$",
                             "", prepared.sender_name, flags=re.IGNORECASE)
            if (display.casefold() not in {"no reply", "noreply", "notifications", "recruiting"}
                    and not _search(r"workday|do.?not.?reply|no.?reply|notifications?", display)
                    and not provider_name(display)
                    and _literal_fragment(display, subject + "\n" + body)):
                employers.append((display, 0.90, "EMPLOYER_SENDER_BRAND",
                                  prepared.sender_name))
    mapped = _domain_value(prepared.sender_domain, EMPLOYER_DOMAINS)
    if mapped:
        employers.append((mapped, 0.92, "EMPLOYER_SENDER_DOMAIN",
                          f"Known employer sender domain: {prepared.sender_domain}"))

    if (provider in {"Workday", "pymetrics"} and prepared.sender_email
            and _domain_value(prepared.sender_domain, PROVIDER_DOMAINS) == provider):
        local = prepared.sender_email.split("@", 1)[0]
        # Template-local employer brands are usable only with a literal
        # corroborating mention in the current subject/body.
        brand = re.sub(r"(?i)(?:[._+-](?:careers|recruiting|jobs|talent|pymetrics|"
                       r"workday|noreply|no-reply|notifications?))+$", "", local)
        brand = re.sub(r"[._-]+", " ", brand).strip()
        alias = canonical_company(brand)
        if alias != brand and _literal_fragment(alias, subject + "\n" + body):
            brand = alias
        short_brand_confirmed = len(brand) >= 4 or bool(re.search(
            r"(?<!\w)" + re.escape(brand.upper()) + r"(?!\w)", subject + "\n" + body,
        ))
        mention = _search(r"(?<!\w)" + r"\s+".join(map(re.escape, brand.split())) + r"(?!\w)",
                          subject + "\n" + body) if len(brand) >= 3 and short_brand_confirmed else None
        if mention:
            brand = mention.group(0)
            source = "WORKDAY_SENDER_BRAND" if provider == "Workday" else "PYMETRICS_SENDER_BRAND"
            employers.append((brand, 0.96, source, prepared.sender_email))
    if provider == "pymetrics":
        match = _search(r"^\s*(.+?)\s*[-|]\s*(?:pymetrics|assessment)\b", subject)
        if match:
            employers.append((match.group(1), 0.95, "PYMETRICS_SUBJECT_BRAND", match.group(0)))

    for link in prepared.links:
        mapped = _domain_value(_link_domain(link), EMPLOYER_DOMAINS)
        if mapped and _search(r"careers|jobs|recruit", link):
            employers.append((mapped, 0.85, "EMPLOYER_CAREERS_URL",
                              f"Employer careers URL: {link}"))

    for match in re.finditer(
        r"\b(?:currently )?reviewing your application for\s+"
        r"((?:[^.!;?\n]|\n[ \t]*){3,180}?)"
        r"(?=,\s*we(?:'ve| have)\b|\s*[.;](?:\s|$)|"
        r"\s+(?:and|if|to)\b|\n\s*\n|$)", body, re.IGNORECASE,
    ):
        roles.append((match.group(1), 0.85, "ROLE_APPLICATION_BODY", match.group(0)))

    for match in re.finditer(
        r"\b(?:application for|applied for|applying for)\s+(?:the |a |an )?"
        r"([^.!;]{3,150}?)\s+(?:role|position)\b", body, re.IGNORECASE,
    ):
        roles.append((match.group(1), 0.85, "ROLE_APPLICATION_BODY", match.group(0)))

    for match in re.finditer(
        r"\byour\s+(?:interview\s+results|results)\s+(?:for|from)\s+the\s+"
        r"((?:[^.!;?\n]|\n[ \t]*){3,150}?)"
        r"(?=\s+(?:have|has|are|were)\b|\s+[.;]|\n\s*\n|$)", body, re.IGNORECASE,
    ):
        roles.append((match.group(1), 0.85, "ROLE_APPLICATION_BODY", match.group(0)))

    match = _search(
        r"\boffer awaiting your signature\s*[-–—]\s*[^\n]{2,60}?\s[-–—]\s*\d{5,}\s*[-–—]\s*(.+)$",
        subject,
    )
    if match:
        roles.append((match.group(1), 0.95, "ROLE_OFFER_SIGNATURE_SUBJECT", match.group(0)))
    match = _search(
        r"\bapplication received\s*[-–—]\s*(?:R-?\d{4,}\s+)?(.{3,140})$", subject,
    )
    if match:
        roles.append((match.group(1), 0.93, "ROLE_RECEIPT_SUBJECT", match.group(0)))
    for text, confidence, source in (
        (subject, 0.92, "ROLE_SUBJECT_APPLICATION"),
        (body, 0.55, "ROLE_GENERIC_BODY"),
    ):
        for pattern in (
            r"\b(?:application for|applied for|applying for|consideration for|"
            r"offer you)\s+(?:the |a |an )?([^!;\n]{3,180})",
            r"\b(?:application|interview)\s*(?:update\s*)?[-:–—]\s*([^\n]+)",
            r"\byour\s+([^.!;\n]{3,140}?)\s+application\b(?!\s+(?:developer|engineer|analyst))",
        ):
            for match in re.finditer(pattern, text, re.IGNORECASE):
                roles.append((match.group(1), confidence, source, match.group(0)))
    titles = find_titles("" if is_assessment_vendor(prepared) else subject, body)
    roles.extend((found.title, 0.80, "STATED_TITLE", found.evidence) for found in titles)
    # Stable sort keeps template order among equally strong candidates while
    # moving generic prose behind labeled, sender and URL evidence.
    employers.sort(key=lambda item: -item[1])
    roles.sort(key=lambda item: -item[1])

    company = None
    company_confidence = 0.0
    company_source = company_evidence = None
    rejected_company = None
    rejected_company_source = rejected_company_evidence = None
    for raw, confidence, source, evidence in employers:
        candidate = validate_employer(raw, evidence, source, prepared)
        if candidate:
            company, company_confidence = candidate, confidence
            company_source, company_evidence = source, evidence
            break
        if rejected_company is None:
            rejected_company = raw.strip()
            rejected_company_source, rejected_company_evidence = source, evidence
    if not company:
        company_source, company_evidence = rejected_company_source, rejected_company_evidence
    role = None
    role_confidence = 0.0
    role_source = role_evidence = None
    rejected_role = None
    rejected_role_source = rejected_role_evidence = None
    for raw, confidence, source, evidence in roles:
        candidate = validate_role(raw, evidence, source, prepared)
        if candidate and (not company or not _role_is_employer(candidate, company)):
            if company:
                candidate = re.sub(r"^" + re.escape(company) + r"\s+(?=20\d{2}\s|[A-Z][a-z]+ing\b)",
                                   "", candidate)
            if company:
                candidate = re.sub(r"\s+[-–—]\s+" + re.escape(company) + r"$", "", candidate)
            if company and source == "ROLE_RECEIPT_SUBJECT":
                candidate = re.sub(r"^" + re.escape(company) + r"\s+", "", candidate)
            role, role_confidence = candidate, confidence
            role_source, role_evidence = source, evidence
            break
        if rejected_role is None:
            rejected_role = raw.strip()
            rejected_role_source, rejected_role_evidence = source, evidence
    if not role:
        role_source, role_evidence = rejected_role_source, rejected_role_evidence

    text = subject + "\n" + body
    requisition = _search(
        r"\b(?:requisition(?:\s*(?:id|number|no\.?))?\b|"
        r"req(?:uisition)?(?:\s*(?:id|number|no\.?))?(?:[.#]|\b)|"
        r"job\s*(?:id|number|no\.?))\s*[:#.-]?\s*"
        r"((?=[A-Z_-]*\d)[A-Z0-9][A-Z0-9_-]{2,39})\b", text,
    ) or _search(r"\b(R-\d{4,})\b", text) or _search(
        r"\b(?:applying to|application for|application status)\b"
        r"[^.!;\n]{0,60}?[-–—|]\s*(\d{3,})\s*[-–—|]", subject,
    ) or _search(r"\((R\d{5,})\)\s+(?:role|position)\b", text) or _search(
        r"\(ID:\s*(\d{5,})\)", text)
    application = _search(
        r"\bapplication\s*(?:id|number|no\.)\s*[:#.-]?\s*([A-Z0-9][A-Z0-9_-]{2,39})\b", text,
    )
    requisition_id = requisition.group(1) if requisition else structured_id
    requisition_source = "REQUISITION_LABELED_FIELD" if requisition_id else None
    requisition_evidence = requisition.group(0) if requisition else structured_id_evidence
    posting = next((found for found in titles if found.posting_id), None)
    if not requisition_id and posting:
        requisition_id = posting.posting_id
        requisition_source, requisition_evidence = "TITLE_POSTING_ID", posting.evidence
    location = _search(r"(?:^|\n)\s*(?:job )?location\s*:\s*([^\n;]+)", body)
    evidence = tuple(item for item in (company_evidence, role_evidence,
                                        requisition.group(0) if requisition else None) if item)
    return Identity(
        employer=canonical_company(company) if company else None,
        employer_confidence=company_confidence, raw_company=company,
        role=role, role_confidence=role_confidence,
        requisition_id=requisition_id,
        ats_application_id=application.group(1) if application else None,
        location=location.group(1).strip() if location else None,
        evidence=evidence, employer_source=company_source, employer_evidence=company_evidence,
        role_source=role_source, role_evidence=role_evidence,
        requisition_source=requisition_source,
        requisition_evidence=requisition_evidence,
        rejected_employer_candidate=rejected_company,
        rejected_role_candidate=rejected_role,

    )


def context_identity(email: EmailMessage, identity: Identity, context: list[RecruitingEvent] | None) -> Identity:
    """Fill missing identity only from consistent, earlier events in the same Gmail thread."""
    if not context or not email.thread_id:
        return identity
    eligible = [event for event in context if event.thread_id == email.thread_id
                and event.message_id != email.message_id and event.received_at <= received_at(email)
                and event.employer and event.employer_confidence >= MIN_CONFIDENCE]
    if not eligible:
        return identity
    companies = {canonical_company(event.employer or "") for event in eligible}
    if len(companies) != 1 or (identity.employer and identity.employer not in companies):
        return identity
    roles = {event.role for event in eligible if event.role and event.role_confidence >= MIN_CONFIDENCE}
    reqs = {event.requisition_id for event in eligible if event.requisition_id}
    application_ids = {event.ats_application_id for event in eligible if event.ats_application_id}
    if (identity.requisition_id and reqs and identity.requisition_id not in reqs) or (
        identity.ats_application_id and application_ids and identity.ats_application_id not in application_ids
    ):
        return identity
    if identity.role and roles and identity.role not in roles:
        return identity
    # More than one historical identity must not silently supply a role/application ID.
    unique = len(roles) <= 1 and len(reqs) <= 1 and len(application_ids) <= 1
    changed_role = bool(_search(r"(?:different|another|new) (?:role|position)|now for", email.content))
    inherit = unique and not changed_role
    role = identity.role or (next(iter(roles)) if inherit and roles else None)
    return replace(
        identity,
        employer=identity.employer or next(iter(companies)),
        employer_confidence=identity.employer_confidence if identity.employer else 0.85,
        role=role,
        role_confidence=identity.role_confidence if identity.role else (0.80 if role else 0.0),
        requisition_id=identity.requisition_id or (next(iter(reqs)) if inherit and reqs else None),
        ats_application_id=identity.ats_application_id or (next(iter(application_ids)) if inherit and application_ids else None),
        employer_source=identity.employer_source if identity.employer else "THREAD_IDENTITY",
        employer_evidence=identity.employer_evidence if identity.employer else
        "Identity supported by consistent earlier messages in this Gmail thread",
        role_source=identity.role_source if identity.role else ("THREAD_IDENTITY" if role else None),
        role_evidence=identity.role_evidence if identity.role else (
            "Identity supported by consistent earlier messages in this Gmail thread" if role else None
        ),
        requisition_source=identity.requisition_source if identity.requisition_id else (
            "THREAD_IDENTITY" if inherit and reqs else None
        ),
        requisition_evidence=identity.requisition_evidence if identity.requisition_id else (
            "Identity supported by consistent earlier messages in this Gmail thread" if inherit and reqs else None
        ),
        evidence=identity.evidence + ("Identity supported by consistent earlier messages in this Gmail thread",),
    )


def build_event(email: EmailMessage, prepared: PreparedEmail, identity: Identity, signal: EventSignal,
                evidence: list[str] | None = None) -> RecruitingEvent:
    """Construct one fresh event, taking all immutable metadata from the current email."""
    return RecruitingEvent(
        message_id=email.message_id, thread_id=email.thread_id,
        employer=identity.employer, employer_confidence=identity.employer_confidence,
        role=identity.role, raw_role=identity.role,
        normalized_role=normalized_role(identity.role) if identity.role else None,
        role_confidence=identity.role_confidence,
        requisition_id=identity.requisition_id, ats_application_id=identity.ats_application_id,
        location=identity.location, event_type=signal.event_type, event_confidence=signal.confidence,
        received_at=received_at(email), sender_name=prepared.sender_name,
        sender_email=prepared.sender_email, sender_domain=prepared.sender_domain,
        platform=prepared.platform, evidence=list(identity.evidence) + (evidence or [signal.evidence]),
        raw_subject=email.subject, email_link=email.email_link, raw_company=identity.raw_company,
    )


def validate_extracted_fields(email: EmailMessage, decision: ExtractionDecision) -> ExtractionDecision:
    """Apply the same source-aware identity gate to rules, model and direct store callers.

    Keep the current event and raw candidates when a field fails; an unsafe
    employer can never become an application seed merely by bypassing an extractor.
    """
    event = decision.event
    if event is None:
        return decision
    prepared = prepare_email(email)
    provenance = decision.provenance
    changes: dict[str, object] = {}
    audit: dict[str, object] = {}
    reason = decision.review_reason

    if event.employer is not None:
        raw = event.raw_company or event.employer
        validated = validate_employer(raw, provenance.employer_evidence,
                                      provenance.employer_source, prepared)
        if not validated or canonical_company(validated) != canonical_company(event.employer) or (
            event.role and normalized_role(raw) == normalized_role(event.role)
        ):
            changes.update(employer=None, employer_confidence=0.0)
            audit["rejected_employer_candidate"] = raw
            reason = reason or "Employer candidate failed organization-name validation"
        else:
            canonical = canonical_company(validated) or None
            if not canonical:
                changes.update(employer=None, employer_confidence=0.0)
                audit["rejected_employer_candidate"] = raw
                reason = reason or "Employer candidate failed organization-name validation"
            else:
                changes["employer"] = canonical
                if provenance.employer_source == "EMPLOYER_GENERIC_BODY":
                    changes["employer_confidence"] = min(event.employer_confidence, 0.55)
                elif provenance.employer_source == "OLLAMA":
                    changes["employer_confidence"] = min(event.employer_confidence, 0.92)
    else:
        if event.employer_confidence:
            changes["employer_confidence"] = 0.0
        if event.raw_company and not provenance.rejected_employer_candidate:
            audit["rejected_employer_candidate"] = event.raw_company
        if event.raw_company or provenance.rejected_employer_candidate:
            reason = reason or "Employer candidate failed organization-name validation"

    if event.role is not None:
        raw = event.raw_role or event.role
        validated = validate_role(raw, provenance.role_evidence, provenance.role_source, prepared)
        if not validated or validated != event.role or (
            event.employer and _role_is_employer(validated, event.employer)
        ):
            # A failed title candidate nulls the field and stays auditable;
            # with a valid employer and action the event remains projectable.
            changes.update(role=None, role_confidence=0.0, normalized_role=None)
            audit["rejected_role_candidate"] = raw
        else:
            changes["normalized_role"] = normalized_role(validated) or None
            if provenance.role_source == "ROLE_GENERIC_BODY":
                changes["role_confidence"] = min(event.role_confidence, 0.55)
            elif provenance.role_source == "OLLAMA":
                changes["role_confidence"] = min(event.role_confidence, 0.92)
    else:
        if event.role_confidence:
            changes["role_confidence"] = 0.0
        if event.normalized_role:
            changes["normalized_role"] = None
        if event.raw_role and not provenance.rejected_role_candidate:
            audit["rejected_role_candidate"] = event.raw_role

    if event.requisition_id and not validate_requisition(
        event.requisition_id, provenance.requisition_evidence,
        provenance.requisition_source, prepared,
    ):
        changes["requisition_id"] = None
        audit["rejected_requisition_candidate"] = event.requisition_id

    if not changes and not audit and reason == decision.review_reason:
        return decision
    return decision.model_copy(update={
        "event": event.model_copy(update=changes) if changes else event,
        "provenance": provenance.model_copy(update=audit) if audit else provenance,
        "review_reason": reason,
    })


class RuleBasedClassifier:
    """Cheap relevance classifier implementing the shared classifier protocol."""

    def classify(self, email: EmailMessage) -> EmailClassification:
        """Return a conservative classification without contacting any model service."""
        return classify_prepared(email, prepare_email(email))


class RuleBasedExtractor:
    """Deterministic baseline with explicit review decisions for unsupported wording."""

    def extract_from_email(self, email: EmailMessage,
                           context: list[RecruitingEvent] | None = None) -> ExtractionDecision:
        """Emit zero or one event; missing identity remains unknown and requires review."""
        prepared = prepare_email(email)
        classification = classify_prepared(email, prepared)
        if classification.email_type != EmailType.APPLICATION_EVENT:
            return ExtractionDecision(classification=classification, review_reason=(
                classification.reason if classification.email_type == EmailType.UNKNOWN else None
            ))
        signal = event_signal(prepared)
        if signal is None:
            return ExtractionDecision(classification=classification,
                                      review_reason="No explicit current recruiting event")
        identity = context_identity(email, extract_identity(prepared), context)
        event = build_event(email, prepared, identity, signal)
        provenance = ExtractionProvenance(
            event_source=signal.source, event_evidence=signal.evidence,
            employer_source=identity.employer_source, employer_evidence=identity.employer_evidence,
            role_source=identity.role_source, role_evidence=identity.role_evidence,
            requisition_source=identity.requisition_source,
            requisition_evidence=identity.requisition_evidence,
            rejected_employer_candidate=identity.rejected_employer_candidate,
            rejected_role_candidate=identity.rejected_role_candidate,
        )
        return validate_extracted_fields(
            email, ExtractionDecision(classification=classification, event=event, provenance=provenance)
        )
