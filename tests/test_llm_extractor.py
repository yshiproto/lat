"""Tests for the rule-first Ollama extractor and its strict model schema."""

import json
from datetime import datetime
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from lazy_email.llm.extractor import (
    JobApplicationExtractor,
    LLMExtractorError,
    ModelDecision,
    parse_model_response,
)
from lazy_email.models.email import EmailMessage
from lazy_email.models.recruiting import EmailType, EventType

if TYPE_CHECKING:
    from _pytest.logging import LogCaptureFixture
    from pytest_mock.plugin import MockerFixture


def _model_email(message_id: str = "next-steps") -> EmailMessage:
    """Build an ambiguous email the deterministic rules hand to the model."""
    when = datetime(2026, 1, 10, 14, 30, 0)
    return EmailMessage(
        message_id=message_id,
        subject="Next steps",
        content="We would like to move forward in the process.",
        date_sent=when,
        email_link=f"https://mail.google.com/mail/u/0/#inbox/{message_id}",
        sender="recruiting@bigcorp.com",
    )


@pytest.fixture
def mock_ollama_client(mocker: "MockerFixture") -> Mock:
    """Create a mock Ollama client.

    Returns:
        Mock client with chat method.
    """
    mock_client = Mock()
    mocker.patch("lazy_email.llm.extractor.ollama.Client", return_value=mock_client)
    return mock_client


class TestJobApplicationExtractorInit:
    """Tests for lazy extractor construction."""

    def test_init_with_defaults(self, mocker: "MockerFixture") -> None:
        """Test extractor initializes with default settings."""
        mock_settings = Mock()
        mock_settings.ollama_model = "qwen2.5:3b"
        mock_settings.ollama_host = "http://localhost:11434"
        mocker.patch("lazy_email.llm.extractor.get_settings", return_value=mock_settings)
        mocker.patch("lazy_email.llm.extractor.ollama.Client")

        extractor = JobApplicationExtractor()

        assert extractor.model == "qwen2.5:3b"
        assert extractor.host == "http://localhost:11434"

    def test_init_with_custom_values(self, mocker: "MockerFixture") -> None:
        """Test extractor initializes with custom values."""
        mocker.patch("lazy_email.llm.extractor.ollama.Client")

        extractor = JobApplicationExtractor(
            model="llama3.2:3b",
            host="http://custom:11434",
        )

        assert extractor.model == "llama3.2:3b"
        assert extractor.host == "http://custom:11434"


class TestOllamaClientTimeout:
    """Inference clients are constructed with bounded socket timeouts."""

    def test_ollama_client_gets_explicit_timeout(self, mocker: "MockerFixture") -> None:
        """A hung Ollama server must not stall the pipeline forever; reads cap at 120s."""
        mocker.patch("lazy_email.llm.extractor.get_settings")
        client_factory = mocker.patch("lazy_email.llm.extractor.ollama.Client")
        client_factory.return_value.list.return_value = {"models": [{"model": "qwen2.5:3b"}]}

        extractor = JobApplicationExtractor(model="qwen2.5:3b", host="http://localhost:11434")

        assert extractor.verify_connection() is True
        timeout = client_factory.call_args.kwargs["timeout"]
        assert timeout.read == 120.0
        assert timeout.connect == 5.0


class TestVerifyConnection:
    """Connection checks target the exact configured model tag."""

    def test_verify_connection_success(self, mock_ollama_client: Mock, mocker: "MockerFixture") -> None:
        """An available exact model name passes the check."""
        mocker.patch("lazy_email.llm.extractor.get_settings")
        mock_ollama_client.list.return_value = {"models": [{"model": "qwen2.5:3b"}]}

        extractor = JobApplicationExtractor(model="qwen2.5:3b", host="http://localhost:11434")

        assert extractor.verify_connection() is True

    def test_verify_connection_accepts_latest_tag(self, mock_ollama_client: Mock, mocker: "MockerFixture") -> None:
        """A tagless model name matches its implicit :latest listing entry."""
        mocker.patch("lazy_email.llm.extractor.get_settings")
        mock_ollama_client.list.return_value = {"models": [{"model": "llama3.2:latest"}]}

        extractor = JobApplicationExtractor(model="llama3.2", host="http://localhost:11434")

        assert extractor.verify_connection() is True

    def test_verify_connection_model_mismatch(
        self, mock_ollama_client: Mock, mocker: "MockerFixture", caplog: "LogCaptureFixture"
    ) -> None:
        """A different tag of the same family fails and advises pulling the model."""
        mocker.patch("lazy_email.llm.extractor.get_settings")
        mock_ollama_client.list.return_value = {"models": [{"model": "qwen2.5:7b"}]}

        extractor = JobApplicationExtractor(model="qwen2.5:3b", host="http://localhost:11434")
        with caplog.at_level("WARNING"):
            assert extractor.verify_connection() is False

        assert "ollama pull qwen2.5:3b" in caplog.text

    def test_verify_connection_failure(self, mock_ollama_client: Mock, mocker: "MockerFixture",
                                       caplog: "LogCaptureFixture") -> None:
        """Service errors return False and log the host, never raising."""
        mocker.patch("lazy_email.llm.extractor.get_settings")
        mock_ollama_client.list.side_effect = ConnectionError("unavailable")

        extractor = JobApplicationExtractor(model="qwen2.5:3b", host="http://localhost:11434")
        with caplog.at_level("WARNING"):
            assert extractor.verify_connection() is False

        assert "http://localhost:11434" in caplog.text

    def test_rules_only_never_contacts_service(self, mocker: "MockerFixture") -> None:
        """Deterministic mode reports readiness without constructing a client."""
        client_factory = mocker.patch("lazy_email.llm.extractor.ollama.Client")
        mocker.patch("lazy_email.llm.extractor.get_settings")

        extractor = JobApplicationExtractor(model="qwen2.5:3b", host="http://localhost:11434",
                                            rules_only=True)

        assert extractor.verify_connection() is True
        client_factory.assert_not_called()


class TestCallLLM:
    """Transport failures become retryable extractor errors."""

    def test_call_llm_wraps_service_error(self, mock_ollama_client: Mock, mocker: "MockerFixture") -> None:
        """Any transport exception raises LLMExtractorError rather than a bare error."""
        mocker.patch("lazy_email.llm.extractor.get_settings")
        mock_ollama_client.chat.side_effect = ConnectionError("refused")

        extractor = JobApplicationExtractor(model="qwen2.5:3b", host="http://localhost:11434")

        with pytest.raises(LLMExtractorError, match="Ollama extraction failed"):
            extractor._call_llm("prompt")

    def test_call_llm_rejects_non_text_content(self, mock_ollama_client: Mock,
                                               mocker: "MockerFixture") -> None:
        """A schema-constrained response without message text is a service failure."""
        mocker.patch("lazy_email.llm.extractor.get_settings")
        mock_ollama_client.chat.return_value = {"message": {"content": None}}

        extractor = JobApplicationExtractor(model="qwen2.5:3b", host="http://localhost:11434")

        with pytest.raises(LLMExtractorError, match="did not contain message text"):
            extractor._call_llm("prompt")


def _decision_payload(**overrides: object) -> dict[str, object]:
    """Build a minimal valid strict application-event payload."""
    payload: dict[str, object] = {
        "email_type": "APPLICATION_EVENT",
        "confidence": 0.95,
        "reason": "Explicit confirmation",
        "employer": "Google",
        "employer_confidence": 0.95,
        "role": "Software Engineer",
        "role_confidence": 0.95,
        "requisition_id": None,
        "ats_application_id": None,
        "location": None,
        "event_type": "APPLICATION_RECEIVED",
        "event_confidence": 0.95,
        "evidence": ["received your application"],
    }
    payload.update(overrides)
    return payload


class TestParseModelResponse:
    """The parser admits exactly one strict JSON object."""

    def test_parses_valid_decision(self) -> None:
        """A complete schema-conformant payload round-trips into a ModelDecision."""
        decision = parse_model_response(json.dumps(_decision_payload()))

        assert decision.email_type == EmailType.APPLICATION_EVENT
        assert decision.event_type == EventType.APPLICATION_RECEIVED
        assert decision.employer == "Google"

    def test_rejects_fenced_json(self) -> None:
        """Markdown fences from chatty models are not accepted."""
        with pytest.raises(json.JSONDecodeError):
            parse_model_response("```json\n" + json.dumps(_decision_payload()) + "\n```")

    def test_rejects_trailing_prose(self) -> None:
        """Extra narration after the object fails parsing."""
        with pytest.raises(json.JSONDecodeError):
            parse_model_response(json.dumps(_decision_payload()) + " Hope this helps!")

    def test_rejects_duplicate_keys(self) -> None:
        """Contradictory duplicated keys never silently coerce."""
        text = '{"email_type":"NEWSLETTER","email_type":"APPLICATION_EVENT"}'

        with pytest.raises(ValueError, match="Duplicate JSON key"):
            parse_model_response(text)

    def test_rejects_extra_keys(self) -> None:
        """Fields outside the schema (e.g. fabricated dates) are forbidden."""
        with pytest.raises(ValidationError):
            parse_model_response(json.dumps(_decision_payload(date_applied="2026-01-01")))


class TestModelDecisionSchema:
    """Cross-field validation blocks placeholder and contradictory output."""

    def test_rejects_placeholder_employer(self) -> None:
        """N/A-style placeholders must be JSON null."""
        with pytest.raises(ValidationError):
            ModelDecision.model_validate(_decision_payload(employer="N/A"))

    def test_rejects_nonzero_confidence_for_null_employer(self) -> None:
        """An unknown employer cannot claim partial confidence."""
        with pytest.raises(ValidationError):
            ModelDecision.model_validate(_decision_payload(employer=None, employer_confidence=0.4))

    def test_rejects_identity_on_non_application(self) -> None:
        """A newsletter cannot smuggle an employer."""
        with pytest.raises(ValidationError):
            ModelDecision.model_validate(_decision_payload(
                email_type="NEWSLETTER", event_type=None, event_confidence=0.0,
                evidence=[], employer="Google", employer_confidence=0.9,
            ))

    def test_requires_event_type_for_application(self) -> None:
        """APPLICATION_EVENT without a controlled event type is rejected."""
        with pytest.raises(ValidationError):
            ModelDecision.model_validate(_decision_payload(event_type=None))

    def test_requires_evidence_for_application(self) -> None:
        """APPLICATION_EVENT without literal evidence is rejected."""
        with pytest.raises(ValidationError):
            ModelDecision.model_validate(_decision_payload(evidence=[]))

    def test_normalizes_percentage_confidences_without_changing_probabilities(self) -> None:
        """JSON percentages and fractions share the strict downstream [0, 1] contract."""
        parsed = parse_model_response(json.dumps(_decision_payload(
            confidence=100, employer_confidence=98, role_confidence=72, event_confidence=1,
        )))
        assert (parsed.confidence, parsed.employer_confidence,
                parsed.role_confidence, parsed.event_confidence) == (1.0, 0.98, 0.72, 1.0)
        assert parse_model_response(json.dumps(_decision_payload(confidence=0.72))).confidence == 0.72

    @pytest.mark.parametrize("invalid", [101, -1, True, "98", float("nan")])
    def test_rejects_invalid_json_confidence_types_and_bounds(self, invalid: object) -> None:
        """Confidence normalization cannot coerce booleans, strings, nonfinite or out-of-range numbers."""
        with pytest.raises((ValidationError, ValueError)):
            parse_model_response(json.dumps(_decision_payload(confidence=invalid)))

    def test_rejects_not_available_placeholder(self) -> None:
        """Placeholder sets match the store's; 'Not available' is not an employer."""
        with pytest.raises(ValidationError):
            ModelDecision.model_validate(_decision_payload(employer="Not available"))
        with pytest.raises(ValidationError):
            ModelDecision.model_validate(
                _decision_payload(employer="Google", role="not mentioned")
            )


class TestModelConfidenceGates:
    """Low-confidence or ungrounded model output abstains to review, never to rows."""

    @staticmethod
    def _extractor_with_payload(mocker: "MockerFixture", payload: dict[str, object]):
        mocker.patch("lazy_email.llm.extractor.get_settings")
        extractor = JobApplicationExtractor(model="qwen2.5:3b", host="http://localhost:11434")
        extractor._call_llm = lambda _prompt: json.dumps(payload)
        return extractor

    def test_low_relevance_confidence_is_reviewed(self, mocker: "MockerFixture") -> None:
        """Relevance below MIN_CONFIDENCE never produces an application event."""
        extractor = self._extractor_with_payload(
            mocker, _decision_payload(confidence=0.4)
        )

        result = extractor.extract_from_email(_model_email())

        assert result.event is None
        assert "relevance confidence" in (result.review_reason or "")

    def test_zero_integer_confidences_are_valid_abstention(
        self, mocker: "MockerFixture"
    ) -> None:
        """A model's JSON zeroes must not turn a safe abstention into a schema error."""
        payload = _decision_payload(
            email_type="UNKNOWN", confidence=0, reason="No current recruiting action",
            employer=None, employer_confidence=0, role=None, role_confidence=0,
            event_type=None, event_confidence=0, evidence=[],
        )
        extractor = self._extractor_with_payload(mocker, payload)

        result = extractor.extract_from_email(_model_email())

        assert result.event is None
        assert result.review_reason == "Model relevance confidence is below threshold"

    def test_low_event_confidence_is_reviewed(self, mocker: "MockerFixture") -> None:
        """An uncertain action abstains even when the email is confidently relevant."""
        extractor = self._extractor_with_payload(
            mocker, _decision_payload(event_confidence=0.4)
        )

        result = extractor.extract_from_email(_model_email())

        assert result.event is None
        assert "event confidence" in (result.review_reason or "")

    def test_non_verbatim_evidence_is_reviewed(self, mocker: "MockerFixture") -> None:
        """Model evidence that is not in the current message cannot create an event."""
        extractor = self._extractor_with_payload(
            mocker, _decision_payload(evidence=["received your application"])
        )

        result = extractor.extract_from_email(_model_email())

        assert result.event is None
        assert "verbatim" in (result.review_reason or "")


class TestFooterExclusion:
    """A boilerplate footer hit like 'unsubscribe' is not a final exclusion verdict."""

    @staticmethod
    def _footer_email() -> EmailMessage:
        """Marketing-footer wording with no deterministic recruiting action."""
        when = datetime(2026, 2, 3, 10, 0, 0)
        return EmailMessage(
            message_id="footer-1",
            subject="Engineering recruiting update",
            content=("Hi Jordan, here is information about your interview next week.\n"
                     "To change your preferences, unsubscribe."),
            date_sent=when,
            email_link="https://mail.google.com/mail/u/0/#inbox/footer-1",
            sender="recruiting@bigcorp.com",
        )

    @staticmethod
    def _extractor(mocker: "MockerFixture", payload: dict[str, object], *,
                   rules_only: bool = False) -> JobApplicationExtractor:
        mocker.patch("lazy_email.llm.extractor.get_settings")
        mocker.patch("lazy_email.llm.extractor.ollama.Client")
        extractor = JobApplicationExtractor(model="qwen2.5:3b", host="http://localhost:11434",
                                            rules_only=rules_only)
        extractor._call_llm = lambda _prompt: json.dumps(payload)
        return extractor

    def test_rules_alone_would_exclude_the_email(self, mocker: "MockerFixture") -> None:
        """Baseline: deterministic rules mark this footer email MARKETING."""
        mocker.patch("lazy_email.llm.extractor.get_settings")
        mocker.patch("lazy_email.llm.extractor.ollama.Client")
        decision = JobApplicationExtractor(
            model="m", host="h", rules_only=True
        ).extract_from_email(self._footer_email())

        assert decision.classification.email_type == EmailType.MARKETING
        assert decision.event is None

    def test_rules_only_still_honors_exclusion(self, mocker: "MockerFixture") -> None:
        """Deterministic mode never contacts the model for footer exclusions."""
        payload = _decision_payload(
            event_type="INTERVIEW_INVITED",
            evidence=["information about your interview"],
        )
        extractor = self._extractor(mocker, payload, rules_only=True)

        result = extractor.extract_from_email(self._footer_email())

        assert result.classification.email_type == EmailType.MARKETING
        assert result.event is None


def test_nonapplication_model_identity_is_discarded_without_losing_type(
    mocker: "MockerFixture",
) -> None:
    """A noisy recommendation may name a job without creating an application."""
    mocker.patch("lazy_email.llm.extractor.get_settings")
    extractor = JobApplicationExtractor(model="qwen2.5:3b")
    response = _decision_payload(
        email_type="NEWSLETTER", confidence=98, reason="A digest, not an application",
        event_type=None, event_confidence=0, evidence=[],
        employer="Acme", employer_confidence=90, role="Software Engineer Intern",
        role_confidence=87, requisition_id="R-123",
    )
    extractor._call_llm = lambda _prompt: json.dumps(response)
    decision = extractor.extract_from_email(_model_email("nonapp-noise"))
    assert decision.classification.email_type == EmailType.NEWSLETTER
    assert decision.event is None
    assert set(decision.provenance.discarded_non_application_fields) >= {
        "employer", "role", "requisition_id",
    }
    assert decision.provenance.confidence_normalizations


def test_eventful_nonapplication_response_remains_invalid() -> None:
    """A contradiction carrying a recruiting action cannot be sanitized away."""
    response = _decision_payload(
        email_type="NEWSLETTER", event_type="OFFER", event_confidence=70,
    )
    with pytest.raises(ValidationError):
        parse_model_response(json.dumps(response))


def test_low_model_relevance_preserves_explicit_rule_event_for_review(
    mocker: "MockerFixture",
) -> None:
    """An affirmed receipt is retained even if the model cannot resolve its employer."""
    mocker.patch("lazy_email.llm.extractor.get_settings")
    extractor = JobApplicationExtractor(model="qwen2.5:3b")
    response = _decision_payload(
        email_type="UNKNOWN", confidence=35, reason="Employer missing",
        employer=None, employer_confidence=0, role=None, role_confidence=0,
        event_type=None, event_confidence=0, evidence=[],
    )
    extractor._call_llm = lambda _prompt: json.dumps(response)
    email = _model_email("rule-preserved").model_copy(update={
        "subject": "Application update", "content": "We've received your application.",
        "sender": "notifications@ashbyhq.com",
    })
    decision = extractor.extract_from_email(email)
    assert decision.classification.email_type == EmailType.APPLICATION_EVENT
    assert decision.event is not None
    assert decision.event.event_type == EventType.APPLICATION_RECEIVED
    assert decision.review_reason
    assert decision.provenance.model_relevance_confidence == 0.35


def test_percent_model_application_passes_current_evidence_gate(
    mocker: "MockerFixture",
) -> None:
    """A percentage-valued structured response can recover literal ATS identity."""
    mocker.patch("lazy_email.llm.extractor.get_settings")
    extractor = JobApplicationExtractor(model="qwen2.5:3b")
    response = _decision_payload(
        confidence=98, employer="Acme", employer_confidence=90,
        role="Senior Engineer", role_confidence=85, event_confidence=95,
        evidence=["received your application"],
    )
    extractor._call_llm = lambda _prompt: json.dumps(response)
    email = _model_email("percent-application").model_copy(update={
        "subject": "Acme application update",
        "content": "We received your application for Senior Engineer at Acme.",
        "sender": "notifications@ashbyhq.com",
    })
    decision = extractor.extract_from_email(email)
    assert decision.event is not None
    assert decision.event.employer == "Acme"
    assert decision.event.role == "Senior Engineer"
    assert decision.classification.email_type == EmailType.APPLICATION_EVENT
    assert decision.provenance.confidence_normalizations
