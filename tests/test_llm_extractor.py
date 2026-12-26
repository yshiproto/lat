"""Tests for the rule-first extractor and its small local model."""

import json
from datetime import datetime
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from lazy_email.llm.extractor import (
    JobApplicationExtractor,
    LLMExtractorError,
    ModelAnswer,
)
from lazy_email.llm.rules import prepare_email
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


def _answer(outcome: str, company: str | None = None, role: str | None = None) -> str:
    """Build one model response."""
    return json.dumps({"outcome": outcome, "company": company, "role": role})


def _mail(subject: str, content: str, sender: str = "Acme Recruiting <jobs@acme.example>",
          message_id: str = "mail") -> EmailMessage:
    return _model_email(message_id).model_copy(update={
        "subject": subject, "content": content, "sender": sender,
    })


#: A decision worded in a way no rule recognizes.
_UNUSUAL_REJECTION = _mail(
    "Your Acme application", "Thank you for your interest in the Data Analyst Intern role at Acme. "
    "The team went a different way this season. We wish you the best in your search.")


@pytest.fixture
def extract(mocker: "MockerFixture"):
    """Run extraction with a scripted model response; None forbids calling the model."""
    mocker.patch("lazy_email.llm.extractor.get_settings")

    def run(email: EmailMessage, response: str | None, **options: bool):
        extractor = JobApplicationExtractor(model="m", host="h", **options)

        def call(_prompt: str) -> str:
            assert response is not None, "the model must not be consulted"
            return response

        extractor._call_llm = call
        return extractor.extract_from_email(email)

    return run


class TestModelRequest:
    """The request keeps small models fast and on task."""

    def test_thinking_is_disabled(self, mock_ollama_client: Mock, mocker: "MockerFixture") -> None:
        """Reasoning models would otherwise spend many seconds per email before answering."""
        mocker.patch("lazy_email.llm.extractor.get_settings")
        mock_ollama_client.chat.return_value = {"message": {"content": _answer("rejected")}}

        JobApplicationExtractor(model="m", host="h").extract_from_email(_UNUSUAL_REJECTION)

        assert mock_ollama_client.chat.call_args.kwargs["think"] is False

    def test_prompt_drops_styles_and_links(self) -> None:
        """Leaked CSS and tracking links must not crowd out the message itself."""
        styles = " ".join(f".c{i} {{ color: #fff; }}" for i in range(40))
        email = _mail("Update", f"{styles} We chose someone else. https://track.example/{'x' * 500}")

        prompt = JobApplicationExtractor._prompt(prepare_email(email))

        assert "We chose someone else." in prompt
        assert "color" not in prompt
        assert "track.example" not in prompt


class TestModelAnswers:
    """The model adds outcomes the rules miss, within limits."""

    def test_rejection_the_rules_miss_is_recorded(self, extract) -> None:
        """This is what the model is for: decisions in unfamiliar wording."""
        assert extract(_UNUSUAL_REJECTION, None, rules_only=True).event is None

        decision = extract(_UNUSUAL_REJECTION, _answer("rejected", "Acme", "Data Analyst Intern"))

        assert decision.event is not None
        assert decision.event.event_type == EventType.REJECTED
        assert decision.event.employer == "Acme"
        assert decision.event.role == "Data Analyst Intern"
        assert decision.review_reason is None

    def test_offer_is_never_taken_from_the_model_alone(self, extract) -> None:
        """A false offer is the costliest mistake, so it waits for review."""
        decision = extract(_UNUSUAL_REJECTION, _answer("offer", "Acme"))

        assert decision.event is None
        assert "offer" in (decision.review_reason or "").lower()

    def test_rules_keep_the_outcome_they_recognize(self, extract) -> None:
        """A model error cannot turn a clear receipt into a rejection."""
        email = _mail("Thank you for applying to Acme", "Thank you for applying to Acme.")

        decision = extract(email, _answer("rejected", "Acme"))

        assert decision.event is not None
        assert decision.event.event_type == EventType.APPLICATION_SUBMITTED

    @pytest.mark.parametrize("response", [
        _answer("application_received", "Acme"), _answer("not_about_my_application"), "not json",
    ])
    def test_receipt_without_a_title_still_counts(self, extract, response: str) -> None:
        """No model answer, good or bad, may send an untitled receipt to review."""
        email = _mail("Thank you for applying to Acme", "Thank you for applying to Acme.")

        decision = extract(email, response)

        assert decision.event is not None
        assert decision.event.employer == "Acme"
        assert decision.review_reason is None

    def test_employer_absent_from_the_email_is_not_recorded(self, extract) -> None:
        """An invented company never creates an application."""
        email = _mail("Update", "We went a different way this season.", "Notices <a@b.example>")

        decision = extract(email, _answer("rejected", "Globex"))

        assert decision.event is None or decision.event.employer is None
        assert decision.review_reason

    def test_unrelated_mail_needs_no_review(self, extract) -> None:
        """A clear "not about an application" settles the email."""
        decision = extract(_mail("Survey", "Tell us about our careers site."),
                           _answer("not_about_my_application", "Acme"))

        assert decision.event is None
        assert decision.review_reason is None

    @pytest.mark.parametrize("response", [
        "```json\n{}\n```", '{"outcome": "maybe", "company": null, "role": null}',
        '{"outcome": "rejected"}',
    ])
    def test_malformed_answer_goes_to_review(self, extract, response: str) -> None:
        """Output outside the schema is never interpreted."""
        decision = extract(_UNUSUAL_REJECTION, response)

        assert decision.event is None
        assert decision.review_reason == "Invalid structured model response"

    def test_placeholder_values_mean_unknown(self) -> None:
        """Small models write "N/A" or an empty string instead of null."""
        answer = ModelAnswer.model_validate_json(_answer("rejected", "N/A", ""))
        assert (answer.company, answer.role) == (None, None)


class TestExcludedMail:
    """Boilerplate does not hide a decision; real newsletters stay away from the model."""

    @pytest.mark.parametrize("footer", [
        "To change your preferences, unsubscribe.", "More job matches: jobs for you at Globex.",
    ])
    def test_decision_with_boilerplate_is_consulted(self, extract, footer: str) -> None:
        """Rejections often carry an unsubscribe link or a list of other jobs."""
        email = _mail("Update from Acme", "Acme went a different way with your application for "
                      f"Data Analyst Intern. {footer}")

        assert extract(email, None, rules_only=True).event is None
        decision = extract(email, _answer("rejected", "Acme", "Data Analyst Intern"))

        assert decision.event is not None
        assert decision.event.event_type == EventType.REJECTED

    def test_job_alert_never_reaches_the_model(self, extract) -> None:
        """Recommendations stay excluded without spending model time."""
        email = _mail("Jobs for you", "New job matches: Data Analyst Intern at Acme.")
        assert extract(email, None).classification.email_type == EmailType.JOB_RECOMMENDATION
