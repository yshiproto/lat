"""Pytest configuration and shared fixtures.

This module provides common fixtures used across all test modules.
"""

from datetime import datetime
from typing import TYPE_CHECKING

import pytest

from lazy_email.models.email import EmailMessage

if TYPE_CHECKING:
    from _pytest.monkeypatch import MonkeyPatch


@pytest.fixture
def sample_email_message() -> EmailMessage:
    """Create a sample EmailMessage for testing.

    Returns:
        An EmailMessage instance with test data.
    """
    return EmailMessage(
        message_id="abc123def456",
        content="Thank you for applying to the Software Engineer position at Acme Corp. We have received your application and will review it shortly.",
        date_sent=datetime(2026, 1, 10, 14, 30, 0),
        email_link="https://mail.google.com/mail/u/0/#inbox/abc123def456",
        sender="careers@acmecorp.com",
    )


@pytest.fixture
def mock_env_vars(monkeypatch: "MonkeyPatch") -> None:
    """Set up mock environment variables for testing.

    Args:
        monkeypatch: Pytest monkeypatch fixture for modifying environment.
    """
    monkeypatch.setenv("SPREADSHEET_ID", "test_spreadsheet_id_123")
    monkeypatch.setenv("SHEET_NAME", "TestSheet")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:3b")
    monkeypatch.setenv("OLLAMA_HOST", "http://localhost:11434")
    monkeypatch.setenv("GMAIL_REQUESTS_PER_SECOND", "40")
    monkeypatch.setenv("SHEETS_WRITES_PER_MINUTE", "50")
    monkeypatch.setenv("SHEETS_BATCH_SIZE", "50")
