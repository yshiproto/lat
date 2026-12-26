"""Pydantic models for email and job application data.

This module defines the data structures used throughout the application
for representing email messages and extracted job application information.

``JobApplication`` and the legacy ``ApplicationStatus`` enum survive only to
read and compare the *old* five-column tracker; the application-centric
pipeline uses :mod:`lazy_email.models.recruiting` instead.
"""

from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ApplicationStatus(str, Enum):
    """Application status options matching the Google Sheet dropdown.

    These values must exactly match the dropdown options in the spreadsheet.
    """

    SUBMITTED = "Submitted Application - Pending Response"
    REJECTED = "Rejected"
    INTERVIEW = "Interview"
    OA_INVITE = "OA Invite"
    NA = "N/A"


class EmailMessage(BaseModel):
    """Represents a Gmail email message with relevant metadata.

    Attributes:
        message_id: The unique Gmail message ID.
        subject: The email subject line.
        content: The email body content (plain text).
        date_sent: The date and time the email was sent.
        email_link: A direct link to the email in Gmail.
        sender: The sender's email address.
    """
    model_config = ConfigDict(frozen=True)


    message_id: str = Field(..., description="Unique Gmail message ID")
    subject: str = Field(default="", description="Email subject line")
    content: str = Field(..., description="Email body content (plain text)")
    date_sent: datetime = Field(..., description="Date and time the email was sent")
    email_link: str = Field(..., description="Direct link to the email in Gmail")
    sender: str = Field(default="", description="Sender's email address")
    received_at: datetime | None = Field(default=None, description="Immutable Gmail internalDate")
    thread_id: str | None = None
    labels: tuple[str, ...] = ()
    recipient: str = Field(default="", description="To header; identifies employers in sent mail")

    @model_validator(mode="after")
    def normalize_timestamp(self) -> "EmailMessage":
        """Normalize source timestamps to UTC, never substituting processing time."""
        sent = self.date_sent
        if sent.tzinfo is None:
            sent = sent.replace(tzinfo=timezone.utc)
        received = self.received_at or sent
        if received.tzinfo is None:
            received = received.replace(tzinfo=timezone.utc)
        object.__setattr__(self, "date_sent", sent.astimezone(timezone.utc))
        object.__setattr__(self, "received_at", received.astimezone(timezone.utc))
        return self


class JobApplication(BaseModel):
    """Represents extracted job application data from an email.

    Attributes:
        company_name: The name of the employer/company.
        role: The job title or role applied for.
        status: The application status (mapped to dropdown options).
        date_submitted: The date the application-related email was received.
        email_link: A direct link to the source email in Gmail.
    """

    company_name: str = Field(..., description="Name of the employer/company")
    role: str = Field(..., description="Job title or role applied for")
    status: ApplicationStatus = Field(
        default=ApplicationStatus.NA,
        description="Application status matching spreadsheet dropdown",
    )
    date_submitted: str = Field(..., description="Date in YYYY-MM-DD format")
    email_link: str = Field(..., description="Direct link to the source email")
