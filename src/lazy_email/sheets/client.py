"""Google Sheets API client for the application-centric tracker tab.

This module provides a high-level interface to the Google Sheets API for
syncing persistent job-application entities (one row per application) with
automatic batching to respect rate limits.
"""

import logging
import re
import time
from collections.abc import Sequence
from datetime import datetime, timezone

from googleapiclient.discovery import Resource
from googleapiclient.errors import HttpError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from lazy_email.auth.google_auth import get_sheets_service
from lazy_email.config import get_settings
from lazy_email.models.recruiting import Application

logger = logging.getLogger(__name__)

#: One row per persistent application; column order defines the tracker layout.
TRACKER_HEADERS: list[str] = [
    "Company",
    "Role",
    "Location",
    "Date Applied",
    "Current Status",
    "Last Updated",
    "Latest Event",
    "Requisition ID",
    "Application ID",
    "Confidence / Review Flag",
    "Source / Notes",
    "Most Recent Email",
    "Original Application Email",
]

APP_ID_COL = TRACKER_HEADERS.index("Application ID")  # 0-based -> column I

_GMAIL_LINK = "https://mail.google.com/mail/u/0/#inbox/{message_id}"


def _column_letter(index: int) -> str:
    """Convert a 0-based column index to a spreadsheet column letter."""
    letters = ""
    index += 1
    while index:
        index, rem = divmod(index - 1, 26)
        letters = chr(65 + rem) + letters
    return letters


_TRACKER_RANGE = f"A:{_column_letter(len(TRACKER_HEADERS) - 1)}"


def application_to_row(application: Application) -> list[str]:
    """Render a persistent application as one tracker row.

    Args:
        application: The application entity to project.

    Returns:
        Cell values in :data:`TRACKER_HEADERS` order. Unknown values stay
        blank instead of receiving fabricated placeholders.
    """
    source_ids = application.source_message_ids
    recent = _GMAIL_LINK.format(message_id=source_ids[-1]) if source_ids else ""
    origin = _GMAIL_LINK.format(message_id=source_ids[0]) if source_ids else ""
    if application.review_required:
        flag = f"REVIEW ({application.confidence:.2f})"
    else:
        flag = f"{application.confidence:.2f}"
    return [
        application.company,
        application.role or "",
        application.location or "",
        application.date_applied.strftime("%Y-%m-%d") if application.date_applied else "",
        application.current_status.value,
        application.last_updated.strftime("%Y-%m-%d %H:%M"),
        application.latest_event.value,
        application.requisition_id or "",
        application.application_id,
        flag,
        ", ".join(source_ids),
        recent,
        origin,
    ]


class SheetsClientError(Exception):
    """Raised when Google Sheets API operations fail."""

    pass


class SheetsClient:
    """Google Sheets API client with batching and rate limiting.

    The tracker tab holds exactly one row per application entity, keyed by
    the Application ID column. Syncing rewrites changed rows in place and
    appends unseen applications; it never appends a row per email.

    Attributes:
        service: Authenticated Sheets API service.
        spreadsheet_id: Target spreadsheet ID.
        sheet_name: Tracker tab name.
        batch_size: Rows per append batch.
    """

    def __init__(
        self,
        service: Resource | None = None,
        spreadsheet_id: str | None = None,
        sheet_name: str | None = None,
        batch_size: int | None = None,
    ) -> None:
        """Initialize Sheets client.

        Args:
            service: Optional authenticated Sheets service. If not provided,
                    will create one using get_sheets_service().
            spreadsheet_id: Google Sheets ID. Defaults to settings.spreadsheet_id.
            sheet_name: Sheet tab name. Defaults to settings.sheet_name.
            batch_size: Rows per batch. Defaults to settings.sheets_batch_size.
        """
        settings = get_settings()

        self.service = service or get_sheets_service()
        self.spreadsheet_id = spreadsheet_id or settings.spreadsheet_id
        self.sheet_name = sheet_name or settings.sheet_name
        self.batch_size = batch_size or settings.sheets_batch_size

        # Track write timing for rate limiting
        self._last_write_time: float = 0
        self._writes_this_minute: int = 0
        self._minute_start_time: float = 0

    def _wait_for_rate_limit(self) -> None:
        """Wait if necessary to respect rate limits.

        Google Sheets API allows 60 writes/minute per user.
        This method tracks writes and adds delays when approaching the limit.
        """
        current_time = time.time()

        # Reset counter if a minute has passed
        if current_time - self._minute_start_time >= 60:
            self._writes_this_minute = 0
            self._minute_start_time = current_time

        # If we've hit the limit, wait until the minute resets
        if self._writes_this_minute >= 50:  # Leave buffer of 10
            wait_time = 60 - (current_time - self._minute_start_time)
            if wait_time > 0:
                logger.info(f"Rate limit approaching, waiting {wait_time:.1f}s...")
                time.sleep(wait_time)
                self._writes_this_minute = 0
                self._minute_start_time = time.time()

        # Minimum delay between writes (1 second for safety)
        time_since_last = current_time - self._last_write_time
        if time_since_last < 1.0:
            time.sleep(1.0 - time_since_last)

    @retry(
        retry=retry_if_exception_type(HttpError),
        wait=wait_exponential(multiplier=1, min=1, max=64),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def _execute_with_retry(self, request: object) -> dict:
        """Execute one request, retrying transient HttpErrors.

        Args:
            request: Built googleapiclient request.

        Returns:
            API response dictionary.

        Raises:
            SheetsClientError: On non-retryable HttpError.
            HttpError: When retries are exhausted on transient errors.
        """
        try:
            result = request.execute()  # type: ignore[attr-defined]
        except HttpError as e:
            if e.resp.status in [429, 500, 503]:
                raise
            raise SheetsClientError(f"Sheets request failed: {e}") from e
        self._last_write_time = time.time()
        self._writes_this_minute += 1
        return result

    def _execute(self, request: object) -> dict:
        """Execute a request with retry and a stable error contract.

        Args:
            request: Built googleapiclient request.

        Returns:
            API response dictionary.

        Raises:
            SheetsClientError: On any API failure, including exhausted retries.
        """
        try:
            return self._execute_with_retry(request)
        except HttpError as e:
            raise SheetsClientError(f"Sheets request failed after retries: {e}") from e

    def _read_header_row(self) -> list[str]:
        """Read the tracker header row (row 1).

        Returns:
            Header cell values (possibly shorter than TRACKER_HEADERS).

        Raises:
            SheetsClientError: If the read fails.
        """
        last = _column_letter(len(TRACKER_HEADERS) - 1)
        try:
            result = (
                self.service.spreadsheets()
                .values()
                .get(spreadsheetId=self.spreadsheet_id, range=f"{self.sheet_name}!A1:{last}1")
                .execute()
            )
        except HttpError as e:
            raise SheetsClientError(f"Failed to read tracker header: {e}") from e
        values = result.get("values", [])
        return values[0] if values else []

    def ensure_tracker_tab(self) -> None:
        """Create the tracker tab with headers if missing; validate if present.

        Refuses to touch an existing tab whose header row is neither empty nor
        exactly the application-tracker layout, so the legacy five-column
        tracker is never overwritten or extended.

        Raises:
            SheetsClientError: If metadata/reads fail or the tab layout clashes.
        """
        titles = self._sheet_titles()
        if self.sheet_name in titles:
            header = self._read_header_row()
            nonempty = [cell for cell in header if cell and cell.strip()]
            if nonempty and header != TRACKER_HEADERS:
                raise SheetsClientError(
                    f"Tab '{self.sheet_name}' has an incompatible header row; "
                    "refusing to write the application tracker there. "
                    "Use --sheet-name to choose a new tab."
                )
            if not nonempty:
                self.write_headers()
            return
        try:
            self._wait_for_rate_limit()
            self._execute(
                self.service.spreadsheets().batchUpdate(
                    spreadsheetId=self.spreadsheet_id,
                    body={"requests": [{"addSheet": {"properties": {"title": self.sheet_name}}}]},
                )
            )
        except SheetsClientError as e:
            raise SheetsClientError(f"Failed to create tab {self.sheet_name}: {e}") from e
        self.write_headers()
        logger.info(f"Created tracker tab: {self.sheet_name}")

    def _sheet_titles(self) -> list[str]:
        """Read the spreadsheet's tab titles.

        Returns:
            List of tab titles.

        Raises:
            SheetsClientError: If metadata read fails.
        """
        try:
            result = (
                self.service.spreadsheets().get(spreadsheetId=self.spreadsheet_id).execute()
            )
        except HttpError as e:
            raise SheetsClientError(f"Failed to read spreadsheet metadata: {e}") from e
        return [s.get("properties", {}).get("title", "") for s in result.get("sheets", [])]

    def write_headers(self) -> None:
        """Write the tracker header row.

        Raises:
            SheetsClientError: If the write fails.
        """
        self._wait_for_rate_limit()
        self._execute(
            self.service.spreadsheets().values().update(
                spreadsheetId=self.spreadsheet_id,
                range=f"{self.sheet_name}!A1:{_column_letter(len(TRACKER_HEADERS) - 1)}1",
                valueInputOption="RAW",
                body={"values": [TRACKER_HEADERS]},
            )
        )

    def read_tracker_rows(self) -> list[tuple[int, list[str]]]:
        """Read all data rows (excluding header) with their physical row indices.

        Returns:
            ``(1-based row index, row values)`` pairs in sheet order, including
            blank rows as index-only placeholders so later writes never shift.

        Raises:
            SheetsClientError: If the read fails.
        """
        try:
            # Rows are written with valueInputOption="RAW" (plain text), so the
            # default FORMATTED_VALUE read returns them verbatim. Do not pass a
            # valueRenderOption here unless it is one the API actually accepts.
            result = (
                self.service.spreadsheets()
                .values()
                .get(
                    spreadsheetId=self.spreadsheet_id,
                    range=f"{self.sheet_name}!{_TRACKER_RANGE}",
                )
                .execute()
            )
        except HttpError as e:
            raise SheetsClientError(f"Failed to read tracker rows: {e}") from e
        values = result.get("values", [])
        return [(i, row) for i, row in enumerate(values[1:], start=2)]

    def get_tracked_applications(self) -> dict[str, tuple[int, list[str]]]:
        """Index existing tracker rows by Application ID.

        Returns:
            Mapping of application_id to (1-based row index, row values).

        Raises:
            SheetsClientError: If the read fails.
        """
        tracked: dict[str, tuple[int, list[str]]] = {}
        for row_index, row in self.read_tracker_rows():
            padded = row + [""] * (len(TRACKER_HEADERS) - len(row))
            app_id = padded[APP_ID_COL].strip()
            if app_id:
                tracked[app_id] = (row_index, padded)
        return tracked

    def sync_applications(self, applications: Sequence[Application]) -> dict[str, int]:
        """Project persistent applications onto the tracker tab in place.

        Rows are updated when their content differs in any column and appended
        only for application IDs not present on the tab. A repeated projection
        of unchanged state writes nothing. Rows on the tab whose application ID
        is absent from the store are reported as ``orphaned`` and never deleted
        automatically.

        Args:
            applications: Current application entities from the store.

        Returns:
            Dict with counts ``updated``, ``appended``, ``unchanged``, ``orphaned``.

        Raises:
            SheetsClientError: If a read or write fails.
        """
        self.ensure_tracker_tab()
        tracked = self.get_tracked_applications()

        updates: list[tuple[int, list[str]]] = []
        new_rows: list[list[str]] = []
        unchanged = 0

        for app in applications:
            row = application_to_row(app)
            existing = tracked.get(app.application_id)
            if existing is None:
                new_rows.append(row)
                continue
            row_index, old_row = existing
            # Any column difference rewrites the row; the projection is the source
            # of truth for the whole row, not just status and timestamp.
            if old_row == row:
                unchanged += 1
                continue
            updates.append((row_index, row))

        for row_index, row in updates:
            self._wait_for_rate_limit()
            self._execute(
                self.service.spreadsheets().values().update(
                    spreadsheetId=self.spreadsheet_id,
                    range=f"{self.sheet_name}!A{row_index}:{_column_letter(len(row) - 1)}{row_index}",
                    valueInputOption="RAW",
                    body={"values": [row]},
                )
            )
            logger.info(f"Updated application row {row_index}: {row[APP_ID_COL]}")

        for i in range(0, len(new_rows), self.batch_size):
            batch = new_rows[i : i + self.batch_size]
            self._wait_for_rate_limit()
            self._execute(
                self.service.spreadsheets().values().append(
                    spreadsheetId=self.spreadsheet_id,
                    range=f"{self.sheet_name}!A:{_column_letter(len(TRACKER_HEADERS) - 1)}",
                    valueInputOption="RAW",
                    insertDataOption="INSERT_ROWS",
                    body={"values": batch},
                )
            )
            logger.info(f"Appended {len(batch)} application rows")

        known_ids = {app.application_id for app in applications}
        orphaned = [app_id for app_id in tracked if app_id not in known_ids]
        for app_id in orphaned:
            logger.warning(
                "Tracker row for application %s is not in the store; left untouched for review",
                app_id,
            )

        return {
            "updated": len(updates),
            "appended": len(new_rows),
            "unchanged": unchanged,
            "orphaned": len(orphaned),
        }

    def verify_connection(self) -> bool:
        """Verify connection to the spreadsheet.

        Attempts to read the sheet to confirm access.

        Returns:
            True if connection is successful, False otherwise.
        """
        if not self.spreadsheet_id:
            print("\n⚠ SPREADSHEET_ID not configured.")
            print("Please set SPREADSHEET_ID in your .env file.")
            print("You can find it in the Google Sheets URL:")
            print("https://docs.google.com/spreadsheets/d/{SPREADSHEET_ID}/edit")
            return False

        try:
            # Try to read sheet metadata
            result = (
                self.service.spreadsheets()
                .get(spreadsheetId=self.spreadsheet_id)
                .execute()
            )
            title = result.get("properties", {}).get("title", "Unknown")
            print(f"✓ Connected to spreadsheet: {title}")
            return True
        except HttpError as e:
            if e.resp.status == 404:
                print(f"\n⚠ Spreadsheet not found: {self.spreadsheet_id}")
                print("Please check your SPREADSHEET_ID is correct.")
            elif e.resp.status == 403:
                print("\n⚠ Access denied to spreadsheet.")
                print("Please ensure you have edit access to the spreadsheet.")
            else:
                print(f"\n⚠ Failed to connect to spreadsheet: {e}")
            return False

    def get_row_count(self) -> int:
        """Get the number of data rows in the sheet.

        Returns:
            Number of rows (excluding header).

        Raises:
            SheetsClientError: If read fails.
        """
        try:
            range_name = f"{self.sheet_name}!A:A"
            result = (
                self.service.spreadsheets()
                .values()
                .get(
                    spreadsheetId=self.spreadsheet_id,
                    range=range_name,
                )
                .execute()
            )

            values = result.get("values", [])
            # Subtract 1 for header row
            return max(0, len(values) - 1)
        except HttpError as e:
            raise SheetsClientError(f"Failed to get row count: {e}") from e

    def rename_spreadsheet(self, date_suffix: str | None = None) -> None:
        """Rename the spreadsheet by appending a date suffix to the title.

        Args:
            date_suffix: Optional date string to append. Defaults to current date in MM/DD/YYYY format.

        Raises:
            SheetsClientError: If rename fails.
        """
        if date_suffix is None:
            date_suffix = datetime.now(timezone.utc).strftime("%m/%d/%Y")

        try:
            # Get current title
            result = (
                self.service.spreadsheets()
                .get(spreadsheetId=self.spreadsheet_id)
                .execute()
            )
            current_title = result.get("properties", {}).get("title", "Job Applications")

            # Append date suffix (avoid duplicating if already has a date)
            # Check if title already ends with a date pattern
            if re.search(r" - \d{2}/\d{2}/\d{4}$", current_title):
                # Replace existing date
                new_title = re.sub(r" - \d{2}/\d{2}/\d{4}$", f" - {date_suffix}", current_title)
            else:
                new_title = f"{current_title} - {date_suffix}"

            # Update title using batchUpdate
            self.service.spreadsheets().batchUpdate(
                spreadsheetId=self.spreadsheet_id,
                body={
                    "requests": [{
                        "updateSpreadsheetProperties": {
                            "properties": {"title": new_title},
                            "fields": "title"
                        }
                    }]
                }
            ).execute()

            logger.info(f"Renamed spreadsheet to: {new_title}")
        except HttpError as e:
            raise SheetsClientError(f"Failed to rename spreadsheet: {e}") from e
