"""Google Sheets API client for the application tracker and its dashboard.

This module provides a high-level interface to the Google Sheets API for
syncing persistent job-application entities (one row per application) with
automatic batching to respect rate limits. Layout and styling live in
:mod:`lazy_email.sheets.tracker` and :mod:`lazy_email.sheets.dashboard`.
"""

import hashlib
import json
import logging
import re
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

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
from lazy_email.sheets.dashboard import CHART_IDS, DASHBOARD_SHEET_ID, dashboard_requests
from lazy_email.sheets.style import CellValue, resize, write_cells
from lazy_email.sheets.tracker import (
    APP_ID_COL,
    ROW_PIXELS,
    ROW_STYLE_VERSION,
    SOURCES_COL,
    TRACKER_HEADERS,
    application_cells,
    application_to_row,
    tracker_style_requests,
)

logger = logging.getLogger(__name__)

#: Tab metadata recording what was last rendered, so unchanged tabs are not rewritten.
_STYLE_KEY = "lazy-email-tracker-style"
_DASHBOARD_KEY = "lazy-email-dashboard"


def _column_letter(index: int) -> str:
    """Convert a 0-based column index to a spreadsheet column letter."""
    letters = ""
    index += 1
    while index:
        index, rem = divmod(index - 1, 26)
        letters = chr(65 + rem) + letters
    return letters


_TRACKER_RANGE = f"A:{_column_letter(len(TRACKER_HEADERS) - 1)}"


def _fingerprint(content: object) -> str:
    """Hash rendered content for change detection."""
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def _same_row(old: list[CellValue], new: list[CellValue]) -> bool:
    """Compare rows, tolerating float noise in date serials (well under a minute)."""
    return len(old) == len(new) and all(
        abs(a - b) < 1e-5
        if isinstance(a, (int, float)) and isinstance(b, (int, float))
        else a == b
        for a, b in zip(old, new, strict=True)
    )


def _index_rows(
    rows: list[tuple[int, list[CellValue]]],
) -> dict[str, tuple[int, list[CellValue]]]:
    """Index tracker rows by Application ID, padding each to the full layout."""
    tracked: dict[str, tuple[int, list[CellValue]]] = {}
    for row_index, row in rows:
        padded = row + [""] * (len(TRACKER_HEADERS) - len(row))
        app_id = str(padded[APP_ID_COL]).strip()
        if app_id:
            tracked[app_id] = (row_index, padded)
    return tracked


def _find_metadata(sheet: dict[str, Any], key: str) -> dict[str, Any]:
    """Return the tab's metadata entry for ``key``, or an empty dict."""
    entries = sheet.get("developerMetadata", [])
    return next((entry for entry in entries if entry.get("metadataKey") == key), {})


def _metadata_request(
    sheet: dict[str, Any], sheet_id: int, key: str, value: str
) -> dict[str, Any]:
    """Build the request that creates or replaces one tab metadata value."""
    existing = _find_metadata(sheet, key)
    if existing:
        return {
            "updateDeveloperMetadata": {
                "dataFilters": [
                    {"developerMetadataLookup": {"metadataId": existing["metadataId"]}}
                ],
                "developerMetadata": {"metadataValue": value},
                "fields": "metadataValue",
            }
        }
    return {
        "createDeveloperMetadata": {
            "developerMetadata": {
                "metadataKey": key,
                "metadataValue": value,
                "location": {"sheetId": sheet_id},
                "visibility": "DOCUMENT",
            }
        }
    }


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
        batch_size: Rows per write batch.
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

        Sorting the whole tab moves the header in among the data, so a complete
        tracker header found on another row is moved back to the top. Any other
        non-empty layout is refused, so the legacy five-column tracker is never
        overwritten or extended.

        Raises:
            SheetsClientError: If metadata/reads fail or the tab layout clashes.
        """
        sheets = {sheet["properties"]["title"]: sheet for sheet in self._read_sheets()}
        if self.sheet_name in sheets:
            header = self._read_header_row()
            nonempty = [cell for cell in header if cell and cell.strip()]
            if nonempty and header != TRACKER_HEADERS:
                displaced = next(
                    (index for index, row in self.read_tracker_rows() if row == TRACKER_HEADERS),
                    None,
                )
                if displaced is None:
                    raise SheetsClientError(
                        f"Tab '{self.sheet_name}' has an incompatible header row; "
                        "refusing to write the application tracker there. "
                        "Use --sheet-name to choose a new tab."
                    )
                self._batch_update([{
                    "moveDimension": {
                        "source": {
                            "sheetId": sheets[self.sheet_name]["properties"]["sheetId"],
                            "dimension": "ROWS",
                            "startIndex": displaced - 1,
                            "endIndex": displaced,
                        },
                        "destinationIndex": 0,
                    }
                }])
                logger.info(f"Moved tracker header from row {displaced} back to row 1")
            if not nonempty:
                self.write_headers()
            return
        try:
            self._batch_update([{"addSheet": {"properties": {"title": self.sheet_name}}}])
        except SheetsClientError as e:
            raise SheetsClientError(f"Failed to create tab {self.sheet_name}: {e}") from e
        self.write_headers()
        logger.info(f"Created tracker tab: {self.sheet_name}")

    def _batch_update(self, requests: list[dict[str, Any]]) -> None:
        """Apply requests atomically in one rate-limited write.

        Args:
            requests: Sheets API ``Request`` objects, applied in order.

        Raises:
            SheetsClientError: If the write fails.
        """
        self._wait_for_rate_limit()
        self._execute(
            self.service.spreadsheets().batchUpdate(
                spreadsheetId=self.spreadsheet_id, body={"requests": requests}
            )
        )

    def _read_sheets(self) -> list[dict[str, Any]]:
        """Read metadata for every tab.

        Returns:
            API ``Sheet`` objects without cell data.

        Raises:
            SheetsClientError: If metadata read fails.
        """
        try:
            result = (
                self.service.spreadsheets().get(spreadsheetId=self.spreadsheet_id).execute()
            )
        except HttpError as e:
            raise SheetsClientError(f"Failed to read spreadsheet metadata: {e}") from e
        return result.get("sheets", [])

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

    def read_tracker_rows(self) -> list[tuple[int, list[CellValue]]]:
        """Read all data rows (excluding header) with their physical row indices.

        Returns:
            ``(1-based row index, row values)`` pairs in sheet order, including
            blank rows as index-only placeholders so later writes never shift.

        Raises:
            SheetsClientError: If the read fails.
        """
        try:
            # Unformatted values return dates as the serials they were written
            # as, independent of the column's display format.
            result = (
                self.service.spreadsheets()
                .values()
                .get(
                    spreadsheetId=self.spreadsheet_id,
                    range=f"{self.sheet_name}!{_TRACKER_RANGE}",
                    valueRenderOption="UNFORMATTED_VALUE",
                )
                .execute()
            )
        except HttpError as e:
            raise SheetsClientError(f"Failed to read tracker rows: {e}") from e
        values = result.get("values", [])
        return [(i, row) for i, row in enumerate(values[1:], start=2)]

    def get_tracked_applications(self) -> dict[str, tuple[int, list[CellValue]]]:
        """Index existing tracker rows by Application ID.

        Returns:
            Mapping of application_id to (1-based row index, row values).

        Raises:
            SheetsClientError: If the read fails.
        """
        return _index_rows(self.read_tracker_rows())

    def sync_applications(self, applications: Sequence[Application]) -> dict[str, int]:
        """Project persistent applications onto the tracker tab in place.

        Rows are updated when their content differs in any column and appended
        only for application IDs not present on the tab. A repeated projection
        of unchanged state writes nothing. Rows on the tab whose application ID
        is absent from the store are reported as ``orphaned`` and never deleted
        automatically. Tab styling and the dashboard are refreshed afterwards,
        so a failure there leaves the synced rows in place for the next run.

        Args:
            applications: Current application entities from the store.

        Returns:
            Dict with counts ``updated``, ``appended``, ``unchanged``, ``orphaned``.

        Raises:
            SheetsClientError: If a read or write fails.
        """
        self.ensure_tracker_tab()
        sheets = {sheet["properties"]["title"]: sheet for sheet in self._read_sheets()}
        tab = sheets[self.sheet_name]
        sheet_id = tab["properties"]["sheetId"]
        rows = self.read_tracker_rows()
        tracked = _index_rows(rows)
        superseded = self._adopt_renamed_rows(tracked, applications)
        next_row = rows[-1][0] + 1 if rows else 2

        style = tracker_style_requests(sheet_id, applications)
        style_mark = _fingerprint([ROW_STYLE_VERSION, style])
        restyle = _find_metadata(tab, _STYLE_KEY).get("metadataValue") != style_mark

        writes: list[tuple[int, Application]] = []
        updated = appended = unchanged = 0
        for app in applications:
            existing = tracked.get(app.application_id)
            if existing is None:
                writes.append((next_row, app))
                next_row += 1
                appended += 1
                continue
            row_index, old_row = existing
            # Any column difference rewrites the row; the projection is the source
            # of truth for the whole row, not just status and timestamp.
            if _same_row(old_row, application_to_row(app)):
                unchanged += 1
                if not restyle:
                    continue
            else:
                updated += 1
            writes.append((row_index, app))

        row_count = tab["properties"]["gridProperties"]["rowCount"]
        missing_rows = next_row - 1 - row_count
        if missing_rows > 0:
            self._batch_update([
                {
                    "appendDimension": {
                        "sheetId": sheet_id, "dimension": "ROWS", "length": missing_rows,
                    }
                },
                resize(sheet_id, "ROWS", row_count, None, ROW_PIXELS),
            ])

        for i in range(0, len(writes), self.batch_size):
            batch = writes[i : i + self.batch_size]
            self._batch_update([
                write_cells(sheet_id, row_index - 1, [application_cells(app)])
                for row_index, app in batch
            ])
            logger.info(f"Wrote {len(batch)} application rows")

        if superseded:
            # Bottom-up, so earlier deletions never shift the remaining indices.
            self._batch_update([
                {
                    "deleteDimension": {
                        "range": {
                            "sheetId": sheet_id, "dimension": "ROWS",
                            "startIndex": row_index - 1, "endIndex": row_index,
                        }
                    }
                }
                for row_index in sorted(superseded, reverse=True)
            ])
            logger.info(f"Removed {len(superseded)} rows merged into other applications")

        if restyle:
            self._style_tracker(tab, style, style_mark)
        if applications:
            self._refresh_dashboard(sheets, applications)

        known_ids = {app.application_id for app in applications}
        orphaned = [app_id for app_id in tracked if app_id not in known_ids]
        for app_id in orphaned:
            logger.warning(
                "Tracker row for application %s is not in the store; left untouched for review",
                app_id,
            )

        return {
            "updated": updated,
            "appended": appended,
            "unchanged": unchanged,
            "orphaned": len(orphaned),
        }

    @staticmethod
    def _adopt_renamed_rows(
        tracked: dict[str, tuple[int, list[CellValue]]], applications: Sequence[Application]
    ) -> list[int]:
        """Resolve rows whose application was re-identified from the same emails.

        An application's ID follows its earliest email, so discovering an older
        email renames it, and two applications can merge. The old row is re-keyed
        in ``tracked`` when its successor has no row yet; otherwise it is redundant.

        Args:
            tracked: Rows by application ID; updated in place.
            applications: Current applications.

        Returns:
            Row indices to delete because another row now covers their emails.
        """
        owners = {
            message_id: app.application_id
            for app in applications for message_id in app.source_message_ids
        }
        current = {app.application_id for app in applications}
        redundant: list[int] = []
        for app_id in [app_id for app_id in tracked if app_id not in current]:
            row_index, row = tracked[app_id]
            sources = [part for part in str(row[SOURCES_COL]).split(", ") if part]
            # An email that no longer identifies any application does not keep the row.
            successors = [owners[source] for source in sources if source in owners]
            if not successors:
                continue
            del tracked[app_id]
            successor = successors[0]
            if successor in tracked:
                redundant.append(row_index)
            else:
                tracked[successor] = (row_index, row)
        return redundant

    def _style_tracker(
        self, tab: dict[str, Any], style: list[dict[str, Any]], style_mark: str
    ) -> None:
        """Apply tab-level tracker styling and record that it was applied.

        Args:
            tab: Tracker tab metadata.
            style: Requests from :func:`tracker_style_requests`.
            style_mark: Fingerprint stored on the tab.

        Raises:
            SheetsClientError: If the write fails.
        """
        sheet_id = tab["properties"]["sheetId"]
        requests = list(style)
        # Replacing an existing filter would discard the user's filter and sort.
        if "basicFilter" not in tab:
            requests.append({
                "setBasicFilter": {
                    "filter": {
                        "range": {
                            "sheetId": sheet_id,
                            "startRowIndex": 0,
                            "startColumnIndex": 0,
                            "endColumnIndex": len(TRACKER_HEADERS),
                        }
                    }
                }
            })
        requests.append(_metadata_request(tab, sheet_id, _STYLE_KEY, style_mark))
        self._batch_update(requests)

    def _refresh_dashboard(
        self, sheets: dict[str, dict[str, Any]], applications: Sequence[Application]
    ) -> None:
        """Redraw the dashboard tab if its content changed, creating it if missing.

        The tab is recognized by its fixed sheet ID, so an unrelated tab that
        happens to be called "Dashboard" is never touched.

        Args:
            sheets: Tab metadata by title.
            applications: Every tracked application; must not be empty.

        Raises:
            SheetsClientError: If the write fails.
        """
        content = dashboard_requests(applications)
        mark = _fingerprint(content)
        tab = next(
            (s for s in sheets.values() if s["properties"]["sheetId"] == DASHBOARD_SHEET_ID),
            None,
        )
        setup: list[dict[str, Any]]
        if tab is None:
            tab = {}
            title = "Dashboard" if "Dashboard" not in sheets else "Applications Dashboard"
            setup = [{
                "addSheet": {
                    "properties": {"sheetId": DASHBOARD_SHEET_ID, "title": title, "index": 0}
                }
            }]
        elif _find_metadata(tab, _DASHBOARD_KEY).get("metadataValue") == mark:
            return
        else:
            setup = [
                {"deleteEmbeddedObject": {"objectId": chart["chartId"]}}
                for chart in tab.get("charts", [])
                if chart["chartId"] in CHART_IDS
            ]
        self._batch_update([
            *setup,
            *content,
            _metadata_request(tab, DASHBOARD_SHEET_ID, _DASHBOARD_KEY, mark),
        ])
        logger.info("Refreshed dashboard")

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
