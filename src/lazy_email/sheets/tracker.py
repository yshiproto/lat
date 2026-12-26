"""Layout and styling of the application tracker tab.

Column order is a compatibility contract: an existing tab is only accepted when
its header row equals :data:`TRACKER_HEADERS`.
"""

from collections.abc import Sequence
from typing import Any

from lazy_email.models.recruiting import Application
from lazy_email.sheets.style import (
    DATE_PATTERN,
    HEADER_FILL,
    LINK,
    MUTED,
    RULE,
    WARNING,
    CellValue,
    border,
    cell,
    cell_format,
    color,
    gmail_link,
    label,
    resize,
    serial,
    status_format,
)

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
SOURCES_COL = TRACKER_HEADERS.index("Source / Notes")

ROW_PIXELS = 32
#: Bump when :func:`application_cells` formats change, so existing rows get restyled.
ROW_STYLE_VERSION = 1

# Wide enough for each header plus the filter button Sheets draws over it.
_COLUMN_PIXELS = (210, 400, 150, 140, 160, 140, 190, 140, 140, 210, 150, 175, 220)
#: Bookkeeping the sync needs but nobody wants to look at.
_INTERNAL_COLUMNS = ("Application ID", "Source / Notes")
#: Columns hidden for as long as no application has a value for them.
_OPTIONAL_COLUMNS = {"Location": "location", "Requisition ID": "requisition_id"}


def application_to_row(application: Application) -> list[CellValue]:
    """Render a persistent application as one tracker row.

    Args:
        application: The application entity to project.

    Returns:
        Cell values in :data:`TRACKER_HEADERS` order, with dates as Sheets date
        serials. Unknown values stay blank instead of receiving fabricated
        placeholders.
    """
    email = "Open" if application.source_message_ids else ""
    flag = f"{application.confidence:.0%}"
    if application.review_required:
        flag = f"Needs review ({flag})"
    return [
        application.company,
        application.role or "",
        application.location or "",
        serial(application.date_applied) if application.date_applied else "",
        label(application.current_status),
        serial(application.last_updated),
        label(application.latest_event),
        application.requisition_id or "",
        application.application_id,
        flag,
        ", ".join(application.source_message_ids),
        email,
        email,
    ]


def application_cells(application: Application) -> list[dict[str, Any]]:
    """Render one tracker row as styled ``CellData``."""
    rule = {"bottom": border(RULE)}
    date = cell_format(text=MUTED, number=("DATE", DATE_PATTERN), borders=rule)
    plain = cell_format(borders=rule)
    muted = cell_format(text=MUTED, borders=rule)
    review = application.review_required
    sources = application.source_message_ids

    def email(index: int) -> dict[str, Any]:
        link = gmail_link(sources[index]) if sources else None
        return cell_format(text=LINK, link=link, borders=rule)

    formats = [
        cell_format(bold=True, borders=rule),
        plain,
        plain,
        date,
        status_format(application.current_status, rule),
        date,
        plain,
        muted,
        muted,
        cell_format(text=WARNING if review else MUTED, bold=review, borders=rule),
        muted,
        email(-1),
        email(0),
    ]
    return [
        cell(value, fmt)
        for value, fmt in zip(application_to_row(application), formats, strict=True)
    ]


def tracker_style_requests(
    sheet_id: int, applications: Sequence[Application]
) -> list[dict[str, Any]]:
    """Build the tab-level styling: header, frozen panes, sizes, hidden columns.

    Args:
        sheet_id: Tracker tab ID.
        applications: Every tracked application, used to hide columns without data.
    """
    hidden = set(_INTERNAL_COLUMNS)
    hidden.update(
        header
        for header, field in _OPTIONAL_COLUMNS.items()
        if not any(getattr(app, field) for app in applications)
    )
    header_row = {
        "sheetId": sheet_id,
        "startRowIndex": 0,
        "endRowIndex": 1,
        "startColumnIndex": 0,
        "endColumnIndex": len(TRACKER_HEADERS),
    }
    status_cell = {
        **header_row,
        "startColumnIndex": TRACKER_HEADERS.index("Current Status"),
        "endColumnIndex": TRACKER_HEADERS.index("Current Status") + 1,
    }
    return [
        {
            "updateSheetProperties": {
                "properties": {
                    "sheetId": sheet_id,
                    "gridProperties": {
                        "frozenRowCount": 1, "frozenColumnCount": 1, "hideGridlines": True,
                    },
                    "tabColorStyle": color(HEADER_FILL),
                },
                "fields": (
                    "gridProperties(frozenRowCount,frozenColumnCount,hideGridlines),"
                    "tabColorStyle"
                ),
            }
        },
        *(
            {
                "repeatCell": {
                    "range": target,
                    "cell": {"userEnteredFormat": cell_format(
                        text="#FFFFFF", fill=HEADER_FILL, bold=True, align=align,
                    )},
                    "fields": "userEnteredFormat",
                }
            }
            for target, align in ((header_row, "LEFT"), (status_cell, "CENTER"))
        ),
        resize(sheet_id, "ROWS", 0, 1, 40),
        resize(sheet_id, "ROWS", 1, None, ROW_PIXELS),
        *(
            resize(sheet_id, "COLUMNS", index, index + 1, pixels, hidden=header in hidden)
            for index, (header, pixels) in enumerate(
                zip(TRACKER_HEADERS, _COLUMN_PIXELS, strict=True)
            )
        ),
    ]
