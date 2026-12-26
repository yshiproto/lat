"""Shared visual vocabulary for generated tabs: colors, labels, and typed cells.

Everything here is a pure builder of Sheets API ``batchUpdate`` fragments. Cells
carry explicit value types, so text taken from an email can never be evaluated
as a formula.
"""

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from lazy_email.models.recruiting import ApplicationStatus

FONT = "Inter"
INK = "#111827"
MUTED = "#6B7280"
RULE = "#E5E7EB"
HEADER_FILL = "#1F2937"
LINK = "#2563EB"
WARNING = "#B45309"

DATE_PATTERN = "mmm d, yyyy"

#: Pill colors per status as ``(fill, text)``; the text color doubles as chart color.
STATUS_COLORS: dict[ApplicationStatus, tuple[str, str]] = {
    ApplicationStatus.UNKNOWN: ("#F3F4F6", "#6B7280"),
    ApplicationStatus.SUBMITTED: ("#DBEAFE", "#1D4ED8"),
    ApplicationStatus.ASSESSMENT: ("#EDE9FE", "#6D28D9"),
    ApplicationStatus.RECRUITER_SCREEN: ("#CFFAFE", "#0E7490"),
    ApplicationStatus.INTERVIEW: ("#FEF3C7", "#B45309"),
    ApplicationStatus.FINAL_ROUND: ("#FFEDD5", "#C2410C"),
    ApplicationStatus.OFFER: ("#DCFCE7", "#15803D"),
    ApplicationStatus.ACCEPTED: ("#BBF7D0", "#166534"),
    ApplicationStatus.DECLINED: ("#E5E7EB", "#374151"),
    ApplicationStatus.REJECTED: ("#FEE2E2", "#B91C1C"),
    ApplicationStatus.WITHDRAWN: ("#E5E7EB", "#374151"),
    ApplicationStatus.CLOSED: ("#E5E7EB", "#374151"),
}

_SHEETS_EPOCH = datetime(1899, 12, 30, tzinfo=timezone.utc)

CellValue = str | float


#: Wording for stored values whose own name would mislead a reader.
_LABELS = {"SCREENING": "Under review", "QUESTIONNAIRE": "Form requested"}


def label(value: Enum) -> str:
    """Turn an enum such as ``RECRUITER_SCREEN`` into ``Recruiter screen``."""
    return _LABELS.get(value.value) or str(value.value).replace("_", " ").capitalize()


def serial(moment: datetime) -> float:
    """Convert an aware datetime to a Sheets date serial at minute precision."""
    minute = moment.replace(second=0, microsecond=0)
    return (minute - _SHEETS_EPOCH).total_seconds() / 86400


def color(hex_code: str) -> dict[str, Any]:
    """Convert ``#RRGGBB`` to an API ``ColorStyle``."""
    red, green, blue = (int(hex_code[i : i + 2], 16) / 255 for i in (1, 3, 5))
    return {"rgbColor": {"red": red, "green": green, "blue": blue}}


def border(hex_code: str, style: str = "SOLID") -> dict[str, Any]:
    """Build one API ``Border``."""
    return {"style": style, "colorStyle": color(hex_code)}


def cell_format(
    *,
    text: str = INK,
    fill: str | None = None,
    size: int = 10,
    bold: bool = False,
    align: str = "LEFT",
    number: tuple[str, str] | None = None,
    link: str | None = None,
    borders: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a complete API ``CellFormat``.

    Args:
        text: Text color.
        fill: Background color, or None for no fill.
        size: Font size in points.
        bold: Whether the text is bold.
        align: Horizontal alignment.
        number: ``(type, pattern)`` number format.
        link: Destination URL for the whole cell.
        borders: API ``Borders`` mapping.
    """
    text_format: dict[str, Any] = {
        "fontFamily": FONT,
        "fontSize": size,
        "bold": bold,
        "underline": False,
        "foregroundColorStyle": color(text),
    }
    if link:
        text_format["link"] = {"uri": link}
    result: dict[str, Any] = {
        "textFormat": text_format,
        "horizontalAlignment": align,
        "verticalAlignment": "MIDDLE",
        "wrapStrategy": "CLIP",
        "padding": {"top": 2, "right": 8, "bottom": 2, "left": 8},
    }
    if fill:
        result["backgroundColorStyle"] = color(fill)
    if number:
        result["numberFormat"] = {"type": number[0], "pattern": number[1]}
    if borders:
        result["borders"] = borders
    return result


def status_format(status: ApplicationStatus, borders: dict[str, Any]) -> dict[str, Any]:
    """Build the colored pill format for a status cell."""
    fill, text = STATUS_COLORS[status]
    return cell_format(text=text, fill=fill, bold=True, align="CENTER", borders=borders)


def cell(value: CellValue, fmt: dict[str, Any]) -> dict[str, Any]:
    """Build typed ``CellData``; an empty string leaves the cell truly blank."""
    data: dict[str, Any] = {"userEnteredFormat": fmt}
    if value != "":
        kind = "stringValue" if isinstance(value, str) else "numberValue"
        data["userEnteredValue"] = {kind: value}
    return data


def write_cells(
    sheet_id: int, row: int, rows: list[list[dict[str, Any]]]
) -> dict[str, Any]:
    """Build an ``updateCells`` request replacing values and formats from column A.

    Args:
        sheet_id: Target tab ID.
        row: 0-based first row.
        rows: ``CellData`` rows.
    """
    return {
        "updateCells": {
            "start": {"sheetId": sheet_id, "rowIndex": row, "columnIndex": 0},
            "rows": [{"values": values} for values in rows],
            "fields": "userEnteredValue,userEnteredFormat",
        }
    }


def resize(
    sheet_id: int,
    dimension: str,
    start: int,
    end: int | None,
    pixels: int,
    hidden: bool = False,
) -> dict[str, Any]:
    """Build a row/column sizing request; ``end=None`` extends to the tab's edge."""
    target: dict[str, Any] = {"sheetId": sheet_id, "dimension": dimension, "startIndex": start}
    if end is not None:
        target["endIndex"] = end
    return {
        "updateDimensionProperties": {
            "range": target,
            "properties": {"pixelSize": pixels, "hiddenByUser": hidden},
            "fields": "pixelSize,hiddenByUser",
        }
    }


def gmail_link(message_id: str) -> str:
    """Build the Gmail URL for one message."""
    return f"https://mail.google.com/mail/u/0/#inbox/{message_id}"
