"""Builds the generated Dashboard tab from the application projection.

The tab has a fixed footprint that is fully rewritten on every refresh, so a
refresh never leaves stale cells behind. Output depends only on the applications,
never on the clock, which lets the caller skip refreshes that change nothing.
"""

from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from lazy_email.models.recruiting import Application, ApplicationStatus
from lazy_email.sheets.style import (
    DATE_PATTERN,
    FONT,
    INK,
    LINK,
    MUTED,
    RULE,
    STATUS_COLORS,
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
    write_cells,
)

#: Fixed IDs identify the generated objects even after the user renames the tab.
DASHBOARD_SHEET_ID = 710_426_001
CHART_IDS = (710_426_101, 710_426_102)

_ROWS = 64
_COLUMNS = 18
_CONTENT_START = 1  # column B
_CONTENT_END = 13  # exclusive; column M is the last visible one
_COLUMN_PIXELS = 90
_STATUS_DATA_COLUMN = 14
_MONTH_DATA_COLUMN = 16
_CHART_ROW = 8
_CHART_ROWS = 14
_CHART_ROW_PIXELS = 20
_MAX_MONTHS = 12
_MAX_IN_PLAY = 15
_MAX_RECENT = 10

_STAGES = (
    ApplicationStatus.ASSESSMENT,
    ApplicationStatus.RECRUITER_SCREEN,
    ApplicationStatus.INTERVIEW,
    ApplicationStatus.FINAL_ROUND,
)
_IN_PLAY = (*_STAGES, ApplicationStatus.OFFER, ApplicationStatus.ACCEPTED)
_OFFERS = (ApplicationStatus.OFFER, ApplicationStatus.ACCEPTED, ApplicationStatus.DECLINED)
_WAITING = (ApplicationStatus.UNKNOWN, ApplicationStatus.SUBMITTED)

#: Table columns as ``(header, first column, column span)``.
_TABLE_COLUMNS = (
    ("Company", 1, 2),
    ("Role", 3, 5),
    ("Status", 8, 2),
    ("Last updated", 10, 2),
    ("Email", 12, 1),
)


class _Canvas:
    """A fixed cell grid that remembers merged spans."""

    def __init__(self) -> None:
        self.cells: list[list[dict[str, Any]]] = [
            [{} for _ in range(_COLUMNS)] for _ in range(_ROWS)
        ]
        self.merges: list[dict[str, Any]] = []
        self.heights: list[dict[str, Any]] = []

    def put(
        self, row: int, column: int, span: int, value: CellValue, fmt: dict[str, Any]
    ) -> None:
        """Place a value across ``span`` merged columns."""
        self.cells[row][column] = cell(value, fmt)
        for extra in range(column + 1, column + span):
            self.cells[row][extra] = cell("", fmt)
        if span > 1:
            self.merges.append({
                "mergeCells": {
                    "range": _grid(row, row + 1, column, column + span),
                    "mergeType": "MERGE_ALL",
                }
            })

    def height(self, row: int, pixels: int, count: int = 1) -> None:
        """Set the height of ``count`` rows."""
        self.heights.append(resize(DASHBOARD_SHEET_ID, "ROWS", row, row + count, pixels))


def _grid(row: int, row_end: int, column: int, column_end: int) -> dict[str, int]:
    return {
        "sheetId": DASHBOARD_SHEET_ID,
        "startRowIndex": row,
        "endRowIndex": row_end,
        "startColumnIndex": column,
        "endColumnIndex": column_end,
    }


def _months(applications: Sequence[Application]) -> list[tuple[str, int]]:
    """Count applications per calendar month, keeping empty months in between."""
    counts = Counter(
        app.date_applied.year * 12 + app.date_applied.month - 1
        for app in applications
        if app.date_applied
    )
    if not counts:
        return []
    last = max(counts)
    first = max(min(counts), last - _MAX_MONTHS + 1)
    return [
        (datetime(month // 12, month % 12 + 1, 1).strftime("%b %Y"), counts[month])
        for month in range(first, last + 1)
    ]


def _draw_header(canvas: _Canvas, applications: Sequence[Application]) -> None:
    width = _CONTENT_END - _CONTENT_START
    latest = max(app.last_updated for app in applications)
    subtitle = f"Latest activity {latest:%b} {latest.day}, {latest.year}"
    flagged = sum(app.review_required for app in applications)
    if flagged:
        subtitle += f"  ·  {flagged} flagged for review"
    canvas.put(1, _CONTENT_START, width, "Job applications", cell_format(size=22, bold=True))
    canvas.put(2, _CONTENT_START, width, subtitle, cell_format(text=MUTED))
    canvas.height(0, 16)
    canvas.height(1, 44)
    canvas.height(2, 24)
    canvas.height(3, 16)


def _draw_cards(canvas: _Canvas, counts: Counter[ApplicationStatus]) -> None:
    total = counts.total()
    waiting = sum(counts[status] for status in _WAITING)
    in_progress = sum(counts[status] for status in _STAGES)
    offers = sum(counts[status] for status in _OFFERS)
    rejected = counts[ApplicationStatus.REJECTED]
    replied = in_progress + offers + rejected
    cards: tuple[tuple[str, CellValue, str, str], ...] = (
        ("Applications", total, "tracked in total", INK),
        ("Waiting", waiting, "no reply yet", STATUS_COLORS[ApplicationStatus.SUBMITTED][1]),
        ("In progress", in_progress, "assessment to final",
         STATUS_COLORS[ApplicationStatus.ASSESSMENT][1]),
        ("Offers", offers, "including decided", STATUS_COLORS[ApplicationStatus.OFFER][1]),
        ("Rejected", rejected, "closed by employer",
         STATUS_COLORS[ApplicationStatus.REJECTED][1]),
        ("Reply rate", replied / total, "moved on or rejected", MUTED),
    )
    for index, (name, value, note, accent) in enumerate(cards):
        column = _CONTENT_START + index * 2
        number = ("PERCENT", "0%") if isinstance(value, float) else ("NUMBER", "#,##0")
        # A thick white edge separates neighboring cards without spacer columns.
        gap = {"right": border("#FFFFFF", "SOLID_THICK")}
        fill = "#F3F4F6"
        canvas.put(4, column, 2, name, cell_format(
            text=MUTED, fill=fill, bold=True,
            borders={**gap, "top": border(accent, "SOLID_THICK")},
        ))
        canvas.put(5, column, 2, value, cell_format(
            text=accent, fill=fill, size=24, bold=True, number=number, borders=gap,
        ))
        canvas.put(6, column, 2, note, cell_format(text=MUTED, fill=fill, size=9, borders=gap))
    canvas.height(4, 30)
    canvas.height(5, 44)
    canvas.height(6, 26)
    canvas.height(7, 24)


def _draw_table(
    canvas: _Canvas, row: int, title: str, applications: Sequence[Application], limit: int
) -> int:
    """Draw a titled application table and return the next free row."""
    shown = applications[:limit]
    if len(shown) < len(applications):
        title += f"  (showing {len(shown)} of {len(applications)})"
    width = _CONTENT_END - _CONTENT_START
    canvas.put(row, _CONTENT_START, width, title, cell_format(size=14, bold=True))
    canvas.height(row, 36)
    row += 1
    for name, column, span in _TABLE_COLUMNS:
        canvas.put(row, column, span, name, cell_format(
            text=MUTED, size=9, bold=True, align="CENTER" if name == "Status" else "LEFT",
            borders={"bottom": border("#9CA3AF")},
        ))
    canvas.height(row, 28)
    row += 1
    rule = {"bottom": border(RULE)}
    if not shown:
        canvas.put(row, _CONTENT_START, width, "Nothing past the application stage yet.",
                   cell_format(text=MUTED))
        canvas.height(row, 30)
        return row + 1
    canvas.height(row, 30, len(shown))
    for app in shown:
        # Open the email behind the shown status; later mail may be about an earlier step.
        latest = app.source_message_ids[-1] if app.source_message_ids else None
        link = app.status_message_id or latest
        values: tuple[tuple[CellValue, dict[str, Any]], ...] = (
            (app.company, cell_format(bold=True, borders=rule)),
            (app.role or "—", cell_format(borders=rule)),
            (label(app.current_status), status_format(app.current_status, rule)),
            (serial(app.last_updated),
             cell_format(text=MUTED, number=("DATE", DATE_PATTERN), borders=rule)),
            ("Open" if link else "", cell_format(
                text=LINK, borders=rule, link=gmail_link(link) if link else None,
            )),
        )
        for (_, column, span), (value, fmt) in zip(_TABLE_COLUMNS, values, strict=True):
            canvas.put(row, column, span, value, fmt)
        row += 1
    return row


def _chart(
    index: int,
    title: str,
    chart_type: str,
    data_column: int,
    points: int,
    peak: int,
    series_style: dict[str, Any],
) -> dict[str, Any]:
    """Build one chart over a hidden ``label, count`` data block starting at row 1."""
    # Bar charts are transposed: their values run along the bottom axis.
    value_axis = "BOTTOM_AXIS" if chart_type == "BAR" else "LEFT_AXIS"

    def source(column: int) -> dict[str, Any]:
        return {"sourceRange": {"sources": [_grid(0, points, column, column + 1)]}}

    return {
        "addChart": {
            "chart": {
                "chartId": CHART_IDS[index],
                "spec": {
                    "title": title,
                    "titleTextFormat": {
                        "fontFamily": FONT, "fontSize": 14, "bold": True,
                        "foregroundColorStyle": color(INK),
                    },
                    "fontName": FONT,
                    "hiddenDimensionStrategy": "SHOW_ALL",
                    "basicChart": {
                        "chartType": chart_type,
                        "legendPosition": "NO_LEGEND",
                        "headerCount": 0,
                        # Headroom keeps the label outside the longest bar visible.
                        "axis": [{
                            "position": value_axis,
                            "viewWindowOptions": {
                                "viewWindowMode": "EXPLICIT",
                                "viewWindowMin": 0,
                                "viewWindowMax": peak * 1.15,
                            },
                        }],
                        "domains": [{"domain": source(data_column)}],
                        "series": [{
                            "series": source(data_column + 1),
                            "targetAxis": value_axis,
                            "dataLabel": {
                                "type": "DATA",
                                "placement": "OUTSIDE_END",
                                "textFormat": {"fontFamily": FONT, "bold": True},
                            },
                            **series_style,
                        }],
                    },
                },
                "position": {
                    "overlayPosition": {
                        "anchorCell": {
                            "sheetId": DASHBOARD_SHEET_ID,
                            "rowIndex": _CHART_ROW,
                            "columnIndex": _CONTENT_START + index * 6,
                        },
                        "widthPixels": _COLUMN_PIXELS * 6 - 8,
                        "heightPixels": _CHART_ROWS * _CHART_ROW_PIXELS,
                    }
                },
                "border": {"colorStyle": color(RULE)},
            }
        }
    }


def _draw_charts(
    canvas: _Canvas, applications: Sequence[Application], counts: Counter[ApplicationStatus]
) -> list[dict[str, Any]]:
    """Write hidden chart data and return the chart requests reading it."""
    canvas.height(_CHART_ROW, _CHART_ROW_PIXELS, _CHART_ROWS)
    canvas.height(_CHART_ROW + _CHART_ROWS, 16)
    plain = cell_format()
    present = [status for status in ApplicationStatus if counts[status]]
    for row, status in enumerate(present):
        canvas.put(row, _STATUS_DATA_COLUMN, 1, label(status), plain)
        canvas.put(row, _STATUS_DATA_COLUMN + 1, 1, counts[status], plain)
    charts = [_chart(
        0, "Where things stand", "BAR", _STATUS_DATA_COLUMN, len(present), max(counts.values()),
        {"styleOverrides": [
            {"index": index, "colorStyle": color(STATUS_COLORS[status][1])}
            for index, status in enumerate(present)
        ]},
    )]
    months = _months(applications)
    for row, (month, count) in enumerate(months):
        canvas.put(row, _MONTH_DATA_COLUMN, 1, month, plain)
        canvas.put(row, _MONTH_DATA_COLUMN + 1, 1, count, plain)
    if months:
        charts.append(_chart(
            1, "Applications by month", "COLUMN", _MONTH_DATA_COLUMN, len(months),
            max(count for _, count in months),
            {"colorStyle": color(STATUS_COLORS[ApplicationStatus.SUBMITTED][1])},
        ))
    return charts


def dashboard_requests(applications: Sequence[Application]) -> list[dict[str, Any]]:
    """Build the requests that redraw the whole dashboard on its existing tab.

    Args:
        applications: Every tracked application; must not be empty.
    """
    counts = Counter(app.current_status for app in applications)
    recent = sorted(
        applications, key=lambda app: (app.last_updated, app.application_id), reverse=True
    )
    in_play = sorted(
        (app for app in recent if app.current_status in _IN_PLAY),
        key=lambda app: _IN_PLAY.index(app.current_status),
        reverse=True,
    )

    canvas = _Canvas()
    _draw_header(canvas, applications)
    _draw_cards(canvas, counts)
    charts = _draw_charts(canvas, applications, counts)
    row = _CHART_ROW + _CHART_ROWS + 1
    row = _draw_table(canvas, row, "Offers and active applications", in_play, _MAX_IN_PLAY)
    canvas.height(row, 20)
    _draw_table(canvas, row + 1, "Recent activity", recent, _MAX_RECENT)

    return [
        {
            "updateSheetProperties": {
                "properties": {
                    "sheetId": DASHBOARD_SHEET_ID,
                    "gridProperties": {
                        "rowCount": _ROWS, "columnCount": _COLUMNS, "hideGridlines": True,
                    },
                    "tabColorStyle": color(LINK),
                },
                "fields": "gridProperties(rowCount,columnCount,hideGridlines),tabColorStyle",
            }
        },
        {"unmergeCells": {"range": _grid(0, _ROWS, 0, _COLUMNS)}},
        write_cells(DASHBOARD_SHEET_ID, 0, canvas.cells),
        *canvas.merges,
        resize(DASHBOARD_SHEET_ID, "ROWS", 0, _ROWS, 21),
        *canvas.heights,
        resize(DASHBOARD_SHEET_ID, "COLUMNS", 0, 1, 24),
        resize(DASHBOARD_SHEET_ID, "COLUMNS", _CONTENT_START, _CONTENT_END, _COLUMN_PIXELS),
        resize(DASHBOARD_SHEET_ID, "COLUMNS", _CONTENT_END, _STATUS_DATA_COLUMN, 24),
        resize(DASHBOARD_SHEET_ID, "COLUMNS", _STATUS_DATA_COLUMN, _COLUMNS, 90, hidden=True),
        *charts,
    ]
