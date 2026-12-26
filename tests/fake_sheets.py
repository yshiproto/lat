"""In-memory Google Sheets service covering the calls the tracker makes.

Every ``batchUpdate`` request is checked against the discovery schema bundled
with google-api-python-client, so misspelled fields or enum values fail tests
instead of failing with HTTP 400 against a real spreadsheet.
"""

import json
import re
from functools import cache
from importlib.resources import files
from typing import Any

_DEFAULT_GRID = {"rowCount": 1000, "columnCount": 26}


@cache
def _schemas() -> dict[str, Any]:
    documents = files("googleapiclient") / "discovery_cache" / "documents"
    return json.loads((documents / "sheets.v4.json").read_text(encoding="utf-8"))["schemas"]


def check_schema(value: Any, schema: dict[str, Any], path: str) -> None:
    """Assert that ``value`` matches a discovery-document schema node."""
    if "$ref" in schema:
        path = f"{path}<{schema['$ref']}>"
        schema = _schemas()[schema["$ref"]]
    kind = schema["type"]
    if kind == "object":
        assert isinstance(value, dict), path
        properties = schema.get("properties", {})
        for key, item in value.items():
            assert key in properties, f"{path}: unknown field {key!r}"
            check_schema(item, properties[key], f"{path}.{key}")
    elif kind == "array":
        assert isinstance(value, list), path
        for index, item in enumerate(value):
            check_schema(item, schema["items"], f"{path}[{index}]")
    else:
        expected = {"string": str, "boolean": bool, "integer": int, "number": (int, float)}
        assert isinstance(value, expected[kind]), f"{path}: {value!r} is not {kind}"
        assert "enum" not in schema or value in schema["enum"], f"{path}: bad enum {value!r}"


class _Call:
    def __init__(self, result: dict[str, Any]) -> None:
        self._result = result

    def execute(self) -> dict[str, Any]:
        return self._result


class FakeSheets:
    """Stateful stand-in for the Sheets ``Resource``; requests apply immediately."""

    def __init__(self) -> None:
        self.tabs: dict[int, dict[str, Any]] = {}
        self.cells: dict[int, dict[tuple[int, int], dict[str, Any]]] = {}
        self.requests: list[dict[str, Any]] = []
        self.writes = 0

    def spreadsheets(self) -> "FakeSheets":
        return self

    def values(self) -> "_FakeValues":
        return _FakeValues(self)

    def get(self, **_kwargs: object) -> _Call:
        return _Call({"sheets": json.loads(json.dumps(list(self.tabs.values())))})

    def batchUpdate(self, *, body: dict[str, Any], **_kwargs: object) -> _Call:  # noqa: N802
        check_schema(body, {"$ref": "BatchUpdateSpreadsheetRequest"}, "body")
        self.writes += 1
        for request in body["requests"]:
            self.requests.append(request)
            ((kind, payload),) = request.items()
            handler = getattr(self, f"_{kind}", None)
            if handler:
                handler(payload)
        return _Call({})

    def tab(self, title: str) -> dict[str, Any]:
        """Return tab metadata by title."""
        return next(t for t in self.tabs.values() if t["properties"]["title"] == title)

    def grid(self, title: str) -> list[list[Any]]:
        """Return the tab's raw values up to its last non-empty row."""
        cells = self.cells[self.tab(title)["properties"]["sheetId"]]
        filled = {
            at: next(iter(data["userEnteredValue"].values()))
            for at, data in cells.items()
            if data.get("userEnteredValue")
        }
        rows: list[list[Any]] = []
        for row in range(max((r for r, _ in filled), default=-1) + 1):
            last = max((c for r, c in filled if r == row), default=-1)
            rows.append([filled.get((row, column), "") for column in range(last + 1)])
        return rows

    def _addSheet(self, payload: dict[str, Any]) -> None:  # noqa: N802
        properties = dict(payload["properties"])
        properties.setdefault("sheetId", len(self.tabs))
        assert properties["sheetId"] not in self.tabs
        assert all(t["properties"]["title"] != properties["title"] for t in self.tabs.values())
        properties["gridProperties"] = dict(_DEFAULT_GRID)
        self.tabs[properties["sheetId"]] = {"properties": properties}
        self.cells[properties["sheetId"]] = {}

    def _updateSheetProperties(self, payload: dict[str, Any]) -> None:  # noqa: N802
        properties = payload["properties"]
        tab = self.tabs[properties["sheetId"]]
        tab["properties"]["gridProperties"].update(properties.get("gridProperties", {}))

    def _appendDimension(self, payload: dict[str, Any]) -> None:  # noqa: N802
        self.tabs[payload["sheetId"]]["properties"]["gridProperties"]["rowCount"] += payload["length"]

    def _moveDimension(self, payload: dict[str, Any]) -> None:  # noqa: N802
        source = payload["source"]
        first, end, target = source["startIndex"], source["endIndex"], payload["destinationIndex"]
        assert source["dimension"] == "ROWS" and target <= first, "only upward row moves"

        def moved(row: int) -> int:
            if first <= row < end:
                return target + row - first
            return row + end - first if target <= row < first else row

        cells = self.cells[source["sheetId"]]
        self.cells[source["sheetId"]] = {(moved(r), c): data for (r, c), data in cells.items()}

    def _deleteDimension(self, payload: dict[str, Any]) -> None:  # noqa: N802
        target = payload["range"]
        first, end = target["startIndex"], target["endIndex"]
        assert target["dimension"] == "ROWS"
        cells = self.cells[target["sheetId"]]
        self.cells[target["sheetId"]] = {
            (r - (end - first) if r >= end else r, c): data
            for (r, c), data in cells.items() if not first <= r < end
        }

    def _updateCells(self, payload: dict[str, Any]) -> None:  # noqa: N802
        start = payload["start"]
        grid = self.tabs[start["sheetId"]]["properties"]["gridProperties"]
        for r, row in enumerate(payload["rows"], start["rowIndex"]):
            assert r < grid["rowCount"], "write past the last grid row"
            for c, data in enumerate(row["values"], start["columnIndex"]):
                assert c < grid["columnCount"], "write past the last grid column"
                self.cells[start["sheetId"]][r, c] = data

    def _setBasicFilter(self, payload: dict[str, Any]) -> None:  # noqa: N802
        self.tabs[payload["filter"]["range"]["sheetId"]]["basicFilter"] = payload["filter"]

    def _addChart(self, payload: dict[str, Any]) -> None:  # noqa: N802
        chart = payload["chart"]
        assert all(
            chart["chartId"] != other["chartId"]
            for tab in self.tabs.values()
            for other in tab.get("charts", [])
        ), "duplicate chart ID"
        sheet_id = chart["position"]["overlayPosition"]["anchorCell"]["sheetId"]
        self.tabs[sheet_id].setdefault("charts", []).append(chart)

    def _deleteEmbeddedObject(self, payload: dict[str, Any]) -> None:  # noqa: N802
        for tab in self.tabs.values():
            tab["charts"] = [
                c for c in tab.get("charts", []) if c["chartId"] != payload["objectId"]
            ]

    def _createDeveloperMetadata(self, payload: dict[str, Any]) -> None:  # noqa: N802
        entry = dict(payload["developerMetadata"])
        tab = self.tabs[entry["location"]["sheetId"]]
        entry["metadataId"] = len(self.requests)
        tab.setdefault("developerMetadata", []).append(entry)

    def _updateDeveloperMetadata(self, payload: dict[str, Any]) -> None:  # noqa: N802
        target = payload["dataFilters"][0]["developerMetadataLookup"]["metadataId"]
        for tab in self.tabs.values():
            for entry in tab.get("developerMetadata", []):
                if entry["metadataId"] == target:
                    entry.update(payload["developerMetadata"])


class _FakeValues:
    def __init__(self, sheets: FakeSheets) -> None:
        self._sheets = sheets

    def get(self, *, range: str, **_kwargs: object) -> _Call:  # noqa: A002
        title, cells = range.rsplit("!", 1)
        rows = self._sheets.grid(title)
        return _Call({"values": rows[:1] if re.search(r"\d", cells) else rows})

    def update(self, *, range: str, body: dict[str, Any], **_kwargs: object) -> _Call:  # noqa: A002
        title, cells = range.rsplit("!", 1)
        first_row = int(re.search(r"\d+", cells).group()) - 1
        sheet_id = self._sheets.tab(title)["properties"]["sheetId"]
        self._sheets.writes += 1
        for r, row in enumerate(body["values"], first_row):
            for c, value in enumerate(row):
                self._sheets.cells[sheet_id][r, c] = {"userEnteredValue": {"stringValue": value}}
        return _Call({})
