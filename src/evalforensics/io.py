"""CSV/JSONL loaders with explicit schema errors.

Schemas (also documented in README.md):

compare      CSV/JSONL rows: item_id, <model_a>, <model_b> (0/1 or scores),
             optional slice/category column.
judge        rows: item_id, human, judge; optional judge_swapped,
             len_a, len_b, judge_picked_a, confidence.
preference   rows: prompt, chosen, rejected; optional annotator,
             chosen_position, chosen_score, rejected_score.
contamination rows: text (or a plain .txt with one item per line).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


class SchemaError(ValueError):
    """Raised when an input file does not match the documented schema."""


def load_rows(path: str | Path) -> list[dict[str, Any]]:
    """Load .csv, .jsonl or .json (list of objects) into row dicts."""
    p = Path(path)
    if not p.exists():
        raise SchemaError(f"file not found: {p}")
    suffix = p.suffix.lower()
    if suffix == ".csv":
        with p.open(newline="", encoding="utf-8") as fh:
            return [dict(row) for row in csv.DictReader(fh)]
    if suffix in (".jsonl", ".ndjson"):
        rows = []
        for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise SchemaError(f"{p}:{lineno}: invalid JSON: {exc}") from exc
        return rows
    if suffix == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise SchemaError(f"{p}: expected a JSON list of row objects")
        return data
    if suffix == ".txt":
        return [{"text": line} for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    raise SchemaError(f"unsupported file type {suffix!r}; use .csv, .jsonl, .json or .txt")


def require_columns(rows: list[dict[str, Any]], columns: list[str], context: str) -> None:
    if not rows:
        raise SchemaError(f"{context}: file contains no rows")
    available = sorted({key for row in rows for key in row.keys()})
    missing = [c for c in columns if c not in available]
    if missing:
        raise SchemaError(
            f"{context}: missing required column(s) {missing}; "
            f"available columns: {available}"
        )


def as_float(value: Any, context: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"{context}: expected a number, got {value!r}") from exc


def as_binary(value: Any, context: str) -> int:
    """Coerce 0/1, true/false, yes/no, correct/incorrect to 0/1."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and value in (0, 1):
        return int(value)
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "correct", "pass"):
        return 1
    if text in ("0", "false", "no", "incorrect", "fail"):
        return 0
    raise SchemaError(f"{context}: expected a binary value (0/1), got {value!r}")


def optional_column(rows: list[dict[str, Any]], *names: str) -> str | None:
    """Return the first of ``names`` present in the rows, else None."""
    available = {key for row in rows for key in row.keys()}
    for name in names:
        if name in available:
            return name
    return None
