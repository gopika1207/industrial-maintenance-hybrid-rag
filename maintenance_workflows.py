"""Validation and evidence helpers for the Databricks fault workflow."""

from __future__ import annotations

import csv
import re
from datetime import date, datetime
from pathlib import Path
from typing import Iterable

SILVER_COLUMNS = ("machine_id", "fault_code", "symptom", "reported_date")
GOLD_COLUMNS = ("error_rank", "fault_code", "occurrence_count")
ASSET_COLUMNS = (
    "machine_id",
    "machine_model",
    "manufacturer",
    "equipment_type",
    "manual_filename",
)
MANUAL_REGISTRY_COLUMNS = (
    "manufacturer",
    "model_scope",
    "applicable_models",
    "equipment_type",
    "manual_filename",
    "document_applicability",
    "chunks_filename",
    "embeddings_filename",
)


class ExportValidationError(ValueError):
    """An exported Databricks CSV does not match the expected table schema."""


def _read_csv(
    path: Path, required_columns: tuple[str, ...], allow_empty: bool = False
) -> list[dict[str, str]]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fields = reader.fieldnames or []
            missing = [column for column in required_columns if column not in fields]
            if missing:
                raise ExportValidationError(
                    f"{path.name} is missing required columns: {', '.join(missing)}."
                )
            if len(fields) != len(set(fields)):
                raise ExportValidationError(f"{path.name} contains duplicate column names.")
            rows = []
            for line_number, row in enumerate(reader, start=2):
                if None in row:
                    raise ExportValidationError(
                        f"{path.name} row {line_number} has more values than its header."
                    )
                rows.append({column: (row.get(column) or "").strip() for column in required_columns})
    except FileNotFoundError:
        raise
    except UnicodeDecodeError as exc:
        raise ExportValidationError(f"{path.name} is not a UTF-8 CSV export.") from exc
    if not rows and not allow_empty:
        raise ExportValidationError(f"{path.name} contains no data rows.")
    return rows


def load_error_exports(
    silver_path: Path, gold_path: Path
) -> tuple[list[dict[str, str]], list[dict[str, object]]]:
    """Load and cross-validate Silver logs and the Gold top-five snapshot."""
    silver = _read_csv(silver_path, SILVER_COLUMNS)
    seen_logs: set[tuple[str, str, str, str]] = set()
    counts: dict[str, int] = {}
    for row_number, row in enumerate(silver, start=2):
        if not all(row[column] for column in SILVER_COLUMNS):
            raise ExportValidationError(f"{silver_path.name} row {row_number} has a blank field.")
        try:
            datetime.fromisoformat(row["reported_date"].replace("Z", "+00:00"))
        except ValueError:
            try:
                date.fromisoformat(row["reported_date"])
            except ValueError as exc:
                raise ExportValidationError(
                    f"{silver_path.name} row {row_number} has an invalid reported_date."
                ) from exc
        dedup_key = tuple(row[column] for column in SILVER_COLUMNS)
        if dedup_key in seen_logs:
            raise ExportValidationError(
                f"{silver_path.name} contains a duplicate cleaned log at row {row_number}."
            )
        seen_logs.add(dedup_key)
        counts[row["fault_code"]] = counts.get(row["fault_code"], 0) + 1

    gold_rows = _read_csv(gold_path, GOLD_COLUMNS)
    if len(gold_rows) != 5:
        raise ExportValidationError(
            f"{gold_path.name} must contain exactly five ranked fault rows; found {len(gold_rows)}."
        )
    gold: list[dict[str, object]] = []
    seen_faults: set[str] = set()
    for row_number, row in enumerate(gold_rows, start=2):
        try:
            rank = int(row["error_rank"])
            occurrence_count = int(row["occurrence_count"])
        except ValueError as exc:
            raise ExportValidationError(
                f"{gold_path.name} row {row_number} needs integer rank and occurrence_count."
            ) from exc
        fault_code = row["fault_code"]
        if rank < 1 or occurrence_count < 1 or not fault_code:
            raise ExportValidationError(f"{gold_path.name} row {row_number} has invalid values.")
        if rank in {item["error_rank"] for item in gold} or fault_code in seen_faults:
            raise ExportValidationError(f"{gold_path.name} contains duplicate ranks or fault codes.")
        if rank != len(gold) + 1:
            raise ExportValidationError(f"{gold_path.name} ranks must be consecutive from 1 to 5.")
        if occurrence_count != counts.get(fault_code, 0):
            raise ExportValidationError(
                f"{gold_path.name} count for {fault_code} does not match the Silver CSV snapshot."
            )
        gold.append(
            {
                "error_rank": rank,
                "fault_code": fault_code,
                "occurrence_count": occurrence_count,
            }
        )
        seen_faults.add(fault_code)
    if any(
        int(gold[index]["occurrence_count"]) < int(gold[index + 1]["occurrence_count"])
        for index in range(4)
    ):
        raise ExportValidationError(f"{gold_path.name} is not ordered by descending occurrence_count.")
    return silver, gold


def load_asset_registry(path: Path) -> dict[str, dict[str, str]]:
    rows = _read_csv(path, ASSET_COLUMNS)
    registry: dict[str, dict[str, str]] = {}
    for row_number, row in enumerate(rows, start=2):
        required = ("machine_id", "machine_model", "equipment_type")
        if any(not row[column] for column in required):
            raise ExportValidationError(
                f"{path.name} row {row_number} is missing machine_id, machine_model, "
                "or equipment_type."
            )
        if row["machine_id"] in registry:
            raise ExportValidationError(
                f"{path.name} has more than one manufacturer mapping for {row['machine_id']}."
            )
        registry[row["machine_id"]] = row
    return registry


def load_manual_registry(path: Path) -> list[dict[str, str]]:
    rows = _read_csv(path, MANUAL_REGISTRY_COLUMNS, allow_empty=True)
    registry = []
    applicability: set[tuple[str, str, str]] = set()
    for row_number, row in enumerate(rows, start=2):
        if any(not row[column] for column in MANUAL_REGISTRY_COLUMNS):
            raise ExportValidationError(f"{path.name} row {row_number} has a blank field.")
        if row["model_scope"] not in {"exact", "family"}:
            raise ExportValidationError(
                f"{path.name} row {row_number} model_scope must be 'exact' or 'family'."
            )
        models = [model.strip() for model in row["applicable_models"].split(";")]
        if any(not model for model in models) or len({model.casefold() for model in models}) != len(models):
            raise ExportValidationError(
                f"{path.name} row {row_number} has an invalid applicable_models list."
            )
        if row["model_scope"] == "exact" and len(models) != 1:
            raise ExportValidationError(
                f"{path.name} row {row_number} exact scope must list exactly one model."
            )
        for column in ("manual_filename", "chunks_filename", "embeddings_filename"):
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", row[column]):
                raise ExportValidationError(
                    f"{path.name} row {row_number} {column} must be a filename, not a path."
                )
        for model in models:
            key = (
                row["manufacturer"].casefold(),
                row["equipment_type"].casefold(),
                model.casefold(),
            )
            if key in applicability:
                raise ExportValidationError(
                    f"{path.name} maps {model} to more than one applicable manual."
                )
            applicability.add(key)
        registry.append({**row, "applicable_models": ";".join(models)})
    return registry


def supported_manual_for_asset(
    asset: dict[str, str],
    manual_registry: Iterable[dict[str, str]],
    manuals_dir: Path,
    index_dir: Path,
) -> dict[str, Path | str] | None:
    """Resolve a manual only from a verified, explicit asset/manual registry match."""
    manufacturer = asset.get("manufacturer", "").strip().casefold()
    model = asset.get("machine_model", "").strip().casefold()
    equipment_type = asset.get("equipment_type", "").strip().casefold()
    manual_filename = asset.get("manual_filename", "").strip()
    if not all((manufacturer, model, equipment_type, manual_filename)):
        return None

    matches = [
        entry
        for entry in manual_registry
        if entry["manufacturer"].casefold() == manufacturer
        and entry["equipment_type"].casefold() == equipment_type
        and entry["manual_filename"] == manual_filename
        and model in {
            item.strip().casefold()
            for item in entry["applicable_models"].split(";")
        }
    ]
    if len(matches) > 1:
        raise ValueError(
            f"More than one verified manual applies to {asset['machine_model']}."
        )
    if not matches:
        return None
    entry = matches[0]
    manual_path = manuals_dir / entry["manual_filename"]
    chunks_path = index_dir / entry["chunks_filename"]
    embeddings_path = index_dir / entry["embeddings_filename"]
    if not all(path.is_file() for path in (manual_path, chunks_path, embeddings_path)):
        return None
    return {
        **entry,
        "manual_path": manual_path,
        "chunks_path": chunks_path,
        "embeddings_path": embeddings_path,
    }


def supported_replacement_name(answer: str, evidence: Iterable[dict]) -> str | None:
    """Accept a replacement name only when a cited manual sentence supports it."""
    match = re.search(r"(?im)^REPLACEMENT PART:\s*(.+?)\s*$", answer)
    if not match:
        return None
    name = match.group(1).strip()
    if name.casefold() in {"none", "not established", "not specified", "n/a"}:
        return None
    normalized_name = " ".join(name.casefold().split())
    name_pattern = rf"(?<![a-z0-9]){re.escape(normalized_name)}(?![a-z0-9])"
    for passage in evidence:
        for sentence in re.split(r"(?<=[.!?])\s+", str(passage.get("text", ""))):
            normalized_sentence = " ".join(sentence.casefold().split())
            if (
                re.search(name_pattern, normalized_sentence)
                and re.search(r"\b(replac(?:e|ed|ement)|renew(?:ed)?)\b", normalized_sentence)
            ):
                return name
    return None


def exact_compatible_part(
    part_name: str, machine_model: str, parts: Iterable[dict]
) -> dict | None:
    """Resolve only an exact catalog name for the exact registered machine model."""
    name = " ".join(part_name.casefold().split())
    model = machine_model.strip().casefold()
    matches = [
        part
        for part in parts
        if " ".join(str(part.get("part_name", "")).casefold().split()) == name
        and str(part.get("compatible_model", "")).strip().casefold() == model
    ]
    if len(matches) > 1:
        raise ValueError(f"Inventory returned multiple exact matches for {part_name}.")
    return matches[0] if matches else None


def stock_status(part: dict) -> str:
    try:
        quantity = int(part["stock_qty"])
        reorder_level = int(part.get("reorder_level") or 0)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Inventory part has an invalid stock quantity or reorder level.") from exc
    if reorder_level < 0:
        raise ValueError("Inventory reorder levels cannot be negative.")
    if quantity <= 0:
        return "OUT OF STOCK"
    if quantity <= reorder_level:
        return "REORDER REQUIRED"
    return "AVAILABLE"


def order_submission_allowed(
    stock_qty: int, requested_quantity: int, user_confirmed: bool
) -> bool:
    if requested_quantity < 1:
        raise ValueError("Requested quantity must be positive.")
    return user_confirmed and stock_qty < requested_quantity
