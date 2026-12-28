import csv
import asyncio
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from fastapi import HTTPException
from fastapi.testclient import TestClient
from fastmcp import Client
import pymupdf
import numpy as np
from pydantic import ValidationError
from rank_bm25 import BM25Okapi

from build_manual_index import extract_manual_chunks
import inventory_api
import mcp_server
from inventory_api import (
    DatabaseUnavailableError,
    SparePartOrderDetails,
    SparePartOrderRequest,
    get_live_parts,
    get_spare_part_order,
    persist_spare_part_order,
)
from maintenance_workflows import (
    ExportValidationError,
    exact_compatible_part,
    load_asset_registry,
    load_error_exports,
    load_manual_registry,
    order_submission_allowed,
    stock_status,
    supported_manual_for_asset,
    supported_replacement_name,
)


class ErrorExportTests(unittest.TestCase):
    def _write_csv(self, path: Path, headers: list[str], rows: list[list[str]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(headers)
            writer.writerows(rows)

    def test_loads_top_five_and_links_faults_to_silver_machine_logs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            silver = root / "silver.csv"
            gold = root / "gold.csv"
            silver_rows = [
                ["M-TEST-1", "F-1", "vibration", "2026-01-01"],
                ["M-TEST-2", "F-1", "noise", "2026-01-02"],
                ["M-TEST-1", "F-2", "heat", "2026-01-03"],
                ["M-TEST-1", "F-3", "leak", "2026-01-04"],
                ["M-TEST-1", "F-4", "pressure", "2026-01-05"],
                ["M-TEST-1", "F-5", "flow", "2026-01-06"],
            ]
            gold_rows = [
                ["1", "F-1", "2"],
                ["2", "F-2", "1"],
                ["3", "F-3", "1"],
                ["4", "F-4", "1"],
                ["5", "F-5", "1"],
            ]
            self._write_csv(silver, ["machine_id", "fault_code", "symptom", "reported_date"], silver_rows)
            self._write_csv(gold, ["error_rank", "fault_code", "occurrence_count"], gold_rows)
            logs, top = load_error_exports(silver, gold)
            self.assertEqual(len(top), 5)
            self.assertEqual(
                [row["machine_id"] for row in logs if row["fault_code"] == "F-1"],
                ["M-TEST-1", "M-TEST-2"],
            )
            self.assertEqual(top[0]["occurrence_count"], 2)

    def test_rejects_duplicate_silver_logs_and_inconsistent_gold_counts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            silver = root / "silver.csv"
            gold = root / "gold.csv"
            silver_rows = [["M-TEST-1", f"F-{rank}", "symptom", f"2026-01-0{rank}"] for rank in range(1, 6)]
            gold_rows = [[str(rank), f"F-{rank}", "1"] for rank in range(1, 6)]
            self._write_csv(silver, ["machine_id", "fault_code", "symptom", "reported_date"], silver_rows)
            self._write_csv(gold, ["error_rank", "fault_code", "occurrence_count"], gold_rows)
            with silver.open("a", encoding="utf-8", newline="") as handle:
                csv.writer(handle).writerow(silver_rows[0])
            with self.assertRaisesRegex(ExportValidationError, "duplicate cleaned log"):
                load_error_exports(silver, gold)

            self._write_csv(silver, ["machine_id", "fault_code", "symptom", "reported_date"], silver_rows)
            gold_rows[0][2] = "9"
            self._write_csv(gold, ["error_rank", "fault_code", "occurrence_count"], gold_rows)
            with self.assertRaisesRegex(ExportValidationError, "does not match"):
                load_error_exports(silver, gold)

    def test_asset_registry_requires_unique_verified_machine_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "assets.csv"
            headers = [
                "machine_id",
                "machine_model",
                "manufacturer",
                "equipment_type",
                "manual_filename",
            ]
            rows = [
                ["M-TEST-1", "Model-1", "Maker", "Pump", "Maker_Pump.pdf"],
                ["M-TEST-1", "Model-2", "Maker", "Pump", "Maker_Pump.pdf"],
            ]
            self._write_csv(path, headers, rows)
            with self.assertRaisesRegex(ExportValidationError, "more than one"):
                load_asset_registry(path)


class ManufacturerEvidenceTests(unittest.TestCase):
    @unittest.skipUnless(
        all((Path(__file__).resolve().parents[1] / name).is_file() for name in (
            "manuals/Grundfos_CR_CRI_CRN.pdf",
            "data/manual_indexes/grundfos_cr_cri_crn.jsonl",
            "data/manual_indexes/grundfos_cr_cri_crn.npy",
        )),
        "Requires locally supplied Grundfos reference PDF and index",
    )
    def test_grundfos_registry_resolves_cr1_index_and_not_cp_demo(self) -> None:
        root = Path(__file__).resolve().parents[1]
        registry = load_manual_registry(
            root / "data" / "manufacturer_manual_registry.csv"
        )
        synthetic_asset = {
            "manufacturer": "GRUNDFOS",
            "machine_model": "CR 1",
            "equipment_type": "Centrifugal Pump",
            "manual_filename": "Grundfos_CR_CRI_CRN.pdf",
        }
        matched = supported_manual_for_asset(
            synthetic_asset,
            registry,
            root / "manuals",
            root / "data" / "manual_indexes",
        )
        self.assertIsNotNone(matched)
        self.assertEqual(matched["chunks_filename"], "grundfos_cr_cri_crn.jsonl")
        self.assertEqual(matched["embeddings_filename"], "grundfos_cr_cri_crn.npy")
        self.assertIn("CR 1", matched["applicable_models"])

        self.assertIsNone(
            supported_manual_for_asset(
                {
                    "manufacturer": "",
                    "machine_model": "CP-DEMO-100",
                    "equipment_type": "Centrifugal Pump",
                    "manual_filename": "",
                },
                registry,
                root / "manuals",
                root / "data" / "manual_indexes",
            )
        )

    @unittest.skipUnless(
        all((Path(__file__).resolve().parents[1] / name).is_file() for name in (
            "manuals/Grundfos_CR_CRI_CRN.pdf",
            "data/manual_indexes/grundfos_cr_cri_crn.jsonl",
            "data/manual_indexes/grundfos_cr_cri_crn.npy",
        )),
        "Requires locally supplied Grundfos reference PDF and index",
    )
    def test_grundfos_jsonl_npy_support_bm25_semantic_rrf_and_page_citations(self) -> None:
        root = Path(__file__).resolve().parents[1]
        index_path = root / "data" / "manual_indexes" / "grundfos_cr_cri_crn.jsonl"
        embeddings_path = root / "data" / "manual_indexes" / "grundfos_cr_cri_crn.npy"
        rows = [
            json.loads(line)
            for line in index_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        vectors = np.load(embeddings_path, allow_pickle=False)
        self.assertEqual(len(rows), 116)
        self.assertEqual(vectors.shape, (116, 384))

        tokenize = lambda text: text.lower().split()
        bm25 = BM25Okapi([tokenize(row["text"]) for row in rows])
        lexical_scores = bm25.get_scores(
            tokenize("fault finding motor pump does not run supply fuses")
        )
        lexical_ranking = [
            int(index)
            for index in np.argsort(lexical_scores)[::-1]
            if lexical_scores[index] > 0
        ][:20]

        fault_page = next(
            index for index, row in enumerate(rows)
            if row["page_number"] == 13
            and "12. Fault finding" in row["text"]
        )
        semantic_vector = vectors[fault_page]
        semantic_scores = vectors @ semantic_vector
        semantic_ranking = [
            int(index)
            for index in np.argsort(semantic_scores)[::-1]
            if semantic_scores[index] >= 0.25
        ][:20]

        fused = {}
        for ranking in (lexical_ranking, semantic_ranking):
            for rank, index in enumerate(ranking, start=1):
                fused[index] = fused.get(index, 0.0) + 1.0 / (60 + rank)
        rrf_ranking = sorted(fused, key=fused.get, reverse=True)
        top_index = rrf_ranking[0]

        self.assertEqual(rows[top_index]["page_number"], 13)
        self.assertIn("Fault finding", rows[top_index]["text"])
        self.assertIn("page_number", rows[top_index])

    def test_simulated_pdf_chunk_builder_keeps_page_citations(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            pdf_path = Path(directory) / "simulated_manual.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page()
                page.insert_text((72, 72), "Simulated first-page inspection procedure.")
                page = pdf.new_page()
                page.insert_text((72, 72), "Simulated second-page replacement procedure.")
                pdf.save(str(pdf_path))

            chunks = extract_manual_chunks(pdf_path, "simulated")

        self.assertEqual([chunk["page_number"] for chunk in chunks], [1, 2])
        self.assertIn("Simulated first-page", chunks[0]["text"])
        self.assertIn("Simulated second-page", chunks[1]["text"])

    def test_cp_demo_pump_does_not_match_general_abb_motor_manual(self) -> None:
        root = Path(__file__).resolve().parents[1]
        pump = {
            "manufacturer": "ABB",
            "machine_model": "CP-DEMO-100",
            "equipment_type": "Centrifugal Pump",
            "manual_filename": "ABB_Motor_English.pdf",
        }
        self.assertIsNone(
            supported_manual_for_asset(
                pump,
                [],
                root / "manuals",
                root / "data" / "manual_indexes",
            )
        )

    def test_simulated_verified_manual_registry_resolves_only_explicit_models(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manuals = root / "manuals"
            indexes = root / "indexes"
            manuals.mkdir()
            indexes.mkdir()
            (manuals / "simulated_vendor_pump.pdf").write_bytes(b"simulated test fixture")
            (indexes / "simulated_chunks.jsonl").write_text("{}", encoding="utf-8")
            (indexes / "simulated_embeddings.npy").write_bytes(b"simulated test fixture")
            registry_path = root / "manual_registry.csv"
            self._write_csv(
                registry_path,
                [
                    "manufacturer",
                    "model_scope",
                    "applicable_models",
                    "equipment_type",
                    "manual_filename",
                    "document_applicability",
                    "chunks_filename",
                    "embeddings_filename",
                ],
                [[
                    "Simulated Maker",
                    "family",
                    "SIM-PUMP-A;SIM-PUMP-B",
                    "Centrifugal Pump",
                    "simulated_vendor_pump.pdf",
                    "Simulated test fixture only",
                    "simulated_chunks.jsonl",
                    "simulated_embeddings.npy",
                ]],
            )
            manuals_registry = load_manual_registry(registry_path)
            matched_asset = {
                "manufacturer": "Simulated Maker",
                "machine_model": "SIM-PUMP-B",
                "equipment_type": "Centrifugal Pump",
                "manual_filename": "simulated_vendor_pump.pdf",
            }
            unmatched_asset = {
                **matched_asset,
                "machine_model": "CP-DEMO-100",
            }
            match = supported_manual_for_asset(
                matched_asset, manuals_registry, manuals, indexes
            )
            self.assertEqual(match["document_applicability"], "Simulated test fixture only")
            self.assertIsNone(
                supported_manual_for_asset(unmatched_asset, manuals_registry, manuals, indexes)
            )

    def test_current_asset_snapshot_accepts_unverified_manual_mapping_as_unavailable(self) -> None:
        root = Path(__file__).resolve().parents[1]
        assets = load_asset_registry(root / "data" / "machine_asset_registry.csv")
        self.assertEqual(assets["PUMP-001"]["machine_model"], "CP-DEMO-100")
        self.assertEqual(assets["PUMP-001"]["manufacturer"], "")

    def test_manual_registry_rejects_ambiguous_model_applicability(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            registry_path = Path(directory) / "manual_registry.csv"
            self._write_csv(
                registry_path,
                [
                    "manufacturer",
                    "model_scope",
                    "applicable_models",
                    "equipment_type",
                    "manual_filename",
                    "document_applicability",
                    "chunks_filename",
                    "embeddings_filename",
                ],
                [
                    [
                        "Simulated Maker",
                        "exact",
                        "SIM-PUMP-A",
                        "Centrifugal Pump",
                        "manual-a.pdf",
                        "Simulated applicability A",
                        "index-a.jsonl",
                        "index-a.npy",
                    ],
                    [
                        "Simulated Maker",
                        "family",
                        "SIM-PUMP-A;SIM-PUMP-B",
                        "Centrifugal Pump",
                        "manual-family.pdf",
                        "Simulated applicability family",
                        "index-family.jsonl",
                        "index-family.npy",
                    ],
                ],
            )
            with self.assertRaisesRegex(ExportValidationError, "more than one applicable manual"):
                load_manual_registry(registry_path)

    def _write_csv(self, path: Path, headers: list[str], rows: list[list[str]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(headers)
            writer.writerows(rows)

    def test_replacement_must_be_explicitly_supported_by_manual_sentence(self) -> None:
        evidence = [
            {"text": "If damaged, replace the Mechanical Seal before reassembly."},
            {"text": "The impeller is located within the casing."},
        ]
        self.assertEqual(
            supported_replacement_name(
                "Inspection is needed.\nREPLACEMENT PART: Mechanical Seal", evidence
            ),
            "Mechanical Seal",
        )
        self.assertIsNone(
            supported_replacement_name(
                "REPLACEMENT PART: Impeller", evidence
            )
        )
        self.assertIsNone(
            supported_replacement_name(
                "REPLACEMENT PART: Mechanical Seal",
                [{"text": "Inspect the Mechanical Seal for wear."}],
            )
        )
        self.assertIsNone(
            supported_replacement_name(
                "REPLACEMENT PART: Seal",
                [{"text": "Replace the sealant around the housing."}],
            )
        )

    def test_inventory_requires_exact_compatible_part_and_reports_live_stock(self) -> None:
        parts = [
            {
                "part_id": "TEST-1",
                "part_name": "Mechanical Seal",
                "compatible_model": "Pump-1",
                "stock_qty": 0,
                "reorder_level": 1,
            },
            {
                "part_id": "TEST-2",
                "part_name": "Mechanical Seal",
                "compatible_model": "Pump-2",
                "stock_qty": 7,
                "reorder_level": 1,
            },
        ]
        selected = exact_compatible_part("Mechanical Seal", "Pump-1", parts)
        self.assertEqual(selected["part_id"], "TEST-1")
        self.assertEqual(stock_status(selected), "OUT OF STOCK")
        self.assertIsNone(exact_compatible_part("Seal", "Pump-1", parts))
        self.assertIsNone(exact_compatible_part("Mechanical Seal", "Pump-3", parts))

    def test_stock_status_handles_out_of_stock_and_reorder_boundaries(self) -> None:
        cases = [
            (-1, 4, "OUT OF STOCK"),
            (0, 4, "OUT OF STOCK"),
            (3, 4, "REORDER REQUIRED"),
            (4, 4, "REORDER REQUIRED"),
            (5, 4, "AVAILABLE"),
        ]
        for stock_qty, reorder_level, expected in cases:
            with self.subTest(stock_qty=stock_qty, reorder_level=reorder_level):
                self.assertEqual(
                    stock_status(
                        {"stock_qty": stock_qty, "reorder_level": reorder_level}
                    ),
                    expected,
                )


class FakeCursor:
    def __init__(self, connection) -> None:
        self.connection = connection
        self.description = []
        self.rows = []

    def execute(self, query: str, *params):
        if "WHERE RequestId = ?" in query:
            existing = self.connection.orders.get(str(params[0]))
            self.rows = [existing] if existing else []
        elif "WHERE OrderID = ?" in query:
            self.rows = [
                order for order in self.connection.orders.values()
                if order[0] == int(params[0])
            ]
        elif query.startswith("SELECT * FROM"):
            self.description = [
                ("PartID",),
                ("PartName",),
                ("CompatibleModel",),
                ("StockQty",),
                ("ReorderLevel",),
                ("Warehouse",),
                ("Rack",),
                ("Unit",),
            ]
            self.rows = [tuple(part[column] for column in (
                "part_id",
                "part_name",
                "compatible_model",
                "stock_qty",
                "reorder_level",
                "warehouse",
                "rack",
                "unit",
            )) for part in self.connection.parts]
        elif query.startswith("INSERT INTO"):
            machine, fault, part, quantity, request_id = params
            order_id = self.connection.next_order_id
            self.connection.next_order_id += 1
            order = (
                order_id,
                machine,
                fault,
                part,
                quantity,
                "PROTOTYPE_REQUEST",
                datetime.now(timezone.utc),
            )
            self.connection.orders[str(request_id)] = order
            self.rows = [(order_id,)]
        else:
            raise AssertionError(f"Unexpected test SQL: {query}")
        return self

    def fetchone(self):
        return self.rows[0] if self.rows else None

    def fetchall(self):
        return self.rows


class FakeConnection:
    """In-memory synthetic SQL fixture; its generated IDs are test-only."""

    def __init__(self, parts: list[dict] | None = None) -> None:
        self.parts = parts or [
            {
                "part_id": "TEST-1",
                "part_name": "Mechanical Seal",
                "compatible_model": "Pump-1",
                "stock_qty": 0,
                "reorder_level": 1,
                "warehouse": "WH-TEST",
                "rack": "A1",
                "unit": "pcs",
            }
        ]
        self.orders = {}
        self.next_order_id = 501
        self.committed = False
        self.closed = False

    def cursor(self):
        return FakeCursor(self)

    def commit(self):
        self.committed = True

    def close(self):
        self.closed = True


class InventoryOrderTests(unittest.TestCase):
    def test_order_table_is_configurable_and_defaults_to_production_name(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(
                inventory_api._orders_table(),
                "[dbo].[SparePartOrders]",
            )
        with patch.dict(
            "os.environ",
            {"SQL_ORDERS_TABLE": "dbo.TEST_ONLY_SparePartOrders"},
            clear=True,
        ):
            self.assertEqual(
                inventory_api._orders_table(),
                "[dbo].[TEST_ONLY_SparePartOrders]",
            )

    def request(self, request_id=None) -> SparePartOrderRequest:
        return SparePartOrderRequest(
            confirmed=True,
            request_id=request_id or uuid4(),
            machine_id="M-TEST-1",
            fault_code="F-1",
            part_id="TEST-1",
            machine_model="Pump-1",
            quantity=1,
        )

    def test_live_inventory_and_order_creation_return_database_generated_id(self) -> None:
        connection = FakeConnection()
        with patch.dict("os.environ", {"SQL_PARTS_TABLE": "dbo.SpareParts"}):
            parts = get_live_parts(lambda: connection)
            self.assertEqual(parts[0]["warehouse"], "WH-TEST")
            self.assertEqual(parts[0]["stock_status"], "OUT OF STOCK")
            response = persist_spare_part_order(
                self.request(), lambda: connection
            )
        self.assertEqual(response.order_id, 501)
        self.assertTrue(response.created)
        self.assertTrue(connection.committed)
        self.assertTrue(connection.closed)
        saved = get_spare_part_order(response.order_id, lambda: connection)
        self.assertEqual(saved.machine_id, "M-TEST-1")
        self.assertEqual(saved.fault_code, "F-1")
        self.assertEqual(saved.part_id, "TEST-1")
        self.assertEqual(saved.quantity, 1)
        self.assertEqual(saved.order_status, "PROTOTYPE_REQUEST")
        self.assertIsInstance(saved.created_at, datetime)

    def test_same_request_id_is_idempotent_and_conflicting_replay_is_rejected(self) -> None:
        connection = FakeConnection()
        request = self.request()
        with patch.dict("os.environ", {"SQL_PARTS_TABLE": "dbo.SpareParts"}):
            first = persist_spare_part_order(request, lambda: connection)
            second = persist_spare_part_order(request, lambda: connection)
            self.assertEqual(first.order_id, second.order_id)
            self.assertFalse(second.created)
            with self.assertRaises(HTTPException) as caught:
                persist_spare_part_order(
                    request.model_copy(update={"quantity": 2}), lambda: connection
                )
        self.assertEqual(caught.exception.status_code, 409)
        self.assertEqual(len(connection.orders), 1)

    def test_orders_reject_available_or_incompatible_parts(self) -> None:
        request = self.request()
        available_connection = FakeConnection()
        available_connection.parts[0]["stock_qty"] = 4
        incompatible_connection = FakeConnection()
        incompatible_connection.parts[0]["compatible_model"] = "Other-Pump"
        with patch.dict("os.environ", {"SQL_PARTS_TABLE": "dbo.SpareParts"}):
            with self.assertRaises(HTTPException) as available:
                persist_spare_part_order(request, lambda: available_connection)
            with self.assertRaises(HTTPException) as incompatible:
                persist_spare_part_order(request, lambda: incompatible_connection)
        self.assertEqual(available.exception.status_code, 409)
        self.assertEqual(incompatible.exception.status_code, 409)
        self.assertEqual(available_connection.orders, {})
        self.assertEqual(incompatible_connection.orders, {})

    def test_insufficient_positive_stock_allows_confirmed_prototype_request(self) -> None:
        connection = FakeConnection()
        connection.parts[0]["stock_qty"] = 2
        request = self.request().model_copy(update={"quantity": 3})
        with patch.dict("os.environ", {"SQL_PARTS_TABLE": "dbo.SpareParts"}):
            response = persist_spare_part_order(request, lambda: connection)
        self.assertTrue(response.created)
        self.assertEqual(response.order_id, 501)
        self.assertEqual(next(iter(connection.orders.values()))[4], 3)

    def test_invalid_part_id_is_rejected_without_order_creation(self) -> None:
        connection = FakeConnection()
        request = self.request().model_copy(update={"part_id": "NOT-IN-INVENTORY"})
        with patch.dict("os.environ", {"SQL_PARTS_TABLE": "dbo.SpareParts"}):
            with self.assertRaises(HTTPException) as caught:
                persist_spare_part_order(request, lambda: connection)
        self.assertEqual(caught.exception.status_code, 404)
        self.assertEqual(connection.orders, {})

    def test_database_unavailable_is_reported_as_service_unavailable(self) -> None:
        request = self.request()
        with patch(
            "inventory_api.persist_spare_part_order",
            side_effect=DatabaseUnavailableError("synthetic database unavailable"),
        ):
            with self.assertRaises(HTTPException) as caught:
                inventory_api.create_order(request)
        self.assertEqual(caught.exception.status_code, 503)

    def test_order_submission_requires_confirmation_and_insufficient_stock(self) -> None:
        self.assertFalse(order_submission_allowed(0, 1, False))
        self.assertFalse(order_submission_allowed(5, 1, True))
        self.assertTrue(order_submission_allowed(0, 1, True))

    def test_order_lookup_returns_none_for_unknown_database_id(self) -> None:
        self.assertIsNone(get_spare_part_order(999, lambda: FakeConnection()))

    def test_read_order_endpoint_returns_saved_order_or_not_found(self) -> None:
        saved = SparePartOrderDetails(
            order_id=501,
            machine_id="M-TEST-1",
            fault_code="F-1",
            part_id="TEST-1",
            quantity=3,
            order_status="PROTOTYPE_REQUEST",
            created_at=datetime.now(timezone.utc),
        )
        client = TestClient(inventory_api.app)
        with patch("inventory_api.get_spare_part_order", return_value=saved):
            response = client.get("/api/orders/501")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["order_id"], 501)
        self.assertEqual(response.json()["quantity"], 3)
        self.assertIn("created_at", response.json())
        with patch("inventory_api.get_spare_part_order", return_value=None):
            response = client.get("/api/orders/999")
        self.assertEqual(response.status_code, 404)

    def test_order_request_rejects_invalid_identifiers_and_quantities(self) -> None:
        with self.assertRaises(ValidationError):
            SparePartOrderRequest(
                confirmed=True,
                request_id=uuid4(),
                machine_id="",
                fault_code="F-1",
                part_id="TEST-1",
                machine_model="Pump-1",
                quantity=1,
            )
        with self.assertRaises(ValidationError):
            SparePartOrderRequest(
                confirmed=True,
                request_id=uuid4(),
                machine_id="M-TEST-1",
                fault_code="F-1",
                part_id="TEST-1",
                machine_model="Pump-1",
                quantity=0,
            )
        whitespace_identifier = SparePartOrderRequest(
            confirmed=True,
            request_id=uuid4(),
            machine_id="  ",
            fault_code="F-1",
            part_id="TEST-1",
            machine_model="Pump-1",
            quantity=1,
        )
        with self.assertRaises(HTTPException) as caught:
            persist_spare_part_order(
                whitespace_identifier, lambda: self.fail("DB must not be opened")
            )
        self.assertEqual(caught.exception.status_code, 422)
        with self.assertRaises(ValidationError):
            SparePartOrderRequest(
                confirmed=False,
                request_id=uuid4(),
                machine_id="M-TEST-1",
                fault_code="F-1",
                part_id="TEST-1",
                machine_model="Pump-1",
                quantity=1,
            )


class MCPProxyTests(unittest.TestCase):
    def test_find_spare_parts_proxies_live_api_data_and_filters_model(self) -> None:
        api_payload = [
            {
                "part_id": "TEST-1",
                "part_name": "Mechanical Seal",
                "compatible_model": "Pump-1",
                "stock_qty": 12,
                "reorder_level": 4,
                "warehouse": "WH-TEST",
            },
            {
                "part_id": "TEST-2",
                "part_name": "Bearing",
                "compatible_model": "Pump-2",
                "stock_qty": 3,
                "warehouse": "WH-OTHER",
            },
        ]

        async def invoke_tool():
            async with Client(mcp_server.mcp) as client:
                result = await client.call_tool(
                    "find_spare_parts",
                    {"machine_model": "Pump-1", "keyword": "seal"},
                )
                return result.data

        with patch("mcp_server._request", return_value=api_payload) as request:
            result = asyncio.run(invoke_tool())
        request.assert_called_once_with("/api/parts")
        self.assertEqual(result["matches_found"], 1)
        self.assertEqual(result["parts"][0]["part_id"], "TEST-1")
        self.assertEqual(result["parts"][0]["stock_status"], "AVAILABLE")

    def test_create_order_tool_returns_the_saved_api_order_id(self) -> None:
        async def invoke_tool():
            async with Client(mcp_server.mcp) as client:
                result = await client.call_tool(
                    "create_spare_part_order",
                    {
                        "request_id": "a6a06d3a-22a4-4e77-8f04-638ec45b64b2",
                        "machine_id": "M-TEST-1",
                        "fault_code": "F-1",
                        "part_id": "TEST-1",
                        "machine_model": "Pump-1",
                        "quantity": 1,
                        "confirmed": True,
                    },
                )
                return result.data

        with patch(
            "mcp_server._request",
            return_value={"order_id": 718, "order_status": "PROTOTYPE_REQUEST", "created": True},
        ) as request:
            result = asyncio.run(invoke_tool())
        self.assertEqual(result["order_id"], 718)
        args, kwargs = request.call_args
        self.assertEqual(args[:2], ("/api/orders",))
        self.assertEqual(kwargs["method"], "POST")
        self.assertEqual(kwargs["payload"]["part_id"], "TEST-1")
        self.assertTrue(kwargs["payload"]["confirmed"])

    def test_unconfirmed_order_cancellation_does_not_call_api(self) -> None:
        with patch("mcp_server._request") as request:
            with self.assertRaisesRegex(ValueError, "Explicit confirmation is required"):
                mcp_server.create_spare_part_order(
                    request_id=str(uuid4()),
                    machine_id="M-TEST-1",
                    fault_code="F-1",
                    part_id="TEST-1",
                    machine_model="Pump-1",
                    quantity=1,
                    confirmed=False,
                )
        request.assert_not_called()

    def test_order_retrieval_tool_returns_saved_order_fields(self) -> None:
        order = {
            "order_id": 718,
            "machine_id": "M-TEST-1",
            "fault_code": "F-1",
            "part_id": "TEST-1",
            "quantity": 3,
            "order_status": "PROTOTYPE_REQUEST",
            "created_at": "2026-12-27T00:00:00Z",
        }

        async def invoke_tool():
            async with Client(mcp_server.mcp) as client:
                result = await client.call_tool("get_spare_part_order", {"order_id": 718})
                return result.data

        with patch("mcp_server._request", return_value=order) as request:
            result = asyncio.run(invoke_tool())
        self.assertEqual(result, order)
        request.assert_called_once_with("/api/orders/718")


if __name__ == "__main__":
    unittest.main()
