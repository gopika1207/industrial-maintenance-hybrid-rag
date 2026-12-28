"""FastAPI inventory and prototype-order API backed by SQL Server."""

from __future__ import annotations

import os
import re
from datetime import datetime
from typing import Callable, Literal
from uuid import UUID

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from maintenance_workflows import stock_status

app = FastAPI(title="Industrial Maintenance Inventory API")


class SparePartOrderRequest(BaseModel):
    confirmed: Literal[True]
    request_id: UUID
    machine_id: str = Field(min_length=1, max_length=100)
    fault_code: str = Field(min_length=1, max_length=100)
    part_id: str = Field(min_length=1, max_length=100)
    machine_model: str = Field(min_length=1, max_length=100)
    quantity: int = Field(ge=1, le=1000)


class SparePartOrderResponse(BaseModel):
    order_id: int
    order_status: str
    created: bool


class SparePartOrderDetails(BaseModel):
    order_id: int
    machine_id: str
    fault_code: str
    part_id: str
    quantity: int
    order_status: str
    created_at: datetime


def _validate_order_request(request: SparePartOrderRequest) -> None:
    for name, value in (
        ("machine_id", request.machine_id),
        ("fault_code", request.fault_code),
        ("part_id", request.part_id),
    ):
        if not value.strip() or any(ord(character) < 32 for character in value):
            raise HTTPException(
                status_code=422,
                detail=f"{name} must be non-empty and contain no control characters.",
            )
    if not request.machine_model.strip() or any(
        ord(character) < 32 for character in request.machine_model
    ):
        raise HTTPException(status_code=422, detail="machine_model is required.")


class DatabaseUnavailableError(RuntimeError):
    """SQL Server could not be reached or does not meet the configured schema."""


def _connection_string() -> str:
    value = os.environ.get("SQL_SERVER_CONNECTION_STRING", "").strip()
    if not value:
        raise DatabaseUnavailableError("Set SQL_SERVER_CONNECTION_STRING before starting the API.")
    return value


def _parts_table() -> str:
    value = os.environ.get("SQL_PARTS_TABLE", "").strip()
    if not value:
        raise DatabaseUnavailableError(
            "Set SQL_PARTS_TABLE to the verified schema-qualified spare-parts table."
        )
    parts = value.split(".")
    if len(parts) not in (1, 2) or any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", p) for p in parts):
        raise DatabaseUnavailableError("SQL_PARTS_TABLE must be a safe SQL table identifier.")
    return ".".join(f"[{part}]" for part in parts)


def _orders_table() -> str:
    value = os.environ.get("SQL_ORDERS_TABLE", "dbo.SparePartOrders").strip()
    parts = value.split(".")
    if len(parts) not in (1, 2) or any(
        not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", part) for part in parts
    ):
        raise DatabaseUnavailableError("SQL_ORDERS_TABLE must be a safe SQL table identifier.")
    return ".".join(f"[{part}]" for part in parts)


def open_connection():
    try:
        import pyodbc
    except ImportError as exc:
        raise DatabaseUnavailableError("Install the pyodbc package and SQL Server ODBC driver.") from exc
    try:
        return pyodbc.connect(_connection_string(), timeout=8)
    except pyodbc.Error as exc:
        raise DatabaseUnavailableError("Could not connect to the configured SQL Server.") from exc


def _normalize_column(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.casefold())


def _rows_as_parts(cursor) -> list[dict]:
    names = [column[0] for column in cursor.description]
    aliases = {
        "partid": "part_id",
        "partname": "part_name",
        "compatiblemodel": "compatible_model",
        "stockqty": "stock_qty",
        "reorderlevel": "reorder_level",
        "warehouse": "warehouse",
        "rack": "rack",
        "unit": "unit",
    }
    result = []
    for row in cursor.fetchall():
        part = {
            aliases.get(_normalize_column(name), name): value
            for name, value in zip(names, row)
        }
        required = ("part_id", "part_name", "compatible_model", "stock_qty", "warehouse")
        if any(column not in part for column in required):
            raise DatabaseUnavailableError(
                "The configured SQL parts table must expose part_id, part_name, "
                "compatible_model, stock_qty, and warehouse columns."
            )
        part["stock_status"] = stock_status(part)
        result.append(part)
    return result


def _read_parts(connection, lock: bool = False) -> list[dict]:
    table = _parts_table()
    hint = " WITH (UPDLOCK, HOLDLOCK)" if lock else ""
    cursor = connection.cursor()
    cursor.execute(f"SELECT * FROM {table}{hint}")
    return _rows_as_parts(cursor)


def get_live_parts(connection_factory: Callable = open_connection) -> list[dict]:
    connection = connection_factory()
    try:
        return _read_parts(connection)
    except DatabaseUnavailableError:
        raise
    except Exception as exc:
        raise DatabaseUnavailableError("Could not read the configured SQL parts table.") from exc
    finally:
        connection.close()


def persist_spare_part_order(
    request: SparePartOrderRequest, connection_factory: Callable = open_connection
) -> SparePartOrderResponse:
    _validate_order_request(request)
    orders_table = _orders_table()
    connection = connection_factory()
    try:
        cursor = connection.cursor()
        cursor.execute(
            f"SELECT OrderID, MachineID, FaultCode, PartID, Quantity, OrderStatus "
            f"FROM {orders_table} WITH (UPDLOCK, HOLDLOCK) WHERE RequestId = ?",
            str(request.request_id),
        )
        existing = cursor.fetchone()
        if existing:
            same_request = (
                str(existing[1]) == request.machine_id
                and str(existing[2]) == request.fault_code
                and str(existing[3]) == request.part_id
                and int(existing[4]) == request.quantity
            )
            if not same_request:
                raise HTTPException(
                    status_code=409,
                    detail="This request ID was already used for different order details.",
                )
            connection.commit()
            return SparePartOrderResponse(
                order_id=int(existing[0]), order_status=str(existing[5]), created=False
            )

        matching_parts = [
            item
            for item in _read_parts(connection, lock=True)
            if str(item["part_id"]).strip().casefold() == request.part_id.casefold()
        ]
        if len(matching_parts) > 1:
            raise DatabaseUnavailableError("The live inventory contains duplicate part IDs.")
        part = matching_parts[0] if matching_parts else None
        if part is None:
            raise HTTPException(status_code=404, detail="The part ID was not found in live inventory.")
        if str(part["compatible_model"]).strip().casefold() != request.machine_model.casefold():
            raise HTTPException(status_code=409, detail="The part is not verified for this machine model.")
        try:
            stock = int(part["stock_qty"])
        except (TypeError, ValueError) as exc:
            raise DatabaseUnavailableError("The live inventory stock quantity is invalid.") from exc
        if stock >= request.quantity:
            raise HTTPException(
                status_code=409,
                detail="Live inventory has sufficient stock for the requested quantity.",
            )

        cursor.execute(
            f"INSERT INTO {orders_table} "
            "(MachineID, FaultCode, PartID, Quantity, OrderStatus, RequestId) "
            "OUTPUT INSERTED.OrderID "
            "VALUES (?, ?, ?, ?, N'PROTOTYPE_REQUEST', ?)",
            request.machine_id,
            request.fault_code,
            request.part_id,
            request.quantity,
            str(request.request_id),
        )
        saved = cursor.fetchone()
        if not saved or saved[0] is None:
            raise DatabaseUnavailableError("SQL Server did not return the saved order ID.")
        connection.commit()
        return SparePartOrderResponse(
            order_id=int(saved[0]), order_status="PROTOTYPE_REQUEST", created=True
        )
    except HTTPException:
        raise
    except DatabaseUnavailableError:
        raise
    except Exception as exc:
        raise DatabaseUnavailableError("SQL Server could not save the spare-part order.") from exc
    finally:
        connection.close()


def get_spare_part_order(
    order_id: int, connection_factory: Callable = open_connection
) -> SparePartOrderDetails | None:
    if order_id < 1:
        raise HTTPException(status_code=422, detail="order_id must be positive.")
    orders_table = _orders_table()
    connection = connection_factory()
    try:
        cursor = connection.cursor()
        cursor.execute(
            f"SELECT OrderID, MachineID, FaultCode, PartID, Quantity, OrderStatus, CreatedAt "
            f"FROM {orders_table} WHERE OrderID = ?",
            order_id,
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return SparePartOrderDetails(
            order_id=int(row[0]),
            machine_id=str(row[1]),
            fault_code=str(row[2]),
            part_id=str(row[3]),
            quantity=int(row[4]),
            order_status=str(row[5]),
            created_at=row[6],
        )
    except DatabaseUnavailableError:
        raise
    except Exception as exc:
        raise DatabaseUnavailableError("SQL Server could not read the spare-part order.") from exc
    finally:
        connection.close()


@app.get("/api/parts")
def list_parts() -> list[dict]:
    try:
        return get_live_parts()
    except DatabaseUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/orders", response_model=SparePartOrderResponse)
def create_order(request: SparePartOrderRequest) -> SparePartOrderResponse:
    """Save an internal prototype request; this endpoint does not contact suppliers."""
    try:
        return persist_spare_part_order(request)
    except DatabaseUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/orders/{order_id}", response_model=SparePartOrderDetails)
def read_order(order_id: int) -> SparePartOrderDetails:
    """Read a saved internal prototype request by its database-generated ID."""
    if order_id < 1:
        raise HTTPException(status_code=422, detail="order_id must be positive.")
    try:
        order = get_spare_part_order(order_id)
    except DatabaseUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if order is None:
        raise HTTPException(status_code=404, detail="The order ID was not found.")
    return order
