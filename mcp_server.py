"""FastMCP tools that proxy inventory and prototype orders through FastAPI."""

from __future__ import annotations

import json
import os
from urllib import request as urlrequest

from fastmcp import FastMCP

from maintenance_workflows import stock_status

mcp = FastMCP("industrial-maintenance-inventory")
API_BASE_URL = os.environ.get("INVENTORY_API_URL", "http://127.0.0.1:8001").rstrip("/")


def _request(path: str, method: str = "GET", payload: dict | None = None) -> dict | list:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urlrequest.Request(
        f"{API_BASE_URL}{path}",
        data=body,
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method=method,
    )
    with urlrequest.urlopen(req, timeout=10) as response:
        return json.load(response)


@mcp.tool
def find_spare_parts(machine_model: str, keyword: str = "") -> dict:
    """Return live parts matching a model and keyword from FastAPI/SQL Server."""
    model = machine_model.strip()
    if not model:
        raise ValueError("machine_model is required.")
    payload = _request("/api/parts")
    if not isinstance(payload, list) or any(not isinstance(item, dict) for item in payload):
        raise ValueError("FastAPI /api/parts returned an invalid response.")
    term = keyword.strip().casefold()
    parts = []
    for part in payload:
        if str(part.get("compatible_model", "")).strip().casefold() != model.casefold():
            continue
        if term and term not in str(part.get("part_name", "")).casefold():
            continue
        parts.append({**part, "stock_status": stock_status(part)})
    return {"machine_model": model, "matches_found": len(parts), "parts": parts}


@mcp.tool
def create_spare_part_order(
    request_id: str,
    machine_id: str,
    fault_code: str,
    part_id: str,
    machine_model: str,
    quantity: int,
    confirmed: bool,
) -> dict:
    """Create an explicitly confirmed internal prototype request via FastAPI."""
    if not confirmed:
        raise ValueError("Explicit confirmation is required before creating an order.")
    payload = _request(
        "/api/orders",
        method="POST",
        payload={
            "confirmed": confirmed,
            "request_id": request_id,
            "machine_id": machine_id,
            "fault_code": fault_code,
            "part_id": part_id,
            "machine_model": machine_model,
            "quantity": quantity,
        },
    )
    if not isinstance(payload, dict) or not isinstance(payload.get("order_id"), int):
        raise ValueError("FastAPI /api/orders did not return a saved Order ID.")
    return payload


@mcp.tool
def get_spare_part_order(order_id: int) -> dict:
    """Read an existing prototype request by its database-generated Order ID."""
    if order_id < 1:
        raise ValueError("order_id must be positive.")
    payload = _request(f"/api/orders/{order_id}")
    required = (
        "order_id",
        "machine_id",
        "fault_code",
        "part_id",
        "quantity",
        "order_status",
        "created_at",
    )
    if not isinstance(payload, dict) or any(key not in payload for key in required):
        raise ValueError("FastAPI /api/orders/{order_id} returned an invalid response.")
    return payload


if __name__ == "__main__":
    mcp.run(transport="http", host="127.0.0.1", port=8002)
