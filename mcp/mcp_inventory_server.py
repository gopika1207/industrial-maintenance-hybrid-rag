
import json
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
from fastmcp import FastMCP

mcp = FastMCP("Industrial Maintenance Inventory")

API_URL = "http://127.0.0.1:8001/api/parts"


@mcp.tool()
def find_spare_parts(
    machine_model: str,
    keyword: str = ""
) -> dict:
    """Search live compatible spare-parts inventory."""

    # Get live data through FastAPI
    try:
        with urlopen(API_URL, timeout=10) as response:
            payload = json.load(response)
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Unable to retrieve live inventory: {exc}") from exc

    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict):
        records = next(
            (
                payload[key]
                for key in ("parts", "data", "items", "results")
                if isinstance(payload.get(key), list)
            ),
            None
        )
        if records is None:
            raise ValueError("Unexpected inventory API format")
    else:
        raise ValueError("Invalid inventory response")

    matches = []

    for part in records:
        if not isinstance(part, dict):
            continue

        compatible_model = str(part.get("compatible_model") or "").strip()
        if not compatible_model or compatible_model.upper() != machine_model.strip().upper():
            continue

        search_text = " ".join(
            str(part.get(field) or "")
            for field in ("part_name", "part_id")
        ).lower()
        if keyword.strip() and keyword.strip().lower() not in search_text:
            continue

        try:
            stock = int(part.get("stock_qty") or 0)
        except (TypeError, ValueError):
            stock = 0
        try:
            reorder = int(part.get("reorder_level") or 0)
        except (TypeError, ValueError):
            reorder = 0

        status = (
            "OUT_OF_STOCK" if stock <= 0
            else "REORDER_REQUIRED" if stock <= reorder
            else "AVAILABLE"
        )

        matches.append({
            **part,
            "stock_status": status
        })

    return {
        "machine_model": machine_model,
        "matches_found": len(matches),
        "parts": matches,
        "source": "Live SQL Server via FastAPI"
    }


if __name__ == "__main__":
    mcp.run(
        transport="http",
        host="127.0.0.1",
        port=8002
    )
