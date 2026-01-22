import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from mcp.server.fastmcp import FastMCP


DB_PATH = os.environ.get("MOCK_DB_PATH", "mock_db.json")

mcp = FastMCP("CRM-Server")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _load_db() -> Dict[str, Any]:
    if not os.path.exists(DB_PATH):
        return {}
    with open(DB_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_db(db: Dict[str, Any]) -> None:
    tmp_path = f"{DB_PATH}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(db, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp_path, DB_PATH)


def _ensure_schema(db: Dict[str, Any]) -> Dict[str, Any]:
    db.setdefault("orders", {})
    db.setdefault("customers", {})
    db.setdefault("products", {})
    db.setdefault("email_templates", {})
    db.setdefault("statistics", {})
    db.setdefault("crm_activity", [])
    return db


@mcp.tool()
def get_order(order_id: str) -> Dict[str, Any]:
    """Fetch a single order by id."""
    db = _ensure_schema(_load_db())
    order = db["orders"].get(order_id)
    if not order:
        return {"ok": False, "error": f"order_not_found: {order_id}"}
    return {"ok": True, "order_id": order_id, "order": order}


@mcp.tool()
def list_orders(status: Optional[str] = None, limit: int = 50) -> Dict[str, Any]:
    """List orders (optionally filtered by status)."""
    db = _ensure_schema(_load_db())
    items = []
    for oid, o in db["orders"].items():
        if status and o.get("status") != status:
            continue
        items.append({"order_id": oid, **o})

    items.sort(key=lambda x: x.get("created_at", ""), reverse=True)
    return {"ok": True, "count": len(items), "orders": items[: max(0, int(limit))]}


@mcp.tool()
def update_order_status(order_id: str, status: str, note: Optional[str] = None) -> Dict[str, Any]:
    """Update an order's status (persisted to mock_db.json)."""
    db = _ensure_schema(_load_db())
    if order_id not in db["orders"]:
        return {"ok": False, "error": f"order_not_found: {order_id}"}

    before = db["orders"][order_id].get("status")
    db["orders"][order_id]["status"] = status

    entry: Dict[str, Any] = {
        "ts": _utc_now_iso(),
        "type": "order_status_update",
        "order_id": order_id,
        "before": before,
        "after": status,
    }
    if note:
        entry["note"] = note

    db["crm_activity"].append(entry)

    _save_db(db)
    return {"ok": True, "order_id": order_id, "before": before, "after": status}


if __name__ == "__main__":
    mcp.run()
