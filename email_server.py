import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional

# Use FastMCP instead of Server for the decorator support
from mcp.server.fastmcp import FastMCP

# Initialize FastMCP
mcp = FastMCP("Email-Server")

EMAIL_LOG_PATH = os.environ.get("SIMULATED_EMAILS_PATH", "simulated_emails.txt")

def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")

@mcp.tool()
def send_email(to: str, subject: str, body: str, cc: Optional[str] = None) -> Dict[str, Any]:
    """Simulate sending an email by appending a JSON line to simulated_emails.txt."""
    entry: Dict[str, Any] = {
        "ts": _utc_now_iso(),
        "to": to,
        "subject": subject,
        "body": body,
    }
    if cc:
        entry["cc"] = cc

    os.makedirs(os.path.dirname(EMAIL_LOG_PATH) or ".", exist_ok=True)
    with open(EMAIL_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    return {"ok": True, "logged_to": EMAIL_LOG_PATH}

if __name__ == "__main__":
    # FastMCP uses .run() to start the stdio server automatically
    mcp.run()