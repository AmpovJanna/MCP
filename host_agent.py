import asyncio
import json
import os
import re
import sys
from typing import Any, Dict, List

from dotenv import load_dotenv
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.types import Tool


def _configure_utf8_stdout() -> None:
    """Best-effort UTF-8 console output on Windows.

    Avoids UnicodeEncodeError when the active console encoding can't represent
    non-ASCII characters (e.g. Cyrillic on cp1252).

    Keep behavior the same: only changes how text is encoded when printed.
    """

    # Python 3.7+ on Windows can reconfigure the underlying text wrappers.
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is None:
            continue

        # If the stream is already UTF-8 (or doesn't expose reconfigure), do nothing.
        reconfigure = getattr(stream, "reconfigure", None)
        if not callable(reconfigure):
            continue

        try:
            # Use 'replace' to guarantee printing never crashes even if a downstream
            # console/pipe can't render some characters.
            reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            # Best-effort only; fall back to whatever the environment provides.
            pass

# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def _tool_to_openai_definition(tool: Tool) -> Dict[str, Any]:
    """Convert MCP tool definition to OpenAI function schema."""
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": tool.inputSchema or {"type": "object", "properties": {}},
        },
    }

async def _call_tool(session: ClientSession, name: str, arguments: Dict[str, Any]) -> str:
    """Invoke an MCP tool and normalize the response for the LLM."""
    result = await session.call_tool(name, arguments)
    blocks = getattr(result, "content", None)
    if not blocks:
        return json.dumps({"ok": True})

    out: List[Any] = []
    for b in blocks:
        if hasattr(b, "text"):
            out.append(b.text)
        else:
            out.append(b.model_dump() if hasattr(b, "model_dump") else str(b))

    if len(out) == 1 and isinstance(out[0], str):
        return out[0]
    return json.dumps(out, ensure_ascii=False)

def _first_text_block(result: Any) -> str:
    """Extract raw text from an MCP result content block."""
    blocks = getattr(result, "content", None)
    if not blocks:
        return "{}"
    b0 = blocks[0]
    return b0.text if hasattr(b0, "text") else json.dumps(b0.model_dump() if hasattr(b0, "model_dump") else str(b0))

# ---------------------------------------------------------
# INTENT PARSING (For Fallback Mode)
# ---------------------------------------------------------

_ORDER_ID_RE = re.compile(r"\b[A-Z]{2,}-\d+\b")

def _extract_order_id(text: str) -> str | None:
    m = _ORDER_ID_RE.search(text.upper())
    return m.group(0) if m else None

def _classify_intent(text: str) -> str:
    t = text.lower()
    if any(k in t for k in ["status", "shipped", "where is", "track"]):
        return "status"
    if any(k in t for k in ["ship", "process", "update", "mark"]):
        return "update"
    return "unknown"

def _infer_new_status(text: str) -> str:
    t = text.lower()
    if "ship" in t: return "shipped"
    if "deliver" in t: return "delivered"
    return "Processed"

# ---------------------------------------------------------
# EXECUTION MODES
# ---------------------------------------------------------

async def _deterministic_fallback(crm_session: ClientSession, email_session: ClientSession, user_question: str) -> None:
    """No-LLM fallback: Manually chains tools based on keywords."""
    question = (user_question or "").strip()
    order_id = _extract_order_id(question) or "XYZ-789"
    intent = _classify_intent(question)
    
    print(f"\n[Fallback] Intent: {intent} | Order: {order_id}")

    if intent == "status":
        res = await crm_session.call_tool("get_order", {"order_id": order_id})
        print(f"[Host] CRM Output: {_first_text_block(res)}")
        return

    if intent == "update":
        new_status = _infer_new_status(question)
        # 1. Update Status
        await crm_session.call_tool("update_order_status", {"order_id": order_id, "status": new_status})
        
        # 2. Get Order to find Customer ID
        res = await crm_session.call_tool("get_order", {"order_id": order_id})
        order_json = _first_text_block(res)
        
        try:
            data = json.loads(order_json)
            # Your server returns {"ok": True, "order": {"customer_id": "..."}}
            order_data = data.get("order", {})
            customer_id = order_data.get("customer_id")
            
            if customer_id:
                # 3. Get Email for Customer
                email_res = await crm_session.call_tool("get_email", {"customer_id": customer_id})
                customer_email = _first_text_block(email_res)
                
                # 4. Send Email
                await email_session.call_tool("send_email", {
                    "to": customer_email,
                    "subject": f"Update: Order {order_id}",
                    "body": f"Your order is now {new_status}."
                })
                print(f"[Host] Status updated and email sent to {customer_email}")
            else:
                print("[Host] Status updated, but no customer_id found for notification.")
        except Exception as e:
            print(f"[Host] Error during manual chain: {e}")
        return

    print("[Host] Could not determine intent. Try 'status of XYZ-789' or 'ship XYZ-789'.")

async def _run_openai_loop(crm_session: ClientSession, email_session: ClientSession, user_question: str) -> None:
    """Autonomous loop: LLM decides which tools to call across both servers."""
    from openai import OpenAI

    base_url = os.environ.get("OPENAI_BASE_URL")
    client = OpenAI(base_url=base_url) if base_url else OpenAI()

    # Discover Tools
    crm_tools = (await crm_session.list_tools()).tools
    email_tools = (await email_session.list_tools()).tools
    all_openai_tools = [_tool_to_openai_definition(t) for t in (crm_tools + email_tools)]

    # Map tool names to the correct session
    tool_map = {}
    for t in crm_tools: tool_map[t.name] = crm_session
    for t in email_tools: tool_map[t.name] = email_session

    messages = [
        {"role": "system", "content": "You are an operations agent. Use CRM-Server for data and Email-Server for notifications. You must fetch order details to find customer IDs before getting emails."},
        {"role": "user", "content": user_question},
    ]

    print("\n[Agent] Starting autonomous reasoning loop...")

    while True:
        resp = client.chat.completions.create(
            model=os.environ.get("OPENAI_MODEL", "gpt-4o"),
            messages=messages,
            tools=all_openai_tools,
        )

        msg = resp.choices[0].message
        messages.append(msg)

        if not msg.tool_calls:
            print(f"\n[Agent Response]: {msg.content}")
            break

        for tc in msg.tool_calls:
            name = tc.function.name
            args = json.loads(tc.function.arguments)
            session = tool_map.get(name)

            if session:
                print(f"[Action] Calling {name} on {session._read_stream}...")
                result = await _call_tool(session, name, args)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
            else:
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": "Error: Tool not found."})

# ---------------------------------------------------------
# MAIN ENTRYPOINT
# ---------------------------------------------------------

async def main() -> None:
    _configure_utf8_stdout()
    load_dotenv()

    # Prompt user for input
    try:
        user_input = input("\nEnter request (e.g., 'ship order XYZ-789') or press Enter for default: ")
    except EOFError:
        user_input = ""
    
    question = user_input.strip() or "is order XYZ-789 shipped?"

    # Setup Server Parameters (Stdio)
    # Ensure these .py files exist in the same directory!
    crm_params = StdioServerParameters(command=sys.executable, args=["crm_server.py"], env=os.environ.copy())
    email_params = StdioServerParameters(command=sys.executable, args=["email_server.py"], env=os.environ.copy())

    # Launch Servers and create Sessions
    async with stdio_client(crm_params) as (crm_r, crm_w), \
               stdio_client(email_params) as (email_read, email_write):
        
        async with ClientSession(crm_r, crm_w) as crm_session, \
                   ClientSession(email_read, email_write) as email_session:
            
            await crm_session.initialize()
            await email_session.initialize()

            # Execute based on API Key availability
            if not os.environ.get("OPENAI_API_KEY"):
                print("--- RUNNING IN DETERMINISTIC FALLBACK MODE (No API Key) ---")
                await _deterministic_fallback(crm_session, email_session, question)
            else:
                print("--- RUNNING IN AUTONOMOUS AGENT MODE ---")
                await _run_openai_loop(crm_session, email_session, question)

if __name__ == "__main__":
    asyncio.run(main())