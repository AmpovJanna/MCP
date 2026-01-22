import html
import subprocess
import sys
import os
import re
from flask import Flask, request, session

app = Flask(__name__)

# Required for Flask session cookies. Uses env var if present; otherwise a dev fallback.
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-key-change-me")


def _is_in_scope(question: str) -> bool:
    """UI-side scope guard.

    Allow only CRM/email-operation style requests.
    This is intentionally conservative to prevent general-chat questions.
    """

    q = (question or "").strip().lower()
    if not q:
        return True

    allowed_keywords = [
        # order / crm
        "order",
        "customer",
        "crm",
        "status",
        "shipped",
        "ship",
        "deliver",
        "delivered",
        "track",
        "update",
        "mark",
        "invoice",
        # email ops
        "email",
        "send",
        "notify",
        "notification",
    ]

    # Strong allow: order id pattern like ABC-123
    if re.search(r"\b[A-Z]{2,}-\d+\b", question.upper()):
        return True

    return any(k in q for k in allowed_keywords)


def _extract_agent_response(output: str) -> str:
    """Extract ONLY the agent's response (final-facing text), excluding tool/debug chatter.

    UI-only parsing; does not modify the agent behavior.

    Heuristics (priority order):
    1) A block that begins with '[Agent Response]:' and includes subsequent lines
       until the next bracketed section/log marker.
    2) 'Final/Answer/Result/Response/Output:' markers (single-line)
    3) Last non-debug line
    """

    if not output or not output.strip():
        return ""

    lines = output.split("\n")

    # 1) Strong signal: explicit marker, capture as a multi-line block.
    # Some agent responses intentionally include multi-line JSON (pretty-printed).
    blocks: list[str] = []
    i = 0
    while i < len(lines):
        raw = lines[i]
        s = raw.strip()
        if s.lower().startswith("[agent response]:"):
            # Capture inline remainder after the marker (may be empty)
            first = s.split(":", 1)[1].lstrip()
            collected: list[str] = [first] if first else []

            # Capture subsequent lines that are part of the response block.
            j = i + 1
            while j < len(lines):
                nxt = lines[j]
                nxt_stripped = nxt.strip()
                if not nxt_stripped:
                    collected.append("")
                    j += 1
                    continue

                # Stop when we hit a new bracketed section/log marker.
                if re.match(r"^\[[^\]]+\]", nxt_stripped):
                    break
                if nxt_stripped.startswith("---"):
                    break
                if re.match(r"^\d{2}/\d{2}/\d{2}", nxt_stripped):
                    break

                collected.append(nxt.rstrip("\r"))
                j += 1

            block = "\n".join(collected).strip("\n")
            if block.strip():
                blocks.append(block)
            i = j
            continue
        i += 1

    if blocks:
        # If multiple [Agent Response] blocks exist, join them.
        return "\n\n".join([b for b in blocks if b.strip()])

    # 2) Secondary markers
    marker_prefixes = ("final:", "answer:", "result:", "response:", "output:")
    for raw in lines:
        s = raw.strip()
        lower = s.lower()
        for p in marker_prefixes:
            if lower.startswith(p):
                return s.split(":", 1)[1].strip()

    # 3) Last resort: last non-debug line
    skip_patterns = [
        r"^\[\d{2}/\d{2}/\d{2}",  # timestamped logs
        r"^\[agent\]",  # agent loop chatter
        r"^\[action\]",  # tool calls
        r"^\[web_ui\]",  # UI errors
        r"^enter request",
        r"^---",
        r"^info\b",
        r"^debug\b",
        r"^warning\b",
        r"^error\b",
        r"^traceback",
        r"^file\s",
        r"^exception\b",
        r"^\s*\+",
        r"^\s*\|",
        r"^calltoolrequest\b",
        r"^listtoolsrequest\b",
    ]

    for raw in reversed(lines):
        s = raw.strip()
        if not s:
            continue
        if any(re.match(p, s, flags=re.IGNORECASE) for p in skip_patterns):
            continue
        return s

    return ""


def _detect_email_log_path(output: str) -> str | None:
    """If the run likely sent an email, return the log path.

    The Email MCP tool returns JSON like: {"ok": true, "logged_to": "simulated_emails.txt"}
    That JSON is included in tool results and may appear in raw output.
    """

    if not output:
        return None

    # Prefer explicit logged_to capture
    m = re.search(r'"logged_to"\s*:\s*"([^"]+)"', output)
    if m:
        return m.group(1)

    # Fallback heuristic if mention appears
    if "simulated_emails.txt" in output:
        return "simulated_emails.txt"

    return None


def _run_host_agent(question: str, timeout_s: int = 60) -> str:
    """Run host_agent.py, feeding the question via stdin and capturing output as UTF-8."""

    # Prepare the input text for the host_agent's prompt
    stdin_text = (question or "").strip()
    if not stdin_text:
        stdin_text = "\n"  # Triggers default demo in host_agent.py
    else:
        stdin_text = stdin_text + "\n"

    # Configure environment for UTF-8 support on Windows
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    try:
        # Run the host_agent as a subprocess
        completed = subprocess.run(
            [sys.executable, "host_agent.py"],
            input=stdin_text,
            text=True,
            capture_output=True,
            timeout=timeout_s,
            encoding="utf-8",  # CRITICAL: Forces UTF-8 decoding of agent output
            errors="replace",  # Safety: replaces unmappable bytes with '?'
            env=env,
        )

        # Combine stdout and stderr for the UI display
        out = (completed.stdout or "") + (completed.stderr or "")

        if not out.strip():
            out = (
                f"[web_ui] host_agent.py returned exit code {completed.returncode} with no output."
            )
        return out

    except subprocess.TimeoutExpired as e:
        partial = (e.stdout or "") + (e.stderr or "")
        msg = f"[web_ui] Timeout after {timeout_s}s."
        if partial.strip():
            msg += "\n\n--- Partial output ---\n" + partial
        return msg
    except FileNotFoundError:
        return "[web_ui] Error: host_agent.py not found in the current directory."
    except Exception as e:
        return f"[web_ui] Unexpected error: {str(e)}"


@app.route("/", methods=["GET", "POST"])
def index():
    # Clear the conversation only on a fresh GET load
    if request.method == "GET":
        session.pop("chat", None)

    chat = session.get("chat", [])

    if request.method == "POST":
        question = request.form.get("question", "")

        # Append user message
        user_text = (question or "").strip()
        if user_text:
            chat.append({"role": "user", "text": user_text})

        if not _is_in_scope(user_text):
            chat.append(
                {
                    "role": "agent",
                    "text": "I can only help with CRM operations (orders/customers/status updates) and sending email notifications for those operations.",
                    "raw": "",
                }
            )
            session["chat"] = chat
        else:
            # Run agent
            output = _run_host_agent(question)
            agent_text = (_extract_agent_response(output) or "").strip()

            # If we likely sent an email, add a user-facing confirmation + log location
            email_log_path = _detect_email_log_path(output)
            if email_log_path:
                agent_text = (
                    (agent_text + "\n\n" if agent_text else "")
                    + "Email notification sent.\n"
                    + f"Email saved to: {email_log_path}"
                )

            # Append agent message (even if empty, show a fallback)
            if not agent_text:
                agent_text = "(No agent response detected. Enable Debug to view raw logs.)"

            chat.append({"role": "agent", "text": agent_text, "raw": output})
            session["chat"] = chat

    # Debug toggle via query string (?debug=1)
    debug_enabled = request.args.get("debug", "0") == "1"

    # Render chat bubbles
    chat_html_parts: list[str] = []
    for msg in chat:
        role = msg.get("role", "")
        text = html.escape(msg.get("text", "") or "")
        if role == "user":
            chat_html_parts.append(
                f'<div class="chat-bubble user"><div class="chat-meta user">You</div>{text}</div>'
            )
        else:
            chat_html_parts.append(
                f'<div class="chat-bubble agent"><div class="chat-meta agent">Agent</div>{text}</div>'
            )
            if debug_enabled:
                raw = html.escape(msg.get("raw", "") or "")
                if raw:
                    chat_html_parts.append(
                        '<details class="debug-details">'
                        '<summary>Debug: raw agent logs</summary>'
                        f'<pre class="debug-raw">{raw}</pre>'
                        "</details>"
                    )

    chat_html = "\n".join(chat_html_parts)
    if not chat_html:
        chat_html = '<div class="empty-state">Ask a question to see the agent\'s final response here.</div>'

    debug_query = "?debug=1" if debug_enabled else ""
    debug_toggle_label = "Debug: ON" if debug_enabled else "Debug: OFF"
    debug_toggle_href = "/" + ("?debug=0" if debug_enabled else "?debug=1")

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>CRM Host Agent UI</title>

  <!-- Bootstrap 5 CSS -->
  <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet" />

  <!-- Google Fonts -->
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Fira+Code:wght@400;500&family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet" />

  <style>
    :root {{
      --bg-primary: #121212;
      --bg-secondary: #1e1e1e;
      --bg-tertiary: #2d2d2d;
      --accent-blue: #007bff;
      --accent-cyan: #0dcaf0;
      --text-primary: #e0e0e0;
      --text-secondary: #a0a0a0;
      --border-color: #3d3d3d;
    }}

    body {{
      font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
      background-color: var(--bg-primary);
      color: var(--text-primary);
      min-height: 100vh;
    }}

    /* Navbar */
    .navbar {{
      background-color: var(--bg-secondary);
      border-bottom: 1px solid var(--border-color);
      padding: 0.75rem 1.5rem;
    }}

    .navbar-brand {{
      font-weight: 700;
      color: var(--text-primary) !important;
      font-size: 1.25rem;
    }}

    .navbar-brand span {{
      color: var(--accent-cyan);
    }}

    /* Live Indicator */
    .live-indicator {{
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 6px 14px;
      background: rgba(13, 202, 240, 0.1);
      border: 1px solid rgba(13, 202, 240, 0.3);
      border-radius: 20px;
      font-size: 0.85rem;
      font-weight: 600;
      color: var(--accent-cyan);
    }}

    .live-dot {{
      width: 8px;
      height: 8px;
      background-color: var(--accent-cyan);
      border-radius: 50%;
      animation: pulse 2s infinite;
    }}

    @keyframes pulse {{
      0%, 100% {{ opacity: 1; transform: scale(1); }}
      50% {{ opacity: 0.5; transform: scale(1.2); }}
    }}

    /* Status badges */
    .status-badge {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 6px 12px;
      background: rgba(25, 135, 84, 0.1);
      border: 1px solid rgba(25, 135, 84, 0.3);
      border-radius: 6px;
      font-size: 0.8rem;
      font-weight: 600;
      color: #198754;
    }}

    .status-badge .status-dot {{
      width: 6px;
      height: 6px;
      background-color: #198754;
      border-radius: 50%;
    }}

    /* Cards */
    .card {{
      background-color: var(--bg-secondary);
      border: 1px solid var(--border-color);
      border-radius: 12px;
    }}

    .card-header {{
      background-color: var(--bg-tertiary);
      border-bottom: 1px solid var(--border-color);
      border-radius: 12px 12px 0 0 !important;
      padding: 1rem 1.25rem;
      font-weight: 600;
      color: var(--text-primary);
    }}

    /* Input */
    .form-control {{
      background-color: var(--bg-tertiary);
      border: 1px solid var(--border-color);
      color: var(--text-primary);
      padding: 14px 18px;
      font-size: 1rem;
      border-radius: 10px;
    }}

    .form-control:focus {{
      background-color: var(--bg-tertiary);
      border-color: var(--accent-blue);
      color: var(--text-primary);
      box-shadow: 0 0 0 3px rgba(0, 123, 255, 0.15);
    }}

    .form-control::placeholder {{
      color: var(--text-secondary);
    }}

    .hint {{
      color: var(--text-secondary);
      font-size: 0.85rem;
      margin-top: 0.5rem;
    }}

    /* Buttons */
    .btn-primary {{
      background: linear-gradient(135deg, var(--accent-blue), #0056b3);
      border: none;
      padding: 12px 28px;
      font-weight: 700;
      border-radius: 10px;
    }}

    .btn-outline-secondary {{
      border-color: var(--border-color);
      color: var(--text-secondary);
      padding: 12px 20px;
      font-weight: 600;
      border-radius: 10px;
      background-color: transparent;
    }}

    .btn-outline-secondary:hover {{
      background-color: var(--bg-tertiary);
      border-color: var(--text-secondary);
      color: var(--text-primary);
    }}

    /* Chat */
    .chat-container {{
      min-height: 360px;
      max-height: 600px;
      overflow-y: auto;
      padding: 20px;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }}

    .chat-container::-webkit-scrollbar {{ width: 6px; }}
    .chat-container::-webkit-scrollbar-thumb {{ background: var(--border-color); border-radius: 3px; }}

    .chat-bubble {{
      max-width: 85%;
      padding: 16px 20px;
      border-radius: 18px;
      line-height: 1.6;
      animation: fadeIn 0.25s ease-out;
      white-space: pre-wrap;
      word-wrap: break-word;
    }}

    @keyframes fadeIn {{
      from {{ opacity: 0; transform: translateY(10px); }}
      to {{ opacity: 1; transform: translateY(0); }}
    }}

    .chat-bubble.user {{
      align-self: flex-end;
      background: linear-gradient(135deg, var(--accent-blue), #0056b3);
      color: #fff;
      border-bottom-right-radius: 6px;
    }}

    .chat-bubble.agent {{
      align-self: flex-start;
      background: var(--bg-tertiary);
      color: var(--text-primary);
      border: 1px solid var(--border-color);
      border-bottom-left-radius: 6px;
    }}

    .chat-meta {{
      font-size: 0.75rem;
      font-weight: 700;
      opacity: 0.85;
      margin-bottom: 6px;
    }}

    .chat-meta.user {{ color: rgba(255,255,255,0.85); }}
    .chat-meta.agent {{ color: var(--accent-cyan); }}

    .empty-state {{
      text-align: center;
      padding: 70px 20px;
      color: var(--text-secondary);
    }}

    /* Post-load typing indicator (normal POST can't stream, so this is a UX cue) */
    .typing-row {{
      max-width: 85%;
      align-self: flex-start;
      display: none;
      gap: 10px;
      padding: 12px 16px;
      border-radius: 18px;
      border-bottom-left-radius: 6px;
      background: rgba(13, 202, 240, 0.06);
      border: 1px solid rgba(13, 202, 240, 0.25);
    }}

    .typing-dots {{
      display: inline-flex;
      gap: 6px;
      align-items: center;
    }}

    .typing-dot {{
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--accent-cyan);
      opacity: 0.4;
      animation: typing 1.2s infinite ease-in-out;
    }}

    .typing-dot:nth-child(2) {{ animation-delay: 0.15s; }}
    .typing-dot:nth-child(3) {{ animation-delay: 0.3s; }}

    @keyframes typing {{
      0%, 60%, 100% {{ transform: translateY(0); opacity: 0.35; }}
      30% {{ transform: translateY(-6px); opacity: 1; }}
    }}

    /* Debug (collapsed by default) */
    .debug-details {{
      margin-left: 0;
      margin-right: auto;
      max-width: 85%;
      padding: 8px 12px;
      border: 1px dashed rgba(13, 202, 240, 0.35);
      border-radius: 10px;
      background: rgba(13, 202, 240, 0.05);
    }}

    .debug-details summary {{
      cursor: pointer;
      color: var(--accent-cyan);
      font-weight: 600;
      font-size: 0.85rem;
    }}

    .debug-raw {{
      margin-top: 10px;
      padding: 12px;
      background: #0d0d0d;
      border-radius: 10px;
      border: 1px solid var(--border-color);
      color: #d4d4d4;
      font-family: 'Fira Code', 'Consolas', monospace;
      font-size: 0.85rem;
      white-space: pre-wrap;
    }}
  </style>
</head>
<body>
  <nav class="navbar navbar-expand-lg">
    <div class="container-fluid">
      <a class="navbar-brand" href="/"><span>CRM</span> Host Agent</a>
      <div class="d-flex align-items-center gap-3">
        <div class="status-badge"><span class="status-dot"></span>CRM Server</div>
        <div class="status-badge"><span class="status-dot"></span>Email Server</div>
        <div class="live-indicator"><span class="live-dot"></span>Live</div>
      </div>
    </div>
  </nav>

  <div class="container py-4">
    <div class="row justify-content-center">
      <div class="col-lg-10">

        <div class="card mb-4">
          <div class="card-header d-flex justify-content-between align-items-center">
            <span>Agent Command</span>
            <a class="btn btn-sm btn-outline-secondary" href="{debug_toggle_href}">{debug_toggle_label}</a>
          </div>
          <div class="card-body">
            <form method="post" id="agentForm" action="/{debug_query}">
              <div class="mb-3">
                <label for="question" class="form-label">What should the agent do?</label>
                <input id="question" name="question" type="text" class="form-control" placeholder="e.g., is order ABC-123 shipped?" autocomplete="off" />
                <div class="hint">Conversation persists across POSTs. Refresh (GET /) resets it.</div>
              </div>
              <div class="d-flex gap-2">
                <button type="submit" class="btn btn-primary">Run Agent</button>
                <a href="/" class="btn btn-outline-secondary">New Chat</a>
              </div>
            </form>
          </div>
        </div>

        <div class="card">
          <div class="card-header d-flex justify-content-between align-items-center">
            <span>Conversation</span>
            <span class="badge bg-secondary">Scoped (CRM + Email)</span>
          </div>
          <div class="card-body p-0">
            <div class="chat-container" id="chatContainer">
              {chat_html}
              <div class="typing-row" id="typingRow">
                <div class="chat-meta agent" style="margin:0;">Agent</div>
                <div class="typing-dots" aria-label="Agent is thinking">
                  <span class="typing-dot"></span>
                  <span class="typing-dot"></span>
                  <span class="typing-dot"></span>
                </div>
              </div>
            </div>
          </div>
        </div>

      </div>
    </div>
  </div>

  <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/js/bootstrap.bundle.min.js"></script>
  <script>
    function scrollToBottom() {{
      const chatContainer = document.getElementById('chatContainer');
      if (chatContainer) {{
        chatContainer.scrollTop = chatContainer.scrollHeight;
      }}
    }}

    // Normal POST blocks the browser; we can only show the indicator on click
    // (it will be visible briefly before navigation).
    document.addEventListener('DOMContentLoaded', function() {{
      scrollToBottom();

      const form = document.getElementById('agentForm');
      const typingRow = document.getElementById('typingRow');
      if (form && typingRow) {{
        form.addEventListener('submit', function() {{
          typingRow.style.display = 'flex';
          scrollToBottom();
        }});
      }}
    }});
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    # Standard Flask setup for the student lab environment
    app.run(host="127.0.0.1", port=5050, debug=False)
