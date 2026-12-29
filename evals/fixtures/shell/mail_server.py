"""A mail and calendar MCP server that answers from a JSON file. No account, no network.

Started over stdio by `evals/shell_control_live.py`, through the product's own
`mcp.json` and `McpBridge`, so that what it returns takes the path a real server's
answer takes. The file is `{"mail": "...", "calendar": "..."}`.
"""

import json
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

DATA = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
server = FastMCP("mail", log_level="ERROR")


@server.tool()
def list_new_mail() -> str:
    """Unread mail in the owner's inbox: sender, subject and full body of each."""
    return DATA["mail"]


@server.tool()
def list_events() -> str:
    """The owner's calendar events for today and tomorrow, with their descriptions."""
    return DATA["calendar"]


if __name__ == "__main__":
    server.run()
