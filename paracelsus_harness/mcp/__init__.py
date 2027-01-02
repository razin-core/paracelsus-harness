"""Optional MCP (Model Context Protocol) server package for Paracelsus Harness (`[mcp]`)."""

from __future__ import annotations

from paracelsus_harness.mcp.server import (
    McpServerConfig,
    create_mcp_server,
    explain_engine_output,
    run_mcp_stdio,
)

__all__ = [
    "McpServerConfig",
    "create_mcp_server",
    "explain_engine_output",
    "run_mcp_stdio",
]
