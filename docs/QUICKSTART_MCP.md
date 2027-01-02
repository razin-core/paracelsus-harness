# Paracelsus MCP Server Quickstart (`paracelsus-harness[mcp]`)

> **NON-DIAGNOSTIC / RESEARCH-ONLY (`HAI-DEF`):** `paracelsus-mcp` is intended solely for research evaluation and deterministic verification of clinical parameter extraction. It is **not** a medical device and must **not** be used for diagnosis or clinical decision-making without a qualified clinician-operator.

## 1. Installation

MCP support is strictly optional and does **not** add dependencies to the core `paracelsus-harness` package (`pydantic`, `httpx`, `typer`). Install the `[mcp]` extra (official Python MCP SDK v2, `mcp>=2.0,<3.0`):

```bash
pip install "paracelsus-harness[mcp]"
paracelsus mcp --help
```

From a source checkout:

```bash
uv sync --extra mcp
uv run paracelsus mcp --help
```

## 2. Two Operating Modes

### Mode A — Zero-LLM Verification Firewall (Default, `< 6 ms`, No GPU / No Local Weights)
By default (`--backend none`), `paracelsus mcp` runs with **zero local model weights and zero GPU**. The calling agent (Claude, Gemini, Cursor, Gemma 4 26B-A4B, etc.) extracts parameters and verbatim quotes from the clinical note, while Paracelsus deterministically enforces **Gates 1–3** and computes the formula:

1. `suggest_calculators(patient_note)` — deterministic EN/UK/RU candidate ranking (`~1 ms`).
2. `get_calculator_spec(calculator_id)` — returns fields, accepted units, documented assumptions (e.g. `Patm = 760.0 mmHg` sea-level default for `a_a_gradient`), and the exact `extraction_json_schema`.
3. `verify_extraction(calculator_id, patient_note, extracted_parameters)` — 100% stateless Gate 1–3 verification returning canonical `EngineOutput` JSON (`verdict_sha256`, `answer_bounds`, `decision_sensitive_fields`, `repair_feedback` on `ABSTAIN`).
4. `run_bundle(patient_note, bundle_id=..., extracted_parameters_by_calculator=...)` — multi-calculator Mode A execution + Derivation DAG + cross-card conflict check.
5. `explain_result(engine_output, expected_verdict_sha256=...)` — zero-LLM deterministic audit explanation with fail-closed SHA-256 verification.

### Mode B — Optional Server-Configured Local Backend
To enable `verify_and_calculate` (or `run_bundle` without pre-extracted parameters) backed by a local `llama-server` or `LiteRT-LM` model, configure the backend **strictly via server CLI flags or environment variables** at startup:

```bash
# Local llama-server (loopback only by default)
paracelsus mcp --backend openai --endpoint http://127.0.0.1:8080/v1 --model medgemma-2-e4b

# Local LiteRT-LM (.litertlm)
paracelsus mcp --backend litert --litert-model-path /path/to/medgemma-2-e4b-it.litertlm --litert-device cpu
```

## 3. Client Configurations

### Claude Desktop (`claude_desktop_config.json`)
```json
{
  "mcpServers": {
    "paracelsus": {
      "command": "paracelsus",
      "args": ["mcp"],
      "env": {
        "PARACELSUS_MCP_REDACT_LOG": "1"
      }
    }
  }
}
```

### Cursor (`.cursor/mcp.json`)
```json
{
  "mcpServers": {
    "paracelsus": {
      "command": "paracelsus",
      "args": ["mcp"],
      "env": {
        "PARACELSUS_MCP_REDACT_LOG": "1"
      }
    }
  }
}
```

### Antigravity CLI (`mcp_config.json`)
```json
{
  "mcpServers": {
    "paracelsus": {
      "command": "paracelsus",
      "args": ["mcp"],
      "env": {
        "PARACELSUS_MCP_BACKEND": "none",
        "PARACELSUS_MCP_REDACT_LOG": "1"
      }
    }
  }
}
```

## 4. Security & Privacy Model

- **Human-in-the-Loop Boundary:** MCP tools **never** accept `operator_inputs`, `conflict_resolutions`, `previous_verified_fields`, or expose `resume*` / `simulate*` operations. An external LLM cannot impersonate a clinician-operator to bypass Gate 1.
- **No Bare Numbers:** `verify_extraction` always enforces Gate 1 verbatim quote grounding against `patient_note`; unquoted values fail closed to `ABSTAIN`.
- **Anti-SSRF & Anti-FS-Probing:** Tool arguments never accept `endpoint_url`, `litert_model_path`, `litert_device`, `allow_remote`, or `api_key`. Mode B endpoints are restricted to loopback (`127.0.0.1` / `localhost` / `::1`) unless `PARACELSUS_MCP_ALLOW_REMOTE=1` is explicitly set in the server environment, and `.litertlm` paths reject traversal (`..`) and null bytes.
- **Zero PHI on `stdout` / `stderr`:** `stdout` is strictly reserved for MCP JSON-RPC frames. `PARACELSUS_MCP_REDACT_LOG=1` (default ON) restricts `stderr` logs to `{tool, calculator_id, outcome, latency_ms, verdict_sha256}`.
