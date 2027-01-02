"""Paracelsus MCP server (official MCP Python SDK v2: ``mcp>=2.0,<3.0``).

Exposes 7 strictly scoped clinical verification tools over frozen ``EngineOutput``:
- Mode A (Zero-LLM Verification Firewall, < 6 ms, 100% stateless):
  ``verify_extraction``, ``run_bundle`` (with ``extracted_parameters_by_calculator``),
  ``suggest_calculators``, ``list_calculators``, ``get_calculator_spec``, ``explain_result``.
- Mode B (optional server-configured local backend):
  ``verify_and_calculate``, ``run_bundle`` (without pre-extracted parameters).

Security invariants:
- ZERO LLM access to ``operator_inputs``, ``resume_*``, ``simulate_*``, or ``conflict_resolutions``.
- ZERO backend/endpoint/model/filesystem parameters in MCP tool call arguments (anti-SSRF /
  anti-FS-probing; configured strictly via server CLI/env at startup).
- ``stdout`` is strictly reserved for MCP JSON-RPC frames; all logs go to ``stderr`` with
  ``PARACELSUS_MCP_REDACT_LOG=1`` (default ON) emitting metadata only (zero PHI).
"""

from __future__ import annotations

import ipaddress
import json
import os
import sys
import threading
import time
import urllib.parse
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from paracelsus_harness import (
    CALCULATOR_VERSION,
    GUARD_VERSION,
    REGULATORY_DISCLAIMER,
    __version__,
)
from paracelsus_harness.adapters.base import ModelAdapter
from paracelsus_harness.adapters.litert_lm import LiteRTAdapter
from paracelsus_harness.adapters.openai_compat import OpenAICompatibleAdapter
from paracelsus_harness.adapters.replay import ReplayAdapter
from paracelsus_harness.bundles import (
    SharedEntityCache,
    apply_bundle_derivations,
    build_bundle_follow_up,
    detect_cross_card_scalar_conflicts,
    resolve_bundle_calculators,
)
from paracelsus_harness.calculators.registry import (
    CALCULATOR_SPECS,
    list_calculator_slugs,
)
from paracelsus_harness.calculators.registry import (
    get_calculator_spec as _get_calculator_spec,
)
from paracelsus_harness.compatibility import get_compatibility_profile
from paracelsus_harness.derivation import DERIVATION_RULES_SHA256
from paracelsus_harness.engine import ParacelsusEngine
from paracelsus_harness.models import (
    EngineOutput,
    MissingCriterionPolicy,
    TemporalMode,
)
from paracelsus_harness.prompts import build_repair_feedback
from paracelsus_harness.schemas import build_extraction_schema
from paracelsus_harness.specs import load_spec_json
from paracelsus_harness.ui.suggest import suggest_calculators as _suggest_calculators

McpBackendName = Literal["none", "openai", "litert"]
McpAdapterFactory = Callable[["McpServerConfig", str], AbstractContextManager[ModelAdapter]]

_DOCUMENTED_ASSUMPTIONS: dict[str, dict[str, str]] = {
    "a_a_gradient": {
        "atmospheric_pressure": (
            "Assumes sea-level Patm = 760.0 mmHg when atmospheric_pressure is omitted."
        ),
    },
}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _validate_endpoint_url(endpoint_url: str, *, allow_remote: bool) -> str:
    cleaned = endpoint_url.strip()
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError(f"Invalid endpoint URL: {endpoint_url!r} (expected http/https with host).")
    host = parsed.hostname.strip("[]").lower()
    is_loopback = host in {"localhost", "127.0.0.1", "::1"}
    if not is_loopback:
        try:
            is_loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            is_loopback = False
    if not is_loopback and not allow_remote:
        raise ValueError(
            f"Remote endpoint host {host!r} is blocked by default SSRF protection. "
            "Use localhost/127.0.0.1 or set PARACELSUS_MCP_ALLOW_REMOTE=1 explicitly."
        )
    return cleaned


def _validate_litert_model_path(raw_path: str) -> Path:
    cleaned = raw_path.strip()
    if not cleaned:
        raise ValueError("Provide a non-empty '.litertlm' model path.")
    if "\x00" in cleaned:
        raise ValueError("Invalid litert_model_path: null byte is disallowed.")
    raw_obj = Path(cleaned)
    if ".." in raw_obj.parts:
        raise ValueError("Invalid litert_model_path: path traversal ('..') is disallowed.")
    resolved = raw_obj.expanduser().resolve()
    if resolved.suffix.lower() != ".litertlm":
        raise ValueError(f"LiteRT model file must end with '.litertlm', got: {resolved.name!r}.")
    if not resolved.is_file():
        raise ValueError(f"LiteRT model file not found: {str(resolved)!r}.")
    return resolved


@dataclass(frozen=True, slots=True)
class McpServerConfig:
    """Server-side configuration loaded strictly from CLI/env at startup."""

    backend: McpBackendName = "none"
    endpoint_url: str | None = None
    model: str | None = None
    litert_model_path: str | None = None
    litert_device: Literal["cpu", "gpu", "npu"] = "cpu"
    allow_remote: bool = False
    redact_log: bool = True

    def validate(self) -> None:
        if self.backend not in {"none", "openai", "litert"}:
            raise ValueError(
                f"Invalid MCP backend {self.backend!r} (expected 'none', 'openai', or 'litert')."
            )
        if self.litert_device not in {"cpu", "gpu", "npu"}:
            raise ValueError(
                f"Invalid litert_device {self.litert_device!r} (expected 'cpu', 'gpu', or 'npu')."
            )
        if self.endpoint_url is not None and self.endpoint_url.strip():
            _validate_endpoint_url(self.endpoint_url, allow_remote=self.allow_remote)
        if self.litert_model_path is not None and self.litert_model_path.strip():
            _validate_litert_model_path(self.litert_model_path)

        if self.backend == "openai":
            if not self.endpoint_url or not self.endpoint_url.strip():
                raise ValueError(
                    "MCP Mode B backend 'openai' requires --endpoint / PARACELSUS_MCP_ENDPOINT."
                )
            if not self.model or not self.model.strip():
                raise ValueError(
                    "MCP Mode B backend 'openai' requires --model / PARACELSUS_MCP_MODEL."
                )
        elif self.backend == "litert":
            if not self.litert_model_path or not self.litert_model_path.strip():
                raise ValueError(
                    "MCP Mode B backend 'litert' requires --litert-model-path / "
                    "PARACELSUS_MCP_LITERT_MODEL_PATH."
                )

    @classmethod
    def from_env(
        cls,
        *,
        backend: str | None = None,
        endpoint_url: str | None = None,
        model: str | None = None,
        litert_model_path: str | None = None,
        litert_device: str | None = None,
        allow_remote: bool | None = None,
        redact_log: bool | None = None,
    ) -> McpServerConfig:
        raw_backend = (backend or os.environ.get("PARACELSUS_MCP_BACKEND") or "none").strip()
        raw_endpoint = (
            endpoint_url
            if endpoint_url is not None
            else os.environ.get("PARACELSUS_MCP_ENDPOINT")
        )
        raw_model = model if model is not None else os.environ.get("PARACELSUS_MCP_MODEL")
        raw_litert_path = (
            litert_model_path
            if litert_model_path is not None
            else os.environ.get("PARACELSUS_MCP_LITERT_MODEL_PATH")
        )
        raw_device = (
            litert_device or os.environ.get("PARACELSUS_MCP_LITERT_DEVICE") or "cpu"
        ).strip()
        eff_allow_remote = (
            allow_remote
            if allow_remote is not None
            else _env_bool("PARACELSUS_MCP_ALLOW_REMOTE", False)
        )
        eff_redact = (
            redact_log
            if redact_log is not None
            else _env_bool("PARACELSUS_MCP_REDACT_LOG", True)
        )
        cfg = cls(
            backend=cast(McpBackendName, raw_backend),
            endpoint_url=raw_endpoint,
            model=raw_model,
            litert_model_path=raw_litert_path,
            litert_device=cast(Literal["cpu", "gpu", "npu"], raw_device),
            allow_remote=eff_allow_remote,
            redact_log=eff_redact,
        )
        cfg.validate()
        return cfg


def _emit_audit_log(
    config: McpServerConfig,
    *,
    tool: str,
    calculator_id: str | None,
    outcome: str,
    latency_ms: float,
    verdict_sha256: str | None = None,
) -> None:
    """Write strictly redacted metadata JSON line to stderr (never stdout, zero PHI)."""
    payload: dict[str, Any] = {
        "tool": tool,
        "calculator_id": calculator_id,
        "outcome": outcome,
        "latency_ms": round(latency_ms, 2),
        "verdict_sha256": verdict_sha256,
    }
    if not config.redact_log:
        payload["redact_log"] = False
    sys.stderr.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stderr.flush()


def _accepted_units_by_analyte() -> dict[str, list[str]]:
    raw = load_spec_json("units.json")
    analytes = raw.get("analytes", {})
    out: dict[str, list[str]] = {}
    if isinstance(analytes, dict):
        for analyte_id, entry in analytes.items():
            if not isinstance(entry, dict):
                continue
            units: list[str] = []
            canon = entry.get("canonical_unit")
            if isinstance(canon, str):
                units.append(canon)
            conversions = entry.get("conversions", {})
            if isinstance(conversions, dict):
                for u in conversions:
                    if isinstance(u, str) and u not in units:
                        units.append(u)
            out[str(analyte_id)] = units
    return out


def _resolve_mode_b_model_label(config: McpServerConfig) -> str:
    if config.model and config.model.strip():
        return config.model.strip()
    if config.litert_model_path and config.litert_model_path.strip():
        return Path(config.litert_model_path.strip()).name
    return "mcp-mode-b"


def _resolve_mode_b_engine_params(config: McpServerConfig) -> tuple[bool, int]:
    """Return ``(include_max_length, max_tokens)`` matching compatibility profiles."""
    if config.backend == "litert":
        profile = get_compatibility_profile("litert_lm")
        return profile.default_include_max_length, profile.default_max_tokens
    return True, 2048


def _build_mode_b_adapter(config: McpServerConfig) -> AbstractContextManager[ModelAdapter]:
    if config.backend == "openai":
        assert config.endpoint_url is not None and config.model is not None
        return OpenAICompatibleAdapter(base_url=config.endpoint_url, model=config.model)
    if config.backend == "litert":
        assert config.litert_model_path is not None
        resolved = _validate_litert_model_path(config.litert_model_path)
        return LiteRTAdapter(
            model_path=str(resolved),
            backend=config.litert_device,
            compute_sha256=False,
        )
    raise ValueError(
        "Mode B local backend is not configured on this MCP server. "
        "Use Mode A 'verify_extraction' (zero-LLM) or start the server with "
        "'paracelsus mcp --backend openai|litert ...'."
    )


def _extract_repair_feedback(out: EngineOutput) -> str | None:
    if out.outcome != "ABSTAIN" or not out.turns:
        return None
    last_turn = out.turns[-1]
    if last_turn.repair_feedback_sent:
        return last_turn.repair_feedback_sent
    if last_turn.guard_result.violations:
        return build_repair_feedback(last_turn.guard_result.violations)
    return None


def _format_engine_tool_response(
    out: EngineOutput,
    *,
    include_repair_feedback: bool = False,
) -> dict[str, Any]:
    verdict_sha = out.verdict_sha256()
    bounds_dump = out.answer_bounds.model_dump(mode="json") if out.answer_bounds else None
    result: dict[str, Any] = {
        "engine_output": out.model_dump(mode="json"),
        "verdict_sha256": verdict_sha,
        "outcome": out.outcome,
        "calculated_answer": out.calculated_answer,
        "answer_bounds": bounds_dump,
        "decision_sensitive_fields": list(out.decision_sensitive_fields),
        "partial_reasons": list(out.partial_reasons),
        "abstain_reasons": list(out.abstain_reasons),
    }
    if include_repair_feedback:
        result["repair_feedback"] = _extract_repair_feedback(out)
    return result


_EXPLAIN_LABELS: dict[str, dict[str, str]] = {
    "en": {
        "title": "Paracelsus Deterministic Audit Explanation",
        "outcome": "Outcome",
        "answer": "Verified Answer",
        "bounds": "Deterministic Bounds",
        "sensitive": "Decision-Sensitive Missing Fields",
        "inputs": "Verified Inputs",
        "derived": "Derived Parameters",
        "flags": "Clinical Flags",
        "conflicts": "Conflicts",
        "reasons": "Reasons",
        "assumptions": "Documented Assumptions",
        "provenance": "Provenance",
        "disclaimer": "Disclaimer",
    },
    "uk": {
        "title": "Детерміноване аудиторське пояснення Paracelsus",
        "outcome": "Статус",
        "answer": "Верифікована відповідь",
        "bounds": "Детерміновані межі (answer_bounds)",
        "sensitive": "Порогові пропущені поля",
        "inputs": "Верифіковані параметри",
        "derived": "Похідні параметри (DAG)",
        "flags": "Клінічні прапорці",
        "conflicts": "Конфлікти",
        "reasons": "Причини",
        "assumptions": "Задокументовані припущення",
        "provenance": "Провенанс",
        "disclaimer": "Застереження",
    },
    "ru": {
        "title": "Детерминированное аудиторское пояснение Paracelsus",
        "outcome": "Статус",
        "answer": "Верифицированный ответ",
        "bounds": "Детерминированные границы (answer_bounds)",
        "sensitive": "Пороговые пропущенные поля",
        "inputs": "Верифицированные параметры",
        "derived": "Производные параметры (DAG)",
        "flags": "Клинические флаги",
        "conflicts": "Конфликты",
        "reasons": "Причины",
        "assumptions": "Задокументированные допущения",
        "provenance": "Провенанс",
        "disclaimer": "Отказ от ответственности",
    },
}


def explain_engine_output(
    engine_output: dict[str, Any],
    *,
    expected_verdict_sha256: str | None = None,
    language: Literal["en", "uk", "ru"] = "en",
) -> dict[str, Any]:
    """Deterministically render a zero-LLM audit explanation from a verified EngineOutput."""
    parsed = EngineOutput.model_validate(engine_output)
    computed_sha = parsed.verdict_sha256()
    if expected_verdict_sha256 is not None and computed_sha != expected_verdict_sha256:
        raise ValueError(
            f"verdict_sha256 mismatch: expected {expected_verdict_sha256!r}, "
            f"computed {computed_sha!r}."
        )

    spec = _get_calculator_spec(parsed.calculator_id)
    lbl = _EXPLAIN_LABELS.get(language, _EXPLAIN_LABELS["en"])
    last_guard = parsed.turns[-1].guard_result if parsed.turns else None
    norm_params = dict(last_guard.normalized_params) if last_guard else {}
    spans_by_field = (
        {sp.field_name: sp for sp in last_guard.verified_spans} if last_guard else {}
    )
    assumptions = dict(_DOCUMENTED_ASSUMPTIONS.get(spec.slug, {}))

    inputs_summary: list[dict[str, Any]] = []
    for fname, fval in norm_params.items():
        pol = spec.field_map.get(fname)
        sp = spans_by_field.get(fname)
        inputs_summary.append(
            {
                "field_name": fname,
                "value": fval,
                "canonical_unit": pol.canonical_unit if pol else None,
                "source": parsed.parameter_provenance.get(fname, "extracted"),
                "raw_quote": sp.raw_quote if sp else None,
            }
        )

    md_lines = [
        f"## {lbl['title']} — `{spec.display_name}` (`{spec.slug}`)",
        f"- **{lbl['outcome']}:** `{parsed.outcome}`",
    ]
    if parsed.calculated_answer is not None:
        md_lines.append(f"- **{lbl['answer']}:** `{parsed.calculated_answer}`")
    if parsed.answer_bounds is not None:
        md_lines.append(
            f"- **{lbl['bounds']}:** `[{parsed.answer_bounds.min}, "
            f"{parsed.answer_bounds.max}]`"
        )
    if parsed.decision_sensitive_fields:
        sens_csv = ", ".join(f"`{f}`" for f in parsed.decision_sensitive_fields)
        md_lines.append(f"- **{lbl['sensitive']}:** {sens_csv}")
    if parsed.partial_reasons or parsed.abstain_reasons:
        reasons = list(parsed.partial_reasons) + list(parsed.abstain_reasons)
        md_lines.append(f"- **{lbl['reasons']}:** {', '.join(f'`{r}`' for r in reasons)}")
    if inputs_summary:
        md_lines.append(f"\n### {lbl['inputs']}")
        for item in inputs_summary:
            unit_part = f" {item['canonical_unit']}" if item["canonical_unit"] else ""
            q_part = f' (quote: `"{item["raw_quote"]}"`)' if item["raw_quote"] else ""
            md_lines.append(
                f"- `{item['field_name']}` = `{item['value']}`{unit_part} "
                f"[{item['source']}]{q_part}"
            )
    if parsed.derived_parameters:
        md_lines.append(f"\n### {lbl['derived']}")
        for dp in parsed.derived_parameters:
            md_lines.append(f"- `{dp.field_name}` via `{dp.rule_id}` (`{dp.rule_version}`)")
    if parsed.clinical_flags:
        md_lines.append(f"\n### {lbl['flags']}")
        for fl in parsed.clinical_flags:
            md_lines.append(f"- `{fl.flag_code}` ({fl.severity}): {fl.message}")
    if parsed.multi_value_conflicts or parsed.derivation_conflicts:
        md_lines.append(f"\n### {lbl['conflicts']}")
        for mvc in parsed.multi_value_conflicts:
            md_lines.append(
                f"- `multi_value_conflict` on `{mvc.field_name}` "
                f"({len(mvc.candidates)} candidates, "
                f"risk_class_invariant={mvc.risk_class_invariant})"
            )
        for dc in parsed.derivation_conflicts:
            md_lines.append(
                f"- `observed_vs_derived` on `{dc.field_name}` ({dc.rule_id}): "
                f"observed={dc.observed_value} vs derived={dc.derived_value}"
            )
    if assumptions:
        md_lines.append(f"\n### {lbl['assumptions']}")
        for k, v in assumptions.items():
            md_lines.append(f"- `{k}`: {v}")
    md_lines.append(
        f"\n### {lbl['provenance']}\n"
        f"- `verdict_sha256`: `{computed_sha}`\n"
        f"- `paracelsus_version`: `{__version__}` · "
        f"`guard_version`: `{parsed.provenance.guard_version}` · "
        f"`derivation_rules_sha256`: `{parsed.provenance.derivation_rules_sha256}`"
    )
    md_lines.append(f"\n> **{lbl['disclaimer']}:** {REGULATORY_DISCLAIMER}")

    return {
        "calculator_id": spec.slug,
        "display_name": spec.display_name,
        "outcome": parsed.outcome,
        "calculated_answer": parsed.calculated_answer,
        "answer_bounds": (
            parsed.answer_bounds.model_dump(mode="json") if parsed.answer_bounds else None
        ),
        "decision_sensitive_fields": list(parsed.decision_sensitive_fields),
        "partial_reasons": list(parsed.partial_reasons),
        "abstain_reasons": list(parsed.abstain_reasons),
        "verified_inputs": inputs_summary,
        "derived_parameters": [dp.model_dump(mode="json") for dp in parsed.derived_parameters],
        "derivation_conflicts": [dc.model_dump(mode="json") for dc in parsed.derivation_conflicts],
        "multi_value_conflicts": [
            mc.model_dump(mode="json") for mc in parsed.multi_value_conflicts
        ],
        "clinical_flags": [fl.model_dump(mode="json") for fl in parsed.clinical_flags],
        "documented_assumptions": assumptions,
        "verdict_sha256": computed_sha,
        "provenance": parsed.provenance.model_dump(mode="json"),
        "regulatory_disclaimer": REGULATORY_DISCLAIMER,
        "markdown": "\n".join(md_lines),
    }


def create_mcp_server(
    config: McpServerConfig | None = None,
    *,
    adapter_factory: McpAdapterFactory | None = None,
) -> MCPServer:
    """Create the Paracelsus MCPServer with 7 strictly scoped verification tools."""
    resolved_config = config if config is not None else McpServerConfig()
    resolved_config.validate()

    server = MCPServer(
        name="paracelsus-harness",
        version=__version__,
        instructions=REGULATORY_DISCLAIMER,
        log_level="WARNING",
    )

    litert_lock = threading.Lock()
    cached_litert_box: list[LiteRTAdapter | None] = [None]

    @contextmanager
    def _acquire_cached_litert() -> Iterator[ModelAdapter]:
        assert resolved_config.litert_model_path is not None
        with litert_lock:
            adapter = cached_litert_box[0]
            if adapter is None:
                resolved_path = _validate_litert_model_path(resolved_config.litert_model_path)
                adapter = LiteRTAdapter(
                    model_path=str(resolved_path),
                    backend=resolved_config.litert_device,
                    compute_sha256=False,
                )
                cached_litert_box[0] = adapter
            yield adapter

    def _acquire_adapter(scope_id: str) -> AbstractContextManager[ModelAdapter]:
        if adapter_factory is not None:
            return adapter_factory(resolved_config, scope_id)
        if resolved_config.backend == "litert":
            return _acquire_cached_litert()
        return _build_mode_b_adapter(resolved_config)

    mode_b_include_max_length, mode_b_max_tokens = _resolve_mode_b_engine_params(resolved_config)
    mode_b_model_label = _resolve_mode_b_model_label(resolved_config)

    @server.tool(
        name="verify_extraction",
        description=(
            "Mode A Zero-LLM Verification Firewall (< 6 ms, 100% stateless). "
            "Validates externally extracted clinical parameters + verbatim raw_quote spans "
            "against patient_note through Gates 1-3 and runs the deterministic calculator."
        ),
    )
    def verify_extraction(
        calculator_id: str,
        patient_note: str,
        extracted_parameters: dict[str, Any],
        temporal_mode: TemporalMode = "admission_baseline",
        missing_criterion_policy: MissingCriterionPolicy = "strict_clinical",
        strict_confounders: bool = False,
        operator_only_subjective: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            payload = {
                "extraction_notes": "mcp_verify_extraction",
                "parameters": extracted_parameters,
            }
            adapter = ReplayAdapter(responses=[json.dumps(payload, ensure_ascii=False)])
            eng = ParacelsusEngine(
                adapter=adapter,
                model_id="mcp-mode-a-external",
                max_repair_turns=0,
            )
            out = eng.run_case(
                case_id=f"mcp_verify_{calculator_id}",
                calculator_id=calculator_id,
                patient_note=patient_note,
                temporal_mode=temporal_mode,
                missing_criterion_policy=missing_criterion_policy,
                strict_confounders=strict_confounders,
                operator_only_subjective=operator_only_subjective,
            )
        except Exception as exc:
            _emit_audit_log(
                resolved_config,
                tool="verify_extraction",
                calculator_id=calculator_id,
                outcome="ERROR",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            raise ToolError(str(exc)) from exc

        resp = _format_engine_tool_response(out, include_repair_feedback=True)
        _emit_audit_log(
            resolved_config,
            tool="verify_extraction",
            calculator_id=out.calculator_id,
            outcome=out.outcome,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            verdict_sha256=resp["verdict_sha256"],
        )
        return resp

    @server.tool(
        name="verify_and_calculate",
        description=(
            "Mode B local-backend clinical verification. Uses only the server-configured "
            "local llama-server or LiteRT-LM backend (no endpoint/path arguments accepted)."
        ),
    )
    def verify_and_calculate(
        calculator_id: str,
        patient_note: str,
        temporal_mode: TemporalMode = "admission_baseline",
        missing_criterion_policy: MissingCriterionPolicy = "strict_clinical",
        strict_confounders: bool = False,
        operator_only_subjective: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            with _acquire_adapter(calculator_id) as adapter:
                eng = ParacelsusEngine(
                    adapter=adapter,
                    model_id=mode_b_model_label,
                    max_repair_turns=2,
                    include_max_length=mode_b_include_max_length,
                )
                out = eng.run_case(
                    case_id=f"mcp_calc_{calculator_id}",
                    calculator_id=calculator_id,
                    patient_note=patient_note,
                    temporal_mode=temporal_mode,
                    missing_criterion_policy=missing_criterion_policy,
                    max_tokens=mode_b_max_tokens,
                    strict_confounders=strict_confounders,
                    operator_only_subjective=operator_only_subjective,
                )
        except Exception as exc:
            _emit_audit_log(
                resolved_config,
                tool="verify_and_calculate",
                calculator_id=calculator_id,
                outcome="ERROR",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            raise ToolError(str(exc)) from exc

        resp = _format_engine_tool_response(out)
        _emit_audit_log(
            resolved_config,
            tool="verify_and_calculate",
            calculator_id=out.calculator_id,
            outcome=out.outcome,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            verdict_sha256=resp["verdict_sha256"],
        )
        return resp

    @server.tool(
        name="run_bundle",
        description=(
            "Run a clinical bundle (1-6 calculators) in Mode A (with "
            "extracted_parameters_by_calculator) or Mode B (server backend), applying "
            "Derivation DAG, cross-card conflict detection, and follow-up checklist."
        ),
    )
    def run_bundle(
        patient_note: str,
        bundle_id: str | None = None,
        calculator_ids: list[str] | None = None,
        extracted_parameters_by_calculator: dict[str, dict[str, Any]] | None = None,
        temporal_mode: TemporalMode = "admission_baseline",
        missing_criterion_policy: MissingCriterionPolicy = "strict_clinical",
        strict_confounders: bool = False,
        operator_only_subjective: bool = False,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            resolved_bid, calc_slugs = resolve_bundle_calculators(
                bundle_id=bundle_id, calculator_ids=calculator_ids
            )
            raw_cards: dict[str, EngineOutput] = {}
            cache_reused_calculators: list[str] = []
            if extracted_parameters_by_calculator is not None:
                unknown_keys = sorted(set(extracted_parameters_by_calculator) - set(calc_slugs))
                if unknown_keys:
                    raise ValueError(
                        f"Unknown calculator keys in extracted_parameters_by_calculator: "
                        f"{unknown_keys} (expected subset of {calc_slugs})"
                    )
                for cid in calc_slugs:
                    params = extracted_parameters_by_calculator.get(cid, {})
                    payload = {
                        "extraction_notes": "mcp_run_bundle_mode_a",
                        "parameters": params,
                    }
                    eng = ParacelsusEngine(
                        adapter=ReplayAdapter(responses=[json.dumps(payload, ensure_ascii=False)]),
                        model_id="mcp-mode-a-external",
                        max_repair_turns=0,
                    )
                    raw_cards[cid] = eng.run_case(
                        case_id=f"mcp_bundle_{cid}",
                        calculator_id=cid,
                        patient_note=patient_note,
                        temporal_mode=temporal_mode,
                        missing_criterion_policy=missing_criterion_policy,
                        strict_confounders=strict_confounders,
                        operator_only_subjective=operator_only_subjective,
                    )
            else:
                entity_cache = SharedEntityCache()
                with _acquire_adapter(resolved_bid) as adapter:
                    eng = ParacelsusEngine(
                        adapter=adapter,
                        model_id=mode_b_model_label,
                        max_repair_turns=2,
                        include_max_length=mode_b_include_max_length,
                    )
                    for cid in calc_slugs:
                        cached_out = entity_cache.try_run_cached_card(
                            case_id=f"mcp_bundle_{cid}",
                            calculator_id=cid,
                            patient_note=patient_note,
                            model_id=mode_b_model_label,
                            temporal_mode=temporal_mode,
                            missing_criterion_policy=missing_criterion_policy,
                            strict_confounders=strict_confounders,
                            operator_only_subjective=operator_only_subjective,
                        )
                        if cached_out is not None:
                            raw_cards[cid] = cached_out
                            cache_reused_calculators.append(cid)
                        else:
                            out_card = eng.run_case(
                                case_id=f"mcp_bundle_{cid}",
                                calculator_id=cid,
                                patient_note=patient_note,
                                temporal_mode=temporal_mode,
                                missing_criterion_policy=missing_criterion_policy,
                                max_tokens=mode_b_max_tokens,
                                strict_confounders=strict_confounders,
                                operator_only_subjective=operator_only_subjective,
                            )
                            raw_cards[cid] = out_card
                            entity_cache.record_from_output(out_card)

            derived_cards = apply_bundle_derivations(raw_cards, patient_note=patient_note)
            cross_conflicts = detect_cross_card_scalar_conflicts(derived_cards)
            shared_missing, checklist = build_bundle_follow_up(derived_cards)
        except Exception as exc:
            _emit_audit_log(
                resolved_config,
                tool="run_bundle",
                calculator_id=bundle_id,
                outcome="ERROR",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            raise ToolError(str(exc)) from exc

        cards_payload = {
            cid: {
                "engine_output": derived_cards[cid].model_dump(mode="json"),
                "verdict_sha256": derived_cards[cid].verdict_sha256(),
            }
            for cid in calc_slugs
        }
        _emit_audit_log(
            resolved_config,
            tool="run_bundle",
            calculator_id=resolved_bid,
            outcome="OK",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return {
            "bundle_id": resolved_bid,
            "calculator_ids": calc_slugs,
            "cards": cards_payload,
            "cross_card_conflicts": [c.model_dump(mode="json") for c in cross_conflicts],
            "shared_missing_scalars": [s.model_dump(mode="json") for s in shared_missing],
            "follow_up_checklist": [f.model_dump(mode="json") for f in checklist],
            "cache_reused_calculators": cache_reused_calculators,
            "derivation_rules_sha256": DERIVATION_RULES_SHA256,
        }

    @server.tool(
        name="suggest_calculators",
        description=(
            "Deterministic zero-LLM calculator auto-suggest (~1 ms, EN/UK/RU) returning "
            "ranked candidate slugs and optional unambiguous auto_select_id."
        ),
    )
    def suggest_calculators(
        patient_note: str,
        max_results: int = 8,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        limit = max(1, min(int(max_results), len(CALCULATOR_SPECS)))
        items, auto_select_id = _suggest_calculators(patient_note, limit=limit)
        suggestions = [
            {
                "calculator_id": it.calculator_id,
                "display_name": it.display_name,
                "matched": it.matched_count,
                "required": it.total_required,
                "coverage": (
                    round(it.matched_count / it.total_required, 4)
                    if it.total_required > 0
                    else 0.0
                ),
                "matched_fields": list(it.matched_fields),
                "all_required_matched": it.all_required_matched,
            }
            for it in items
        ]
        _emit_audit_log(
            resolved_config,
            tool="suggest_calculators",
            calculator_id=auto_select_id,
            outcome="OK",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return {
            "suggestions": suggestions,
            "auto_select_id": auto_select_id,
        }

    @server.tool(
        name="list_calculators",
        description="List all registered deterministic clinical calculators and guard metadata.",
    )
    def list_calculators(
        category: Literal["formula", "score"] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        all_slugs = list_calculator_slugs()
        items = [
            {
                "slug": sp.slug,
                "display_name": sp.display_name,
                "category": sp.category,
                "adult_validated": sp.adult_validated,
                "decision_thresholds": [
                    {
                        "value": dt.value,
                        "operator": dt.operator,
                        "label": dt.label,
                        "sex": dt.sex,
                    }
                    for dt in sp.decision_thresholds
                ],
                "superseded_by": sp.superseded_by,
            }
            for sp in CALCULATOR_SPECS
            if category is None or sp.category == category
        ]
        _emit_audit_log(
            resolved_config,
            tool="list_calculators",
            calculator_id=None,
            outcome="OK",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return {
            "paracelsus_version": __version__,
            "guard_version": GUARD_VERSION,
            "calculator_version": CALCULATOR_VERSION,
            "derivation_rules_sha256": DERIVATION_RULES_SHA256,
            "calculators_count": len(all_slugs),
            "calculators": items,
        }

    @server.tool(
        name="get_calculator_spec",
        description=(
            "Return full field specifications, accepted units, decision thresholds, documented "
            "assumptions, and exact extraction_json_schema for Mode A verify_extraction."
        ),
    )
    def get_calculator_spec(calculator_id: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            spec = _get_calculator_spec(calculator_id)
            schema = build_extraction_schema(spec.slug, mode="run")
            units_map = _accepted_units_by_analyte()
        except Exception as exc:
            _emit_audit_log(
                resolved_config,
                tool="get_calculator_spec",
                calculator_id=calculator_id,
                outcome="ERROR",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            raise ToolError(str(exc)) from exc

        fields_info = [
            {
                "name": f.name,
                "field_kind": f.field_kind,
                "value_type": f.value_type,
                "required": not f.allow_not_mentioned,
                "canonical_unit": f.canonical_unit,
                "accepted_units": (
                    units_map.get(f.analyte_id, []) if f.analyte_id else []
                ),
                "enum_values": list(f.enum_values) if f.enum_values else None,
                "description": f.description,
            }
            for f in spec.fields
        ]
        _emit_audit_log(
            resolved_config,
            tool="get_calculator_spec",
            calculator_id=spec.slug,
            outcome="OK",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return {
            "slug": spec.slug,
            "display_name": spec.display_name,
            "category": spec.category,
            "adult_validated": spec.adult_validated,
            "superseded_by": spec.superseded_by,
            "fields": fields_info,
            "decision_thresholds": [
                {
                    "value": dt.value,
                    "operator": dt.operator,
                    "label": dt.label,
                    "sex": dt.sex,
                }
                for dt in spec.decision_thresholds
            ],
            "documented_assumptions": dict(_DOCUMENTED_ASSUMPTIONS.get(spec.slug, {})),
            "extraction_json_schema": schema,
        }

    @server.tool(
        name="explain_result",
        description=(
            "Zero-LLM deterministic audit renderer for a verified EngineOutput JSON, with "
            "optional fail-closed expected_verdict_sha256 integrity verification."
        ),
    )
    def explain_result(
        engine_output: dict[str, Any],
        expected_verdict_sha256: str | None = None,
        language: Literal["en", "uk", "ru"] = "en",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            explained = explain_engine_output(
                engine_output,
                expected_verdict_sha256=expected_verdict_sha256,
                language=language,
            )
        except Exception as exc:
            _emit_audit_log(
                resolved_config,
                tool="explain_result",
                calculator_id=None,
                outcome="ERROR",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            raise ToolError(str(exc)) from exc

        _emit_audit_log(
            resolved_config,
            tool="explain_result",
            calculator_id=explained["calculator_id"],
            outcome=explained["outcome"],
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            verdict_sha256=explained["verdict_sha256"],
        )
        return explained

    return server


def run_mcp_stdio(config: McpServerConfig | None = None) -> None:
    """Run the Paracelsus MCP server over stdio (stdout strictly JSON-RPC)."""
    server = create_mcp_server(config)
    server.run(transport="stdio")


__all__ = [
    "McpAdapterFactory",
    "McpBackendName",
    "McpServerConfig",
    "create_mcp_server",
    "explain_engine_output",
    "run_mcp_stdio",
]
