from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def stable_hash(value: str | bytes) -> str:
    data = value if isinstance(value, bytes) else value.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


DEFAULT_NODE_RESULT_MAX_SERIALIZED_BYTES = 262144
NODE_RESULT_STATUSES = frozenset({"completed", "failed", "skipped"})
NODE_RESULT_SENSITIVITY_LEVELS = frozenset({"public", "internal", "sensitive"})
NODE_RESULT_PERSIST_MODES = frozenset({"none", "hash", "inline", "reference"})

NODE_RESULT_INVALID = "node_result_invalid"
NODE_RESULT_NODE_ID_INVALID = "node_result_node_id_invalid"
NODE_RESULT_STATUS_INVALID = "node_result_status_invalid"
NODE_RESULT_OUTPUT_INVALID = "node_result_output_invalid"
NODE_RESULT_OUTPUT_TOO_LARGE = "node_result_output_too_large"
NODE_RESULT_OUTPUT_HASH_MISMATCH = "node_result_output_hash_mismatch"
NODE_RESULT_SCHEMA_HASH_INVALID = "node_result_schema_hash_invalid"
NODE_RESULT_SENSITIVITY_INVALID = "node_result_sensitivity_invalid"
NODE_RESULT_PERSIST_INVALID = "node_result_persist_invalid"
NODE_RESULT_PERSISTENCE_POLICY_VIOLATION = "node_result_persistence_policy_violation"
NODE_RESULT_TIMESTAMP_INVALID = "node_result_timestamp_invalid"
NODE_RESULT_LIMIT_INVALID = "node_result_limit_invalid"

_NODE_RESULT_ID = re.compile(r"^[a-zA-Z][a-zA-Z0-9_:-]*$")
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")


class NodeResultError(ValueError):
    def __init__(self, message: str, *, code: str = NODE_RESULT_INVALID, field: str | None = None):
        super().__init__(f"{code}: {message}")
        self.message = message
        self.code = code
        self.field = field


AGENT_STATE_NODE_RESULT_INVALID = "agent_state_node_result_invalid"
AGENT_STATE_NODE_RESULT_DUPLICATE = "agent_state_node_result_duplicate"
AGENT_STATE_NODE_ID_INVALID = "agent_state_node_id_invalid"


class AgentStateNodeResultError(ValueError):
    def __init__(self, message: str, *, code: str = AGENT_STATE_NODE_RESULT_INVALID, field: str | None = None):
        super().__init__(f"{code}: {message}")
        self.message = message
        self.code = code
        self.field = field


@dataclass(frozen=True, repr=False, init=False)
class NodeResult:
    node_id: str
    status: str
    output_hash: str
    output_schema_hash: str | None
    sensitivity: str
    persist: str
    created_at: str
    _output_json: str = field(repr=False, compare=False)
    _output_size_bytes: int = field(repr=False, compare=False)

    def __init__(
        self,
        *,
        node_id: str,
        status: str,
        output: Any,
        output_hash: str,
        output_schema_hash: str | None,
        sensitivity: str,
        persist: str,
        created_at: str,
        max_serialized_bytes: int = DEFAULT_NODE_RESULT_MAX_SERIALIZED_BYTES,
    ):
        _require_node_result_id(node_id)
        _require_node_result_literal(status, NODE_RESULT_STATUSES, "status", NODE_RESULT_STATUS_INVALID)
        _require_node_result_literal(
            sensitivity,
            NODE_RESULT_SENSITIVITY_LEVELS,
            "sensitivity",
            NODE_RESULT_SENSITIVITY_INVALID,
        )
        _require_node_result_literal(persist, NODE_RESULT_PERSIST_MODES, "persist", NODE_RESULT_PERSIST_INVALID)
        _validate_node_result_persistence_policy(sensitivity, persist)
        _require_sha256_hex(output_hash, "output_hash", NODE_RESULT_INVALID)
        if output_schema_hash is not None:
            _require_sha256_hex(output_schema_hash, "output_schema_hash", NODE_RESULT_SCHEMA_HASH_INVALID)
        normalized_created_at = _normalize_utc_iso_timestamp(created_at)
        _require_node_result_max_bytes(max_serialized_bytes)
        if status in {"failed", "skipped"} and output is not None:
            raise NodeResultError(
                "failed and skipped node results must not contain output",
                code=NODE_RESULT_OUTPUT_INVALID,
                field="output",
            )

        output_json, output_size = _canonical_node_result_json(
            output,
            invalid_code=NODE_RESULT_OUTPUT_INVALID,
            too_large_code=NODE_RESULT_OUTPUT_TOO_LARGE,
            max_serialized_bytes=max_serialized_bytes,
        )
        computed_hash = stable_hash(output_json)
        if output_hash != computed_hash:
            raise NodeResultError(
                "output hash does not match canonical output",
                code=NODE_RESULT_OUTPUT_HASH_MISMATCH,
                field="output_hash",
            )

        object.__setattr__(self, "node_id", node_id)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "output_hash", output_hash)
        object.__setattr__(self, "output_schema_hash", output_schema_hash)
        object.__setattr__(self, "sensitivity", sensitivity)
        object.__setattr__(self, "persist", persist)
        object.__setattr__(self, "created_at", normalized_created_at)
        object.__setattr__(self, "_output_json", output_json)
        object.__setattr__(self, "_output_size_bytes", output_size)

    @property
    def output(self) -> Any:
        return json.loads(self._output_json)

    @property
    def output_size_bytes(self) -> int:
        return self._output_size_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "status": self.status,
            "output": self.output,
            "output_hash": self.output_hash,
            "output_schema_hash": self.output_schema_hash,
            "sensitivity": self.sensitivity,
            "persist": self.persist,
            "created_at": self.created_at,
        }

    def safe_to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "status": self.status,
            "output_hash": self.output_hash,
            "output_schema_hash": self.output_schema_hash,
            "sensitivity": self.sensitivity,
            "persist": self.persist,
            "created_at": self.created_at,
            "has_output": self._output_json != "null",
            "output_size_bytes": self._output_size_bytes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NodeResult":
        _require_node_result_mapping(data, "node result")
        _reject_node_result_unknown_fields(
            data,
            {
                "node_id",
                "status",
                "output",
                "output_hash",
                "output_schema_hash",
                "sensitivity",
                "persist",
                "created_at",
            },
            "node result",
        )
        for field_name in {
            "node_id",
            "status",
            "output",
            "output_hash",
            "output_schema_hash",
            "sensitivity",
            "persist",
            "created_at",
        }:
            if field_name not in data:
                raise NodeResultError("required field is missing", code=NODE_RESULT_INVALID, field=field_name)
        return cls(
            node_id=_required_node_result_string(data, "node_id"),
            status=_required_node_result_string(data, "status"),
            output=data["output"],
            output_hash=_required_node_result_string(data, "output_hash"),
            output_schema_hash=_optional_node_result_string(data, "output_schema_hash"),
            sensitivity=_required_node_result_string(data, "sensitivity"),
            persist=_required_node_result_string(data, "persist"),
            created_at=_required_node_result_string(data, "created_at"),
        )

    def __repr__(self) -> str:
        return (
            "NodeResult("
            f"node_id={self.node_id!r}, "
            f"status={self.status!r}, "
            f"output_hash={self.output_hash!r}, "
            f"output_schema_hash={self.output_schema_hash!r}, "
            f"sensitivity={self.sensitivity!r}, "
            f"persist={self.persist!r}, "
            f"created_at={self.created_at!r}, "
            f"output_size_bytes={self.output_size_bytes!r}"
            ")"
        )


def create_node_result(
    *,
    node_id: str,
    output: Any,
    status: str = "completed",
    output_schema: dict[str, Any] | None = None,
    sensitivity: str = "internal",
    persist: str = "hash",
    max_serialized_bytes: int = DEFAULT_NODE_RESULT_MAX_SERIALIZED_BYTES,
    created_at: str | None = None,
) -> NodeResult:
    _require_node_result_max_bytes(max_serialized_bytes)
    output_json, _ = _canonical_node_result_json(
        output,
        invalid_code=NODE_RESULT_OUTPUT_INVALID,
        too_large_code=NODE_RESULT_OUTPUT_TOO_LARGE,
        max_serialized_bytes=max_serialized_bytes,
    )
    output_schema_hash = None
    if output_schema is not None:
        _require_node_result_mapping(output_schema, "output_schema")
        schema_json, _ = _canonical_node_result_json(
            output_schema,
            invalid_code=NODE_RESULT_SCHEMA_HASH_INVALID,
            too_large_code=NODE_RESULT_SCHEMA_HASH_INVALID,
            max_serialized_bytes=max_serialized_bytes,
        )
        output_schema_hash = stable_hash(schema_json)
    return NodeResult(
        node_id=node_id,
        status=status,
        output=output,
        output_hash=stable_hash(output_json),
        output_schema_hash=output_schema_hash,
        sensitivity=sensitivity,
        persist=persist,
        created_at=utc_now() if created_at is None else created_at,
        max_serialized_bytes=max_serialized_bytes,
    )


@dataclass(frozen=True)
class EvidenceItem:
    id: str
    source_type: str
    uri: str
    locator: str
    content_hash: str
    summary: str
    confidence: float
    collected_at: str
    used_for: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvidenceItem":
        return cls(
            id=str(data["id"]),
            source_type=str(data["source_type"]),
            uri=str(data["uri"]),
            locator=str(data["locator"]),
            content_hash=str(data["content_hash"]),
            summary=str(data["summary"]),
            confidence=float(data["confidence"]),
            collected_at=str(data["collected_at"]),
            used_for=list(data.get("used_for", [])),
        )


@dataclass(frozen=True)
class KnowledgeChunk:
    source: str
    span: str
    text: str
    content_hash: str
    score: float
    evidence_id: str
    retrieval_method: str = "keyword"
    score_breakdown: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvidenceRequirement:
    mode: str
    risk_level: str
    category: str
    reasons: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class GateDecision:
    gate_id: str
    risk_level: str
    status: str
    reasons: list[str]
    required_evidence: list[str] = field(default_factory=list)
    approved_by: str | None = None
    state_snapshot_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentState:
    user_goal: str = ""
    current_stage: str = "intake"
    response_kind: str = "routine"
    difficulty: str = "simple"
    workflow_variant: str = "routine"
    routing_source: str = "rules"
    routing_confidence: float = 0.0
    routing_decision: dict[str, Any] = field(default_factory=dict)
    reviewer_decision: dict[str, Any] = field(default_factory=dict)
    reviewer_status: str = "not_run"
    risk_level: str = "none"
    evidence_mode: str = "optional"
    evidence_strictness: str = "none"
    evidence_status: str = "not_required"
    evidence_category: str = "routine"
    evidence_reasons: list[str] = field(default_factory=list)
    evidence_sources: list[str] = field(default_factory=list)
    plan: list[str] = field(default_factory=list)
    retrieval_results: list[KnowledgeChunk] = field(default_factory=list)
    rag_methods: list[str] = field(default_factory=list)
    rag_diagnostics: list[dict[str, Any]] = field(default_factory=list)
    external_results: list[KnowledgeChunk] = field(default_factory=list)
    external_search_attempted: list[str] = field(default_factory=list)
    external_search_diagnostics: list[dict[str, Any]] = field(default_factory=list)
    evidence: list[EvidenceItem] = field(default_factory=list)
    qualified_evidence_ids: list[str] = field(default_factory=list)
    unqualified_evidence_ids: list[str] = field(default_factory=list)
    gate_decisions: list[GateDecision] = field(default_factory=list)
    action_results: list[str] = field(default_factory=list)
    verification_notes: list[str] = field(default_factory=list)
    claim_review: dict[str, Any] = field(default_factory=dict)
    pending_consolidation: list[str] = field(default_factory=list)
    evidence_consolidation_proposals: list[dict[str, Any]] = field(default_factory=list)
    answer: str = ""
    stage_trace: list[str] = field(default_factory=list)
    stage_events: list[dict[str, Any]] = field(default_factory=list)
    _node_results: dict[str, NodeResult] = field(default_factory=dict, init=False, repr=False, compare=False)

    @property
    def node_results(self) -> Mapping[str, NodeResult]:
        return MappingProxyType(self._node_results)

    def record_node_result(self, result: NodeResult) -> None:
        if not isinstance(result, NodeResult):
            raise AgentStateNodeResultError(
                "node result must be a NodeResult",
                code=AGENT_STATE_NODE_RESULT_INVALID,
                field="result",
            )
        node_id = result.node_id
        if node_id in self._node_results:
            raise AgentStateNodeResultError(
                "node result already exists",
                code=AGENT_STATE_NODE_RESULT_DUPLICATE,
                field="node_id",
            )
        self._node_results[node_id] = result

    def get_node_result(self, node_id: str) -> NodeResult | None:
        try:
            _require_node_result_id(node_id)
        except NodeResultError as exc:
            raise AgentStateNodeResultError(
                "node id is invalid",
                code=AGENT_STATE_NODE_ID_INVALID,
                field="node_id",
            ) from exc
        return self._node_results.get(node_id)

    def completed_node_outputs(self) -> dict[str, Any]:
        return {
            node_id: result.output
            for node_id, result in self._node_results.items()
            if result.status == "completed"
        }

    def node_result_summaries(self) -> list[dict[str, Any]]:
        return [result.safe_to_dict() for result in self._node_results.values()]


@dataclass(frozen=True)
class WorkflowResult:
    answer: str
    state: AgentState
    stage_trace: list[str]
    evidence: list[EvidenceItem]
    gate_decisions: list[GateDecision]


@dataclass(frozen=True)
class MemoryWriteResult:
    partition: str
    key: str
    decision: GateDecision
    path: Path | None = None


@dataclass(frozen=True)
class EvolutionProposal:
    proposal_id: str
    target: str
    path: Path
    status: str
    evidence_ids: list[str]


@dataclass(frozen=True)
class RuntimeHandle:
    backend: str
    invoke: Callable[[dict[str, Any]], Any]


@dataclass(frozen=True)
class SkillMetadata:
    name: str
    description: str
    path: Path


def _require_node_result_mapping(value: Any, field_name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise NodeResultError("expected JSON object", code=NODE_RESULT_INVALID, field=field_name)
    return value


def _reject_node_result_unknown_fields(data: dict[str, Any], allowed: set[str], field_name: str) -> None:
    unknown = set(data) - allowed
    if unknown:
        raise NodeResultError("unknown field is not allowed", code=NODE_RESULT_INVALID, field=field_name)


def _required_node_result_string(data: dict[str, Any], field_name: str) -> str:
    value = data[field_name]
    if not isinstance(value, str):
        raise NodeResultError("expected string", code=NODE_RESULT_INVALID, field=field_name)
    return value


def _optional_node_result_string(data: dict[str, Any], field_name: str) -> str | None:
    value = data[field_name]
    if value is None:
        return None
    if not isinstance(value, str):
        raise NodeResultError("expected string or null", code=NODE_RESULT_INVALID, field=field_name)
    return value


def _require_node_result_id(value: Any) -> str:
    if not isinstance(value, str) or not _NODE_RESULT_ID.fullmatch(value):
        raise NodeResultError("node id is invalid", code=NODE_RESULT_NODE_ID_INVALID, field="node_id")
    return value


def _require_node_result_literal(value: Any, allowed: frozenset[str], field_name: str, code: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise NodeResultError("unexpected literal value", code=code, field=field_name)
    return value


def _require_node_result_max_bytes(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise NodeResultError("expected positive integer limit", code=NODE_RESULT_LIMIT_INVALID, field="max_serialized_bytes")
    return value


def _require_sha256_hex(value: Any, field_name: str, code: str) -> str:
    if not isinstance(value, str) or _SHA256_HEX.fullmatch(value) is None:
        raise NodeResultError("expected sha256 hex digest", code=code, field=field_name)
    return value


def _validate_node_result_persistence_policy(sensitivity: str, persist: str) -> None:
    if sensitivity == "sensitive" and persist == "inline":
        raise NodeResultError(
            "sensitive output must not persist inline",
            code=NODE_RESULT_PERSISTENCE_POLICY_VIOLATION,
            field="persist",
        )


def _normalize_utc_iso_timestamp(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise NodeResultError("timestamp must be a UTC ISO 8601 string", code=NODE_RESULT_TIMESTAMP_INVALID, field="created_at")
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise NodeResultError("timestamp must be a valid UTC ISO 8601 string", code=NODE_RESULT_TIMESTAMP_INVALID, field="created_at") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise NodeResultError("timestamp must use UTC timezone", code=NODE_RESULT_TIMESTAMP_INVALID, field="created_at")
    return parsed.astimezone(timezone.utc).replace(microsecond=parsed.microsecond).isoformat().replace("+00:00", "Z")


def _canonical_node_result_json(
    value: Any,
    *,
    invalid_code: str,
    too_large_code: str,
    max_serialized_bytes: int,
) -> tuple[str, int]:
    _require_node_result_max_bytes(max_serialized_bytes)
    _assert_node_result_json_value(value, invalid_code)
    try:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise NodeResultError("value must be JSON compatible", code=invalid_code) from exc
    size = len(text.encode("utf-8"))
    if size > max_serialized_bytes:
        raise NodeResultError("serialized value exceeds size limit", code=too_large_code, field="output")
    return text, size


def _assert_node_result_json_value(value: Any, code: str) -> None:
    if value is None or isinstance(value, (str, bool)):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if value != value or value in {float("inf"), float("-inf")}:
            raise NodeResultError("non-finite numbers are not allowed", code=code)
        return
    if isinstance(value, list):
        for item in value:
            _assert_node_result_json_value(item, code)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise NodeResultError("object keys must be strings", code=code)
            _assert_node_result_json_value(item, code)
        return
    raise NodeResultError("value must be JSON compatible", code=code)
