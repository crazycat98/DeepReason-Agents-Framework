from __future__ import annotations

import difflib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from reasoning_agent_template.models import GateDecision, stable_hash, utc_now


WORKFLOW_SPEC_VERSION = "1.0"
DEFAULT_WORKFLOW_SPEC_PATH = Path("configs/workflows/default.workflow.json")
DEFAULT_DRAFT_PATH = Path("configs/workflows/default.workflow.draft.json")
PROPOSAL_DIR = Path("configs/workflows/proposals")
SUPPORTED_HANDLER_KINDS = {"builtin", "plugin_tool"}
WORKFLOW_MAPPING_INVALID = "workflow_mapping_invalid"
WORKFLOW_MAPPING_PATH_INVALID = "workflow_mapping_path_invalid"
WORKFLOW_MAPPING_TARGET_INVALID = "workflow_mapping_target_invalid"
WORKFLOW_MAPPING_TARGET_DUPLICATE = "workflow_mapping_target_duplicate"
WORKFLOW_MAPPING_SOURCE_KIND_INVALID = "workflow_mapping_source_kind_invalid"
WORKFLOW_MAPPING_SOURCE_NODE_UNKNOWN = "workflow_mapping_source_node_unknown"
WORKFLOW_MAPPING_SELF_REFERENCE = "workflow_mapping_self_reference"
WORKFLOW_MAPPING_FORWARD_REFERENCE = "workflow_mapping_forward_reference"
WORKFLOW_MAPPING_OUTPUT_UNDECLARED = "workflow_mapping_output_undeclared"
WORKFLOW_MAPPING_DEFAULT_INVALID = "workflow_mapping_default_invalid"
WORKFLOW_MAPPING_LITERAL_INVALID = "workflow_mapping_literal_invalid"
WORKFLOW_MAPPING_LIMIT_EXCEEDED = "workflow_mapping_limit_exceeded"
WORKFLOW_INPUT_SPEC_REQUIRED = "workflow_input_spec_required"
WORKFLOW_NODE_OUTPUT_INVALID = "workflow_node_output_invalid"
WORKFLOW_SENSITIVITY_LEVELS = {"public", "internal", "sensitive"}
WORKFLOW_VALUE_SOURCE_KINDS = {"workflow_input", "node_output", "literal"}
WORKFLOW_NODE_OUTPUT_PERSIST_MODES = {"none", "hash", "inline", "reference"}
DEFAULT_MAPPING_MAX_SERIALIZED_BYTES = 262144
MAX_WORKFLOW_BINDINGS_PER_NODE = 64
BUILTIN_STAGE_HANDLERS = {
    "intake",
    "plan",
    "retrieve",
    "reason",
    "evidence_audit",
    "gate",
    "act_or_answer",
    "verify",
    "consolidate",
    "respond",
    "passthrough",
    "review_note",
    "claim_check",
}


_MISSING = object()


class WorkflowMappingError(ValueError):
    def __init__(self, message: str, *, code: str = WORKFLOW_MAPPING_INVALID, field: str | None = None):
        super().__init__(f"{code}: {message}")
        self.message = message
        self.code = code
        self.field = field

    def to_validation_error(self) -> str:
        if self.field:
            return f"{self.code}: {self.field}: {self.message}"
        return f"{self.code}: {self.message}"


@dataclass(frozen=True)
class WorkflowInputSpec:
    schema: dict[str, Any]
    sensitivity: str = "sensitive"
    sensitive_paths: tuple[str, ...] = ()
    max_serialized_bytes: int = DEFAULT_MAPPING_MAX_SERIALIZED_BYTES

    def __post_init__(self) -> None:
        object.__setattr__(self, "schema", _clone_json_object(self.schema, "schema"))
        object.__setattr__(self, "sensitive_paths", tuple(self.sensitive_paths))
        self.validate()

    def validate(self) -> None:
        _require_literal(self.sensitivity, WORKFLOW_SENSITIVITY_LEVELS, "sensitivity", WORKFLOW_MAPPING_INVALID)
        _require_positive_int(self.max_serialized_bytes, "max_serialized_bytes", WORKFLOW_MAPPING_LIMIT_EXCEEDED)
        _validate_json_value(self.schema, "schema", max_serialized_bytes=self.max_serialized_bytes)
        _validate_pointer_tuple(self.sensitive_paths, "sensitive_paths")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": _clone_json_value(self.schema, "schema"),
            "sensitivity": self.sensitivity,
            "sensitive_paths": list(self.sensitive_paths),
            "max_serialized_bytes": self.max_serialized_bytes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkflowInputSpec":
        _require_mapping(data, "workflow input spec")
        _reject_unknown_fields(
            data,
            {"schema", "sensitivity", "sensitive_paths", "max_serialized_bytes"},
            "workflow input spec",
        )
        return cls(
            schema=_required_json_object_field(data, "schema"),
            sensitivity=_optional_string_value(data, "sensitivity", "sensitive"),
            sensitive_paths=_optional_string_tuple_field(data, "sensitive_paths"),
            max_serialized_bytes=_optional_positive_int_field(
                data,
                "max_serialized_bytes",
                DEFAULT_MAPPING_MAX_SERIALIZED_BYTES,
            ),
        )


@dataclass(frozen=True)
class WorkflowValueSource:
    kind: str
    path: str | None = None
    node_id: str | None = None
    value: Any = _MISSING

    def __post_init__(self) -> None:
        if self.value is not _MISSING:
            object.__setattr__(self, "value", _clone_json_value(self.value, "value"))
        self.validate()

    def validate(self) -> None:
        _require_literal(self.kind, WORKFLOW_VALUE_SOURCE_KINDS, "kind", WORKFLOW_MAPPING_SOURCE_KIND_INVALID)
        if self.kind == "workflow_input":
            _require_json_pointer(self.path, "path")
            if self.node_id is not None or self.value is not _MISSING:
                raise WorkflowMappingError(
                    "workflow_input sources may only declare path",
                    code=WORKFLOW_MAPPING_INVALID,
                    field="source",
                )
        elif self.kind == "node_output":
            _require_non_empty_string(self.node_id, "node_id", WORKFLOW_MAPPING_INVALID)
            _require_json_pointer(self.path, "path")
            if self.value is not _MISSING:
                raise WorkflowMappingError(
                    "node_output sources must not declare literal value",
                    code=WORKFLOW_MAPPING_INVALID,
                    field="source",
                )
        elif self.kind == "literal":
            if self.value is _MISSING:
                raise WorkflowMappingError("literal sources require value", code=WORKFLOW_MAPPING_LITERAL_INVALID, field="value")
            if self.path is not None or self.node_id is not None:
                raise WorkflowMappingError(
                    "literal sources may only declare value",
                    code=WORKFLOW_MAPPING_INVALID,
                    field="source",
                )
            _validate_json_value(self.value, "value", max_serialized_bytes=DEFAULT_MAPPING_MAX_SERIALIZED_BYTES)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"kind": self.kind}
        if self.path is not None:
            payload["path"] = self.path
        if self.node_id is not None:
            payload["node_id"] = self.node_id
        if self.value is not _MISSING:
            payload["value"] = _clone_json_value(self.value, "value")
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkflowValueSource":
        _require_mapping(data, "workflow value source")
        _reject_unknown_fields(data, {"kind", "path", "node_id", "value"}, "workflow value source")
        value = data["value"] if "value" in data else _MISSING
        return cls(
            kind=_required_string_field(data, "kind"),
            path=_optional_string_field(data, "path"),
            node_id=_optional_string_field(data, "node_id"),
            value=value,
        )


@dataclass(frozen=True)
class WorkflowInputBinding:
    target: str
    source: WorkflowValueSource
    required: bool = True
    default: Any = _MISSING

    def __post_init__(self) -> None:
        if isinstance(self.source, dict):
            object.__setattr__(self, "source", WorkflowValueSource.from_dict(self.source))
        if self.default is not _MISSING:
            object.__setattr__(self, "default", _clone_json_value(self.default, "default"))
        self.validate()

    def validate(self) -> None:
        if not isinstance(self.target, str) or not _VALID_TARGET.match(self.target):
            raise WorkflowMappingError(
                "binding target must be a top-level tool payload name",
                code=WORKFLOW_MAPPING_TARGET_INVALID,
                field="target",
            )
        if not isinstance(self.source, WorkflowValueSource):
            raise WorkflowMappingError("source must be a WorkflowValueSource", code=WORKFLOW_MAPPING_INVALID, field="source")
        if not isinstance(self.required, bool):
            raise WorkflowMappingError("required must be boolean", code=WORKFLOW_MAPPING_INVALID, field="required")
        if self.required and self.default is not _MISSING:
            raise WorkflowMappingError(
                "required bindings must not declare default",
                code=WORKFLOW_MAPPING_DEFAULT_INVALID,
                field="default",
            )
        if self.source.kind == "literal" and self.default is not _MISSING:
            raise WorkflowMappingError(
                "literal bindings must not declare default",
                code=WORKFLOW_MAPPING_DEFAULT_INVALID,
                field="default",
            )
        if self.default is not _MISSING:
            _validate_json_value(self.default, "default", max_serialized_bytes=DEFAULT_MAPPING_MAX_SERIALIZED_BYTES)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "target": self.target,
            "source": self.source.to_dict(),
            "required": self.required,
        }
        if self.default is not _MISSING:
            payload["default"] = _clone_json_value(self.default, "default")
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkflowInputBinding":
        _require_mapping(data, "workflow input binding")
        _reject_unknown_fields(data, {"target", "source", "required", "default"}, "workflow input binding")
        default = data["default"] if "default" in data else _MISSING
        return cls(
            target=_required_string_field(data, "target"),
            source=WorkflowValueSource.from_dict(_required_json_object_field(data, "source")),
            required=_optional_bool_field(data, "required", True),
            default=default,
        )


@dataclass(frozen=True)
class WorkflowNodeOutputSpec:
    schema: dict[str, Any]
    sensitivity: str = "internal"
    persist: str = "hash"
    expose_in_trace: bool = False
    max_serialized_bytes: int = DEFAULT_MAPPING_MAX_SERIALIZED_BYTES

    def __post_init__(self) -> None:
        object.__setattr__(self, "schema", _clone_json_object(self.schema, "schema"))
        self.validate()

    def validate(self) -> None:
        _require_literal(self.sensitivity, WORKFLOW_SENSITIVITY_LEVELS, "sensitivity", WORKFLOW_NODE_OUTPUT_INVALID)
        _require_literal(self.persist, WORKFLOW_NODE_OUTPUT_PERSIST_MODES, "persist", WORKFLOW_NODE_OUTPUT_INVALID)
        if not isinstance(self.expose_in_trace, bool):
            raise WorkflowMappingError("expose_in_trace must be boolean", code=WORKFLOW_NODE_OUTPUT_INVALID, field="expose_in_trace")
        _require_positive_int(self.max_serialized_bytes, "max_serialized_bytes", WORKFLOW_MAPPING_LIMIT_EXCEEDED)
        _validate_json_value(self.schema, "schema", max_serialized_bytes=self.max_serialized_bytes)
        if self.sensitivity == "sensitive" and self.persist == "inline":
            raise WorkflowMappingError("sensitive output must not persist inline", code=WORKFLOW_NODE_OUTPUT_INVALID, field="persist")
        if self.sensitivity in {"internal", "sensitive"} and self.expose_in_trace:
            raise WorkflowMappingError(
                "internal or sensitive output must not be exposed in trace",
                code=WORKFLOW_NODE_OUTPUT_INVALID,
                field="expose_in_trace",
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": _clone_json_value(self.schema, "schema"),
            "sensitivity": self.sensitivity,
            "persist": self.persist,
            "expose_in_trace": self.expose_in_trace,
            "max_serialized_bytes": self.max_serialized_bytes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkflowNodeOutputSpec":
        _require_mapping(data, "workflow node output spec")
        _reject_unknown_fields(
            data,
            {"schema", "sensitivity", "persist", "expose_in_trace", "max_serialized_bytes"},
            "workflow node output spec",
        )
        return cls(
            schema=_required_json_object_field(data, "schema"),
            sensitivity=_optional_string_value(data, "sensitivity", "internal"),
            persist=_optional_string_value(data, "persist", "hash"),
            expose_in_trace=_optional_bool_field(data, "expose_in_trace", False),
            max_serialized_bytes=_optional_positive_int_field(
                data,
                "max_serialized_bytes",
                DEFAULT_MAPPING_MAX_SERIALIZED_BYTES,
            ),
        )


@dataclass(frozen=True)
class WorkflowNodeSpec:
    id: str
    label: str
    agent: str
    description: str
    work: str
    input_contract: str
    output_contract: str
    handler_kind: str = "builtin"
    handler: str = ""
    checkpoint: bool = False
    gate_policy: dict[str, Any] = field(default_factory=dict)
    ui: dict[str, Any] = field(default_factory=dict)
    input_bindings: tuple[WorkflowInputBinding, ...] | None = None
    output_spec: WorkflowNodeOutputSpec | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "gate_policy", dict(self.gate_policy))
        object.__setattr__(self, "ui", dict(self.ui))
        if self.input_bindings is not None:
            object.__setattr__(
                self,
                "input_bindings",
                tuple(WorkflowInputBinding.from_dict(item) if isinstance(item, dict) else item for item in self.input_bindings),
            )
        if isinstance(self.output_spec, dict):
            object.__setattr__(self, "output_spec", WorkflowNodeOutputSpec.from_dict(self.output_spec))
        self.validate()

    @property
    def mapping_mode(self) -> str:
        return "legacy" if self.input_bindings is None else "declared"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkflowNodeSpec":
        _require_mapping(data, "workflow node spec")
        node_id = str(data.get("id", "")).strip()
        input_bindings = data.get("input_bindings", None)
        if input_bindings is not None and not isinstance(input_bindings, list):
            raise WorkflowMappingError("input_bindings must be an array", code=WORKFLOW_MAPPING_INVALID, field="input_bindings")
        output_spec = data.get("output_spec", None)
        if output_spec is not None and not isinstance(output_spec, dict):
            raise WorkflowMappingError("output_spec must be an object", code=WORKFLOW_NODE_OUTPUT_INVALID, field="output_spec")
        return cls(
            id=node_id,
            label=str(data.get("label") or node_id),
            agent=str(data.get("agent") or "coordinator"),
            description=str(data.get("description") or ""),
            work=str(data.get("work") or data.get("description") or ""),
            input_contract=str(data.get("input_contract") or data.get("input") or ""),
            output_contract=str(data.get("output_contract") or data.get("output") or ""),
            handler_kind=str(data.get("handler_kind") or "builtin"),
            handler=str(data.get("handler") or node_id),
            checkpoint=bool(data.get("checkpoint", False)),
            gate_policy=dict(data.get("gate_policy") or {}),
            ui=dict(data.get("ui") or {}),
            input_bindings=None if input_bindings is None else tuple(WorkflowInputBinding.from_dict(item) for item in input_bindings),
            output_spec=None if output_spec is None else WorkflowNodeOutputSpec.from_dict(output_spec),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.input_bindings is None:
            payload.pop("input_bindings", None)
        else:
            payload["input_bindings"] = [binding.to_dict() for binding in self.input_bindings]
        if self.output_spec is None:
            payload.pop("output_spec", None)
        else:
            payload["output_spec"] = self.output_spec.to_dict()
        return payload

    def validate(self) -> None:
        _require_non_empty_string(self.id, "id", WORKFLOW_MAPPING_INVALID)
        if self.input_bindings is not None:
            if len(self.input_bindings) > MAX_WORKFLOW_BINDINGS_PER_NODE:
                raise WorkflowMappingError(
                    "too many workflow input bindings",
                    code=WORKFLOW_MAPPING_LIMIT_EXCEEDED,
                    field="input_bindings",
                )
            targets: set[str] = set()
            for binding in self.input_bindings:
                if not isinstance(binding, WorkflowInputBinding):
                    raise WorkflowMappingError("input_bindings must contain WorkflowInputBinding items", code=WORKFLOW_MAPPING_INVALID, field="input_bindings")
                if binding.target in targets:
                    raise WorkflowMappingError(
                        "duplicate binding target",
                        code=WORKFLOW_MAPPING_TARGET_DUPLICATE,
                        field="target",
                    )
                targets.add(binding.target)
        if self.output_spec is not None and not isinstance(self.output_spec, WorkflowNodeOutputSpec):
            raise WorkflowMappingError("output_spec must be a WorkflowNodeOutputSpec", code=WORKFLOW_NODE_OUTPUT_INVALID, field="output_spec")


@dataclass(frozen=True)
class WorkflowEdgeSpec:
    id: str
    from_node: str
    to_node: str
    type: str = "flow"
    condition: str = ""
    handoff_contract: dict[str, Any] = field(default_factory=dict)
    gate_policy: dict[str, Any] = field(default_factory=dict)
    planner_contract: dict[str, Any] = field(default_factory=dict)
    reviewer_required: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkflowEdgeSpec":
        from_node = str(data.get("from") or data.get("from_node") or "").strip()
        to_node = str(data.get("to") or data.get("to_node") or "").strip()
        edge_id = str(data.get("id") or f"{from_node}->{to_node}").strip()
        return cls(
            id=edge_id,
            from_node=from_node,
            to_node=to_node,
            type=str(data.get("type") or "flow"),
            condition=str(data.get("condition") or data.get("label") or ""),
            handoff_contract=dict(data.get("handoff_contract") or {}),
            gate_policy=dict(data.get("gate_policy") or {}),
            planner_contract=dict(data.get("planner_contract") or {}),
            reviewer_required=bool(data.get("reviewer_required", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["from"] = data.pop("from_node")
        data["to"] = data.pop("to_node")
        return data


@dataclass(frozen=True)
class WorkflowValidation:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    requires_code: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WorkflowSpec:
    version: str
    name: str
    revision: str
    start_node: str
    terminal_nodes: list[str]
    nodes: list[WorkflowNodeSpec]
    edges: list[WorkflowEdgeSpec]
    protected_nodes: list[str] = field(default_factory=list)
    input_spec: WorkflowInputSpec | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "terminal_nodes", list(self.terminal_nodes))
        object.__setattr__(self, "nodes", list(self.nodes))
        object.__setattr__(self, "edges", list(self.edges))
        object.__setattr__(self, "protected_nodes", list(self.protected_nodes))
        if isinstance(self.input_spec, dict):
            object.__setattr__(self, "input_spec", WorkflowInputSpec.from_dict(self.input_spec))
        self.validate()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkflowSpec":
        _require_mapping(data, "workflow spec")
        nodes = [WorkflowNodeSpec.from_dict(item) for item in data.get("nodes", [])]
        edges = [WorkflowEdgeSpec.from_dict(item) for item in data.get("edges", [])]
        return cls(
            version=str(data.get("version") or WORKFLOW_SPEC_VERSION),
            name=str(data.get("name") or "default"),
            revision=str(data.get("revision") or "dev"),
            start_node=str(data.get("start_node") or (nodes[0].id if nodes else "")),
            terminal_nodes=[str(item) for item in data.get("terminal_nodes", [])],
            nodes=nodes,
            edges=edges,
            protected_nodes=[str(item) for item in data.get("protected_nodes", [])],
            input_spec=None if data.get("input_spec") is None else WorkflowInputSpec.from_dict(data["input_spec"]),
        )

    @classmethod
    def default(cls) -> "WorkflowSpec":
        return cls.from_dict(DEFAULT_WORKFLOW_SPEC)

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "version": self.version,
            "name": self.name,
            "revision": self.revision,
            "start_node": self.start_node,
            "terminal_nodes": list(self.terminal_nodes),
            "protected_nodes": list(self.protected_nodes),
            "nodes": [node.to_dict() for node in self.nodes],
            "edges": [edge.to_dict() for edge in self.edges],
        }
        if self.input_spec is not None:
            payload["input_spec"] = self.input_spec.to_dict()
        return payload

    def node_map(self) -> dict[str, WorkflowNodeSpec]:
        return {node.id: node for node in self.nodes}

    def node_ids(self) -> list[str]:
        return [node.id for node in self.nodes]

    def checkpoints(self) -> list[str]:
        return [node.id for node in self.nodes if node.checkpoint]

    def execution_nodes(self) -> list[WorkflowNodeSpec]:
        return list(self.nodes)

    def execution_contract_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "input_spec": self.input_spec.to_dict() if self.input_spec else None,
            "nodes": [
                {
                    "id": node.id,
                    "node_type": node.handler_kind,
                    "handler_kind": node.handler_kind,
                    "handler": node.handler,
                    "checkpoint": node.checkpoint,
                    "gate_policy": _clone_json_value(node.gate_policy, "gate_policy"),
                    "input_bindings": None
                    if node.input_bindings is None
                    else [binding.to_dict() for binding in node.input_bindings],
                    "output_spec": None if node.output_spec is None else node.output_spec.to_dict(),
                }
                for node in self.nodes
            ],
        }

    def execution_contract_hash(self) -> str:
        return stable_hash(_canonical_json(self.execution_contract_dict()))

    def stage_agents(self) -> dict[str, str]:
        return {node.id: node.agent for node in self.nodes}

    def validate(
        self,
        *,
        known_builtin_handlers: set[str] | None = None,
        base: "WorkflowSpec | None" = None,
    ) -> WorkflowValidation:
        known = known_builtin_handlers or BUILTIN_STAGE_HANDLERS
        errors: list[str] = []
        warnings: list[str] = []
        requires_code: list[str] = []

        if self.version != WORKFLOW_SPEC_VERSION:
            errors.append(f"unsupported workflow spec version: {self.version}")
        if not self.nodes:
            errors.append("workflow must contain at least one node")
        duplicate_nodes = _duplicates(node.id for node in self.nodes)
        duplicate_edges = _duplicates(edge.id for edge in self.edges)
        errors.extend(f"duplicate node id: {node_id}" for node_id in duplicate_nodes)
        errors.extend(f"duplicate edge id: {edge_id}" for edge_id in duplicate_edges)

        ids = {node.id for node in self.nodes}
        node_map = self.node_map()
        for node in self.nodes:
            if not _VALID_ID.match(node.id):
                errors.append(f"invalid node id: {node.id}")
            if node.handler_kind not in SUPPORTED_HANDLER_KINDS:
                errors.append(f"unsupported handler_kind for {node.id}: {node.handler_kind}")
            if node.handler_kind == "builtin" and node.handler not in known:
                requires_code.append(f"node {node.id} requires builtin handler: {node.handler}")
            if node.handler_kind == "plugin_tool" and not node.handler:
                errors.append(f"plugin_tool node {node.id} must declare handler")

        if self.start_node not in ids:
            errors.append(f"start_node is missing from nodes: {self.start_node}")
        for terminal in self.terminal_nodes:
            if terminal not in ids:
                errors.append(f"terminal node is missing from nodes: {terminal}")
        for protected in self.protected_nodes:
            if protected not in ids:
                errors.append(f"protected node is missing from nodes: {protected}")

        for edge in self.edges:
            if not edge.from_node or not edge.to_node:
                errors.append(f"edge {edge.id} must declare from and to")
            if edge.from_node not in ids:
                errors.append(f"edge {edge.id} references missing from node: {edge.from_node}")
            if edge.to_node not in ids:
                errors.append(f"edge {edge.id} references missing to node: {edge.to_node}")

        for node in self.nodes:
            if node.input_bindings:
                for binding in node.input_bindings:
                    if binding.source.kind == "workflow_input":
                        if self.input_spec is None:
                            errors.append(f"{WORKFLOW_INPUT_SPEC_REQUIRED}: node {node.id}")
                        _validate_json_pointer(binding.source.path, errors, field=f"{node.id}.{binding.target}")
                    elif binding.source.kind == "node_output":
                        source_node = node_map.get(binding.source.node_id or "")
                        if source_node is None:
                            errors.append(f"{WORKFLOW_MAPPING_SOURCE_NODE_UNKNOWN}: {binding.source.node_id}")
                        else:
                            if source_node.id == node.id:
                                errors.append(f"{WORKFLOW_MAPPING_SELF_REFERENCE}: {node.id}")
                            if _node_index(source_node.id, self.nodes) >= _node_index(node.id, self.nodes):
                                errors.append(f"{WORKFLOW_MAPPING_FORWARD_REFERENCE}: {source_node.id}->{node.id}")
                            if source_node.output_spec is None:
                                errors.append(f"{WORKFLOW_MAPPING_OUTPUT_UNDECLARED}: {source_node.id}")

        if not errors and self.start_node in ids:
            reachable = _reachable_nodes(self.start_node, self.edges)
            unreachable = sorted(ids - reachable)
            if unreachable:
                errors.append(f"unreachable nodes from start_node: {', '.join(unreachable)}")
            terminal_reachable = [terminal for terminal in self.terminal_nodes if terminal in reachable]
            if self.terminal_nodes and not terminal_reachable:
                errors.append("no terminal node is reachable from start_node")

        if base is not None:
            missing_protected = [node_id for node_id in base.protected_nodes if node_id not in ids]
            errors.extend(f"protected node cannot be deleted: {node_id}" for node_id in missing_protected)
            for node_id in base.protected_nodes:
                current = self.node_map().get(node_id)
                original = base.node_map().get(node_id)
                if current and original and current.handler != original.handler:
                    warnings.append(f"protected node handler changed: {node_id}")

        return WorkflowValidation(
            ok=not errors and not requires_code,
            errors=errors,
            warnings=warnings,
            requires_code=requires_code,
        )


class WorkflowSpecStore:
    def __init__(self, workspace_root: str | Path, config: dict[str, Any] | None = None):
        self.workspace_root = Path(workspace_root)
        self.config = dict(config or {})
        self.spec_path = _resolve_workspace_path(
            self.workspace_root,
            self.config.get("workflow_spec") or DEFAULT_WORKFLOW_SPEC_PATH,
        )
        self.draft_path = _resolve_workspace_path(
            self.workspace_root,
            self.config.get("workflow_draft") or DEFAULT_DRAFT_PATH,
        )
        self.proposal_dir = _resolve_workspace_path(
            self.workspace_root,
            self.config.get("workflow_proposal_dir") or PROPOSAL_DIR,
        )

    def load(self) -> WorkflowSpec:
        if self.spec_path.exists():
            return _read_spec(self.spec_path)
        return WorkflowSpec.default()

    def load_draft(self) -> WorkflowSpec | None:
        if not self.draft_path.exists():
            return None
        return _read_spec(self.draft_path)

    def save_draft(self, spec: WorkflowSpec) -> dict[str, Any]:
        self.draft_path.parent.mkdir(parents=True, exist_ok=True)
        _write_json(self.draft_path, spec.to_dict())
        validation = spec.validate(base=self.load())
        return {"path": str(self.draft_path), "spec": spec.to_dict(), "validation": validation.to_dict()}

    def clear_draft(self) -> None:
        if self.draft_path.exists():
            self.draft_path.unlink()

    def create_proposal(self, spec: WorkflowSpec | None = None) -> dict[str, Any]:
        base = self.load()
        candidate = spec or self.load_draft()
        if candidate is None:
            raise ValueError("workflow draft is required before creating a proposal")
        validation = candidate.validate(base=base)
        draft_hash = stable_hash(_canonical_json(candidate.to_dict()))
        proposal_id = f"wfp_{draft_hash[:12]}"
        target_relative = self.spec_path.relative_to(self.workspace_root).as_posix()
        proposal = {
            "proposal_id": proposal_id,
            "created_at": utc_now(),
            "status": "pending_approval",
            "draft_hash": draft_hash,
            "target_path": target_relative,
            "modified_files": [target_relative],
            "test_command": "$env:PYTHONPATH='src'; python -m unittest discover -s tests -v",
            "validation": validation.to_dict(),
            "diff_preview": workflow_diff(base, candidate),
            "spec": candidate.to_dict(),
            "gate_decision": GateDecision(
                gate_id=f"gate_{draft_hash[:12]}",
                risk_level="medium" if validation.requires_code else "low",
                status="interrupt",
                reasons=["workflow spec changes require explicit approval before code-modifier apply"],
                required_evidence=[],
            ).to_dict(),
        }
        self.proposal_dir.mkdir(parents=True, exist_ok=True)
        _write_json(self.proposal_dir / f"{proposal_id}.json", proposal)
        return proposal

    def load_proposal(self, proposal_id: str) -> dict[str, Any]:
        proposal_path = self._proposal_path(proposal_id)
        if not proposal_path.exists():
            raise FileNotFoundError(f"workflow proposal not found: {proposal_id}")
        return json.loads(proposal_path.read_text(encoding="utf-8"))

    def save_proposal(self, proposal: dict[str, Any]) -> None:
        proposal_id = str(proposal.get("proposal_id") or "")
        if not proposal_id:
            raise ValueError("proposal_id is required")
        self.proposal_dir.mkdir(parents=True, exist_ok=True)
        _write_json(self._proposal_path(proposal_id), proposal)

    def _proposal_path(self, proposal_id: str) -> Path:
        safe_id = re.sub(r"[^a-zA-Z0-9_.-]", "_", proposal_id)
        return self.proposal_dir / f"{safe_id}.json"


def load_workflow_spec(workspace_root: str | Path, runtime_config: dict[str, Any] | None = None) -> WorkflowSpec:
    return WorkflowSpecStore(workspace_root, runtime_config).load()


def workflow_diff(before: WorkflowSpec, after: WorkflowSpec) -> str:
    before_lines = _canonical_json(before.to_dict()).splitlines(keepends=True)
    after_lines = _canonical_json(after.to_dict()).splitlines(keepends=True)
    return "".join(
        difflib.unified_diff(
            before_lines,
            after_lines,
            fromfile="current.workflow.json",
            tofile="draft.workflow.json",
        )
    )


def _read_spec(path: Path) -> WorkflowSpec:
    return WorkflowSpec.from_dict(json.loads(path.read_text(encoding="utf-8")))


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(_canonical_json(data) + "\n", encoding="utf-8")


def _canonical_json(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)


def _resolve_workspace_path(workspace_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else workspace_root / path


def _duplicates(values: Any) -> list[str]:
    seen: set[str] = set()
    duplicates: list[str] = []
    for value in values:
        text = str(value)
        if text in seen and text not in duplicates:
            duplicates.append(text)
        seen.add(text)
    return duplicates


def _reachable_nodes(start_node: str, edges: list[WorkflowEdgeSpec]) -> set[str]:
    adjacency: dict[str, list[str]] = {}
    for edge in edges:
        adjacency.setdefault(edge.from_node, []).append(edge.to_node)
    reachable = {start_node}
    frontier = [start_node]
    while frontier:
        current = frontier.pop()
        for target in adjacency.get(current, []):
            if target not in reachable:
                reachable.add(target)
                frontier.append(target)
    return reachable


def _require_mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise WorkflowMappingError("expected object", field=field)
    return value


def _reject_unknown_fields(data: dict[str, Any], allowed: set[str], field: str) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise WorkflowMappingError("unknown fields are not allowed", field=field)


def _required_string_field(data: dict[str, Any], field: str) -> str:
    value = data.get(field)
    if not isinstance(value, str):
        raise WorkflowMappingError("expected string", field=field)
    return value


def _optional_string_field(data: dict[str, Any], field: str) -> str | None:
    value = data.get(field)
    if value is None:
        return None
    if not isinstance(value, str):
        raise WorkflowMappingError("expected string", field=field)
    return value


def _optional_string_value(data: dict[str, Any], field: str, default: str) -> str:
    if field not in data:
        return default
    value = data[field]
    if not isinstance(value, str):
        raise WorkflowMappingError("expected string", field=field)
    return value


def _required_json_object_field(data: dict[str, Any], field: str) -> dict[str, Any]:
    value = data.get(field)
    if not isinstance(value, dict):
        raise WorkflowMappingError("expected object", field=field)
    return _clone_json_object(value, field)


def _optional_bool_field(data: dict[str, Any], field: str, default: bool) -> bool:
    value = data.get(field, default)
    if not isinstance(value, bool):
        raise WorkflowMappingError("expected boolean", field=field)
    return value


def _optional_positive_int_field(data: dict[str, Any], field: str, default: int) -> int:
    value = data.get(field, default)
    return _require_positive_int(value, field, WORKFLOW_MAPPING_LIMIT_EXCEEDED)


def _optional_string_tuple_field(data: dict[str, Any], field: str) -> tuple[str, ...]:
    value = data.get(field, [])
    if not isinstance(value, list):
        raise WorkflowMappingError("expected array", field=field)
    return tuple(_require_json_pointer(item, field) for item in value)


def _require_non_empty_string(value: Any, field: str, code: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise WorkflowMappingError("expected non-empty string", code=code, field=field)
    return value


def _require_literal(value: Any, allowed: set[str], field: str, code: str = WORKFLOW_MAPPING_INVALID) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise WorkflowMappingError("unexpected literal value", code=code, field=field)
    return value


def _require_positive_int(value: Any, field: str, code: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise WorkflowMappingError("expected positive integer", code=code, field=field)
    return value


def _validate_json_value(value: Any, field: str, *, max_serialized_bytes: int) -> None:
    _assert_json_tree(value, field)
    try:
        payload = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise WorkflowMappingError("value must be JSON compatible", code=WORKFLOW_MAPPING_INVALID, field=field) from exc
    if len(payload.encode("utf-8")) > max_serialized_bytes:
        raise WorkflowMappingError("value exceeds size limit", code=WORKFLOW_MAPPING_LIMIT_EXCEEDED, field=field)


def _clone_json_value(value: Any, field: str) -> Any:
    _validate_json_value(value, field, max_serialized_bytes=DEFAULT_MAPPING_MAX_SERIALIZED_BYTES)
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")))


def _clone_json_object(value: dict[str, Any], field: str) -> dict[str, Any]:
    cloned = _clone_json_value(value, field)
    if not isinstance(cloned, dict):
        raise WorkflowMappingError("expected object", field=field)
    return cloned


def _require_json_pointer(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise WorkflowMappingError("expected json pointer string", code=WORKFLOW_MAPPING_PATH_INVALID, field=field)
    try:
        _validate_json_pointer_strict(value)
    except WorkflowMappingError as exc:
        raise WorkflowMappingError(exc.message, code=exc.code, field=field) from exc
    return value


def _validate_json_pointer(pointer: str, errors: list[str], field: str) -> None:
    try:
        _validate_json_pointer_strict(pointer)
    except WorkflowMappingError as exc:
        errors.append(f"{exc.code}: {field}: {exc.message}")


def _validate_json_pointer_strict(pointer: str) -> None:
    if not isinstance(pointer, str):
        raise WorkflowMappingError("expected json pointer string", code=WORKFLOW_MAPPING_PATH_INVALID)
    if pointer == "":
        return
    if len(pointer) > 512:
        raise WorkflowMappingError("json pointer is too long", code=WORKFLOW_MAPPING_PATH_INVALID)
    if not pointer.startswith("/"):
        raise WorkflowMappingError("json pointer must start with /", code=WORKFLOW_MAPPING_PATH_INVALID)
    if pointer in {"-", "*"} or "$" in pointer or ".." in pointer or "[" in pointer or "]" in pointer or "?" in pointer:
        raise WorkflowMappingError("unsupported pointer syntax", code=WORKFLOW_MAPPING_PATH_INVALID)
    tokens = pointer.split("/")[1:]
    if len(tokens) > 32:
        raise WorkflowMappingError("json pointer is too deep", code=WORKFLOW_MAPPING_PATH_INVALID)
    for token in tokens:
        if token == "-" or "*" in token or "(" in token or ")" in token:
            raise WorkflowMappingError("unsupported pointer syntax", code=WORKFLOW_MAPPING_PATH_INVALID)
        if any(ord(ch) < 32 for ch in token):
            raise WorkflowMappingError("unsupported pointer syntax", code=WORKFLOW_MAPPING_PATH_INVALID)
        i = 0
        while i < len(token):
            if token[i] == "~":
                if i + 1 >= len(token) or token[i + 1] not in {"0", "1"}:
                    raise WorkflowMappingError("unsupported pointer syntax", code=WORKFLOW_MAPPING_PATH_INVALID)
                i += 2
                continue
            i += 1


def _node_index(node_id: str, nodes: list[WorkflowNodeSpec]) -> int:
    for index, node in enumerate(nodes):
        if node.id == node_id:
            return index
    return -1


def _validate_pointer_tuple(paths: tuple[str, ...], field: str) -> None:
    seen: set[str] = set()
    for path in paths:
        _require_json_pointer(path, field)
        if path in seen:
            raise WorkflowMappingError("duplicate json pointer", code=WORKFLOW_MAPPING_PATH_INVALID, field=field)
        seen.add(path)


def _assert_json_tree(value: Any, field: str) -> None:
    if value is None or isinstance(value, (str, bool)):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise WorkflowMappingError("non-finite numbers are not allowed", code=WORKFLOW_MAPPING_INVALID, field=field)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise WorkflowMappingError("object keys must be strings", code=WORKFLOW_MAPPING_INVALID, field=field)
            _assert_json_tree(item, field)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _assert_json_tree(item, field)
        return
    raise WorkflowMappingError("value must be JSON compatible", code=WORKFLOW_MAPPING_INVALID, field=field)


_VALID_ID = re.compile(r"^[a-zA-Z][a-zA-Z0-9_:-]*$")
_VALID_TARGET = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


DEFAULT_WORKFLOW_SPEC: dict[str, Any] = {
    "version": WORKFLOW_SPEC_VERSION,
    "name": "default-heavy-reasoning-workflow",
    "revision": "baseline",
    "start_node": "intake",
    "terminal_nodes": ["respond"],
    "protected_nodes": [
        "intake",
        "plan",
        "retrieve",
        "reason",
        "evidence_audit",
        "gate",
        "act_or_answer",
        "verify",
        "consolidate",
        "respond",
    ],
    "nodes": [
        {
            "id": "intake",
            "label": "接收",
            "agent": "coordinator",
            "description": "接收目标并建立运行上下文",
            "work": "规范化用户目标，形成难度、风险和证据工作流上下文。",
            "input_contract": "用户问题",
            "output_contract": "规范化目标",
            "handler_kind": "builtin",
            "handler": "intake",
            "checkpoint": False,
        },
        {
            "id": "plan",
            "label": "计划",
            "agent": "planner",
            "description": "生成可审计的推理计划",
            "work": "根据路由和 reviewer 审查生成可执行计划。",
            "input_contract": "规范化目标",
            "output_contract": "计划步骤",
            "handler_kind": "builtin",
            "handler": "plan",
            "checkpoint": False,
        },
        {
            "id": "retrieve",
            "label": "检索",
            "agent": "retriever",
            "description": "检索本地知识库、外部论文和用户经验证据",
            "work": "按证据策略检索 RAG、论文、网页或用户经验证据。",
            "input_contract": "计划步骤",
            "output_contract": "证据候选",
            "handler_kind": "builtin",
            "handler": "retrieve",
            "checkpoint": True,
        },
        {
            "id": "reason",
            "label": "推理",
            "agent": "reasoner",
            "description": "基于证据生成草案答案",
            "work": "基于当前证据、记忆和计划生成答案草案。",
            "input_contract": "证据候选",
            "output_contract": "答案草案",
            "handler_kind": "builtin",
            "handler": "reason",
            "checkpoint": False,
        },
        {
            "id": "evidence_audit",
            "label": "证据审计",
            "agent": "critic",
            "description": "检查关键结论是否绑定证据",
            "work": "审计答案草案和证据状态，记录不足与合格证据。",
            "input_contract": "答案草案",
            "output_contract": "证据审计结果",
            "handler_kind": "builtin",
            "handler": "evidence_audit",
            "checkpoint": True,
        },
        {
            "id": "gate",
            "label": "门禁",
            "agent": "critic",
            "description": "执行风险、证据和审批门禁",
            "work": "根据风险、证据和审批策略作出 allow/interruption/deny。",
            "input_contract": "证据审计结果",
            "output_contract": "门禁决策",
            "handler_kind": "builtin",
            "handler": "gate",
            "checkpoint": True,
            "gate_policy": {"approval_action": "answer", "risk": "dynamic"},
        },
        {
            "id": "act_or_answer",
            "label": "行动/回答",
            "agent": "coordinator",
            "description": "根据门禁结果行动或回答",
            "work": "在门禁允许时发布答案，阻断时返回受限状态。",
            "input_contract": "门禁决策",
            "output_contract": "可发布结果",
            "handler_kind": "builtin",
            "handler": "act_or_answer",
            "checkpoint": False,
        },
        {
            "id": "verify",
            "label": "验证",
            "agent": "critic",
            "description": "验证状态、证据和输出一致性",
            "work": "检查输出、门禁和证据状态是否一致。",
            "input_contract": "可发布结果",
            "output_contract": "验证记录",
            "handler_kind": "builtin",
            "handler": "verify",
            "checkpoint": True,
        },
        {
            "id": "consolidate",
            "label": "沉淀",
            "agent": "memory",
            "description": "只生成记忆/演进候选，不直接写保护资产",
            "work": "把合格证据生成可审查沉淀提案，不直接改长期记忆或技能。",
            "input_contract": "验证记录",
            "output_contract": "沉淀候选",
            "handler_kind": "builtin",
            "handler": "consolidate",
            "checkpoint": True,
        },
        {
            "id": "respond",
            "label": "响应",
            "agent": "coordinator",
            "description": "输出最终答案和调试遥测",
            "work": "输出最终答案、参考文献索引和调试 payload。",
            "input_contract": "沉淀候选",
            "output_contract": "最终响应",
            "handler_kind": "builtin",
            "handler": "respond",
            "checkpoint": False,
        },
    ],
    "edges": [
        {
            "id": "intake_to_plan",
            "from": "intake",
            "to": "plan",
            "type": "flow",
            "condition": "normalized goal",
            "handoff_contract": {"payload": "routing + normalized_goal"},
            "reviewer_required": True,
        },
        {"id": "plan_to_retrieve", "from": "plan", "to": "retrieve", "type": "branch", "condition": "evidence required"},
        {"id": "plan_to_reason", "from": "plan", "to": "reason", "type": "branch", "condition": "routine path"},
        {"id": "retrieve_to_reason", "from": "retrieve", "to": "reason", "type": "flow", "condition": "evidence context"},
        {"id": "reason_to_evidence_audit", "from": "reason", "to": "evidence_audit", "type": "flow", "condition": "claim audit"},
        {"id": "evidence_audit_to_gate", "from": "evidence_audit", "to": "gate", "type": "flow", "condition": "audit result"},
        {"id": "evidence_audit_to_retrieve", "from": "evidence_audit", "to": "retrieve", "type": "retry", "condition": "evidence gap"},
        {"id": "gate_to_act_or_answer", "from": "gate", "to": "act_or_answer", "type": "flow", "condition": "gate decision"},
        {"id": "gate_to_retrieve", "from": "gate", "to": "retrieve", "type": "retry", "condition": "gate blocked"},
        {"id": "act_or_answer_to_verify", "from": "act_or_answer", "to": "verify", "type": "flow", "condition": "answer/action"},
        {"id": "verify_to_consolidate", "from": "verify", "to": "consolidate", "type": "flow", "condition": "verified output"},
        {"id": "verify_to_reason", "from": "verify", "to": "reason", "type": "revise", "condition": "verification failed"},
        {"id": "consolidate_to_respond", "from": "consolidate", "to": "respond", "type": "flow", "condition": "publishable result"},
        {"id": "consolidate_to_evidence_audit", "from": "consolidate", "to": "evidence_audit", "type": "loop", "condition": "proposal audit"},
    ],
}
