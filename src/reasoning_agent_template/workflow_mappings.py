from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Mapping

from reasoning_agent_template.models import stable_hash
from reasoning_agent_template.workflow_spec import (
    WorkflowInputBinding,
    WorkflowSpec,
)


WORKFLOW_MAPPING_CONTEXT_INVALID = "workflow_mapping_context_invalid"
WORKFLOW_MAPPING_NODE_UNKNOWN = "workflow_mapping_node_unknown"
WORKFLOW_MAPPING_LEGACY_NODE_UNSUPPORTED = "workflow_mapping_legacy_node_unsupported"
WORKFLOW_MAPPING_WORKFLOW_INPUT_REQUIRED = "workflow_mapping_workflow_input_required"
WORKFLOW_MAPPING_WORKFLOW_INPUT_INVALID = "workflow_mapping_workflow_input_invalid"
WORKFLOW_MAPPING_WORKFLOW_INPUT_TOO_LARGE = "workflow_mapping_workflow_input_too_large"
WORKFLOW_MAPPING_NODE_OUTPUT_MISSING = "workflow_mapping_node_output_missing"
WORKFLOW_MAPPING_NODE_OUTPUT_INVALID = "workflow_mapping_node_output_invalid"
WORKFLOW_MAPPING_NODE_OUTPUT_TOO_LARGE = "workflow_mapping_node_output_too_large"
WORKFLOW_MAPPING_PATH_NOT_FOUND = "workflow_mapping_path_not_found"
WORKFLOW_MAPPING_PATH_TYPE_MISMATCH = "workflow_mapping_path_type_mismatch"
WORKFLOW_MAPPING_ARRAY_INDEX_INVALID = "workflow_mapping_array_index_invalid"
WORKFLOW_MAPPING_ARRAY_INDEX_OUT_OF_RANGE = "workflow_mapping_array_index_out_of_range"
WORKFLOW_MAPPING_VALUE_INVALID = "workflow_mapping_value_invalid"
WORKFLOW_MAPPING_PAYLOAD_TOO_LARGE = "workflow_mapping_payload_too_large"
WORKFLOW_MAPPING_HASH_FAILED = "workflow_mapping_hash_failed"

_ARRAY_INDEX = re.compile(r"0|[1-9][0-9]*")
_MISSING = object()


class WorkflowMappingResolutionError(ValueError):
    def __init__(self, message: str, *, code: str, field: str | None = None):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.field = field


@dataclass(frozen=True)
class WorkflowPayloadResolution:
    node_id: str
    payload: dict[str, Any]
    payload_hash: str
    workflow_input_hash: str | None
    source_output_hashes: dict[str, str]
    resolved_targets: tuple[str, ...]
    omitted_targets: tuple[str, ...]
    mapping_mode: str = "declared"
    action_permitted: bool = False
    tool_schema_validated: bool = False
    dry_run_only: bool = True
    checkpoint_mutated: bool = False
    resume_supported: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "payload", _clone_json_value(self.payload, WORKFLOW_MAPPING_VALUE_INVALID))
        object.__setattr__(self, "source_output_hashes", dict(self.source_output_hashes))
        object.__setattr__(self, "resolved_targets", tuple(self.resolved_targets))
        object.__setattr__(self, "omitted_targets", tuple(self.omitted_targets))

    def safe_to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "payload_hash": self.payload_hash,
            "workflow_input_hash": self.workflow_input_hash,
            "source_output_hashes": dict(self.source_output_hashes),
            "source_node_ids": sorted(self.source_output_hashes),
            "resolved_targets": list(self.resolved_targets),
            "omitted_targets": list(self.omitted_targets),
            "payload_target_count": len(self.payload),
            "mapping_mode": self.mapping_mode,
            "action_permitted": self.action_permitted,
            "tool_schema_validated": self.tool_schema_validated,
            "dry_run_only": self.dry_run_only,
            "checkpoint_mutated": self.checkpoint_mutated,
            "resume_supported": self.resume_supported,
        }


def resolve_workflow_node_payload(
    workflow_spec: WorkflowSpec,
    node_id: str,
    *,
    workflow_input: Any,
    node_outputs: Mapping[str, Any],
    max_payload_bytes: int = 1_048_576,
) -> WorkflowPayloadResolution:
    if not isinstance(workflow_spec, WorkflowSpec):
        raise WorkflowMappingResolutionError(
            "workflow spec must be explicit",
            code=WORKFLOW_MAPPING_CONTEXT_INVALID,
            field="workflow_spec",
        )
    if not isinstance(node_id, str) or not node_id:
        raise WorkflowMappingResolutionError("node id is invalid", code=WORKFLOW_MAPPING_CONTEXT_INVALID, field="node_id")
    if not isinstance(node_outputs, Mapping) or isinstance(node_outputs, (str, bytes)):
        raise WorkflowMappingResolutionError(
            "node outputs must be an explicit mapping",
            code=WORKFLOW_MAPPING_CONTEXT_INVALID,
            field="node_outputs",
        )
    _require_positive_int(max_payload_bytes, "max_payload_bytes")

    nodes_by_id = {node.id: node for node in workflow_spec.nodes}
    node = nodes_by_id.get(node_id)
    if node is None:
        raise WorkflowMappingResolutionError("workflow node is not declared", code=WORKFLOW_MAPPING_NODE_UNKNOWN)
    if node.input_bindings is None:
        raise WorkflowMappingResolutionError(
            "legacy node payload builders are not supported",
            code=WORKFLOW_MAPPING_LEGACY_NODE_UNSUPPORTED,
        )

    bindings = tuple(node.input_bindings)
    uses_workflow_input = any(binding.source.kind == "workflow_input" for binding in bindings)
    workflow_input_hash = _prepare_workflow_input(workflow_spec, workflow_input, uses_workflow_input)
    referenced_output_hashes = _prepare_referenced_node_outputs(workflow_spec, node_id, node_outputs, bindings)

    payload: dict[str, Any] = {}
    resolved_targets: list[str] = []
    omitted_targets: list[str] = []

    for binding in bindings:
        try:
            value = _resolve_binding_value(binding, workflow_input=workflow_input, node_outputs=node_outputs)
        except _SourceMissing:
            default = _binding_default(binding)
            if binding.required:
                raise WorkflowMappingResolutionError(
                    "required mapping source is missing",
                    code=_missing_code_for_binding(binding),
                    field=binding.target,
                ) from None
            if default is _MISSING:
                omitted_targets.append(binding.target)
                continue
            value = _clone_json_value(default, WORKFLOW_MAPPING_VALUE_INVALID)
        except WorkflowMappingResolutionError as exc:
            if exc.code != WORKFLOW_MAPPING_PATH_NOT_FOUND or binding.required:
                raise
            default = _binding_default(binding)
            if default is _MISSING:
                omitted_targets.append(binding.target)
                continue
            value = _clone_json_value(default, WORKFLOW_MAPPING_VALUE_INVALID)
        payload[binding.target] = _clone_json_value(value, WORKFLOW_MAPPING_VALUE_INVALID)
        resolved_targets.append(binding.target)

    canonical_payload = _canonical_json_bytes(payload, WORKFLOW_MAPPING_VALUE_INVALID, WORKFLOW_MAPPING_PAYLOAD_TOO_LARGE, max_payload_bytes)
    payload_hash = _hash_bytes(canonical_payload)
    return WorkflowPayloadResolution(
        node_id=node_id,
        payload=payload,
        payload_hash=payload_hash,
        workflow_input_hash=workflow_input_hash,
        source_output_hashes=referenced_output_hashes,
        resolved_targets=tuple(resolved_targets),
        omitted_targets=tuple(omitted_targets),
    )


def _prepare_workflow_input(workflow_spec: WorkflowSpec, workflow_input: Any, used: bool) -> str | None:
    if not used:
        return None
    if workflow_spec.input_spec is None:
        raise WorkflowMappingResolutionError(
            "workflow input spec is required",
            code=WORKFLOW_MAPPING_WORKFLOW_INPUT_REQUIRED,
            field="workflow_input",
        )
    if workflow_input is None:
        raise WorkflowMappingResolutionError(
            "workflow input must be explicit",
            code=WORKFLOW_MAPPING_WORKFLOW_INPUT_REQUIRED,
            field="workflow_input",
        )
    canonical = _canonical_json_bytes(
        workflow_input,
        WORKFLOW_MAPPING_WORKFLOW_INPUT_INVALID,
        WORKFLOW_MAPPING_WORKFLOW_INPUT_TOO_LARGE,
        workflow_spec.input_spec.max_serialized_bytes,
    )
    return _hash_bytes(canonical)


def _prepare_referenced_node_outputs(
    workflow_spec: WorkflowSpec,
    node_id: str,
    node_outputs: Mapping[str, Any],
    bindings: tuple[WorkflowInputBinding, ...],
) -> dict[str, str]:
    node_indexes = {node.id: index for index, node in enumerate(workflow_spec.nodes)}
    current_index = node_indexes[node_id]
    source_ids: list[str] = []
    for binding in bindings:
        source = binding.source
        if source.kind == "node_output" and source.node_id not in source_ids:
            source_ids.append(source.node_id)

    hashes: dict[str, str] = {}
    for source_id in source_ids:
        source_node = next((node for node in workflow_spec.nodes if node.id == source_id), None)
        if source_node is None or node_indexes[source_id] >= current_index or source_node.output_spec is None:
            raise WorkflowMappingResolutionError(
                "declared source node is unavailable",
                code=WORKFLOW_MAPPING_NODE_OUTPUT_MISSING,
            )
        if source_id not in node_outputs:
            continue
        canonical = _canonical_json_bytes(
            node_outputs[source_id],
            WORKFLOW_MAPPING_NODE_OUTPUT_INVALID,
            WORKFLOW_MAPPING_NODE_OUTPUT_TOO_LARGE,
            source_node.output_spec.max_serialized_bytes,
        )
        hashes[source_id] = _hash_bytes(canonical)
    return hashes


def _resolve_binding_value(binding: WorkflowInputBinding, *, workflow_input: Any, node_outputs: Mapping[str, Any]) -> Any:
    source = binding.source
    if source.kind == "workflow_input":
        return _resolve_json_pointer(workflow_input, source.path or "")
    if source.kind == "node_output":
        if source.node_id not in node_outputs:
            raise _SourceMissing
        return _resolve_json_pointer(node_outputs[source.node_id], source.path or "")
    if source.kind == "literal":
        return _clone_json_value(source.value, WORKFLOW_MAPPING_VALUE_INVALID)
    raise WorkflowMappingResolutionError("mapping source kind is unsupported", code=WORKFLOW_MAPPING_CONTEXT_INVALID)


def _resolve_json_pointer(value: Any, pointer: str) -> Any:
    if pointer == "":
        return _clone_json_value(value, WORKFLOW_MAPPING_VALUE_INVALID)
    current = value
    for raw_token in pointer.split("/")[1:]:
        token = _decode_pointer_token(raw_token)
        if isinstance(current, dict):
            if token not in current:
                raise WorkflowMappingResolutionError(
                    "pointer target is missing",
                    code=WORKFLOW_MAPPING_PATH_NOT_FOUND,
                )
            current = current[token]
            continue
        if isinstance(current, list):
            if not _ARRAY_INDEX.fullmatch(token):
                raise WorkflowMappingResolutionError(
                    "array index is invalid",
                    code=WORKFLOW_MAPPING_ARRAY_INDEX_INVALID,
                )
            index = int(token)
            if index >= len(current):
                raise WorkflowMappingResolutionError(
                    "array index is out of range",
                    code=WORKFLOW_MAPPING_ARRAY_INDEX_OUT_OF_RANGE,
                )
            current = current[index]
            continue
        raise WorkflowMappingResolutionError(
            "pointer cannot continue through this value",
            code=WORKFLOW_MAPPING_PATH_TYPE_MISMATCH,
        )
    return _clone_json_value(current, WORKFLOW_MAPPING_VALUE_INVALID)


def _decode_pointer_token(token: str) -> str:
    return token.replace("~1", "/").replace("~0", "~")


def _binding_default(binding: WorkflowInputBinding) -> Any:
    data = binding.to_dict()
    return data["default"] if "default" in data else _MISSING


def _missing_code_for_binding(binding: WorkflowInputBinding) -> str:
    if binding.source.kind == "node_output":
        return WORKFLOW_MAPPING_NODE_OUTPUT_MISSING
    return WORKFLOW_MAPPING_PATH_NOT_FOUND


def _canonical_json_bytes(value: Any, invalid_code: str, too_large_code: str, max_bytes: int) -> bytes:
    _assert_json_value(value, invalid_code)
    try:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise WorkflowMappingResolutionError("value must be JSON compatible", code=invalid_code) from exc
    data = text.encode("utf-8")
    if len(data) > max_bytes:
        raise WorkflowMappingResolutionError("serialized value exceeds size limit", code=too_large_code)
    return data


def _clone_json_value(value: Any, invalid_code: str) -> Any:
    data = _canonical_json_bytes(value, invalid_code, invalid_code, 1_048_576_000)
    return json.loads(data.decode("utf-8"))


def _assert_json_value(value: Any, code: str) -> None:
    if value is None or isinstance(value, (str, bool)):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if value != value or value in {float("inf"), float("-inf")}:
            raise WorkflowMappingResolutionError("non-finite numbers are not allowed", code=code)
        return
    if isinstance(value, list):
        for item in value:
            _assert_json_value(item, code)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise WorkflowMappingResolutionError("object keys must be strings", code=code)
            _assert_json_value(item, code)
        return
    raise WorkflowMappingResolutionError("value must be JSON compatible", code=code)


def _require_positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise WorkflowMappingResolutionError("expected positive integer", code=WORKFLOW_MAPPING_CONTEXT_INVALID, field=field)
    return value


def _hash_bytes(data: bytes) -> str:
    try:
        return stable_hash(data)
    except Exception as exc:
        raise WorkflowMappingResolutionError("hash computation failed", code=WORKFLOW_MAPPING_HASH_FAILED) from exc


class _SourceMissing(Exception):
    pass
