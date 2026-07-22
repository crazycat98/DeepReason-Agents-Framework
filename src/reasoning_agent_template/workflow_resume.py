from __future__ import annotations

"""Read-only validation for workflow resume approval intent.

This module prepares a bound approval decision from an existing pending
checkpoint and dry-runs declared payload reconstruction for hash validation.
It does not resolve tools, execute actions, mutate checkpoints, or resume
workflow nodes.
"""

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Mapping

from reasoning_agent_template.models import AgentState, AgentStateNodeResultError
from reasoning_agent_template.workflow_checkpoints import (
    WORKFLOW_CHECKPOINT_CORRUPT,
    WORKFLOW_CHECKPOINT_INVALID,
    WORKFLOW_CHECKPOINT_NOT_FOUND,
    WORKFLOW_CHECKPOINT_VERSION_UNSUPPORTED,
    WORKFLOW_CHECKPOINT_WORKSPACE_MISMATCH,
    ApprovalDecisionRecord,
    PendingApprovalRecord,
    WorkflowCheckpoint,
    WorkflowCheckpointError,
    WorkflowCheckpointStore,
    compute_workflow_spec_hash,
)
from reasoning_agent_template.workflow_mappings import (
    WORKFLOW_MAPPING_LEGACY_NODE_UNSUPPORTED,
    WORKFLOW_MAPPING_NODE_OUTPUT_MISSING,
    WorkflowMappingResolutionError,
    resolve_workflow_node_payload,
)
from reasoning_agent_template.workflow_node_result_checkpoints import (
    CHECKPOINT_NODE_RESULT_NOT_RESTORABLE,
    CHECKPOINT_NODE_RESULT_REFERENCE_READER_FAILED,
    CHECKPOINT_NODE_RESULT_REFERENCE_READER_REQUIRED,
    CheckpointNodeResultError,
    CheckpointNodeResultRecord,
    restore_node_result,
)
from reasoning_agent_template.workflow_spec import WorkflowSpec


WORKFLOW_RESUME_REQUEST_INVALID = "workflow_resume_request_invalid"
WORKFLOW_RESUME_CHECKPOINT_NOT_FOUND = "workflow_resume_checkpoint_not_found"
WORKFLOW_RESUME_CHECKPOINT_INVALID = "workflow_resume_checkpoint_invalid"
WORKFLOW_RESUME_REVISION_CONFLICT = "workflow_resume_revision_conflict"
WORKFLOW_RESUME_WORKSPACE_MISMATCH = "workflow_resume_workspace_mismatch"
WORKFLOW_RESUME_CHECKPOINT_NOT_PENDING = "workflow_resume_checkpoint_not_pending"
WORKFLOW_RESUME_SPEC_MISMATCH = "workflow_resume_spec_mismatch"
WORKFLOW_RESUME_NODE_MISMATCH = "workflow_resume_node_mismatch"
WORKFLOW_RESUME_APPROVAL_INVALID = "workflow_resume_approval_invalid"
WORKFLOW_RESUME_CONTEXT_INVALID = "workflow_resume_context_invalid"
WORKFLOW_RESUME_LEGACY_MAPPING_UNSUPPORTED = "workflow_resume_legacy_mapping_unsupported"
WORKFLOW_RESUME_DEPENDENCY_INVALID = "workflow_resume_dependency_invalid"
WORKFLOW_RESUME_NODE_RESULT_INVALID = "workflow_resume_node_result_invalid"
WORKFLOW_RESUME_NODE_RESULT_UNEXPECTED = "workflow_resume_node_result_unexpected"
WORKFLOW_RESUME_NODE_RESULT_STATUS_INVALID = "workflow_resume_node_result_status_invalid"
WORKFLOW_RESUME_NODE_RESULT_MISSING = "workflow_resume_node_result_missing"
WORKFLOW_RESUME_NODE_RESULT_NOT_RESTORABLE = "workflow_resume_node_result_not_restorable"
WORKFLOW_RESUME_NODE_RESULT_RESTORE_FAILED = "workflow_resume_node_result_restore_failed"
WORKFLOW_RESUME_REFERENCE_READER_REQUIRED = "workflow_resume_reference_reader_required"
WORKFLOW_RESUME_PAYLOAD_RECONSTRUCTION_FAILED = "workflow_resume_payload_reconstruction_failed"
WORKFLOW_RESUME_PAYLOAD_HASH_MISMATCH = "workflow_resume_payload_hash_mismatch"

WORKFLOW_RESUME_VALIDATION_KIND = "workflow_resume_validation"

_ALLOWED_INTENT_STATUSES = {"approved", "denied", "pending"}
_CHECKPOINT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_SAFE_TEXT_RE = re.compile(r"^[^\x00-\x1f\x7f]*$")
_REQUEST_FIELDS = {"checkpoint_id", "expected_revision", "status", "decided_by", "reason"}
_BINDING_FIELDS = {
    "workflow_run_id",
    "request_id",
    "node_id",
    "tool_name",
    "risk_level",
    "approval_action",
    "payload_hash",
    "schema_hash",
    "workflow_spec_hash",
    "checkpoint_revision",
    "checkpoint_status",
    "payload",
    "tool_payload",
    "input_schema",
    "runtime_tool",
    "action_result",
}


class WorkflowResumeError(ValueError):
    def __init__(self, message: str, *, code: str = WORKFLOW_RESUME_CONTEXT_INVALID):
        super().__init__(message)
        self.code = code
        self.message = message

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}


@dataclass(frozen=True)
class WorkflowResumeRequest:
    checkpoint_id: str
    expected_revision: int
    status: str
    decided_by: str | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _require_checkpoint_id(self.checkpoint_id)
        _require_non_negative_int(self.expected_revision, "expected_revision")
        if self.status not in _ALLOWED_INTENT_STATUSES:
            raise WorkflowResumeError("resume status is invalid", code=WORKFLOW_RESUME_REQUEST_INVALID)
        if self.status in {"approved", "denied"}:
            _require_safe_non_empty_text(self.decided_by, "decided_by", limit=80)
        elif self.decided_by is not None:
            raise WorkflowResumeError("pending resume intent must not declare decided_by", code=WORKFLOW_RESUME_REQUEST_INVALID)
        if self.reason is not None:
            _require_safe_text(self.reason, "reason", limit=240)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "checkpoint_id": self.checkpoint_id,
            "expected_revision": self.expected_revision,
            "status": self.status,
        }
        if self.decided_by is not None:
            payload["decided_by"] = self.decided_by
        if self.reason is not None:
            payload["reason"] = self.reason
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkflowResumeRequest":
        if not isinstance(data, dict):
            raise WorkflowResumeError("resume request must be an object", code=WORKFLOW_RESUME_REQUEST_INVALID)
        unknown = set(data) - _REQUEST_FIELDS
        if unknown:
            if unknown & _BINDING_FIELDS:
                raise WorkflowResumeError("resume request must not include bound checkpoint fields", code=WORKFLOW_RESUME_REQUEST_INVALID)
            raise WorkflowResumeError("resume request includes unknown fields", code=WORKFLOW_RESUME_REQUEST_INVALID)
        for field_name in ("checkpoint_id", "expected_revision", "status"):
            if field_name not in data:
                raise WorkflowResumeError(f"resume request missing {field_name}", code=WORKFLOW_RESUME_REQUEST_INVALID)
        return cls(
            checkpoint_id=_require_string_field(data, "checkpoint_id"),
            expected_revision=_require_int_field(data, "expected_revision"),
            status=_require_string_field(data, "status"),
            decided_by=_optional_string_field(data, "decided_by"),
            reason=_optional_string_field(data, "reason"),
        )


@dataclass(frozen=True)
class WorkflowResumeValidationResult:
    kind: str
    status: str
    checkpoint_id: str
    checkpoint_revision: int
    workflow_run_id: str
    workflow_spec_hash: str
    next_node_index: int
    pending_node_id: str
    request_id: str
    tool_name: str
    risk_level: str
    approval_action: str
    payload_hash: str
    schema_hash: str
    approval_decision: ApprovalDecisionRecord
    next_validation_stage: str
    action_permitted: bool = False
    checkpoint_mutated: bool = False
    dry_run_only: bool = True
    resume_supported: bool = False
    payload_reconstructed: bool = False
    reconstructed_payload_hash: str | None = None
    required_prior_node_ids: tuple[str, ...] = ()
    pending_direct_source_node_ids: tuple[str, ...] = ()
    restored_node_ids: tuple[str, ...] = ()
    resume_data_complete: bool = False

    def __post_init__(self) -> None:
        if self.kind != WORKFLOW_RESUME_VALIDATION_KIND:
            raise WorkflowResumeError("resume validation result kind is invalid", code=WORKFLOW_RESUME_CONTEXT_INVALID)
        if self.action_permitted or self.checkpoint_mutated or not self.dry_run_only or self.resume_supported:
            raise WorkflowResumeError("resume validation result overstates execution capability", code=WORKFLOW_RESUME_CONTEXT_INVALID)
        object.__setattr__(self, "required_prior_node_ids", tuple(self.required_prior_node_ids))
        object.__setattr__(self, "pending_direct_source_node_ids", tuple(self.pending_direct_source_node_ids))
        object.__setattr__(self, "restored_node_ids", tuple(self.restored_node_ids))

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "status": self.status,
            "checkpoint_id": self.checkpoint_id,
            "checkpoint_revision": self.checkpoint_revision,
            "workflow_run_id": self.workflow_run_id,
            "workflow_spec_hash": self.workflow_spec_hash,
            "next_node_index": self.next_node_index,
            "pending_node_id": self.pending_node_id,
            "request_id": self.request_id,
            "tool_name": self.tool_name,
            "risk_level": self.risk_level,
            "approval_action": self.approval_action,
            "payload_hash": self.payload_hash,
            "schema_hash": self.schema_hash,
            "approval_decision": self.approval_decision.to_dict(),
            "next_validation_stage": self.next_validation_stage,
            "action_permitted": self.action_permitted,
            "checkpoint_mutated": self.checkpoint_mutated,
            "dry_run_only": self.dry_run_only,
            "resume_supported": self.resume_supported,
            "payload_reconstructed": self.payload_reconstructed,
            "reconstructed_payload_hash": self.reconstructed_payload_hash,
            "required_prior_node_ids": list(self.required_prior_node_ids),
            "pending_direct_source_node_ids": list(self.pending_direct_source_node_ids),
            "restored_node_ids": list(self.restored_node_ids),
            "resume_data_complete": self.resume_data_complete,
        }


def validate_workflow_resume_request(
    request: WorkflowResumeRequest,
    *,
    checkpoint_store: WorkflowCheckpointStore,
    workflow_spec: WorkflowSpec,
    workflow_input: Any = None,
    checkpoint_node_result_reference_reader: Callable[[str, Mapping[str, Any]], Any] | None = None,
) -> WorkflowResumeValidationResult:
    if not isinstance(request, WorkflowResumeRequest):
        raise WorkflowResumeError("resume request is invalid", code=WORKFLOW_RESUME_REQUEST_INVALID)
    request.validate()
    if not isinstance(checkpoint_store, WorkflowCheckpointStore):
        raise WorkflowResumeError("checkpoint store is required", code=WORKFLOW_RESUME_CONTEXT_INVALID)
    if not isinstance(workflow_spec, WorkflowSpec):
        raise WorkflowResumeError("workflow spec is required", code=WORKFLOW_RESUME_CONTEXT_INVALID)

    checkpoint = _load_checkpoint(checkpoint_store, request.checkpoint_id)
    if checkpoint.revision != request.expected_revision:
        raise WorkflowResumeError("checkpoint revision does not match expected revision", code=WORKFLOW_RESUME_REVISION_CONFLICT)
    if checkpoint.status != "pending_approval":
        raise WorkflowResumeError("checkpoint is not pending approval", code=WORKFLOW_RESUME_CHECKPOINT_NOT_PENDING)
    if checkpoint.pending_approval is None or checkpoint.pending_node_id is None:
        raise WorkflowResumeError("checkpoint pending approval state is incomplete", code=WORKFLOW_RESUME_CHECKPOINT_INVALID)
    if checkpoint.next_node_index < 0:
        raise WorkflowResumeError("checkpoint next node index is invalid", code=WORKFLOW_RESUME_NODE_MISMATCH)

    workflow_spec_hash = _compute_spec_hash(workflow_spec)
    if workflow_spec_hash != checkpoint.workflow_spec_hash:
        raise WorkflowResumeError("workflow spec does not match checkpoint", code=WORKFLOW_RESUME_SPEC_MISMATCH)

    nodes = workflow_spec.execution_nodes()
    if checkpoint.next_node_index >= len(nodes):
        raise WorkflowResumeError("checkpoint next node index is outside the workflow", code=WORKFLOW_RESUME_NODE_MISMATCH)
    pending_node = nodes[checkpoint.next_node_index]
    if pending_node.id != checkpoint.pending_node_id:
        raise WorkflowResumeError("checkpoint pending node does not match workflow spec", code=WORKFLOW_RESUME_NODE_MISMATCH)
    if pending_node.input_bindings is None:
        raise WorkflowResumeError(
            _resume_message(WORKFLOW_RESUME_LEGACY_MAPPING_UNSUPPORTED),
            code=WORKFLOW_RESUME_LEGACY_MAPPING_UNSUPPORTED,
        )

    pending = checkpoint.pending_approval
    _validate_pending_binding(checkpoint, pending)

    try:
        decision = ApprovalDecisionRecord(
            request_id=pending.request_id,
            checkpoint_id=checkpoint.checkpoint_id,
            checkpoint_revision=checkpoint.revision,
            workflow_run_id=checkpoint.workflow_run_id,
            node_id=pending.node_id,
            tool_name=pending.tool_name,
            risk_level=pending.risk_level,
            approval_action=pending.approval_action,
            payload_hash=pending.payload_hash,
            schema_hash=pending.schema_hash,
            status=request.status,
            decided_at=_utc_now(),
            decided_by=request.decided_by,
            reason=request.reason,
        )
    except WorkflowCheckpointError as exc:
        raise WorkflowResumeError(_resume_message(WORKFLOW_RESUME_APPROVAL_INVALID), code=WORKFLOW_RESUME_APPROVAL_INVALID) from exc

    required_prior_node_ids, pending_direct_source_node_ids = _dependency_closure_for_resume(
        workflow_spec,
        pending_index=checkpoint.next_node_index,
    )
    restored_node_outputs, restored_node_ids = _restore_required_prior_node_results(
        checkpoint,
        nodes=nodes,
        pending_index=checkpoint.next_node_index,
        required_prior_node_ids=required_prior_node_ids,
        reference_reader=checkpoint_node_result_reference_reader,
    )
    resolution = _reconstruct_pending_payload(
        workflow_spec,
        pending.node_id,
        workflow_input=workflow_input,
        restored_node_outputs=restored_node_outputs,
    )
    if resolution.payload_hash != pending.payload_hash:
        raise WorkflowResumeError(
            _resume_message(WORKFLOW_RESUME_PAYLOAD_HASH_MISMATCH),
            code=WORKFLOW_RESUME_PAYLOAD_HASH_MISMATCH,
        )

    return WorkflowResumeValidationResult(
        kind=WORKFLOW_RESUME_VALIDATION_KIND,
        status=_result_status_for_intent(request.status),
        checkpoint_id=checkpoint.checkpoint_id,
        checkpoint_revision=checkpoint.revision,
        workflow_run_id=checkpoint.workflow_run_id,
        workflow_spec_hash=checkpoint.workflow_spec_hash,
        next_node_index=checkpoint.next_node_index,
        pending_node_id=checkpoint.pending_node_id,
        request_id=pending.request_id,
        tool_name=pending.tool_name,
        risk_level=pending.risk_level,
        approval_action=pending.approval_action,
        payload_hash=pending.payload_hash,
        schema_hash=pending.schema_hash,
        approval_decision=decision,
        next_validation_stage=_next_stage_for_intent(request.status),
        payload_reconstructed=True,
        reconstructed_payload_hash=resolution.payload_hash,
        required_prior_node_ids=required_prior_node_ids,
        pending_direct_source_node_ids=pending_direct_source_node_ids,
        restored_node_ids=restored_node_ids,
        resume_data_complete=True,
    )


def _dependency_closure_for_resume(workflow_spec: WorkflowSpec, *, pending_index: int) -> tuple[tuple[str, ...], tuple[str, ...]]:
    nodes = workflow_spec.execution_nodes()
    node_indexes = _node_indexes(nodes)
    required_prior_node_ids: list[str] = []
    pending_direct_source_node_ids: list[str] = []
    for current_index, node in enumerate(nodes[pending_index:], start=pending_index):
        bindings = tuple(node.input_bindings or ())
        for binding in bindings:
            source = binding.source
            if source.kind != "node_output":
                continue
            source_id = source.node_id
            source_index = node_indexes.get(source_id or "")
            if source_id is None or source_index is None:
                raise WorkflowResumeError(
                    _resume_message(WORKFLOW_RESUME_DEPENDENCY_INVALID),
                    code=WORKFLOW_RESUME_DEPENDENCY_INVALID,
                )
            if source_index >= current_index:
                raise WorkflowResumeError(
                    _resume_message(WORKFLOW_RESUME_DEPENDENCY_INVALID),
                    code=WORKFLOW_RESUME_DEPENDENCY_INVALID,
                )
            if source_index < pending_index:
                _append_unique(required_prior_node_ids, source_id)
                if current_index == pending_index:
                    _append_unique(pending_direct_source_node_ids, source_id)
    return tuple(required_prior_node_ids), tuple(pending_direct_source_node_ids)


def _node_indexes(nodes: list[Any]) -> dict[str, int]:
    indexes: dict[str, int] = {}
    for index, node in enumerate(nodes):
        if node.id in indexes:
            raise WorkflowResumeError(
                _resume_message(WORKFLOW_RESUME_DEPENDENCY_INVALID),
                code=WORKFLOW_RESUME_DEPENDENCY_INVALID,
            )
        indexes[node.id] = index
    return indexes


def _append_unique(values: list[str], value: str) -> None:
    if value not in values:
        values.append(value)


def _restore_required_prior_node_results(
    checkpoint: WorkflowCheckpoint,
    *,
    nodes: list[Any],
    pending_index: int,
    required_prior_node_ids: tuple[str, ...],
    reference_reader: Callable[[str, Mapping[str, Any]], Any] | None,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    record_by_node_id = _checkpoint_records_by_node_id(checkpoint, nodes=nodes, pending_index=pending_index)
    state = AgentState(user_goal="")
    for node_id in required_prior_node_ids:
        record = record_by_node_id.get(node_id)
        if record is None:
            raise WorkflowResumeError(
                _resume_message(WORKFLOW_RESUME_NODE_RESULT_MISSING),
                code=WORKFLOW_RESUME_NODE_RESULT_MISSING,
            )
        result = _restore_checkpoint_node_result(record, reference_reader=reference_reader)
        if result.node_id != node_id or result.status != "completed":
            raise WorkflowResumeError(
                _resume_message(WORKFLOW_RESUME_NODE_RESULT_INVALID),
                code=WORKFLOW_RESUME_NODE_RESULT_INVALID,
            )
        try:
            state.record_node_result(result)
        except AgentStateNodeResultError as exc:
            raise WorkflowResumeError(
                _resume_message(WORKFLOW_RESUME_NODE_RESULT_INVALID),
                code=WORKFLOW_RESUME_NODE_RESULT_INVALID,
            ) from exc
    return state.completed_node_outputs(), tuple(required_prior_node_ids)


def _checkpoint_records_by_node_id(
    checkpoint: WorkflowCheckpoint,
    *,
    nodes: list[Any],
    pending_index: int,
) -> dict[str, CheckpointNodeResultRecord]:
    completed_ids = set(checkpoint.completed_node_ids)
    node_indexes = _node_indexes(nodes)
    record_by_node_id: dict[str, CheckpointNodeResultRecord] = {}
    for record in checkpoint.node_result_records:
        if type(record) is not CheckpointNodeResultRecord:
            raise WorkflowResumeError(
                _resume_message(WORKFLOW_RESUME_NODE_RESULT_INVALID),
                code=WORKFLOW_RESUME_NODE_RESULT_INVALID,
            )
        if record.node_id in record_by_node_id:
            raise WorkflowResumeError(
                _resume_message(WORKFLOW_RESUME_NODE_RESULT_INVALID),
                code=WORKFLOW_RESUME_NODE_RESULT_INVALID,
            )
        if record.node_id == checkpoint.pending_node_id:
            raise WorkflowResumeError(
                _resume_message(WORKFLOW_RESUME_NODE_RESULT_UNEXPECTED),
                code=WORKFLOW_RESUME_NODE_RESULT_UNEXPECTED,
            )
        if record.node_id not in completed_ids or record.node_id not in node_indexes:
            raise WorkflowResumeError(
                _resume_message(WORKFLOW_RESUME_NODE_RESULT_UNEXPECTED),
                code=WORKFLOW_RESUME_NODE_RESULT_UNEXPECTED,
            )
        if node_indexes[record.node_id] >= pending_index:
            raise WorkflowResumeError(
                _resume_message(WORKFLOW_RESUME_NODE_RESULT_UNEXPECTED),
                code=WORKFLOW_RESUME_NODE_RESULT_UNEXPECTED,
            )
        if record.status != "completed":
            raise WorkflowResumeError(
                _resume_message(WORKFLOW_RESUME_NODE_RESULT_STATUS_INVALID),
                code=WORKFLOW_RESUME_NODE_RESULT_STATUS_INVALID,
            )
        record_by_node_id[record.node_id] = record
    return record_by_node_id


def _restore_checkpoint_node_result(
    record: CheckpointNodeResultRecord,
    *,
    reference_reader: Callable[[str, Mapping[str, Any]], Any] | None,
) -> Any:
    try:
        if record.storage_kind == "reference":
            return restore_node_result(record, reference_reader=reference_reader)
        return restore_node_result(record)
    except CheckpointNodeResultError as exc:
        code = _map_node_result_restore_error_code(exc.code)
        raise WorkflowResumeError(_resume_message(code), code=code) from exc


def _map_node_result_restore_error_code(code: str) -> str:
    if code == CHECKPOINT_NODE_RESULT_REFERENCE_READER_REQUIRED:
        return WORKFLOW_RESUME_REFERENCE_READER_REQUIRED
    if code == CHECKPOINT_NODE_RESULT_NOT_RESTORABLE:
        return WORKFLOW_RESUME_NODE_RESULT_NOT_RESTORABLE
    if code == CHECKPOINT_NODE_RESULT_REFERENCE_READER_FAILED:
        return WORKFLOW_RESUME_NODE_RESULT_RESTORE_FAILED
    return WORKFLOW_RESUME_NODE_RESULT_RESTORE_FAILED


def _reconstruct_pending_payload(
    workflow_spec: WorkflowSpec,
    pending_node_id: str,
    *,
    workflow_input: Any,
    restored_node_outputs: dict[str, Any],
) -> Any:
    try:
        return resolve_workflow_node_payload(
            workflow_spec,
            pending_node_id,
            workflow_input=workflow_input,
            node_outputs=restored_node_outputs,
        )
    except WorkflowMappingResolutionError as exc:
        if exc.code == WORKFLOW_MAPPING_LEGACY_NODE_UNSUPPORTED:
            code = WORKFLOW_RESUME_LEGACY_MAPPING_UNSUPPORTED
        elif exc.code == WORKFLOW_MAPPING_NODE_OUTPUT_MISSING:
            code = WORKFLOW_RESUME_NODE_RESULT_MISSING
        else:
            code = WORKFLOW_RESUME_PAYLOAD_RECONSTRUCTION_FAILED
        raise WorkflowResumeError(_resume_message(code), code=code) from exc


def _load_checkpoint(checkpoint_store: WorkflowCheckpointStore, checkpoint_id: str) -> WorkflowCheckpoint:
    try:
        return checkpoint_store.load(checkpoint_id)
    except WorkflowCheckpointError as exc:
        code = _map_checkpoint_error_code(exc.code)
        raise WorkflowResumeError(_resume_message(code), code=code) from exc
    except Exception as exc:
        raise WorkflowResumeError(_resume_message(WORKFLOW_RESUME_CONTEXT_INVALID), code=WORKFLOW_RESUME_CONTEXT_INVALID) from exc


def _compute_spec_hash(workflow_spec: WorkflowSpec) -> str:
    try:
        return compute_workflow_spec_hash(workflow_spec.to_dict())
    except Exception as exc:
        raise WorkflowResumeError(_resume_message(WORKFLOW_RESUME_CONTEXT_INVALID), code=WORKFLOW_RESUME_CONTEXT_INVALID) from exc


def _validate_pending_binding(checkpoint: WorkflowCheckpoint, pending: PendingApprovalRecord) -> None:
    if pending.status != "pending":
        raise WorkflowResumeError("pending approval record is not pending", code=WORKFLOW_RESUME_NODE_MISMATCH)
    if pending.workflow_run_id != checkpoint.workflow_run_id:
        raise WorkflowResumeError("pending approval run does not match checkpoint", code=WORKFLOW_RESUME_NODE_MISMATCH)
    if pending.node_id != checkpoint.pending_node_id:
        raise WorkflowResumeError("pending approval node does not match checkpoint", code=WORKFLOW_RESUME_NODE_MISMATCH)
    if checkpoint.pending_node_id in checkpoint.completed_node_ids:
        raise WorkflowResumeError("pending node must not be completed", code=WORKFLOW_RESUME_NODE_MISMATCH)


def _result_status_for_intent(status: str) -> str:
    if status == "approved":
        return "ready_for_payload_validation"
    if status == "denied":
        return "denied"
    return "pending"


def _next_stage_for_intent(status: str) -> str:
    if status == "approved":
        return "tool_contract_and_payload"
    if status == "pending":
        return "awaiting_decision"
    return "none"


def _map_checkpoint_error_code(code: str) -> str:
    if code == WORKFLOW_CHECKPOINT_NOT_FOUND:
        return WORKFLOW_RESUME_CHECKPOINT_NOT_FOUND
    if code == WORKFLOW_CHECKPOINT_WORKSPACE_MISMATCH:
        return WORKFLOW_RESUME_WORKSPACE_MISMATCH
    if code in {WORKFLOW_CHECKPOINT_CORRUPT, WORKFLOW_CHECKPOINT_INVALID, WORKFLOW_CHECKPOINT_VERSION_UNSUPPORTED}:
        return WORKFLOW_RESUME_CHECKPOINT_INVALID
    return WORKFLOW_RESUME_CONTEXT_INVALID


def _resume_message(code: str) -> str:
    messages = {
        WORKFLOW_RESUME_REQUEST_INVALID: "resume request is invalid",
        WORKFLOW_RESUME_CHECKPOINT_NOT_FOUND: "resume checkpoint was not found",
        WORKFLOW_RESUME_CHECKPOINT_INVALID: "resume checkpoint is invalid",
        WORKFLOW_RESUME_REVISION_CONFLICT: "resume checkpoint revision conflict",
        WORKFLOW_RESUME_WORKSPACE_MISMATCH: "resume checkpoint workspace mismatch",
        WORKFLOW_RESUME_CHECKPOINT_NOT_PENDING: "resume checkpoint is not pending approval",
        WORKFLOW_RESUME_SPEC_MISMATCH: "resume workflow spec mismatch",
        WORKFLOW_RESUME_NODE_MISMATCH: "resume pending node mismatch",
        WORKFLOW_RESUME_APPROVAL_INVALID: "resume approval intent is invalid",
        WORKFLOW_RESUME_CONTEXT_INVALID: "resume context is invalid",
        WORKFLOW_RESUME_LEGACY_MAPPING_UNSUPPORTED: "resume pending payload uses unsupported legacy mapping",
        WORKFLOW_RESUME_DEPENDENCY_INVALID: "resume dependency graph is invalid",
        WORKFLOW_RESUME_NODE_RESULT_INVALID: "resume node result record is invalid",
        WORKFLOW_RESUME_NODE_RESULT_UNEXPECTED: "resume node result record is unexpected",
        WORKFLOW_RESUME_NODE_RESULT_STATUS_INVALID: "resume node result status is invalid",
        WORKFLOW_RESUME_NODE_RESULT_MISSING: "resume node result is missing",
        WORKFLOW_RESUME_NODE_RESULT_NOT_RESTORABLE: "resume node result is not restorable",
        WORKFLOW_RESUME_NODE_RESULT_RESTORE_FAILED: "resume node result restore failed",
        WORKFLOW_RESUME_REFERENCE_READER_REQUIRED: "resume reference reader is required",
        WORKFLOW_RESUME_PAYLOAD_RECONSTRUCTION_FAILED: "resume payload reconstruction failed",
        WORKFLOW_RESUME_PAYLOAD_HASH_MISMATCH: "resume payload hash mismatch",
    }
    return messages.get(code, messages[WORKFLOW_RESUME_CONTEXT_INVALID])


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _require_checkpoint_id(value: Any) -> str:
    if not isinstance(value, str) or not _CHECKPOINT_ID_RE.fullmatch(value):
        raise WorkflowResumeError("checkpoint_id is invalid", code=WORKFLOW_RESUME_REQUEST_INVALID)
    return value


def _require_non_negative_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise WorkflowResumeError(f"{field_name} must be a non-negative integer", code=WORKFLOW_RESUME_REQUEST_INVALID)
    return value


def _require_string_field(data: dict[str, Any], field_name: str) -> str:
    value = data[field_name]
    if not isinstance(value, str):
        raise WorkflowResumeError(f"{field_name} must be a string", code=WORKFLOW_RESUME_REQUEST_INVALID)
    return value


def _require_int_field(data: dict[str, Any], field_name: str) -> int:
    return _require_non_negative_int(data[field_name], field_name)


def _optional_string_field(data: dict[str, Any], field_name: str) -> str | None:
    if field_name not in data:
        return None
    value = data[field_name]
    if value is None:
        return None
    if not isinstance(value, str):
        raise WorkflowResumeError(f"{field_name} must be a string", code=WORKFLOW_RESUME_REQUEST_INVALID)
    return value


def _require_safe_non_empty_text(value: Any, field_name: str, *, limit: int) -> str:
    if not isinstance(value, str) or not value.strip():
        raise WorkflowResumeError(f"{field_name} must be a non-empty string", code=WORKFLOW_RESUME_REQUEST_INVALID)
    return _require_safe_text(value, field_name, limit=limit)


def _require_safe_text(value: str, field_name: str, *, limit: int) -> str:
    if len(value) > limit:
        raise WorkflowResumeError(f"{field_name} is too long", code=WORKFLOW_RESUME_REQUEST_INVALID)
    if not _SAFE_TEXT_RE.fullmatch(value):
        raise WorkflowResumeError(f"{field_name} contains unsupported control characters", code=WORKFLOW_RESUME_REQUEST_INVALID)
    return value


__all__ = [
    "WORKFLOW_RESUME_REQUEST_INVALID",
    "WORKFLOW_RESUME_CHECKPOINT_NOT_FOUND",
    "WORKFLOW_RESUME_CHECKPOINT_INVALID",
    "WORKFLOW_RESUME_REVISION_CONFLICT",
    "WORKFLOW_RESUME_WORKSPACE_MISMATCH",
    "WORKFLOW_RESUME_CHECKPOINT_NOT_PENDING",
    "WORKFLOW_RESUME_SPEC_MISMATCH",
    "WORKFLOW_RESUME_NODE_MISMATCH",
    "WORKFLOW_RESUME_APPROVAL_INVALID",
    "WORKFLOW_RESUME_CONTEXT_INVALID",
    "WORKFLOW_RESUME_LEGACY_MAPPING_UNSUPPORTED",
    "WORKFLOW_RESUME_DEPENDENCY_INVALID",
    "WORKFLOW_RESUME_NODE_RESULT_INVALID",
    "WORKFLOW_RESUME_NODE_RESULT_UNEXPECTED",
    "WORKFLOW_RESUME_NODE_RESULT_STATUS_INVALID",
    "WORKFLOW_RESUME_NODE_RESULT_MISSING",
    "WORKFLOW_RESUME_NODE_RESULT_NOT_RESTORABLE",
    "WORKFLOW_RESUME_NODE_RESULT_RESTORE_FAILED",
    "WORKFLOW_RESUME_REFERENCE_READER_REQUIRED",
    "WORKFLOW_RESUME_PAYLOAD_RECONSTRUCTION_FAILED",
    "WORKFLOW_RESUME_PAYLOAD_HASH_MISMATCH",
    "WORKFLOW_RESUME_VALIDATION_KIND",
    "WorkflowResumeError",
    "WorkflowResumeRequest",
    "WorkflowResumeValidationResult",
    "validate_workflow_resume_request",
]
