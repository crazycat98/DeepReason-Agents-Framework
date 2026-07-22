from __future__ import annotations

"""Workflow checkpoint contracts and local file storage.

This module only provides JSON data contracts, single-workspace file storage,
revision checks, state-transition validation, and approval/execution record
shapes. It does not rebuild tool payloads, run tool actions, resume
TemplateCoordinator, expose Web/CLI APIs, implement cross-process locks, or
claim exactly-once execution.
"""

import hashlib
import json
import math
import os
import re
import tempfile
import threading
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from reasoning_agent_template.workflow_node_result_checkpoints import (
    CheckpointNodeResultError,
    CheckpointNodeResultRecord,
)

WORKFLOW_CHECKPOINT_LEGACY_VERSION = 1
WORKFLOW_CHECKPOINT_NODE_RESULTS_VERSION = 2
WORKFLOW_CHECKPOINT_VERSION = 3
WORKFLOW_APPROVAL_CYCLE_VERSION = 1
DEFAULT_MAX_CHECKPOINT_BYTES = 1_048_576
CHECKPOINT_DIRECTORY_NAME = ".runtime/workflow_checkpoints"

WORKFLOW_CHECKPOINT_INVALID = "workflow_checkpoint_invalid"
WORKFLOW_CHECKPOINT_NOT_FOUND = "workflow_checkpoint_not_found"
WORKFLOW_CHECKPOINT_VERSION_UNSUPPORTED = "workflow_checkpoint_version_unsupported"
WORKFLOW_CHECKPOINT_REVISION_CONFLICT = "workflow_checkpoint_revision_conflict"
WORKFLOW_CHECKPOINT_WORKSPACE_MISMATCH = "workflow_checkpoint_workspace_mismatch"
WORKFLOW_CHECKPOINT_CORRUPT = "workflow_checkpoint_corrupt"
WORKFLOW_CHECKPOINT_TOO_LARGE = "workflow_checkpoint_too_large"
WORKFLOW_CHECKPOINT_PATH_INVALID = "workflow_checkpoint_path_invalid"
WORKFLOW_CHECKPOINT_SYMLINK_ESCAPE = "workflow_checkpoint_symlink_escape"
WORKFLOW_CHECKPOINT_TRANSITION_INVALID = "workflow_checkpoint_transition_invalid"
WORKFLOW_CHECKPOINT_WRITE_FAILED = "workflow_checkpoint_write_failed"
WORKFLOW_CHECKPOINT_NODE_RESULT_INVALID = "workflow_checkpoint_node_result_invalid"
WORKFLOW_CHECKPOINT_NODE_RESULT_DUPLICATE = "workflow_checkpoint_node_result_duplicate"
WORKFLOW_APPROVAL_CYCLE_INVALID = "workflow_approval_cycle_invalid"
WORKFLOW_APPROVAL_CYCLE_DUPLICATE = "workflow_approval_cycle_duplicate"

_SAFE_FILE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_SAFE_TEXT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ISO_8601_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})$")

_WORKFLOW_STATUSES = {
    "created",
    "running",
    "pending_approval",
    "approved",
    "denied",
    "executing_tool",
    "completed",
    "failed",
    "cancelled",
}
_PENDING_APPROVAL_STATUSES = {"pending"}
_APPROVAL_DECISION_STATUSES = {"approved", "denied", "pending"}
_EXECUTION_CLAIM_STATUSES = {"claimed", "completed", "abandoned"}
_APPROVAL_CYCLE_STATUSES = {"completed", "failed", "output_rejected", "outcome_uncertain"}
_ALLOWED_RISK_LEVELS = {"none", "low", "medium", "high", "critical"}
_ALLOWED_PAYLOAD_SUMMARY_KEYS = {
    "type",
    "key_count",
    "top_level_keys",
    "truncated_keys",
    "missing_features",
    "features_used",
    "model_name",
    "model_version",
    "artifact_id",
    "prediction_status",
}
_SENSITIVE_FIELD_NAMES = {
    "payload",
    "raw_payload",
    "raw_input",
    "input_echo",
    "patient_data",
    "case_data",
    "features",
    "prediction",
    "model_path",
    "artifact_path",
    "manifest_path",
    "trusted_root",
    "model_binary",
    "binary",
}
_TRUTHY_STATE_FIELDS = {
    "pending_approval",
    "approval_decision",
    "execution_claim",
}
_WORKFLOW_CHECKPOINT_V1_FIELDS = {
    "checkpoint_version",
    "checkpoint_id",
    "workflow_run_id",
    "workspace_fingerprint",
    "workflow_spec_hash",
    "revision",
    "status",
    "created_at",
    "updated_at",
    "next_node_index",
    "pending_node_id",
    "completed_node_ids",
    "failed_node_id",
    "action_results",
    "verification_notes",
    "stage_events",
    "pending_approval",
    "approval_decision",
    "execution_claim",
    "last_error_code",
    "last_error_message",
}
_WORKFLOW_CHECKPOINT_V2_FIELDS = _WORKFLOW_CHECKPOINT_V1_FIELDS | {"node_result_records"}
_WORKFLOW_CHECKPOINT_V3_FIELDS = _WORKFLOW_CHECKPOINT_V2_FIELDS | {"approval_cycle_history"}


class WorkflowCheckpointError(ValueError):
    def __init__(
        self,
        message: str,
        *,
        code: str = WORKFLOW_CHECKPOINT_INVALID,
        field: str | None = None,
        details: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.code = code
        self.field = field
        self.details = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
            "details": dict(self.details),
        }
        if self.field is not None:
            payload["field"] = self.field
        return payload


@dataclass(frozen=True)
class PendingApprovalRecord:
    request_id: str
    workflow_run_id: str
    node_id: str
    tool_name: str
    risk_level: str
    approval_action: str
    payload_hash: str
    schema_hash: str
    created_at: str
    status: str
    payload_summary: dict[str, Any]

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _require_text_identifier(self.request_id, "request_id")
        _require_text_identifier(self.workflow_run_id, "workflow_run_id")
        _require_text_identifier(self.node_id, "node_id")
        _require_non_empty_string(self.tool_name, "tool_name")
        _require_literal(self.risk_level, _ALLOWED_RISK_LEVELS, "risk_level")
        _require_non_empty_string(self.approval_action, "approval_action")
        _require_sha256(self.payload_hash, "payload_hash")
        _require_sha256(self.schema_hash, "schema_hash")
        _require_iso_datetime(self.created_at, "created_at")
        _require_literal(self.status, _PENDING_APPROVAL_STATUSES, "status")
        _validate_payload_summary(self.payload_summary)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "workflow_run_id": self.workflow_run_id,
            "node_id": self.node_id,
            "tool_name": self.tool_name,
            "risk_level": self.risk_level,
            "approval_action": self.approval_action,
            "payload_hash": self.payload_hash,
            "schema_hash": self.schema_hash,
            "created_at": self.created_at,
            "status": self.status,
            "payload_summary": _clone_json_value(self.payload_summary),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PendingApprovalRecord":
        _require_mapping(data, "pending approval record")
        _reject_unknown_fields(
            data,
            {
                "request_id",
                "workflow_run_id",
                "node_id",
                "tool_name",
                "risk_level",
                "approval_action",
                "payload_hash",
                "schema_hash",
                "created_at",
                "status",
                "payload_summary",
            },
            code=WORKFLOW_CHECKPOINT_INVALID,
            field="pending_approval",
        )
        return cls(
            request_id=_require_text_identifier_field(data, "request_id"),
            workflow_run_id=_require_text_identifier_field(data, "workflow_run_id"),
            node_id=_require_text_identifier_field(data, "node_id"),
            tool_name=_require_non_empty_string_field(data, "tool_name"),
            risk_level=_require_literal_field(data, "risk_level", _ALLOWED_RISK_LEVELS),
            approval_action=_require_non_empty_string_field(data, "approval_action"),
            payload_hash=_require_sha256_field(data, "payload_hash"),
            schema_hash=_require_sha256_field(data, "schema_hash"),
            created_at=_require_iso_datetime_field(data, "created_at"),
            status=_require_literal_field(data, "status", _PENDING_APPROVAL_STATUSES),
            payload_summary=_require_payload_summary_field(data, "payload_summary"),
        )


@dataclass(frozen=True)
class ApprovalDecisionRecord:
    request_id: str
    checkpoint_id: str
    checkpoint_revision: int
    workflow_run_id: str
    node_id: str
    tool_name: str
    risk_level: str
    approval_action: str
    payload_hash: str
    schema_hash: str
    status: str
    decided_at: str
    decided_by: str | None = None
    reason: str | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _require_text_identifier(self.request_id, "request_id")
        _require_file_identifier(self.checkpoint_id, "checkpoint_id")
        _require_non_negative_int(self.checkpoint_revision, "checkpoint_revision")
        _require_text_identifier(self.workflow_run_id, "workflow_run_id")
        _require_text_identifier(self.node_id, "node_id")
        _require_non_empty_string(self.tool_name, "tool_name")
        _require_literal(self.risk_level, _ALLOWED_RISK_LEVELS, "risk_level")
        _require_non_empty_string(self.approval_action, "approval_action")
        _require_sha256(self.payload_hash, "payload_hash")
        _require_sha256(self.schema_hash, "schema_hash")
        _require_literal(self.status, _APPROVAL_DECISION_STATUSES, "status")
        _require_iso_datetime(self.decided_at, "decided_at")
        if self.status in {"approved", "denied"}:
            _require_non_empty_string(self.decided_by, "decided_by")
        else:
            if self.decided_by is not None:
                raise WorkflowCheckpointError(
                    "pending approval decisions must not declare decided_by",
                    code=WORKFLOW_CHECKPOINT_INVALID,
                    field="decided_by",
                )
        if self.reason is not None:
            _require_safe_summary_text(self.reason, "reason")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "request_id": self.request_id,
            "checkpoint_id": self.checkpoint_id,
            "checkpoint_revision": self.checkpoint_revision,
            "workflow_run_id": self.workflow_run_id,
            "node_id": self.node_id,
            "tool_name": self.tool_name,
            "risk_level": self.risk_level,
            "approval_action": self.approval_action,
            "payload_hash": self.payload_hash,
            "schema_hash": self.schema_hash,
            "status": self.status,
            "decided_at": self.decided_at,
        }
        if self.decided_by is not None:
            payload["decided_by"] = self.decided_by
        if self.reason is not None:
            payload["reason"] = self.reason
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ApprovalDecisionRecord":
        _require_mapping(data, "approval decision record")
        _reject_unknown_fields(
            data,
            {
                "request_id",
                "checkpoint_id",
                "checkpoint_revision",
                "workflow_run_id",
                "node_id",
                "tool_name",
                "risk_level",
                "approval_action",
                "payload_hash",
                "schema_hash",
                "status",
                "decided_at",
                "decided_by",
                "reason",
            },
            code=WORKFLOW_CHECKPOINT_INVALID,
            field="approval_decision",
        )
        return cls(
            request_id=_require_text_identifier_field(data, "request_id"),
            checkpoint_id=_require_file_identifier_field(data, "checkpoint_id"),
            checkpoint_revision=_require_non_negative_int_field(data, "checkpoint_revision"),
            workflow_run_id=_require_text_identifier_field(data, "workflow_run_id"),
            node_id=_require_text_identifier_field(data, "node_id"),
            tool_name=_require_non_empty_string_field(data, "tool_name"),
            risk_level=_require_literal_field(data, "risk_level", _ALLOWED_RISK_LEVELS),
            approval_action=_require_non_empty_string_field(data, "approval_action"),
            payload_hash=_require_sha256_field(data, "payload_hash"),
            schema_hash=_require_sha256_field(data, "schema_hash"),
            status=_require_literal_field(data, "status", _APPROVAL_DECISION_STATUSES),
            decided_at=_require_iso_datetime_field(data, "decided_at"),
            decided_by=_optional_string_field(data, "decided_by"),
            reason=_optional_string_field(data, "reason"),
        )


@dataclass(frozen=True)
class ExecutionClaim:
    execution_id: str
    checkpoint_id: str
    node_id: str
    claim_revision: int
    claimed_at: str
    lease_expires_at: str
    consumed_at: str | None
    result_hash: str | None
    status: str

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _require_text_identifier(self.execution_id, "execution_id")
        _require_file_identifier(self.checkpoint_id, "checkpoint_id")
        _require_text_identifier(self.node_id, "node_id")
        _require_non_negative_int(self.claim_revision, "claim_revision")
        _require_iso_datetime(self.claimed_at, "claimed_at")
        _require_iso_datetime(self.lease_expires_at, "lease_expires_at")
        _require_literal(self.status, _EXECUTION_CLAIM_STATUSES, "status")
        if _parse_iso_datetime(self.lease_expires_at) < _parse_iso_datetime(self.claimed_at):
            raise WorkflowCheckpointError(
                "lease_expires_at must not be earlier than claimed_at",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="lease_expires_at",
            )
        if self.status == "claimed":
            if self.consumed_at is not None:
                raise WorkflowCheckpointError(
                    "claimed execution claims must not declare consumed_at",
                    code=WORKFLOW_CHECKPOINT_INVALID,
                    field="consumed_at",
                )
            if self.result_hash is not None:
                raise WorkflowCheckpointError(
                    "claimed execution claims must not declare result_hash",
                    code=WORKFLOW_CHECKPOINT_INVALID,
                    field="result_hash",
                )
        elif self.status == "completed":
            _require_iso_datetime(self.consumed_at, "consumed_at")
            _require_sha256(self.result_hash, "result_hash")
            if self.consumed_at is None or self.result_hash is None:
                raise WorkflowCheckpointError(
                    "completed execution claims require consumed_at and result_hash",
                    code=WORKFLOW_CHECKPOINT_INVALID,
                    field="status",
                )
        elif self.status == "abandoned":
            if self.result_hash is not None:
                raise WorkflowCheckpointError(
                    "abandoned execution claims must not declare result_hash",
                    code=WORKFLOW_CHECKPOINT_INVALID,
                    field="result_hash",
                )
            if self.consumed_at is not None:
                _require_iso_datetime(self.consumed_at, "consumed_at")
        else:
            raise WorkflowCheckpointError(
                "unsupported execution claim status",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="status",
            )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "execution_id": self.execution_id,
            "checkpoint_id": self.checkpoint_id,
            "node_id": self.node_id,
            "claim_revision": self.claim_revision,
            "claimed_at": self.claimed_at,
            "lease_expires_at": self.lease_expires_at,
            "consumed_at": self.consumed_at,
            "result_hash": self.result_hash,
            "status": self.status,
        }
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExecutionClaim":
        _require_mapping(data, "execution claim")
        _reject_unknown_fields(
            data,
            {
                "execution_id",
                "checkpoint_id",
                "node_id",
                "claim_revision",
                "claimed_at",
                "lease_expires_at",
                "consumed_at",
                "result_hash",
                "status",
            },
            code=WORKFLOW_CHECKPOINT_INVALID,
            field="execution_claim",
        )
        return cls(
            execution_id=_require_text_identifier_field(data, "execution_id"),
            checkpoint_id=_require_file_identifier_field(data, "checkpoint_id"),
            node_id=_require_text_identifier_field(data, "node_id"),
            claim_revision=_require_non_negative_int_field(data, "claim_revision"),
            claimed_at=_require_iso_datetime_field(data, "claimed_at"),
            lease_expires_at=_require_iso_datetime_field(data, "lease_expires_at"),
            consumed_at=_optional_string_field(data, "consumed_at"),
            result_hash=_optional_sha256_field(data, "result_hash"),
            status=_require_literal_field(data, "status", _EXECUTION_CLAIM_STATUSES),
        )


@dataclass(frozen=True)
class WorkflowApprovalCycleRecord:
    cycle_version: int
    cycle_index: int
    pending_approval: PendingApprovalRecord
    approval_decision: ApprovalDecisionRecord
    execution_claim: ExecutionClaim
    cycle_status: str
    started_revision: int
    ended_revision: int
    completed_at: str
    next_node_index_after: int
    error_code: str | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _require_exact_int(self.cycle_version, WORKFLOW_APPROVAL_CYCLE_VERSION, "cycle_version")
        _require_non_negative_int(self.cycle_index, "cycle_index")
        if type(self.pending_approval) is not PendingApprovalRecord:
            raise WorkflowCheckpointError(
                "approval cycle pending_approval must be a PendingApprovalRecord",
                code=WORKFLOW_APPROVAL_CYCLE_INVALID,
                field="approval_cycle_history",
            )
        if type(self.approval_decision) is not ApprovalDecisionRecord:
            raise WorkflowCheckpointError(
                "approval cycle approval_decision must be an ApprovalDecisionRecord",
                code=WORKFLOW_APPROVAL_CYCLE_INVALID,
                field="approval_cycle_history",
            )
        if type(self.execution_claim) is not ExecutionClaim:
            raise WorkflowCheckpointError(
                "approval cycle execution_claim must be an ExecutionClaim",
                code=WORKFLOW_APPROVAL_CYCLE_INVALID,
                field="approval_cycle_history",
            )
        _require_literal(self.cycle_status, _APPROVAL_CYCLE_STATUSES, "cycle_status")
        _require_non_negative_int(self.started_revision, "started_revision")
        _require_non_negative_int(self.ended_revision, "ended_revision")
        if self.started_revision >= self.ended_revision:
            raise WorkflowCheckpointError(
                "approval cycle started_revision must be earlier than ended_revision",
                code=WORKFLOW_APPROVAL_CYCLE_INVALID,
                field="approval_cycle_history",
            )
        _require_iso_datetime(self.completed_at, "completed_at")
        if not self.completed_at.endswith("Z"):
            raise WorkflowCheckpointError(
                "approval cycle completed_at must use UTC Z",
                code=WORKFLOW_APPROVAL_CYCLE_INVALID,
                field="approval_cycle_history",
            )
        _require_non_negative_int(self.next_node_index_after, "next_node_index_after")
        if self.error_code is not None:
            _require_safe_summary_text(self.error_code, "error_code")
        if self.pending_approval.status != "pending":
            raise WorkflowCheckpointError(
                "approval cycle pending record must be pending",
                code=WORKFLOW_APPROVAL_CYCLE_INVALID,
                field="approval_cycle_history",
            )
        if self.approval_decision.status != "approved":
            raise WorkflowCheckpointError(
                "approval cycle decision must be approved",
                code=WORKFLOW_APPROVAL_CYCLE_INVALID,
                field="approval_cycle_history",
            )
        try:
            _validate_decision_matches_pending(self.approval_decision, self.pending_approval)
        except WorkflowCheckpointError as exc:
            raise WorkflowCheckpointError(
                "approval cycle decision binding mismatch",
                code=WORKFLOW_APPROVAL_CYCLE_INVALID,
                field="approval_cycle_history",
            ) from exc
        if self.execution_claim.checkpoint_id != self.approval_decision.checkpoint_id:
            raise WorkflowCheckpointError(
                "approval cycle claim checkpoint_id mismatch",
                code=WORKFLOW_APPROVAL_CYCLE_INVALID,
                field="approval_cycle_history",
            )
        if self.execution_claim.node_id != self.approval_decision.node_id:
            raise WorkflowCheckpointError(
                "approval cycle claim node_id mismatch",
                code=WORKFLOW_APPROVAL_CYCLE_INVALID,
                field="approval_cycle_history",
            )
        if self.execution_claim.claim_revision != self.approval_decision.checkpoint_revision:
            raise WorkflowCheckpointError(
                "approval cycle claim revision mismatch",
                code=WORKFLOW_APPROVAL_CYCLE_INVALID,
                field="approval_cycle_history",
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "cycle_version": self.cycle_version,
            "cycle_index": self.cycle_index,
            "pending_approval": self.pending_approval.to_dict(),
            "approval_decision": self.approval_decision.to_dict(),
            "execution_claim": self.execution_claim.to_dict(),
            "cycle_status": self.cycle_status,
            "started_revision": self.started_revision,
            "ended_revision": self.ended_revision,
            "completed_at": self.completed_at,
            "next_node_index_after": self.next_node_index_after,
            "error_code": self.error_code,
        }

    def safe_to_dict(self) -> dict[str, Any]:
        return {
            "cycle_version": self.cycle_version,
            "cycle_index": self.cycle_index,
            "cycle_status": self.cycle_status,
            "node_id": self.pending_approval.node_id,
            "tool_name": self.pending_approval.tool_name,
            "request_id": self.pending_approval.request_id,
            "claim_id": self.execution_claim.execution_id,
            "risk_level": self.pending_approval.risk_level,
            "approval_action": self.pending_approval.approval_action,
            "payload_hash": self.pending_approval.payload_hash,
            "schema_hash": self.pending_approval.schema_hash,
            "started_revision": self.started_revision,
            "ended_revision": self.ended_revision,
            "completed_at": self.completed_at,
            "next_node_index_after": self.next_node_index_after,
            "error_code": self.error_code,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkflowApprovalCycleRecord":
        _require_mapping(data, "workflow approval cycle record")
        _reject_unknown_fields(
            data,
            {
                "cycle_version",
                "cycle_index",
                "pending_approval",
                "approval_decision",
                "execution_claim",
                "cycle_status",
                "started_revision",
                "ended_revision",
                "completed_at",
                "next_node_index_after",
                "error_code",
            },
            code=WORKFLOW_APPROVAL_CYCLE_INVALID,
            field="approval_cycle_history",
        )
        _reject_missing_fields(
            data,
            {
                "cycle_version",
                "cycle_index",
                "pending_approval",
                "approval_decision",
                "execution_claim",
                "cycle_status",
                "started_revision",
                "ended_revision",
                "completed_at",
                "next_node_index_after",
                "error_code",
            },
            code=WORKFLOW_APPROVAL_CYCLE_INVALID,
            field="approval_cycle_history",
        )
        return cls(
            cycle_version=_require_exact_int(data["cycle_version"], WORKFLOW_APPROVAL_CYCLE_VERSION, "cycle_version"),
            cycle_index=_require_non_negative_int_field(data, "cycle_index"),
            pending_approval=PendingApprovalRecord.from_dict(_require_mapping(data["pending_approval"], "pending_approval")),
            approval_decision=ApprovalDecisionRecord.from_dict(_require_mapping(data["approval_decision"], "approval_decision")),
            execution_claim=ExecutionClaim.from_dict(_require_mapping(data["execution_claim"], "execution_claim")),
            cycle_status=_require_literal_field(data, "cycle_status", _APPROVAL_CYCLE_STATUSES),
            started_revision=_require_non_negative_int_field(data, "started_revision"),
            ended_revision=_require_non_negative_int_field(data, "ended_revision"),
            completed_at=_require_iso_datetime_field(data, "completed_at"),
            next_node_index_after=_require_non_negative_int_field(data, "next_node_index_after"),
            error_code=_optional_string_field(data, "error_code"),
        )


@dataclass(frozen=True)
class WorkflowCheckpoint:
    checkpoint_version: int
    checkpoint_id: str
    workflow_run_id: str
    workspace_fingerprint: str
    workflow_spec_hash: str
    revision: int
    status: str
    created_at: str
    updated_at: str
    next_node_index: int
    pending_node_id: str | None = None
    completed_node_ids: list[str] = field(default_factory=list)
    failed_node_id: str | None = None
    action_results: list[Any] = field(default_factory=list)
    verification_notes: list[str] = field(default_factory=list)
    stage_events: list[dict[str, Any]] = field(default_factory=list)
    pending_approval: PendingApprovalRecord | None = None
    approval_decision: ApprovalDecisionRecord | None = None
    execution_claim: ExecutionClaim | None = None
    last_error_code: str | None = None
    last_error_message: str | None = None
    node_result_records: tuple[CheckpointNodeResultRecord, ...] = ()
    approval_cycle_history: tuple[WorkflowApprovalCycleRecord, ...] = ()

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _require_supported_checkpoint_version(self.checkpoint_version)
        _require_file_identifier(self.checkpoint_id, "checkpoint_id")
        _require_text_identifier(self.workflow_run_id, "workflow_run_id")
        _require_sha256(self.workspace_fingerprint, "workspace_fingerprint")
        _require_sha256(self.workflow_spec_hash, "workflow_spec_hash")
        _require_non_negative_int(self.revision, "revision")
        _require_literal(self.status, _WORKFLOW_STATUSES, "status")
        _require_iso_datetime(self.created_at, "created_at")
        _require_iso_datetime(self.updated_at, "updated_at")
        if _parse_iso_datetime(self.updated_at) < _parse_iso_datetime(self.created_at):
            raise WorkflowCheckpointError(
                "updated_at must not be earlier than created_at",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="updated_at",
            )
        _require_non_negative_int(self.next_node_index, "next_node_index")
        if self.pending_node_id is not None:
            _require_text_identifier(self.pending_node_id, "pending_node_id")
        if self.failed_node_id is not None:
            _require_text_identifier(self.failed_node_id, "failed_node_id")
        _require_unique_text_identifiers(self.completed_node_ids, "completed_node_ids")
        if self.pending_node_id is not None and self.pending_node_id in self.completed_node_ids:
            raise WorkflowCheckpointError(
                "pending_node_id must not appear in completed_node_ids",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="pending_node_id",
            )
        if self.failed_node_id is not None and self.failed_node_id in self.completed_node_ids:
            raise WorkflowCheckpointError(
                "failed_node_id must not appear in completed_node_ids",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="failed_node_id",
            )
        _validate_json_safe_value(self.action_results, field_name="action_results")
        _validate_verification_notes(self.verification_notes)
        _validate_json_safe_value(self.stage_events, field_name="stage_events")
        if self.pending_approval is not None and not isinstance(self.pending_approval, PendingApprovalRecord):
            raise WorkflowCheckpointError(
                "pending_approval must be a PendingApprovalRecord",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="pending_approval",
            )
        if self.approval_decision is not None and not isinstance(self.approval_decision, ApprovalDecisionRecord):
            raise WorkflowCheckpointError(
                "approval_decision must be an ApprovalDecisionRecord",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="approval_decision",
            )
        if self.execution_claim is not None and not isinstance(self.execution_claim, ExecutionClaim):
            raise WorkflowCheckpointError(
                "execution_claim must be an ExecutionClaim",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="execution_claim",
            )
        _validate_checkpoint_state(self)
        if self.last_error_code is not None:
            _require_safe_summary_text(self.last_error_code, "last_error_code")
        if self.last_error_message is not None:
            _require_safe_summary_text(self.last_error_message, "last_error_message")
        _validate_node_result_records(self.node_result_records, checkpoint_version=self.checkpoint_version)
        _validate_approval_cycle_history(self)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "checkpoint_version": self.checkpoint_version,
            "checkpoint_id": self.checkpoint_id,
            "workflow_run_id": self.workflow_run_id,
            "workspace_fingerprint": self.workspace_fingerprint,
            "workflow_spec_hash": self.workflow_spec_hash,
            "revision": self.revision,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "next_node_index": self.next_node_index,
            "pending_node_id": self.pending_node_id,
            "completed_node_ids": list(self.completed_node_ids),
            "failed_node_id": self.failed_node_id,
            "action_results": [_clone_json_value(item) for item in self.action_results],
            "verification_notes": list(self.verification_notes),
            "stage_events": [_clone_json_value(item) for item in self.stage_events],
            "pending_approval": self.pending_approval.to_dict() if self.pending_approval else None,
            "approval_decision": self.approval_decision.to_dict() if self.approval_decision else None,
            "execution_claim": self.execution_claim.to_dict() if self.execution_claim else None,
            "last_error_code": self.last_error_code,
            "last_error_message": self.last_error_message,
        }
        if self.checkpoint_version in {WORKFLOW_CHECKPOINT_NODE_RESULTS_VERSION, WORKFLOW_CHECKPOINT_VERSION}:
            payload["node_result_records"] = [record.to_dict() for record in self.node_result_records]
        if self.checkpoint_version == WORKFLOW_CHECKPOINT_VERSION:
            payload["approval_cycle_history"] = [record.to_dict() for record in self.approval_cycle_history]
        _validate_json_safe_value(payload, field_name="checkpoint")
        return payload

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)

    @classmethod
    def from_json(cls, payload: str) -> "WorkflowCheckpoint":
        return cls.from_dict(json.loads(payload))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "WorkflowCheckpoint":
        _require_mapping(data, "workflow checkpoint")
        _reject_missing_fields(
            data,
            {"checkpoint_version"},
            code=WORKFLOW_CHECKPOINT_INVALID,
            field="workflow_checkpoint",
        )
        checkpoint_version = _require_supported_checkpoint_version(data["checkpoint_version"])
        if checkpoint_version == WORKFLOW_CHECKPOINT_LEGACY_VERSION:
            allowed_fields = _WORKFLOW_CHECKPOINT_V1_FIELDS
        elif checkpoint_version == WORKFLOW_CHECKPOINT_NODE_RESULTS_VERSION:
            allowed_fields = _WORKFLOW_CHECKPOINT_V2_FIELDS
        else:
            allowed_fields = _WORKFLOW_CHECKPOINT_V3_FIELDS
        _reject_unknown_fields(data, allowed_fields, code=WORKFLOW_CHECKPOINT_INVALID, field="workflow_checkpoint")
        _reject_missing_fields(data, allowed_fields, code=WORKFLOW_CHECKPOINT_INVALID, field="workflow_checkpoint")
        return cls(
            checkpoint_version=checkpoint_version,
            checkpoint_id=_require_file_identifier_field(data, "checkpoint_id"),
            workflow_run_id=_require_text_identifier_field(data, "workflow_run_id"),
            workspace_fingerprint=_require_sha256_field(data, "workspace_fingerprint"),
            workflow_spec_hash=_require_sha256_field(data, "workflow_spec_hash"),
            revision=_require_non_negative_int_field(data, "revision"),
            status=_require_literal_field(data, "status", _WORKFLOW_STATUSES),
            created_at=_require_iso_datetime_field(data, "created_at"),
            updated_at=_require_iso_datetime_field(data, "updated_at"),
            next_node_index=_require_non_negative_int_field(data, "next_node_index"),
            pending_node_id=_optional_text_identifier_field(data, "pending_node_id"),
            completed_node_ids=_require_text_identifier_list_field(data, "completed_node_ids"),
            failed_node_id=_optional_text_identifier_field(data, "failed_node_id"),
            action_results=_require_action_results_field(data, "action_results"),
            verification_notes=_require_string_list_field(data, "verification_notes"),
            stage_events=_require_json_object_list_field(data, "stage_events"),
            pending_approval=_from_optional_dict(data, "pending_approval", PendingApprovalRecord.from_dict),
            approval_decision=_from_optional_dict(data, "approval_decision", ApprovalDecisionRecord.from_dict),
            execution_claim=_from_optional_dict(data, "execution_claim", ExecutionClaim.from_dict),
            last_error_code=_optional_string_field(data, "last_error_code"),
            last_error_message=_optional_string_field(data, "last_error_message"),
            node_result_records=(
                ()
                if checkpoint_version == WORKFLOW_CHECKPOINT_LEGACY_VERSION
                else _require_node_result_records_field(data, "node_result_records")
            ),
            approval_cycle_history=(
                _require_approval_cycle_history_field(data, "approval_cycle_history")
                if checkpoint_version == WORKFLOW_CHECKPOINT_VERSION
                else ()
            ),
        )


class WorkflowCheckpointStore:
    def __init__(self, workspace_root: Path | str, *, max_checkpoint_bytes: int = DEFAULT_MAX_CHECKPOINT_BYTES):
        self.workspace_root = _resolve_workspace_root(workspace_root)
        self.max_checkpoint_bytes = _require_positive_int_value(max_checkpoint_bytes, "max_checkpoint_bytes")
        self._workspace_fingerprint = compute_workspace_fingerprint(self.workspace_root)
        self._checkpoint_root = self.workspace_root / CHECKPOINT_DIRECTORY_NAME
        self._lock = threading.RLock()

    @property
    def checkpoint_root(self) -> Path:
        return self._checkpoint_root

    @property
    def workspace_fingerprint(self) -> str:
        return self._workspace_fingerprint

    def exists(self, checkpoint_id: str) -> bool:
        path = self._checkpoint_path(checkpoint_id)
        return path.exists()

    def create(self, checkpoint: WorkflowCheckpoint) -> WorkflowCheckpoint:
        if checkpoint.revision != 0:
            raise WorkflowCheckpointError(
                "new checkpoints must start at revision 0",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="revision",
                details={"expected": 0, "value": checkpoint.revision},
            )
        if checkpoint.status not in {"created", "pending_approval"}:
            raise WorkflowCheckpointError(
                "new checkpoints must start in created or pending_approval status",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="status",
            )
        self._assert_store_matches(checkpoint.workspace_fingerprint, checkpoint.workflow_spec_hash)
        path = self._checkpoint_path(checkpoint.checkpoint_id)
        with self._lock:
            if path.exists() or path.is_symlink():
                raise WorkflowCheckpointError(
                    "checkpoint already exists",
                    code=WORKFLOW_CHECKPOINT_REVISION_CONFLICT,
                    field="checkpoint_id",
                )
            self._ensure_parent_directory(path)
            persisted = replace(checkpoint, revision=1, updated_at=_utc_now())
            self._assert_store_matches(persisted.workspace_fingerprint, persisted.workflow_spec_hash)
            self._validate_serialized_size(persisted)
            self._atomic_write_json(path, persisted.to_dict())
            return persisted

    def load(self, checkpoint_id: str) -> WorkflowCheckpoint:
        path = self._checkpoint_path(checkpoint_id)
        with self._lock:
            if not path.exists():
                raise WorkflowCheckpointError(
                    "checkpoint not found",
                    code=WORKFLOW_CHECKPOINT_NOT_FOUND,
                    field="checkpoint_id",
                )
            self._ensure_existing_path_is_safe(path)
            if path.stat().st_size > self.max_checkpoint_bytes:
                raise WorkflowCheckpointError(
                    "checkpoint file exceeds the configured size limit",
                    code=WORKFLOW_CHECKPOINT_TOO_LARGE,
                    field="checkpoint_id",
                )
            try:
                raw = path.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as exc:
                raise WorkflowCheckpointError(
                    "checkpoint could not be read",
                    code=WORKFLOW_CHECKPOINT_CORRUPT,
                    field="checkpoint_id",
                ) from exc
            try:
                data = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise WorkflowCheckpointError(
                    "checkpoint JSON is corrupt",
                    code=WORKFLOW_CHECKPOINT_CORRUPT,
                    field="checkpoint_id",
                ) from exc
            try:
                checkpoint = WorkflowCheckpoint.from_dict(data)
            except WorkflowCheckpointError as exc:
                if exc.code == WORKFLOW_CHECKPOINT_VERSION_UNSUPPORTED:
                    raise
                raise WorkflowCheckpointError(
                    "checkpoint JSON is invalid",
                    code=WORKFLOW_CHECKPOINT_INVALID,
                    field="checkpoint_id",
                    details={"cause": exc.code},
                ) from exc
            self._assert_store_matches(checkpoint.workspace_fingerprint, checkpoint.workflow_spec_hash)
            return checkpoint

    def save(self, checkpoint: WorkflowCheckpoint, *, expected_revision: int) -> WorkflowCheckpoint:
        _require_non_negative_int(expected_revision, "expected_revision")
        if checkpoint.revision != expected_revision:
            raise WorkflowCheckpointError(
                "checkpoint revision does not match expected revision",
                code=WORKFLOW_CHECKPOINT_REVISION_CONFLICT,
                field="revision",
                details={"expected": expected_revision, "value": checkpoint.revision},
            )
        self._assert_store_matches(checkpoint.workspace_fingerprint, checkpoint.workflow_spec_hash)
        path = self._checkpoint_path(checkpoint.checkpoint_id)
        with self._lock:
            if not path.exists():
                raise WorkflowCheckpointError(
                    "checkpoint not found",
                    code=WORKFLOW_CHECKPOINT_NOT_FOUND,
                    field="checkpoint_id",
                )
            self._ensure_existing_path_is_safe(path)
            current = self.load(checkpoint.checkpoint_id)
            if current.revision != expected_revision:
                raise WorkflowCheckpointError(
                    "checkpoint revision does not match expected revision",
                    code=WORKFLOW_CHECKPOINT_REVISION_CONFLICT,
                    field="revision",
                    details={"expected": expected_revision, "value": current.revision},
                )
            self._assert_store_matches(current.workspace_fingerprint, current.workflow_spec_hash)
            self._assert_save_compatible(current, checkpoint)
            validate_checkpoint_transition(current.status, checkpoint.status)
            persisted = replace(checkpoint, revision=expected_revision + 1, updated_at=_utc_now())
            self._assert_store_matches(persisted.workspace_fingerprint, persisted.workflow_spec_hash)
            self._validate_serialized_size(persisted)
            self._atomic_write_json(path, persisted.to_dict())
            return persisted

    def _assert_save_compatible(self, current: WorkflowCheckpoint, candidate: WorkflowCheckpoint) -> None:
        if current.checkpoint_id != candidate.checkpoint_id:
            raise WorkflowCheckpointError(
                "checkpoint id mismatch",
                code=WORKFLOW_CHECKPOINT_REVISION_CONFLICT,
                field="checkpoint_id",
            )
        if current.workflow_run_id != candidate.workflow_run_id:
            raise WorkflowCheckpointError(
                "workflow run id mismatch",
                code=WORKFLOW_CHECKPOINT_REVISION_CONFLICT,
                field="workflow_run_id",
            )
        if current.workspace_fingerprint != candidate.workspace_fingerprint:
            raise WorkflowCheckpointError(
                "workspace fingerprint mismatch",
                code=WORKFLOW_CHECKPOINT_WORKSPACE_MISMATCH,
                field="workspace_fingerprint",
            )
        if current.workflow_spec_hash != candidate.workflow_spec_hash:
            raise WorkflowCheckpointError(
                "workflow spec hash mismatch",
                code=WORKFLOW_CHECKPOINT_REVISION_CONFLICT,
                field="workflow_spec_hash",
            )
        if current.created_at != candidate.created_at:
            raise WorkflowCheckpointError(
                "created_at must not change across saves",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="created_at",
            )
        if current.checkpoint_version != candidate.checkpoint_version and not _is_allowed_checkpoint_version_upgrade(current, candidate):
            raise WorkflowCheckpointError(
                "checkpoint version must not change across saves",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="checkpoint_version",
            )

    def _assert_store_matches(self, workspace_fingerprint: str, workflow_spec_hash: str) -> None:
        if workspace_fingerprint != self._workspace_fingerprint:
            raise WorkflowCheckpointError(
                "checkpoint workspace does not match this store",
                code=WORKFLOW_CHECKPOINT_WORKSPACE_MISMATCH,
                field="workspace_fingerprint",
                details={"expected": self._workspace_fingerprint, "value": workspace_fingerprint},
            )
        _require_sha256(workflow_spec_hash, "workflow_spec_hash")

    def _checkpoint_path(self, checkpoint_id: str) -> Path:
        checkpoint_id = _require_file_identifier(checkpoint_id, "checkpoint_id")
        candidate = self._checkpoint_root / f"{checkpoint_id}.json"
        resolved = candidate.resolve(strict=False)
        try:
            resolved.relative_to(self.workspace_root)
        except ValueError as exc:
            raise WorkflowCheckpointError(
                "checkpoint path escapes workspace root",
                code=WORKFLOW_CHECKPOINT_PATH_INVALID,
                field="checkpoint_id",
            ) from exc
        return candidate

    def _ensure_existing_path_is_safe(self, path: Path) -> None:
        _ensure_no_symlink_escape(path, self.workspace_root)
        try:
            path.relative_to(self._checkpoint_root)
        except ValueError as exc:
            raise WorkflowCheckpointError(
                "checkpoint path is outside the checkpoint root",
                code=WORKFLOW_CHECKPOINT_PATH_INVALID,
                field="checkpoint_id",
            ) from exc
        if path.is_symlink():
            raise WorkflowCheckpointError(
                "checkpoint file must not be a symlink",
                code=WORKFLOW_CHECKPOINT_SYMLINK_ESCAPE,
                field="checkpoint_id",
            )

    def _ensure_parent_directory(self, path: Path) -> None:
        _ensure_no_symlink_escape(path.parent, self.workspace_root)
        path.parent.mkdir(parents=True, exist_ok=True)

    def _validate_serialized_size(self, checkpoint: WorkflowCheckpoint) -> None:
        payload = canonical_json_bytes(checkpoint.to_dict())
        if len(payload) > self.max_checkpoint_bytes:
            raise WorkflowCheckpointError(
                "checkpoint exceeds the configured size limit",
                code=WORKFLOW_CHECKPOINT_TOO_LARGE,
                field="checkpoint_id",
            )

    def _atomic_write_json(self, path: Path, data: dict[str, Any]) -> None:
        payload = canonical_json_bytes(data)
        if len(payload) > self.max_checkpoint_bytes:
            raise WorkflowCheckpointError(
                "checkpoint exceeds the configured size limit",
                code=WORKFLOW_CHECKPOINT_TOO_LARGE,
                field="checkpoint_id",
            )
        _ensure_no_symlink_escape(path.parent, self.workspace_root)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "wb",
                delete=False,
                dir=str(path.parent),
                prefix=f".{path.name}.",
                suffix=".tmp",
            ) as handle:
                tmp_path = Path(handle.name)
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.chmod(tmp_path, 0o600)
            except OSError:
                pass
            os.replace(tmp_path, path)
            tmp_path = None
            _fsync_directory(path.parent)
        except Exception as exc:
            if tmp_path is not None:
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise WorkflowCheckpointError(
                "checkpoint write failed",
                code=WORKFLOW_CHECKPOINT_WRITE_FAILED,
                field="checkpoint_id",
            ) from exc


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def canonical_json_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def compute_workspace_fingerprint(workspace_root: Path | str) -> str:
    root = _resolve_workspace_root(workspace_root)
    return hashlib.sha256(root.as_posix().encode("utf-8")).hexdigest()


def compute_workflow_spec_hash(spec_snapshot: dict[str, Any]) -> str:
    _require_mapping(spec_snapshot, "workflow spec snapshot")
    return canonical_json_sha256(spec_snapshot)


def validate_checkpoint_transition(previous_status: str, next_status: str) -> None:
    if previous_status not in _WORKFLOW_STATUSES:
        raise WorkflowCheckpointError(
            "previous workflow checkpoint status is invalid",
            code=WORKFLOW_CHECKPOINT_INVALID,
            field="status",
        )
    if next_status not in _WORKFLOW_STATUSES:
        raise WorkflowCheckpointError(
            "next workflow checkpoint status is invalid",
            code=WORKFLOW_CHECKPOINT_INVALID,
            field="status",
        )
    allowed = {
        ("created", "running"),
        ("running", "pending_approval"),
        ("running", "failed"),
        ("running", "cancelled"),
        ("pending_approval", "approved"),
        ("pending_approval", "executing_tool"),
        ("pending_approval", "denied"),
        ("pending_approval", "cancelled"),
        ("approved", "executing_tool"),
        ("approved", "failed"),
        ("executing_tool", "completed"),
        ("executing_tool", "failed"),
        ("executing_tool", "pending_approval"),
    }
    if (previous_status, next_status) not in allowed:
        raise WorkflowCheckpointError(
            "workflow checkpoint transition is not allowed",
            code=WORKFLOW_CHECKPOINT_TRANSITION_INVALID,
            field="status",
            details={"previous": previous_status, "next": next_status},
        )


def new_checkpoint_id() -> str:
    return f"chk_{uuid.uuid4().hex}"


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _validate_checkpoint_state(checkpoint: WorkflowCheckpoint) -> None:
    if checkpoint.pending_approval is not None:
        if checkpoint.pending_approval.workflow_run_id != checkpoint.workflow_run_id:
            raise WorkflowCheckpointError(
                "pending approval workflow_run_id mismatch",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="pending_approval",
            )
        if checkpoint.pending_node_id is not None and checkpoint.pending_approval.node_id != checkpoint.pending_node_id:
            raise WorkflowCheckpointError(
                "pending approval node_id mismatch",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="pending_approval",
            )
    if checkpoint.approval_decision is not None:
        if checkpoint.approval_decision.checkpoint_id != checkpoint.checkpoint_id:
            raise WorkflowCheckpointError(
                "approval decision checkpoint_id mismatch",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="approval_decision",
            )
        if checkpoint.approval_decision.workflow_run_id != checkpoint.workflow_run_id:
            raise WorkflowCheckpointError(
                "approval decision workflow_run_id mismatch",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="approval_decision",
            )
        if checkpoint.pending_node_id is not None and checkpoint.approval_decision.node_id != checkpoint.pending_node_id:
            raise WorkflowCheckpointError(
                "approval decision node_id mismatch",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="approval_decision",
            )
        if checkpoint.pending_approval is not None and checkpoint.approval_decision.status != "pending":
            _validate_decision_matches_pending(checkpoint.approval_decision, checkpoint.pending_approval)
    if checkpoint.execution_claim is not None:
        if checkpoint.execution_claim.checkpoint_id != checkpoint.checkpoint_id:
            raise WorkflowCheckpointError(
                "execution claim checkpoint_id mismatch",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="execution_claim",
            )
        if checkpoint.pending_node_id is not None and checkpoint.execution_claim.node_id != checkpoint.pending_node_id:
            raise WorkflowCheckpointError(
                "execution claim node_id mismatch",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="execution_claim",
            )
        if checkpoint.approval_decision is not None and checkpoint.execution_claim.claim_revision != checkpoint.approval_decision.checkpoint_revision:
            raise WorkflowCheckpointError(
                "execution claim revision must match approval decision revision",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="execution_claim",
            )
    status = checkpoint.status
    if status == "created":
        if checkpoint.pending_approval is not None or checkpoint.approval_decision is not None or checkpoint.execution_claim is not None:
            raise WorkflowCheckpointError(
                "created checkpoints must not include approval or execution records",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="status",
            )
    elif status == "running":
        if checkpoint.pending_approval is not None or checkpoint.approval_decision is not None or checkpoint.execution_claim is not None:
            raise WorkflowCheckpointError(
                "running checkpoints must not include approval or execution records",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="status",
            )
    elif status == "pending_approval":
        if checkpoint.pending_approval is None:
            raise WorkflowCheckpointError(
                "pending approval checkpoints require pending_approval",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="pending_approval",
            )
        if checkpoint.pending_node_id is None:
            raise WorkflowCheckpointError(
                "pending approval checkpoints require pending_node_id",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="pending_node_id",
            )
        if checkpoint.execution_claim is not None:
            raise WorkflowCheckpointError(
                "pending approval checkpoints must not include execution claims",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="execution_claim",
            )
        if checkpoint.checkpoint_version == WORKFLOW_CHECKPOINT_VERSION and checkpoint.approval_decision is not None:
            raise WorkflowCheckpointError(
                "v3 pending approval checkpoints must not include approval decisions",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="approval_decision",
            )
        if checkpoint.approval_decision is not None and checkpoint.approval_decision.status != "pending":
            raise WorkflowCheckpointError(
                "pending approval checkpoints require a pending approval decision",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="approval_decision",
            )
        if checkpoint.pending_approval.status != "pending":
            raise WorkflowCheckpointError(
                "pending approval record must be pending",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="pending_approval",
            )
        if checkpoint.pending_approval.workflow_run_id != checkpoint.workflow_run_id:
            raise WorkflowCheckpointError(
                "pending approval workflow_run_id mismatch",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="pending_approval",
            )
        if checkpoint.pending_approval.node_id != checkpoint.pending_node_id:
            raise WorkflowCheckpointError(
                "pending approval node_id mismatch",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="pending_approval",
            )
        if checkpoint.approval_decision is not None:
            if checkpoint.approval_decision.checkpoint_id != checkpoint.checkpoint_id:
                raise WorkflowCheckpointError(
                    "pending approval decision checkpoint_id mismatch",
                    code=WORKFLOW_CHECKPOINT_INVALID,
                    field="approval_decision",
                )
            if checkpoint.approval_decision.workflow_run_id != checkpoint.workflow_run_id:
                raise WorkflowCheckpointError(
                    "pending approval decision workflow_run_id mismatch",
                    code=WORKFLOW_CHECKPOINT_INVALID,
                    field="approval_decision",
                )
            if checkpoint.approval_decision.node_id != checkpoint.pending_node_id:
                raise WorkflowCheckpointError(
                    "pending approval decision node_id mismatch",
                    code=WORKFLOW_CHECKPOINT_INVALID,
                    field="approval_decision",
                )
            if checkpoint.approval_decision.tool_name != checkpoint.pending_approval.tool_name:
                raise WorkflowCheckpointError(
                    "pending approval decision tool_name mismatch",
                    code=WORKFLOW_CHECKPOINT_INVALID,
                    field="approval_decision",
                )
    elif status == "approved":
        if checkpoint.approval_decision is None:
            raise WorkflowCheckpointError(
                "approved checkpoints require approval_decision",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="approval_decision",
            )
        if checkpoint.approval_decision.status != "approved":
            raise WorkflowCheckpointError(
                "approved checkpoints require an approved decision",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="approval_decision",
            )
        if checkpoint.execution_claim is not None:
            raise WorkflowCheckpointError(
                "approved checkpoints must not include execution claims",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="execution_claim",
            )
    elif status == "denied":
        if checkpoint.approval_decision is None:
            raise WorkflowCheckpointError(
                "denied checkpoints require approval_decision",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="approval_decision",
            )
        if checkpoint.approval_decision.status != "denied":
            raise WorkflowCheckpointError(
                "denied checkpoints require a denied decision",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="approval_decision",
            )
        if checkpoint.execution_claim is not None:
            raise WorkflowCheckpointError(
                "denied checkpoints must not include execution claims",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="execution_claim",
            )
    elif status == "executing_tool":
        if checkpoint.execution_claim is None:
            raise WorkflowCheckpointError(
                "executing checkpoints require execution_claim",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="execution_claim",
            )
        if checkpoint.execution_claim.status != "claimed":
            raise WorkflowCheckpointError(
                "executing checkpoints require a claimed execution",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="execution_claim",
            )
        if checkpoint.approval_decision is None or checkpoint.approval_decision.status != "approved":
            raise WorkflowCheckpointError(
                "executing checkpoints require an approved decision",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="approval_decision",
            )
        if checkpoint.pending_approval is None:
            raise WorkflowCheckpointError(
                "executing checkpoints require the original pending approval binding",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="pending_approval",
            )
    elif status == "completed":
        if checkpoint.checkpoint_version == WORKFLOW_CHECKPOINT_VERSION:
            if checkpoint.pending_approval is not None or checkpoint.approval_decision is not None or checkpoint.execution_claim is not None:
                raise WorkflowCheckpointError(
                    "v3 completed checkpoints must archive active approval fields",
                    code=WORKFLOW_CHECKPOINT_INVALID,
                    field="approval_cycle_history",
                )
            return
        if checkpoint.pending_approval is not None:
            raise WorkflowCheckpointError(
                "completed checkpoints must not include pending approval records",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="pending_approval",
            )
        if checkpoint.execution_claim is None or checkpoint.execution_claim.status not in {"completed", "abandoned"}:
            raise WorkflowCheckpointError(
                "completed checkpoints require a finished execution claim",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="execution_claim",
            )
        if checkpoint.approval_decision is None or checkpoint.approval_decision.status != "approved":
            raise WorkflowCheckpointError(
                "completed checkpoints require an approved decision",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="approval_decision",
            )
    elif status == "failed":
        if checkpoint.last_error_code is None:
            raise WorkflowCheckpointError(
                "failed checkpoints require last_error_code",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="last_error_code",
            )
        if checkpoint.checkpoint_version == WORKFLOW_CHECKPOINT_VERSION:
            if checkpoint.pending_approval is not None or checkpoint.approval_decision is not None or checkpoint.execution_claim is not None:
                raise WorkflowCheckpointError(
                    "v3 failed checkpoints must archive active approval fields",
                    code=WORKFLOW_CHECKPOINT_INVALID,
                    field="approval_cycle_history",
                )
    elif status == "cancelled":
        if checkpoint.execution_claim is not None:
            raise WorkflowCheckpointError(
                "cancelled checkpoints must not include execution claims",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field="execution_claim",
            )
    else:
        raise WorkflowCheckpointError(
            "unsupported workflow checkpoint status",
            code=WORKFLOW_CHECKPOINT_INVALID,
            field="status",
        )


def _validate_decision_matches_pending(decision: ApprovalDecisionRecord, pending: PendingApprovalRecord) -> None:
    if decision.request_id != pending.request_id:
        raise WorkflowCheckpointError("approval decision request_id mismatch", code=WORKFLOW_CHECKPOINT_INVALID, field="approval_decision")
    if decision.workflow_run_id != pending.workflow_run_id:
        raise WorkflowCheckpointError("approval decision workflow_run_id mismatch", code=WORKFLOW_CHECKPOINT_INVALID, field="approval_decision")
    if decision.node_id != pending.node_id:
        raise WorkflowCheckpointError("approval decision node_id mismatch", code=WORKFLOW_CHECKPOINT_INVALID, field="approval_decision")
    if decision.tool_name != pending.tool_name:
        raise WorkflowCheckpointError("approval decision tool_name mismatch", code=WORKFLOW_CHECKPOINT_INVALID, field="approval_decision")
    if decision.risk_level != pending.risk_level:
        raise WorkflowCheckpointError("approval decision risk_level mismatch", code=WORKFLOW_CHECKPOINT_INVALID, field="approval_decision")
    if decision.approval_action != pending.approval_action:
        raise WorkflowCheckpointError("approval decision approval_action mismatch", code=WORKFLOW_CHECKPOINT_INVALID, field="approval_decision")
    if decision.payload_hash != pending.payload_hash:
        raise WorkflowCheckpointError("approval decision payload_hash mismatch", code=WORKFLOW_CHECKPOINT_INVALID, field="approval_decision")
    if decision.schema_hash != pending.schema_hash:
        raise WorkflowCheckpointError("approval decision schema_hash mismatch", code=WORKFLOW_CHECKPOINT_INVALID, field="approval_decision")


def _validate_payload_summary(summary: dict[str, Any]) -> None:
    _require_mapping(summary, "payload_summary")
    _reject_unknown_fields(
        summary,
        _ALLOWED_PAYLOAD_SUMMARY_KEYS,
        code=WORKFLOW_CHECKPOINT_INVALID,
        field="payload_summary",
    )
    _require_non_empty_string_field(summary, "type")
    if summary["type"] != "object":
        raise WorkflowCheckpointError(
            "payload_summary type must be object",
            code=WORKFLOW_CHECKPOINT_INVALID,
            field="payload_summary",
        )
    _require_non_negative_int_field(summary, "key_count")
    _require_string_list_field(summary, "top_level_keys")
    if "truncated_keys" in summary:
        _require_non_negative_int_field(summary, "truncated_keys")
    for optional_list_field in ("missing_features", "features_used"):
        if optional_list_field in summary:
            _require_string_list_field(summary, optional_list_field)
    for optional_text_field in ("model_name", "model_version", "artifact_id", "prediction_status"):
        if optional_text_field in summary:
            _require_non_empty_string_field(summary, optional_text_field)


def _validate_verification_notes(notes: list[str]) -> None:
    if not isinstance(notes, list):
        raise WorkflowCheckpointError(
            "verification_notes must be a list of strings",
            code=WORKFLOW_CHECKPOINT_INVALID,
            field="verification_notes",
        )
    for index, item in enumerate(notes):
        if not isinstance(item, str):
            raise WorkflowCheckpointError(
                "verification_notes must be a list of strings",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field=f"verification_notes[{index}]",
            )
        _require_safe_summary_text(item, f"verification_notes[{index}]")


def _validate_json_safe_value(value: Any, *, field_name: str) -> None:
    _ensure_json_safe(value, field_name=field_name)


def _ensure_json_safe(value: Any, *, field_name: str) -> None:
    if value is None or isinstance(value, (str, bool)):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise WorkflowCheckpointError(
                "non-finite numbers are not allowed in workflow checkpoints",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field=field_name,
            )
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _ensure_json_safe(item, field_name=f"{field_name}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise WorkflowCheckpointError(
                    "workflow checkpoint keys must be strings",
                    code=WORKFLOW_CHECKPOINT_INVALID,
                    field=field_name,
                )
            normalized = _normalize_key(key)
            if normalized in _SENSITIVE_FIELD_NAMES:
                raise WorkflowCheckpointError(
                    "workflow checkpoint contains a sensitive field name",
                    code=WORKFLOW_CHECKPOINT_INVALID,
                    field=field_name,
                    details={"key": key},
                )
            _ensure_json_safe(item, field_name=f"{field_name}.{key}")
        return
    raise WorkflowCheckpointError(
        "workflow checkpoint values must be JSON serializable",
        code=WORKFLOW_CHECKPOINT_INVALID,
        field=field_name,
    )


def _clone_json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise WorkflowCheckpointError(
                "non-finite numbers are not allowed in workflow checkpoints",
                code=WORKFLOW_CHECKPOINT_INVALID,
            )
        return value
    if isinstance(value, list):
        return [_clone_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _clone_json_value(item) for key, item in value.items()}
    raise WorkflowCheckpointError(
        "workflow checkpoint values must be JSON serializable",
        code=WORKFLOW_CHECKPOINT_INVALID,
    )


def _reject_unknown_fields(data: dict[str, Any], allowed: set[str], *, code: str, field: str) -> None:
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise WorkflowCheckpointError(
            "workflow checkpoint contains unknown field(s)",
            code=code,
            field=field,
            details={"unknown": unknown},
        )


def _reject_missing_fields(data: dict[str, Any], required: set[str], *, code: str, field: str) -> None:
    missing = sorted(required - set(data))
    if missing:
        raise WorkflowCheckpointError(
            "workflow checkpoint is missing required field(s)",
            code=code,
            field=field,
            details={"missing": missing},
        )


def _require_mapping(value: Any, context: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise WorkflowCheckpointError(
            f"{context} must be a JSON object",
            code=WORKFLOW_CHECKPOINT_INVALID,
        )
    return value


def _require_non_empty_string(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value:
        raise WorkflowCheckpointError(
            f"{field_name} must be a non-empty string",
            code=WORKFLOW_CHECKPOINT_INVALID,
            field=field_name,
        )
    return value


def _optional_string_field(data: dict[str, Any], field_name: str) -> str | None:
    if field_name not in data or data[field_name] is None:
        return None
    return _require_non_empty_string(data[field_name], field_name)


def _require_non_empty_string_field(data: dict[str, Any], field_name: str) -> str:
    return _require_non_empty_string(data[field_name], field_name)


def _require_exact_int(value: Any, expected: int, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value != expected:
        raise WorkflowCheckpointError(
            f"{field_name} must equal {expected}",
            code=WORKFLOW_CHECKPOINT_INVALID,
            field=field_name,
            details={"expected": expected, "value": value},
        )
    return value


def _require_supported_checkpoint_version(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise WorkflowCheckpointError(
            "checkpoint_version must be an integer",
            code=WORKFLOW_CHECKPOINT_VERSION_UNSUPPORTED,
            field="checkpoint_version",
        )
    supported = {WORKFLOW_CHECKPOINT_LEGACY_VERSION, WORKFLOW_CHECKPOINT_NODE_RESULTS_VERSION, WORKFLOW_CHECKPOINT_VERSION}
    if value not in supported:
        raise WorkflowCheckpointError(
            "unsupported workflow checkpoint version",
            code=WORKFLOW_CHECKPOINT_VERSION_UNSUPPORTED,
            field="checkpoint_version",
            details={"supported": sorted(supported), "value": value},
        )
    return value


def _is_allowed_checkpoint_version_upgrade(current: WorkflowCheckpoint, candidate: WorkflowCheckpoint) -> bool:
    if candidate.checkpoint_version != WORKFLOW_CHECKPOINT_VERSION:
        return False
    if current.checkpoint_version not in {WORKFLOW_CHECKPOINT_LEGACY_VERSION, WORKFLOW_CHECKPOINT_NODE_RESULTS_VERSION}:
        return False
    if current.status != "executing_tool":
        return False
    if candidate.status not in {"pending_approval", "completed", "failed"}:
        return False
    return True


def _required_int_field(data: dict[str, Any], field_name: str) -> int:
    value = data[field_name]
    if isinstance(value, bool) or not isinstance(value, int):
        raise WorkflowCheckpointError(
            f"{field_name} must be an integer",
            code=WORKFLOW_CHECKPOINT_INVALID,
            field=field_name,
        )
    return value


def _require_text_identifier(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not _SAFE_TEXT_ID_RE.fullmatch(value):
        raise WorkflowCheckpointError(
            f"{field_name} must be a safe identifier",
            code=WORKFLOW_CHECKPOINT_INVALID,
            field=field_name,
        )
    if value in {".", ".."}:
        raise WorkflowCheckpointError(
            f"{field_name} must not be a traversal token",
            code=WORKFLOW_CHECKPOINT_INVALID,
            field=field_name,
        )
    return value


def _require_file_identifier(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not _SAFE_FILE_ID_RE.fullmatch(value):
        raise WorkflowCheckpointError(
            f"{field_name} must be a safe file identifier",
            code=WORKFLOW_CHECKPOINT_PATH_INVALID,
            field=field_name,
        )
    if value in {".", ".."}:
        raise WorkflowCheckpointError(
            f"{field_name} must not be a traversal token",
            code=WORKFLOW_CHECKPOINT_PATH_INVALID,
            field=field_name,
        )
    return value


def _require_text_identifier_field(data: dict[str, Any], field_name: str) -> str:
    return _require_text_identifier(data[field_name], field_name)


def _require_node_result_records_field(data: dict[str, Any], field_name: str) -> tuple[CheckpointNodeResultRecord, ...]:
    value = data[field_name]
    if not isinstance(value, list):
        raise WorkflowCheckpointError(
            "node_result_records must be a list",
            code=WORKFLOW_CHECKPOINT_NODE_RESULT_INVALID,
            field=field_name,
        )
    records: list[CheckpointNodeResultRecord] = []
    for index, item in enumerate(value):
        try:
            records.append(CheckpointNodeResultRecord.from_dict(item))
        except CheckpointNodeResultError as exc:
            raise WorkflowCheckpointError(
                "node_result_records contains an invalid record",
                code=WORKFLOW_CHECKPOINT_NODE_RESULT_INVALID,
                field=f"{field_name}[{index}]",
                details={"cause": exc.code},
            ) from exc
    return tuple(records)


def _validate_node_result_records(records: tuple[CheckpointNodeResultRecord, ...], *, checkpoint_version: int) -> None:
    if not isinstance(records, tuple):
        raise WorkflowCheckpointError(
            "node_result_records must be a tuple",
            code=WORKFLOW_CHECKPOINT_NODE_RESULT_INVALID,
            field="node_result_records",
        )
    if checkpoint_version == WORKFLOW_CHECKPOINT_LEGACY_VERSION and records:
        raise WorkflowCheckpointError(
            "legacy checkpoints must not contain node result records",
            code=WORKFLOW_CHECKPOINT_NODE_RESULT_INVALID,
            field="node_result_records",
        )
    seen: set[str] = set()
    for index, record in enumerate(records):
        if type(record) is not CheckpointNodeResultRecord:
            raise WorkflowCheckpointError(
                "node_result_records must contain checkpoint node result records",
                code=WORKFLOW_CHECKPOINT_NODE_RESULT_INVALID,
                field=f"node_result_records[{index}]",
            )
        if record.node_id in seen:
            raise WorkflowCheckpointError(
                "node_result_records contains duplicate node ids",
                code=WORKFLOW_CHECKPOINT_NODE_RESULT_DUPLICATE,
                field="node_result_records",
            )
        seen.add(record.node_id)


def _require_approval_cycle_history_field(data: dict[str, Any], field_name: str) -> tuple[WorkflowApprovalCycleRecord, ...]:
    value = data[field_name]
    if not isinstance(value, list):
        raise WorkflowCheckpointError(
            "approval_cycle_history must be a list",
            code=WORKFLOW_APPROVAL_CYCLE_INVALID,
            field=field_name,
        )
    records: list[WorkflowApprovalCycleRecord] = []
    for index, item in enumerate(value):
        try:
            records.append(WorkflowApprovalCycleRecord.from_dict(item))
        except WorkflowCheckpointError as exc:
            raise WorkflowCheckpointError(
                "approval_cycle_history contains an invalid record",
                code=WORKFLOW_APPROVAL_CYCLE_INVALID,
                field=f"{field_name}[{index}]",
                details={"cause": exc.code},
            ) from exc
    return tuple(records)


def _validate_approval_cycle_history(checkpoint: WorkflowCheckpoint) -> None:
    records = checkpoint.approval_cycle_history
    if not isinstance(records, tuple):
        raise WorkflowCheckpointError(
            "approval_cycle_history must be a tuple",
            code=WORKFLOW_APPROVAL_CYCLE_INVALID,
            field="approval_cycle_history",
        )
    if checkpoint.checkpoint_version != WORKFLOW_CHECKPOINT_VERSION and records:
        raise WorkflowCheckpointError(
            "legacy checkpoints must not contain approval cycle history",
            code=WORKFLOW_APPROVAL_CYCLE_INVALID,
            field="approval_cycle_history",
        )
    seen_request_ids: set[str] = set()
    seen_claim_ids: set[str] = set()
    for expected_index, record in enumerate(records):
        if type(record) is not WorkflowApprovalCycleRecord:
            raise WorkflowCheckpointError(
                "approval_cycle_history must contain workflow approval cycle records",
                code=WORKFLOW_APPROVAL_CYCLE_INVALID,
                field=f"approval_cycle_history[{expected_index}]",
            )
        if record.cycle_index != expected_index:
            raise WorkflowCheckpointError(
                "approval_cycle_history cycle indexes must be contiguous",
                code=WORKFLOW_APPROVAL_CYCLE_INVALID,
                field="approval_cycle_history",
            )
        if record.pending_approval.workflow_run_id != checkpoint.workflow_run_id:
            raise WorkflowCheckpointError(
                "approval cycle workflow_run_id mismatch",
                code=WORKFLOW_APPROVAL_CYCLE_INVALID,
                field="approval_cycle_history",
            )
        if record.approval_decision.checkpoint_id != checkpoint.checkpoint_id:
            raise WorkflowCheckpointError(
                "approval cycle checkpoint_id mismatch",
                code=WORKFLOW_APPROVAL_CYCLE_INVALID,
                field="approval_cycle_history",
            )
        if record.execution_claim.checkpoint_id != checkpoint.checkpoint_id:
            raise WorkflowCheckpointError(
                "approval cycle claim checkpoint_id mismatch",
                code=WORKFLOW_APPROVAL_CYCLE_INVALID,
                field="approval_cycle_history",
            )
        request_id = record.pending_approval.request_id
        if request_id in seen_request_ids:
            raise WorkflowCheckpointError(
                "approval_cycle_history contains duplicate request ids",
                code=WORKFLOW_APPROVAL_CYCLE_DUPLICATE,
                field="approval_cycle_history",
            )
        seen_request_ids.add(request_id)
        claim_id = record.execution_claim.execution_id
        if claim_id in seen_claim_ids:
            raise WorkflowCheckpointError(
                "approval_cycle_history contains duplicate claim ids",
                code=WORKFLOW_APPROVAL_CYCLE_DUPLICATE,
                field="approval_cycle_history",
            )
        seen_claim_ids.add(claim_id)
    if checkpoint.pending_approval is not None and checkpoint.pending_approval.request_id in seen_request_ids:
        raise WorkflowCheckpointError(
            "active pending approval request_id duplicates history",
            code=WORKFLOW_APPROVAL_CYCLE_DUPLICATE,
            field="pending_approval",
        )
    if checkpoint.execution_claim is not None and checkpoint.execution_claim.execution_id in seen_claim_ids:
        raise WorkflowCheckpointError(
            "active execution claim duplicates history",
            code=WORKFLOW_APPROVAL_CYCLE_DUPLICATE,
            field="execution_claim",
        )


def _require_file_identifier_field(data: dict[str, Any], field_name: str) -> str:
    return _require_file_identifier(data[field_name], field_name)


def _optional_text_identifier_field(data: dict[str, Any], field_name: str) -> str | None:
    if field_name not in data or data[field_name] is None:
        return None
    return _require_text_identifier(data[field_name], field_name)


def _require_literal(value: Any, allowed: set[str], field_name: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise WorkflowCheckpointError(
            f"{field_name} must be one of the allowed values",
            code=WORKFLOW_CHECKPOINT_INVALID,
            field=field_name,
            details={"allowed": sorted(allowed), "value": value},
        )
    return value


def _require_literal_field(data: dict[str, Any], field_name: str, allowed: set[str]) -> str:
    return _require_literal(data[field_name], allowed, field_name)


def _require_sha256(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise WorkflowCheckpointError(
            f"{field_name} must be a lowercase SHA-256 hex digest",
            code=WORKFLOW_CHECKPOINT_INVALID,
            field=field_name,
        )
    return value


def _require_sha256_field(data: dict[str, Any], field_name: str) -> str:
    return _require_sha256(data[field_name], field_name)


def _optional_sha256_field(data: dict[str, Any], field_name: str) -> str | None:
    if field_name not in data or data[field_name] is None:
        return None
    return _require_sha256(data[field_name], field_name)


def _require_iso_datetime(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not _ISO_8601_RE.fullmatch(value):
        raise WorkflowCheckpointError(
            f"{field_name} must be a timezone-aware ISO 8601 string",
            code=WORKFLOW_CHECKPOINT_INVALID,
            field=field_name,
        )
    parsed = _parse_iso_datetime(value)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise WorkflowCheckpointError(
            f"{field_name} must include timezone information",
            code=WORKFLOW_CHECKPOINT_INVALID,
            field=field_name,
        )
    return value


def _require_iso_datetime_field(data: dict[str, Any], field_name: str) -> str:
    return _require_iso_datetime(data[field_name], field_name)


def _parse_iso_datetime(value: str) -> datetime:
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    return datetime.fromisoformat(normalized)


def _require_non_negative_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise WorkflowCheckpointError(
            f"{field_name} must be a non-negative integer",
            code=WORKFLOW_CHECKPOINT_INVALID,
            field=field_name,
        )
    return value


def _require_non_negative_int_field(data: dict[str, Any], field_name: str) -> int:
    return _require_non_negative_int(data[field_name], field_name)


def _require_positive_int_value(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise WorkflowCheckpointError(
            f"{field_name} must be a positive integer",
            code=WORKFLOW_CHECKPOINT_INVALID,
            field=field_name,
        )
    return value


def _require_unique_text_identifiers(values: Any, field_name: str) -> list[str]:
    if not isinstance(values, list):
        raise WorkflowCheckpointError(
            f"{field_name} must be a list of identifiers",
            code=WORKFLOW_CHECKPOINT_INVALID,
            field=field_name,
        )
    result: list[str] = []
    seen: set[str] = set()
    for index, item in enumerate(values):
        text = _require_text_identifier(item, f"{field_name}[{index}]")
        if text in seen:
            raise WorkflowCheckpointError(
                f"{field_name} must not contain duplicates",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field=field_name,
            )
        seen.add(text)
        result.append(text)
    return result


def _require_text_identifier_list_field(data: dict[str, Any], field_name: str) -> list[str]:
    return _require_unique_text_identifiers(data[field_name], field_name)


def _require_string_list_field(data: dict[str, Any], field_name: str) -> list[str]:
    value = data[field_name]
    if not isinstance(value, list):
        raise WorkflowCheckpointError(
            f"{field_name} must be a list of strings",
            code=WORKFLOW_CHECKPOINT_INVALID,
            field=field_name,
        )
    result: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str):
            raise WorkflowCheckpointError(
                f"{field_name} must be a list of strings",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field=f"{field_name}[{index}]",
            )
        result.append(item)
    return result


def _require_action_results_field(data: dict[str, Any], field_name: str) -> list[Any]:
    value = data[field_name]
    if not isinstance(value, list):
        raise WorkflowCheckpointError(
            f"{field_name} must be a list of JSON-safe action records",
            code=WORKFLOW_CHECKPOINT_INVALID,
            field=field_name,
        )
    result: list[Any] = []
    for index, item in enumerate(value):
        if isinstance(item, dict):
            _ensure_json_safe(item, field_name=f"{field_name}[{index}]")
            result.append({str(key): _clone_json_value(val) for key, val in item.items()})
            continue
        if isinstance(item, str):
            try:
                parsed = json.loads(item)
            except json.JSONDecodeError:
                _require_safe_summary_text(item, f"{field_name}[{index}]")
            else:
                _ensure_json_safe(parsed, field_name=f"{field_name}[{index}]")
            result.append(item)
            continue
        raise WorkflowCheckpointError(
            f"{field_name} must contain JSON objects or safe text strings",
            code=WORKFLOW_CHECKPOINT_INVALID,
            field=f"{field_name}[{index}]",
        )
    return result


def _require_json_object_list_field(data: dict[str, Any], field_name: str) -> list[dict[str, Any]]:
    value = data[field_name]
    if not isinstance(value, list):
        raise WorkflowCheckpointError(
            f"{field_name} must be a list of JSON objects",
            code=WORKFLOW_CHECKPOINT_INVALID,
            field=field_name,
        )
    result: list[dict[str, Any]] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            raise WorkflowCheckpointError(
                f"{field_name} must be a list of JSON objects",
                code=WORKFLOW_CHECKPOINT_INVALID,
                field=f"{field_name}[{index}]",
            )
        _ensure_json_safe(item, field_name=f"{field_name}[{index}]")
        result.append({str(key): _clone_json_value(val) for key, val in item.items()})
    return result


def _require_payload_summary_field(data: dict[str, Any], field_name: str) -> dict[str, Any]:
    value = data[field_name]
    if not isinstance(value, dict):
        raise WorkflowCheckpointError(
            "payload_summary must be a JSON object",
            code=WORKFLOW_CHECKPOINT_INVALID,
            field=field_name,
        )
    payload = {str(key): _clone_json_value(item) for key, item in value.items()}
    _validate_payload_summary(payload)
    return payload


def _resolve_workspace_root(workspace_root: Path | str) -> Path:
    root = Path(workspace_root)
    try:
        resolved = root.resolve(strict=True)
    except OSError as exc:
        raise WorkflowCheckpointError(
            "workspace root must exist",
            code=WORKFLOW_CHECKPOINT_WORKSPACE_MISMATCH,
            field="workspace_root",
        ) from exc
    if not resolved.is_dir():
        raise WorkflowCheckpointError(
            "workspace root must be a directory",
            code=WORKFLOW_CHECKPOINT_WORKSPACE_MISMATCH,
            field="workspace_root",
        )
    return resolved


def _ensure_no_symlink_escape(path: Path, root: Path) -> None:
    current = path
    while True:
        if current.is_symlink():
            raise WorkflowCheckpointError(
                "checkpoint path must not traverse a symlink",
                code=WORKFLOW_CHECKPOINT_SYMLINK_ESCAPE,
                field="checkpoint_id",
            )
        if current == root:
            return
        if root not in current.parents:
            return
        current = current.parent


def _fsync_directory(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def _normalize_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _require_safe_summary_text(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value or len(value) > 240:
        raise WorkflowCheckpointError(
            f"{field_name} must be a short non-empty string",
            code=WORKFLOW_CHECKPOINT_INVALID,
            field=field_name,
        )
    if any(ch in value for ch in "\r\n\t"):
        raise WorkflowCheckpointError(
            f"{field_name} must be a single-line string",
            code=WORKFLOW_CHECKPOINT_INVALID,
            field=field_name,
        )
    return value


def _from_optional_dict(data: dict[str, Any], field_name: str, parser: Any) -> Any:
    value = data.get(field_name)
    if value is None:
        return None
    if not isinstance(value, dict):
        raise WorkflowCheckpointError(
            f"{field_name} must be a JSON object or null",
            code=WORKFLOW_CHECKPOINT_INVALID,
            field=field_name,
        )
    return parser(value)


__all__ = [
    "CHECKPOINT_DIRECTORY_NAME",
    "DEFAULT_MAX_CHECKPOINT_BYTES",
    "WORKFLOW_CHECKPOINT_LEGACY_VERSION",
    "WORKFLOW_CHECKPOINT_NODE_RESULTS_VERSION",
    "WORKFLOW_CHECKPOINT_VERSION",
    "WORKFLOW_APPROVAL_CYCLE_VERSION",
    "WORKFLOW_CHECKPOINT_INVALID",
    "WORKFLOW_CHECKPOINT_NOT_FOUND",
    "WORKFLOW_CHECKPOINT_VERSION_UNSUPPORTED",
    "WORKFLOW_CHECKPOINT_REVISION_CONFLICT",
    "WORKFLOW_CHECKPOINT_WORKSPACE_MISMATCH",
    "WORKFLOW_CHECKPOINT_CORRUPT",
    "WORKFLOW_CHECKPOINT_TOO_LARGE",
    "WORKFLOW_CHECKPOINT_PATH_INVALID",
    "WORKFLOW_CHECKPOINT_SYMLINK_ESCAPE",
    "WORKFLOW_CHECKPOINT_TRANSITION_INVALID",
    "WORKFLOW_CHECKPOINT_WRITE_FAILED",
    "WORKFLOW_CHECKPOINT_NODE_RESULT_DUPLICATE",
    "WORKFLOW_CHECKPOINT_NODE_RESULT_INVALID",
    "WORKFLOW_APPROVAL_CYCLE_DUPLICATE",
    "WORKFLOW_APPROVAL_CYCLE_INVALID",
    "WorkflowCheckpointError",
    "PendingApprovalRecord",
    "ApprovalDecisionRecord",
    "ExecutionClaim",
    "WorkflowApprovalCycleRecord",
    "WorkflowCheckpoint",
    "WorkflowCheckpointStore",
    "canonical_json_bytes",
    "canonical_json_sha256",
    "compute_workspace_fingerprint",
    "compute_workflow_spec_hash",
    "new_checkpoint_id",
    "validate_checkpoint_transition",
]
