from __future__ import annotations

"""Side-effecting workflow resume execution.

This module layers actual checkpoint mutation and resumed workflow execution on
top of the read-only resume validator. It does not provide exactly-once
external effects, claim stealing, lease recovery, or legacy payload resume.
"""

import json
import re
import uuid
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping

from reasoning_agent_template.gates import ToolRiskConfigurationError, normalize_tool_risk, runtime_tool_gate_action
from reasoning_agent_template.models import AgentState, AgentStateNodeResultError, WorkflowResult
from reasoning_agent_template.workflow import TemplateCoordinator
from reasoning_agent_template.workflow_checkpoints import (
    ExecutionClaim,
    WORKFLOW_CHECKPOINT_REVISION_CONFLICT,
    ApprovalDecisionRecord,
    PendingApprovalRecord,
    WorkflowApprovalCycleRecord,
    WorkflowCheckpoint,
    WorkflowCheckpointError,
    WorkflowCheckpointStore,
    WORKFLOW_CHECKPOINT_VERSION,
    canonical_json_sha256,
)
from reasoning_agent_template.workflow_node_result_checkpoints import (
    CheckpointNodeResultError,
    CheckpointNodeResultRecord,
    restore_node_result,
    snapshot_node_result,
)
from reasoning_agent_template.workflow_resume import (
    WorkflowResumeError,
    WorkflowResumeRequest,
    WorkflowResumeValidationResult,
    validate_workflow_resume_request,
)
from reasoning_agent_template.workflow_spec import WorkflowSpec


WORKFLOW_RESUME_EXECUTION_INVALID = "workflow_resume_execution_invalid"
WORKFLOW_RESUME_CLAIM_OWNER_INVALID = "workflow_resume_claim_owner_invalid"
WORKFLOW_RESUME_REVISION_CONFLICT = "workflow_resume_revision_conflict"
WORKFLOW_RESUME_ALREADY_CLAIMED = "workflow_resume_already_claimed"
WORKFLOW_RESUME_EXECUTION_IN_PROGRESS = "workflow_resume_execution_in_progress"
WORKFLOW_RESUME_EXECUTION_OUTCOME_UNCERTAIN = "workflow_resume_execution_outcome_uncertain"
WORKFLOW_RESUME_CLAIM_FAILED = "workflow_resume_claim_failed"
WORKFLOW_RESUME_STATE_RESTORE_FAILED = "workflow_resume_state_restore_failed"
WORKFLOW_RESUME_TOOL_BINDING_MISMATCH = "workflow_resume_tool_binding_mismatch"
WORKFLOW_RESUME_TOOL_EXECUTION_FAILED = "workflow_resume_tool_execution_failed"
WORKFLOW_RESUME_OUTPUT_REJECTED = "workflow_resume_output_rejected"
WORKFLOW_RESUME_CHECKPOINT_FINALIZE_FAILED = "workflow_resume_checkpoint_finalize_failed"
WORKFLOW_RESUME_FOLLOWUP_PENDING_UNSUPPORTED = "workflow_resume_followup_pending_unsupported"
WORKFLOW_RESUME_HANDOFF_INVALID = "workflow_resume_handoff_invalid"
WORKFLOW_RESUME_HANDOFF_REVISION_CONFLICT = "workflow_resume_handoff_revision_conflict"
WORKFLOW_RESUME_HANDOFF_PENDING_INVALID = "workflow_resume_handoff_pending_invalid"
WORKFLOW_RESUME_HANDOFF_HISTORY_INVALID = "workflow_resume_handoff_history_invalid"
WORKFLOW_RESUME_HANDOFF_CYCLE_DUPLICATE = "workflow_resume_handoff_cycle_duplicate"
WORKFLOW_RESUME_HANDOFF_SNAPSHOT_FAILED = "workflow_resume_handoff_snapshot_failed"
WORKFLOW_RESUME_HANDOFF_FINALIZE_FAILED = "workflow_resume_handoff_finalize_failed"
WORKFLOW_RESUME_HANDOFF_REFERENCE_FAILED = "workflow_resume_handoff_reference_failed"
WORKFLOW_RESUME_CYCLE_VERSION_UNSUPPORTED = "workflow_resume_cycle_version_unsupported"

_CLAIM_OWNER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,27}$")
_APPROVAL_DECISION_KIND = "plugin_tool_approval_decision"


class WorkflowResumeExecutionError(ValueError):
    def __init__(self, message: str, *, code: str = WORKFLOW_RESUME_EXECUTION_INVALID):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "message": self.message}


@dataclass(frozen=True)
class WorkflowResumeExecutionResult:
    checkpoint_id: str
    previous_revision: int
    current_revision: int | None
    final_status: str
    decision_status: str
    pending_node_id: str
    tool_name: str
    claim_id: str | None
    claimed_by: str | None
    action_invoked: bool
    output_accepted: bool
    node_result_recorded: bool
    next_node_index: int
    completed_node_ids: tuple[str, ...]
    checkpoint_mutated: bool
    action_permitted: bool
    outcome_uncertain: bool
    error_code: str | None = None
    dry_run_only: bool = False
    resume_supported: bool = True
    approval_cycle_count: int = 0
    handoff_created: bool = False
    current_pending_request_id: str | None = None
    current_cycle_index: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "completed_node_ids", tuple(self.completed_node_ids))
        if self.dry_run_only or not self.resume_supported:
            raise WorkflowResumeExecutionError("resume execution result flags are invalid")

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "previous_revision": self.previous_revision,
            "current_revision": self.current_revision,
            "final_status": self.final_status,
            "decision_status": self.decision_status,
            "pending_node_id": self.pending_node_id,
            "tool_name": self.tool_name,
            "claim_id": self.claim_id,
            "claimed_by": self.claimed_by,
            "action_invoked": self.action_invoked,
            "output_accepted": self.output_accepted,
            "node_result_recorded": self.node_result_recorded,
            "next_node_index": self.next_node_index,
            "completed_node_ids": list(self.completed_node_ids),
            "checkpoint_mutated": self.checkpoint_mutated,
            "action_permitted": self.action_permitted,
            "dry_run_only": self.dry_run_only,
            "resume_supported": self.resume_supported,
            "outcome_uncertain": self.outcome_uncertain,
            "error_code": self.error_code,
            "approval_cycle_count": self.approval_cycle_count,
            "handoff_created": self.handoff_created,
            "current_pending_request_id": self.current_pending_request_id,
            "current_cycle_index": self.current_cycle_index,
        }


@dataclass(frozen=True)
class _PendingApprovalHandoff:
    approval_request: dict[str, Any]
    node_index: int
    completed_node_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "approval_request", deepcopy(self.approval_request))
        object.__setattr__(self, "completed_node_ids", tuple(self.completed_node_ids))


def resume_workflow_from_checkpoint(
    request: WorkflowResumeRequest,
    *,
    workflow_spec: WorkflowSpec,
    checkpoint_store: WorkflowCheckpointStore,
    coordinator: TemplateCoordinator,
    workflow_input: Any = None,
    checkpoint_node_result_reference_reader: Callable[[str, Mapping[str, Any]], Any] | None = None,
    checkpoint_node_result_reference_writer: Callable[[Any, Mapping[str, Any]], str] | None = None,
    claim_owner: str,
) -> WorkflowResumeExecutionResult:
    _validate_execution_context(
        request=request,
        workflow_spec=workflow_spec,
        checkpoint_store=checkpoint_store,
        coordinator=coordinator,
        claim_owner=claim_owner,
    )
    validation = _validate_resume_or_raise(
        request,
        workflow_spec=workflow_spec,
        checkpoint_store=checkpoint_store,
        workflow_input=workflow_input,
        checkpoint_node_result_reference_reader=checkpoint_node_result_reference_reader,
    )
    if request.status == "pending":
        raise WorkflowResumeExecutionError("pending decisions cannot execute resume", code=WORKFLOW_RESUME_EXECUTION_INVALID)
    if request.status == "denied":
        return _persist_denied(
            request,
            validation=validation,
            checkpoint_store=checkpoint_store,
        )
    return _execute_approved_resume(
        request,
        validation=validation,
        workflow_spec=workflow_spec,
        checkpoint_store=checkpoint_store,
        coordinator=coordinator,
        workflow_input=workflow_input,
        reference_reader=checkpoint_node_result_reference_reader,
        reference_writer=checkpoint_node_result_reference_writer,
        claim_owner=claim_owner,
    )


def _validate_resume_or_raise(
    request: WorkflowResumeRequest,
    *,
    workflow_spec: WorkflowSpec,
    checkpoint_store: WorkflowCheckpointStore,
    workflow_input: Any,
    checkpoint_node_result_reference_reader: Callable[[str, Mapping[str, Any]], Any] | None,
) -> WorkflowResumeValidationResult:
    try:
        return validate_workflow_resume_request(
            request,
            workflow_spec=workflow_spec,
            checkpoint_store=checkpoint_store,
            workflow_input=workflow_input,
            checkpoint_node_result_reference_reader=checkpoint_node_result_reference_reader,
        )
    except WorkflowResumeError as exc:
        if exc.code == WORKFLOW_RESUME_REVISION_CONFLICT:
            raise WorkflowResumeExecutionError("resume checkpoint revision conflict", code=WORKFLOW_RESUME_REVISION_CONFLICT) from exc
        try:
            checkpoint = checkpoint_store.load(request.checkpoint_id)
        except Exception:
            raise WorkflowResumeExecutionError("resume validation failed", code=exc.code) from exc
        if checkpoint.status == "executing_tool":
            raise WorkflowResumeExecutionError("resume execution is already in progress", code=WORKFLOW_RESUME_EXECUTION_IN_PROGRESS) from exc
        if checkpoint.status in {"completed", "failed", "denied"}:
            raise WorkflowResumeExecutionError("resume checkpoint is already terminal", code=WORKFLOW_RESUME_ALREADY_CLAIMED) from exc
        raise WorkflowResumeExecutionError("resume validation failed", code=exc.code) from exc


def _persist_denied(
    request: WorkflowResumeRequest,
    *,
    validation: WorkflowResumeValidationResult,
    checkpoint_store: WorkflowCheckpointStore,
) -> WorkflowResumeExecutionResult:
    checkpoint = _load_expected_pending_checkpoint(checkpoint_store, request)
    candidate = replace(
        checkpoint,
        status="denied",
        approval_decision=validation.approval_decision,
        execution_claim=None,
        last_error_code=None,
        last_error_message=None,
    )
    try:
        persisted = checkpoint_store.save(candidate, expected_revision=request.expected_revision)
    except WorkflowCheckpointError as exc:
        raise _map_pre_action_checkpoint_error(exc) from exc
    return WorkflowResumeExecutionResult(
        checkpoint_id=persisted.checkpoint_id,
        previous_revision=request.expected_revision,
        current_revision=persisted.revision,
        final_status="denied",
        decision_status="denied",
        pending_node_id=validation.pending_node_id,
        tool_name=validation.tool_name,
        claim_id=None,
        claimed_by=None,
        action_invoked=False,
        output_accepted=False,
        node_result_recorded=False,
        next_node_index=persisted.next_node_index,
        completed_node_ids=tuple(persisted.completed_node_ids),
        checkpoint_mutated=True,
        action_permitted=False,
        outcome_uncertain=False,
        approval_cycle_count=len(persisted.approval_cycle_history),
        current_pending_request_id=persisted.pending_approval.request_id if persisted.pending_approval else None,
    )


def _execute_approved_resume(
    request: WorkflowResumeRequest,
    *,
    validation: WorkflowResumeValidationResult,
    workflow_spec: WorkflowSpec,
    checkpoint_store: WorkflowCheckpointStore,
    coordinator: TemplateCoordinator,
    workflow_input: Any,
    reference_reader: Callable[[str, Mapping[str, Any]], Any] | None,
    reference_writer: Callable[[Any, Mapping[str, Any]], str] | None,
    claim_owner: str,
) -> WorkflowResumeExecutionResult:
    checkpoint = _load_expected_pending_checkpoint(checkpoint_store, request)
    claim = _new_execution_claim(
        checkpoint=checkpoint,
        decision=validation.approval_decision,
        claim_owner=claim_owner,
    )
    try:
        executing = checkpoint_store.save(
            replace(
                checkpoint,
                status="executing_tool",
                approval_decision=validation.approval_decision,
                execution_claim=claim,
                last_error_code=None,
                last_error_message=None,
            ),
            expected_revision=request.expected_revision,
        )
    except WorkflowCheckpointError as exc:
        raise _map_claim_checkpoint_error(exc) from exc

    if not _pending_tool_context_matches(coordinator, validation):
        return _finalize_failed(
            executing,
            checkpoint_store=checkpoint_store,
            workflow_spec=workflow_spec,
            state=AgentState(user_goal=""),
            completed_node_ids=tuple(executing.completed_node_ids),
            failed_node_id=validation.pending_node_id,
            error_code=WORKFLOW_RESUME_TOOL_BINDING_MISMATCH,
            claim_owner=claim_owner,
            action_invoked=False,
            output_accepted=False,
            node_result_recorded=False,
            reference_writer=reference_writer,
            outcome_uncertain=False,
        )

    try:
        state = _restore_agent_state(
            executing,
            validation=validation,
            workflow_spec=workflow_spec,
            reference_reader=reference_reader,
        )
    except WorkflowResumeExecutionError as exc:
        return _finalize_failed(
            executing,
            checkpoint_store=checkpoint_store,
            workflow_spec=workflow_spec,
            state=AgentState(user_goal=""),
            completed_node_ids=tuple(executing.completed_node_ids),
            failed_node_id=validation.pending_node_id,
            error_code=exc.code,
            claim_owner=claim_owner,
            action_invoked=False,
            output_accepted=False,
            node_result_recorded=False,
            reference_writer=reference_writer,
            outcome_uncertain=False,
        )

    resolver = _OneShotApprovedDecisionResolver(validation)
    captured_handoffs: list[_PendingApprovalHandoff] = []

    def capture_pending(approval_request: dict[str, Any], node_index: int, completed_node_ids: list[str]) -> None:
        captured_handoffs.append(
            _PendingApprovalHandoff(
                approval_request=approval_request,
                node_index=node_index,
                completed_node_ids=tuple(completed_node_ids),
            )
        )

    try:
        _result, completed_node_ids, stopped = coordinator._run_from_index(
            state=state,
            start_node_index=executing.next_node_index,
            workflow_run_id=executing.workflow_run_id,
            completed_node_ids=list(executing.completed_node_ids),
            workflow_input=workflow_input,
            approval_resolver=resolver,
            checkpoint_persistence_enabled=False,
            first_node_approval_request_id=validation.request_id,
            pending_checkpoint_mode="return_only",
            pending_approval_capture=capture_pending,
        )
    except Exception as exc:  # noqa: BLE001
        code = getattr(exc, "code", WORKFLOW_RESUME_TOOL_EXECUTION_FAILED)
        return _finalize_failed(
            executing,
            checkpoint_store=checkpoint_store,
            workflow_spec=workflow_spec,
            state=state,
            completed_node_ids=tuple(executing.completed_node_ids),
            failed_node_id=validation.pending_node_id,
            error_code=code,
            claim_owner=claim_owner,
            action_invoked=resolver.consumed,
            output_accepted=False,
            node_result_recorded=state.get_node_result(validation.pending_node_id) is not None,
            reference_writer=reference_writer,
            outcome_uncertain=resolver.consumed,
        )

    action_invoked = _action_invoked(state, validation.pending_node_id)
    output_accepted = _output_accepted(state, validation.pending_node_id)
    node_result_recorded = state.get_node_result(validation.pending_node_id) is not None
    if stopped:
        if captured_handoffs:
            return _handoff_pending_approval(
                executing,
                checkpoint_store=checkpoint_store,
                workflow_spec=workflow_spec,
                state=state,
                completed_node_ids=completed_node_ids,
                handoff=captured_handoffs[-1],
                claim_owner=claim_owner,
                action_invoked=action_invoked,
                output_accepted=output_accepted,
                node_result_recorded=node_result_recorded,
                reference_writer=reference_writer,
            )
        error_code = _last_error_code(state) or WORKFLOW_RESUME_TOOL_EXECUTION_FAILED
        if error_code == WORKFLOW_RESUME_FOLLOWUP_PENDING_UNSUPPORTED:
            return _finalize_failed(
                executing,
                checkpoint_store=checkpoint_store,
                workflow_spec=workflow_spec,
                state=state,
                completed_node_ids=completed_node_ids,
                failed_node_id=_failed_node_id(state, completed_node_ids, workflow_spec),
                error_code=error_code,
                claim_owner=claim_owner,
                action_invoked=action_invoked,
                output_accepted=output_accepted,
                node_result_recorded=node_result_recorded,
                reference_writer=reference_writer,
                outcome_uncertain=False,
            )
        if output_accepted is False and action_invoked:
            error_code = WORKFLOW_RESUME_OUTPUT_REJECTED if node_result_recorded is False else error_code
        return _finalize_failed(
            executing,
            checkpoint_store=checkpoint_store,
            workflow_spec=workflow_spec,
            state=state,
            completed_node_ids=completed_node_ids,
            failed_node_id=_failed_node_id(state, completed_node_ids, workflow_spec),
            error_code=error_code,
            claim_owner=claim_owner,
            action_invoked=action_invoked,
            output_accepted=output_accepted,
            node_result_recorded=node_result_recorded,
            reference_writer=reference_writer,
            outcome_uncertain=False,
        )

    return _finalize_completed(
        executing,
        checkpoint_store=checkpoint_store,
        workflow_spec=workflow_spec,
        state=state,
        completed_node_ids=completed_node_ids,
        claim_owner=claim_owner,
        action_invoked=action_invoked,
        output_accepted=output_accepted,
        node_result_recorded=node_result_recorded,
        reference_writer=reference_writer,
    )


class _OneShotApprovedDecisionResolver:
    def __init__(self, validation: WorkflowResumeValidationResult):
        self._validation = validation
        self.consumed = False

    def __call__(self, request: dict[str, Any]) -> dict[str, Any]:
        if self.consumed:
            return {
                "approval_action": request["approval_action"],
                "kind": _APPROVAL_DECISION_KIND,
                "node_id": request["node_id"],
                "payload_hash": request["payload_hash"],
                "request_id": request["request_id"],
                "risk_level": request["risk_level"],
                "schema_hash": request["schema_hash"],
                "status": "pending",
                "tool_name": request["tool_name"],
                "workflow_run_id": request["workflow_run_id"],
            }
        expected = {
            "request_id": self._validation.request_id,
            "workflow_run_id": self._validation.workflow_run_id,
            "node_id": self._validation.pending_node_id,
            "tool_name": self._validation.tool_name,
            "risk_level": self._validation.risk_level,
            "approval_action": self._validation.approval_action,
            "payload_hash": self._validation.payload_hash,
            "schema_hash": self._validation.schema_hash,
        }
        for field, value in expected.items():
            if request.get(field) != value:
                raise WorkflowResumeExecutionError(
                    "resume tool approval binding mismatch",
                    code=WORKFLOW_RESUME_TOOL_BINDING_MISMATCH,
                )
        decision = self._validation.approval_decision
        self.consumed = True
        payload: dict[str, Any] = {
            "approval_action": request["approval_action"],
            "kind": _APPROVAL_DECISION_KIND,
            "node_id": request["node_id"],
            "payload_hash": request["payload_hash"],
            "request_id": request["request_id"],
            "risk_level": request["risk_level"],
            "schema_hash": request["schema_hash"],
            "status": "approved",
            "tool_name": request["tool_name"],
            "workflow_run_id": request["workflow_run_id"],
            "decided_by": decision.decided_by,
        }
        if decision.reason is not None:
            payload["reason"] = decision.reason
        return payload


def _handoff_pending_approval(
    executing: WorkflowCheckpoint,
    *,
    checkpoint_store: WorkflowCheckpointStore,
    workflow_spec: WorkflowSpec,
    state: AgentState,
    completed_node_ids: tuple[str, ...],
    handoff: _PendingApprovalHandoff,
    claim_owner: str,
    action_invoked: bool,
    output_accepted: bool,
    node_result_recorded: bool,
    reference_writer: Callable[[Any, Mapping[str, Any]], str] | None,
) -> WorkflowResumeExecutionResult:
    try:
        nodes = workflow_spec.execution_nodes()
        if handoff.node_index < 0 or handoff.node_index >= len(nodes):
            raise WorkflowResumeExecutionError("handoff pending node is invalid", code=WORKFLOW_RESUME_HANDOFF_PENDING_INVALID)
        pending_node = nodes[handoff.node_index]
        pending = _pending_record_from_request(handoff.approval_request)
        if pending.node_id != pending_node.id:
            raise WorkflowResumeExecutionError("handoff pending binding mismatch", code=WORKFLOW_RESUME_HANDOFF_PENDING_INVALID)
        if pending.node_id in completed_node_ids:
            raise WorkflowResumeExecutionError("handoff pending node is already completed", code=WORKFLOW_RESUME_HANDOFF_PENDING_INVALID)
        if handoff.node_index <= executing.next_node_index:
            raise WorkflowResumeExecutionError("handoff pending node index must advance", code=WORKFLOW_RESUME_HANDOFF_PENDING_INVALID)
        records = _snapshot_completed_records(
            state,
            workflow_spec=workflow_spec,
            completed_node_ids=completed_node_ids,
            reference_writer=reference_writer,
        )
        target_revision = executing.revision + 1
        cycle = _approval_cycle_from_executing(
            executing,
            cycle_status="completed",
            ended_revision=target_revision,
            next_node_index_after=handoff.node_index,
            error_code=None,
        )
        action_results = _bind_handoff_action_records(
            state.action_results,
            request_id=pending.request_id,
            checkpoint_id=executing.checkpoint_id,
            checkpoint_revision=target_revision,
        )
        stage_events = _bind_handoff_stage_events(
            state.stage_events,
            request_id=pending.request_id,
            checkpoint_id=executing.checkpoint_id,
            checkpoint_revision=target_revision,
        )
        candidate = replace(
            executing,
            checkpoint_version=WORKFLOW_CHECKPOINT_VERSION,
            status="pending_approval",
            pending_approval=pending,
            approval_decision=None,
            execution_claim=None,
            pending_node_id=pending.node_id,
            completed_node_ids=list(completed_node_ids),
            failed_node_id=None,
            next_node_index=handoff.node_index,
            action_results=action_results,
            verification_notes=list(state.verification_notes),
            stage_events=stage_events,
            last_error_code=None,
            last_error_message=None,
            node_result_records=records,
            approval_cycle_history=(*executing.approval_cycle_history, cycle),
        )
        persisted = checkpoint_store.save(candidate, expected_revision=executing.revision)
    except WorkflowCheckpointError as exc:
        code = WORKFLOW_RESUME_HANDOFF_REVISION_CONFLICT if exc.code == WORKFLOW_CHECKPOINT_REVISION_CONFLICT else WORKFLOW_RESUME_HANDOFF_FINALIZE_FAILED
        return _uncertain_result(
            executing,
            claim_owner=claim_owner,
            action_invoked=action_invoked,
            output_accepted=output_accepted,
            node_result_recorded=node_result_recorded,
            error_code=code,
        )
    except Exception:  # noqa: BLE001
        return _uncertain_result(
            executing,
            claim_owner=claim_owner,
            action_invoked=action_invoked,
            output_accepted=output_accepted,
            node_result_recorded=node_result_recorded,
            error_code=WORKFLOW_RESUME_HANDOFF_SNAPSHOT_FAILED,
        )
    return WorkflowResumeExecutionResult(
        checkpoint_id=persisted.checkpoint_id,
        previous_revision=executing.revision,
        current_revision=persisted.revision,
        final_status="pending_approval",
        decision_status="approved",
        pending_node_id=persisted.pending_node_id or "",
        tool_name=persisted.pending_approval.tool_name if persisted.pending_approval else "",
        claim_id=cycle.execution_claim.execution_id,
        claimed_by=claim_owner,
        action_invoked=action_invoked,
        output_accepted=output_accepted,
        node_result_recorded=node_result_recorded,
        next_node_index=persisted.next_node_index,
        completed_node_ids=tuple(persisted.completed_node_ids),
        checkpoint_mutated=True,
        action_permitted=True,
        outcome_uncertain=False,
        approval_cycle_count=len(persisted.approval_cycle_history),
        handoff_created=True,
        current_pending_request_id=persisted.pending_approval.request_id if persisted.pending_approval else None,
        current_cycle_index=len(persisted.approval_cycle_history),
    )


def _finalize_completed(
    executing: WorkflowCheckpoint,
    *,
    checkpoint_store: WorkflowCheckpointStore,
    workflow_spec: WorkflowSpec,
    state: AgentState,
    completed_node_ids: tuple[str, ...],
    claim_owner: str,
    action_invoked: bool,
    output_accepted: bool,
    node_result_recorded: bool,
    reference_writer: Callable[[Any, Mapping[str, Any]], str] | None,
) -> WorkflowResumeExecutionResult:
    try:
        records = _snapshot_completed_records(
            state,
            workflow_spec=workflow_spec,
            completed_node_ids=completed_node_ids,
            reference_writer=reference_writer,
        )
        cycle = _approval_cycle_from_executing(
            executing,
            cycle_status="completed",
            ended_revision=executing.revision + 1,
            next_node_index_after=len(workflow_spec.execution_nodes()),
            error_code=None,
        )
        candidate = replace(
            executing,
            checkpoint_version=WORKFLOW_CHECKPOINT_VERSION,
            status="completed",
            pending_approval=None,
            pending_node_id=None,
            completed_node_ids=list(completed_node_ids),
            failed_node_id=None,
            next_node_index=len(workflow_spec.execution_nodes()),
            action_results=list(state.action_results),
            verification_notes=list(state.verification_notes),
            stage_events=deepcopy(state.stage_events),
            approval_decision=None,
            execution_claim=None,
            last_error_code=None,
            last_error_message=None,
            node_result_records=records,
            approval_cycle_history=(*executing.approval_cycle_history, cycle),
        )
        persisted = checkpoint_store.save(candidate, expected_revision=executing.revision)
    except Exception as exc:  # noqa: BLE001
        return _uncertain_result(
            executing,
            claim_owner=claim_owner,
            action_invoked=action_invoked,
            output_accepted=output_accepted,
            node_result_recorded=node_result_recorded,
            error_code=WORKFLOW_RESUME_CHECKPOINT_FINALIZE_FAILED,
        )
    return WorkflowResumeExecutionResult(
        checkpoint_id=persisted.checkpoint_id,
        previous_revision=executing.revision,
        current_revision=persisted.revision,
        final_status="completed",
        decision_status="approved",
        pending_node_id=executing.pending_node_id or "",
        tool_name=executing.pending_approval.tool_name if executing.pending_approval else "",
        claim_id=executing.execution_claim.execution_id if executing.execution_claim else None,
        claimed_by=claim_owner,
        action_invoked=action_invoked,
        output_accepted=output_accepted,
        node_result_recorded=node_result_recorded,
        next_node_index=persisted.next_node_index,
        completed_node_ids=tuple(persisted.completed_node_ids),
        checkpoint_mutated=True,
        action_permitted=True,
        outcome_uncertain=False,
        approval_cycle_count=len(persisted.approval_cycle_history),
        current_cycle_index=len(persisted.approval_cycle_history) - 1,
    )


def _finalize_failed(
    executing: WorkflowCheckpoint,
    *,
    checkpoint_store: WorkflowCheckpointStore,
    workflow_spec: WorkflowSpec,
    state: AgentState,
    completed_node_ids: tuple[str, ...],
    failed_node_id: str,
    error_code: str,
    claim_owner: str,
    action_invoked: bool,
    output_accepted: bool,
    node_result_recorded: bool,
    reference_writer: Callable[[Any, Mapping[str, Any]], str] | None,
    outcome_uncertain: bool,
) -> WorkflowResumeExecutionResult:
    try:
        records = _snapshot_completed_records(
            state,
            workflow_spec=workflow_spec,
            completed_node_ids=completed_node_ids,
            reference_writer=reference_writer,
        )
        cycle_status = WORKFLOW_RESUME_OUTPUT_REJECTED if error_code == WORKFLOW_RESUME_OUTPUT_REJECTED else "failed"
        cycle = _approval_cycle_from_executing(
            executing,
            cycle_status="output_rejected" if cycle_status == WORKFLOW_RESUME_OUTPUT_REJECTED else "failed",
            ended_revision=executing.revision + 1,
            next_node_index_after=_index_for_node(workflow_spec, failed_node_id),
            error_code=error_code,
        )
        candidate = replace(
            executing,
            checkpoint_version=WORKFLOW_CHECKPOINT_VERSION,
            status="failed",
            pending_approval=None,
            approval_decision=None,
            execution_claim=None,
            pending_node_id=None,
            completed_node_ids=list(completed_node_ids),
            failed_node_id=failed_node_id,
            next_node_index=_index_for_node(workflow_spec, failed_node_id),
            action_results=list(state.action_results),
            verification_notes=list(state.verification_notes),
            stage_events=deepcopy(state.stage_events),
            last_error_code=_safe_code(error_code),
            last_error_message=_safe_message(error_code),
            node_result_records=records,
            approval_cycle_history=(*executing.approval_cycle_history, cycle),
        )
        persisted = checkpoint_store.save(candidate, expected_revision=executing.revision)
    except Exception:  # noqa: BLE001
        return _uncertain_result(
            executing,
            claim_owner=claim_owner,
            action_invoked=action_invoked,
            output_accepted=output_accepted,
            node_result_recorded=node_result_recorded,
            error_code=WORKFLOW_RESUME_CHECKPOINT_FINALIZE_FAILED,
        )
    return WorkflowResumeExecutionResult(
        checkpoint_id=persisted.checkpoint_id,
        previous_revision=executing.revision,
        current_revision=persisted.revision,
        final_status="failed",
        decision_status="approved",
        pending_node_id=executing.pending_node_id or "",
        tool_name=executing.pending_approval.tool_name if executing.pending_approval else "",
        claim_id=executing.execution_claim.execution_id if executing.execution_claim else None,
        claimed_by=claim_owner,
        action_invoked=action_invoked,
        output_accepted=output_accepted,
        node_result_recorded=node_result_recorded,
        next_node_index=persisted.next_node_index,
        completed_node_ids=tuple(persisted.completed_node_ids),
        checkpoint_mutated=True,
        action_permitted=True,
        outcome_uncertain=outcome_uncertain,
        error_code=_safe_code(error_code),
        approval_cycle_count=len(persisted.approval_cycle_history),
        current_cycle_index=len(persisted.approval_cycle_history) - 1,
    )


def _uncertain_result(
    executing: WorkflowCheckpoint,
    *,
    claim_owner: str,
    action_invoked: bool,
    output_accepted: bool,
    node_result_recorded: bool,
    error_code: str,
) -> WorkflowResumeExecutionResult:
    return WorkflowResumeExecutionResult(
        checkpoint_id=executing.checkpoint_id,
        previous_revision=executing.revision,
        current_revision=executing.revision,
        final_status=executing.status,
        decision_status="approved",
        pending_node_id=executing.pending_node_id or "",
        tool_name=executing.pending_approval.tool_name if executing.pending_approval else "",
        claim_id=executing.execution_claim.execution_id if executing.execution_claim else None,
        claimed_by=claim_owner,
        action_invoked=action_invoked,
        output_accepted=output_accepted,
        node_result_recorded=node_result_recorded,
        next_node_index=executing.next_node_index,
        completed_node_ids=tuple(executing.completed_node_ids),
        checkpoint_mutated=True,
        action_permitted=True,
        outcome_uncertain=True,
        error_code=error_code,
        approval_cycle_count=len(executing.approval_cycle_history),
        current_cycle_index=len(executing.approval_cycle_history),
    )


def _restore_agent_state(
    checkpoint: WorkflowCheckpoint,
    *,
    validation: WorkflowResumeValidationResult,
    workflow_spec: WorkflowSpec,
    reference_reader: Callable[[str, Mapping[str, Any]], Any] | None,
) -> AgentState:
    state = AgentState(user_goal="")
    state.action_results = list(checkpoint.action_results)
    state.verification_notes = list(checkpoint.verification_notes)
    state.stage_events = deepcopy(checkpoint.stage_events)
    state.stage_trace = list(checkpoint.completed_node_ids)
    record_by_node_id = {record.node_id: record for record in checkpoint.node_result_records}
    for node_id in validation.required_prior_node_ids:
        record = record_by_node_id.get(node_id)
        if record is None:
            raise WorkflowResumeExecutionError("required node result is missing", code=WORKFLOW_RESUME_STATE_RESTORE_FAILED)
        try:
            result = restore_node_result(record, reference_reader=reference_reader) if record.storage_kind == "reference" else restore_node_result(record)
            if result.node_id != node_id or result.status != "completed":
                raise WorkflowResumeExecutionError("node result binding mismatch", code=WORKFLOW_RESUME_STATE_RESTORE_FAILED)
            state.record_node_result(result)
        except (CheckpointNodeResultError, AgentStateNodeResultError) as exc:
            raise WorkflowResumeExecutionError("node result restore failed", code=WORKFLOW_RESUME_STATE_RESTORE_FAILED) from exc
    return state


def _snapshot_completed_records(
    state: AgentState,
    *,
    workflow_spec: WorkflowSpec,
    completed_node_ids: tuple[str, ...],
    reference_writer: Callable[[Any, Mapping[str, Any]], str] | None,
) -> tuple[CheckpointNodeResultRecord, ...]:
    completed = set(completed_node_ids)
    records: list[CheckpointNodeResultRecord] = []
    for node in workflow_spec.execution_nodes():
        if node.id not in completed:
            continue
        result = state.get_node_result(node.id)
        if result is None:
            continue
        records.append(snapshot_node_result(result, reference_writer=reference_writer))
    return tuple(records)


def _pending_record_from_request(request: Mapping[str, Any]) -> PendingApprovalRecord:
    try:
        return PendingApprovalRecord(
            request_id=_safe_identifier_from_mapping(request, "request_id"),
            workflow_run_id=_safe_identifier_from_mapping(request, "workflow_run_id"),
            node_id=_safe_identifier_from_mapping(request, "node_id"),
            tool_name=_safe_text_from_mapping(request, "tool_name"),
            risk_level=_safe_text_from_mapping(request, "risk_level"),
            approval_action=_safe_text_from_mapping(request, "approval_action"),
            payload_hash=_safe_text_from_mapping(request, "payload_hash"),
            schema_hash=_safe_text_from_mapping(request, "schema_hash"),
            created_at=_safe_text_from_mapping(request, "created_at"),
            status=_safe_text_from_mapping(request, "status"),
            payload_summary=deepcopy(request["payload_summary"]),
        )
    except Exception as exc:  # noqa: BLE001
        raise WorkflowResumeExecutionError("handoff pending record is invalid", code=WORKFLOW_RESUME_HANDOFF_PENDING_INVALID) from exc


def _approval_cycle_from_executing(
    executing: WorkflowCheckpoint,
    *,
    cycle_status: str,
    ended_revision: int,
    next_node_index_after: int,
    error_code: str | None,
) -> WorkflowApprovalCycleRecord:
    if executing.pending_approval is None or executing.approval_decision is None or executing.execution_claim is None:
        raise WorkflowResumeExecutionError("executing checkpoint cannot be archived", code=WORKFLOW_RESUME_HANDOFF_HISTORY_INVALID)
    result_hash = canonical_json_sha256(
        {
            "checkpoint_id": executing.checkpoint_id,
            "cycle_index": len(executing.approval_cycle_history),
            "cycle_status": cycle_status,
            "ended_revision": ended_revision,
            "node_id": executing.pending_approval.node_id,
        }
    )
    claim = replace(
        executing.execution_claim,
        status="completed" if cycle_status == "completed" else "abandoned",
        consumed_at=_utc_now(),
        result_hash=result_hash if cycle_status == "completed" else None,
    )
    return WorkflowApprovalCycleRecord(
        cycle_version=1,
        cycle_index=len(executing.approval_cycle_history),
        pending_approval=executing.pending_approval,
        approval_decision=executing.approval_decision,
        execution_claim=claim,
        cycle_status=cycle_status,
        started_revision=executing.approval_decision.checkpoint_revision,
        ended_revision=ended_revision,
        completed_at=_utc_now(),
        next_node_index_after=next_node_index_after,
        error_code=_safe_code(error_code) if error_code is not None else None,
    )


def _bind_handoff_action_records(
    action_results: list[Any],
    *,
    request_id: str,
    checkpoint_id: str,
    checkpoint_revision: int,
) -> list[Any]:
    bound: list[Any] = []
    for item in action_results:
        record = _parse_record(item)
        if isinstance(record, dict) and record.get("request_id") == request_id:
            record = dict(record)
            record["checkpoint_id"] = checkpoint_id
            record["checkpoint_revision"] = checkpoint_revision
            record["checkpoint_persisted"] = True
            record["resume_supported"] = True
            bound.append(_json_record(record))
            continue
        if isinstance(record, dict) and record.get("approval_request_id") == request_id:
            record = dict(record)
            record["checkpoint_id"] = checkpoint_id
            record["checkpoint_revision"] = checkpoint_revision
            record["checkpoint_persisted"] = True
            record["resume_supported"] = True
            bound.append(_json_record(record))
            continue
        bound.append(item)
    return bound


def _bind_handoff_stage_events(
    stage_events: list[dict[str, Any]],
    *,
    request_id: str,
    checkpoint_id: str,
    checkpoint_revision: int,
) -> list[dict[str, Any]]:
    bound: list[dict[str, Any]] = []
    for event in stage_events:
        item = deepcopy(event)
        if item.get("request_id") == request_id:
            item["checkpoint_id"] = checkpoint_id
            item["checkpoint_revision"] = checkpoint_revision
            item["checkpoint_persisted"] = True
        bound.append(item)
    return bound


def _safe_identifier_from_mapping(value: Mapping[str, Any], key: str) -> str:
    item = value[key]
    if not isinstance(item, str):
        raise WorkflowResumeExecutionError("handoff binding is invalid", code=WORKFLOW_RESUME_HANDOFF_PENDING_INVALID)
    return item


def _safe_text_from_mapping(value: Mapping[str, Any], key: str) -> str:
    item = value[key]
    if not isinstance(item, str):
        raise WorkflowResumeExecutionError("handoff binding is invalid", code=WORKFLOW_RESUME_HANDOFF_PENDING_INVALID)
    return item


def _json_record(value: dict[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _pending_tool_context_matches(coordinator: TemplateCoordinator, validation: WorkflowResumeValidationResult) -> bool:
    if coordinator.tool_resolver is None:
        return False
    try:
        tool = coordinator.tool_resolver(validation.tool_name)
        risk_level = normalize_tool_risk(getattr(tool, "risk_level", None))
        if risk_level != validation.risk_level:
            return False
        approval_action = runtime_tool_gate_action(
            risk_level=risk_level,
            tool_name=validation.tool_name,
            approval_action=getattr(tool, "approval_action", None),
        )
        if approval_action != validation.approval_action:
            return False
        input_schema = getattr(tool, "input_schema", {}) or {"type": "object"}
        if canonical_json_sha256(input_schema) != validation.schema_hash:
            return False
    except (Exception, ToolRiskConfigurationError):  # noqa: BLE001
        return False
    return True


def _load_expected_pending_checkpoint(checkpoint_store: WorkflowCheckpointStore, request: WorkflowResumeRequest) -> WorkflowCheckpoint:
    try:
        checkpoint = checkpoint_store.load(request.checkpoint_id)
    except WorkflowCheckpointError as exc:
        raise _map_pre_action_checkpoint_error(exc) from exc
    if checkpoint.revision != request.expected_revision:
        raise WorkflowResumeExecutionError("resume checkpoint revision conflict", code=WORKFLOW_RESUME_REVISION_CONFLICT)
    if checkpoint.status == "executing_tool":
        raise WorkflowResumeExecutionError("resume execution is already in progress", code=WORKFLOW_RESUME_EXECUTION_IN_PROGRESS)
    if checkpoint.status in {"completed", "failed", "denied"}:
        raise WorkflowResumeExecutionError("resume checkpoint is already terminal", code=WORKFLOW_RESUME_ALREADY_CLAIMED)
    if checkpoint.status != "pending_approval":
        raise WorkflowResumeExecutionError("resume checkpoint cannot be claimed", code=WORKFLOW_RESUME_CLAIM_FAILED)
    return checkpoint


def _new_execution_claim(
    *,
    checkpoint: WorkflowCheckpoint,
    decision: ApprovalDecisionRecord,
    claim_owner: str,
) -> ExecutionClaim:
    now = _utc_now()
    lease = _utc_plus(minutes=5)
    return ExecutionClaim(
        execution_id=f"exec_{claim_owner}_{uuid.uuid4().hex}",
        checkpoint_id=checkpoint.checkpoint_id,
        node_id=decision.node_id,
        claim_revision=checkpoint.revision,
        claimed_at=now,
        lease_expires_at=lease,
        consumed_at=None,
        result_hash=None,
        status="claimed",
    )


def _validate_execution_context(
    *,
    request: WorkflowResumeRequest,
    workflow_spec: WorkflowSpec,
    checkpoint_store: WorkflowCheckpointStore,
    coordinator: TemplateCoordinator,
    claim_owner: str,
) -> None:
    if not isinstance(request, WorkflowResumeRequest):
        raise WorkflowResumeExecutionError("resume request is invalid", code=WORKFLOW_RESUME_EXECUTION_INVALID)
    if not isinstance(workflow_spec, WorkflowSpec):
        raise WorkflowResumeExecutionError("workflow spec is invalid", code=WORKFLOW_RESUME_EXECUTION_INVALID)
    if not isinstance(checkpoint_store, WorkflowCheckpointStore):
        raise WorkflowResumeExecutionError("checkpoint store is invalid", code=WORKFLOW_RESUME_EXECUTION_INVALID)
    if not isinstance(coordinator, TemplateCoordinator):
        raise WorkflowResumeExecutionError("coordinator is invalid", code=WORKFLOW_RESUME_EXECUTION_INVALID)
    if not isinstance(claim_owner, str) or not _CLAIM_OWNER_RE.fullmatch(claim_owner):
        raise WorkflowResumeExecutionError("claim owner is invalid", code=WORKFLOW_RESUME_CLAIM_OWNER_INVALID)
    if canonical_json_sha256(workflow_spec.to_dict()) != canonical_json_sha256(coordinator.workflow_spec.to_dict()):
        raise WorkflowResumeExecutionError("coordinator workflow spec mismatch", code=WORKFLOW_RESUME_EXECUTION_INVALID)


def _map_pre_action_checkpoint_error(exc: WorkflowCheckpointError) -> WorkflowResumeExecutionError:
    if exc.code == WORKFLOW_CHECKPOINT_REVISION_CONFLICT:
        return WorkflowResumeExecutionError("resume checkpoint revision conflict", code=WORKFLOW_RESUME_REVISION_CONFLICT)
    return WorkflowResumeExecutionError("resume checkpoint update failed", code=WORKFLOW_RESUME_CLAIM_FAILED)


def _map_claim_checkpoint_error(exc: WorkflowCheckpointError) -> WorkflowResumeExecutionError:
    if exc.code == WORKFLOW_CHECKPOINT_REVISION_CONFLICT:
        return WorkflowResumeExecutionError("resume checkpoint revision conflict", code=WORKFLOW_RESUME_REVISION_CONFLICT)
    return WorkflowResumeExecutionError("resume execution claim failed", code=WORKFLOW_RESUME_CLAIM_FAILED)


def _action_invoked(state: AgentState, node_id: str) -> bool:
    for record in _plugin_records(state, node_id):
        if record.get("status") == "completed":
            return True
        if record.get("action_executed") is True:
            return True
    return False


def _output_accepted(state: AgentState, node_id: str) -> bool:
    if state.get_node_result(node_id) is not None:
        return True
    for record in _plugin_records(state, node_id):
        if record.get("output_accepted") is False:
            return False
    return False


def _last_error_code(state: AgentState) -> str | None:
    for item in reversed(state.action_results):
        record = _parse_record(item)
        if isinstance(record, dict) and isinstance(record.get("error_code"), str):
            return record["error_code"]
    return None


def _plugin_records(state: AgentState, node_id: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for item in state.action_results:
        record = _parse_record(item)
        if isinstance(record, dict) and record.get("kind") == "plugin_tool_execution" and record.get("node_id") == node_id:
            records.append(record)
    return records


def _parse_record(value: Any) -> Any:
    if not isinstance(value, str):
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return None


def _failed_node_id(state: AgentState, completed_node_ids: tuple[str, ...], workflow_spec: WorkflowSpec) -> str:
    current = state.current_stage
    if isinstance(current, str) and current and current not in completed_node_ids:
        return current
    for node in workflow_spec.execution_nodes():
        if node.id not in completed_node_ids:
            return node.id
    return workflow_spec.execution_nodes()[-1].id


def _index_for_node(workflow_spec: WorkflowSpec, node_id: str) -> int:
    for index, node in enumerate(workflow_spec.execution_nodes()):
        if node.id == node_id:
            return index
    return 0


def _safe_code(code: str) -> str:
    if not isinstance(code, str):
        return WORKFLOW_RESUME_EXECUTION_INVALID
    safe = re.sub(r"[^A-Za-z0-9_.:-]", "_", code)[:120]
    return safe or WORKFLOW_RESUME_EXECUTION_INVALID


def _safe_message(code: str) -> str:
    return f"workflow resume stopped with {_safe_code(code)}"


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _utc_plus(*, minutes: int) -> str:
    return (datetime.now(timezone.utc).replace(microsecond=0) + timedelta(minutes=minutes)).isoformat().replace("+00:00", "Z")


__all__ = [
    "WORKFLOW_RESUME_EXECUTION_INVALID",
    "WORKFLOW_RESUME_CLAIM_OWNER_INVALID",
    "WORKFLOW_RESUME_REVISION_CONFLICT",
    "WORKFLOW_RESUME_ALREADY_CLAIMED",
    "WORKFLOW_RESUME_EXECUTION_IN_PROGRESS",
    "WORKFLOW_RESUME_EXECUTION_OUTCOME_UNCERTAIN",
    "WORKFLOW_RESUME_CLAIM_FAILED",
    "WORKFLOW_RESUME_STATE_RESTORE_FAILED",
    "WORKFLOW_RESUME_TOOL_BINDING_MISMATCH",
    "WORKFLOW_RESUME_TOOL_EXECUTION_FAILED",
    "WORKFLOW_RESUME_OUTPUT_REJECTED",
    "WORKFLOW_RESUME_CHECKPOINT_FINALIZE_FAILED",
    "WORKFLOW_RESUME_FOLLOWUP_PENDING_UNSUPPORTED",
    "WorkflowResumeExecutionError",
    "WorkflowResumeExecutionResult",
    "resume_workflow_from_checkpoint",
]
