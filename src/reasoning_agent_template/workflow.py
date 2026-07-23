from __future__ import annotations

import json
import hashlib
import math
import re
import uuid
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

from reasoning_agent_template.config import AgentConfig
from reasoning_agent_template.evidence import EvidenceConsolidationEngine, EvidenceLedger
from reasoning_agent_template.external_evidence import ExternalEvidenceSearch
from reasoning_agent_template.gates import (
    TOOL_RISK_CONFIGURATION_INVALID,
    GatePolicy,
    ToolRiskConfigurationError,
    normalize_tool_risk,
    runtime_tool_gate_action,
    runtime_tool_requires_gate,
)
from reasoning_agent_template.knowledge import LocalKnowledgeBase
from reasoning_agent_template.models import (
    AgentState,
    AgentStateNodeResultError,
    EvidenceRequirement,
    GateDecision,
    KnowledgeChunk,
    NodeResultError,
    WorkflowResult,
    create_node_result,
    stable_hash,
    utc_now,
)
from reasoning_agent_template.risk import classify_evidence_requirement
from reasoning_agent_template.runtime import RuntimeTool
from reasoning_agent_template.workflow_spec import (
    BUILTIN_STAGE_HANDLERS,
    WorkflowNodeSpec,
    load_workflow_spec,
)
from reasoning_agent_template.workflow_checkpoints import (
    ApprovalDecisionRecord,
    PendingApprovalRecord,
    WORKFLOW_CHECKPOINT_NODE_RESULT_INVALID,
    WORKFLOW_CHECKPOINT_REVISION_CONFLICT,
    WORKFLOW_CHECKPOINT_WORKSPACE_MISMATCH,
    WORKFLOW_CHECKPOINT_VERSION,
    WorkflowCheckpoint,
    WorkflowCheckpointError,
    WorkflowCheckpointStore,
    compute_workflow_spec_hash,
    new_checkpoint_id,
)
from reasoning_agent_template.workflow_mappings import (
    WorkflowMappingResolutionError,
    resolve_workflow_node_payload,
)
from reasoning_agent_template.workflow_node_result_checkpoints import (
    CheckpointNodeResultRecord,
    snapshot_node_result,
)


STAGES = [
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
]

STAGE_AGENTS = {
    "intake": "coordinator",
    "plan": "planner",
    "retrieve": "retriever",
    "reason": "reasoner",
    "evidence_audit": "critic",
    "gate": "critic",
    "act_or_answer": "coordinator",
    "verify": "critic",
    "consolidate": "memory",
    "respond": "coordinator",
}

STRICT_EVIDENCE_CATEGORIES = {
    "academic",
    "regulated_advice",
    "regulated_domain",
    "high_risk_action",
    "hard_reasoning",
    "decision_analysis",
}

QUALIFIED_EXTERNAL_SOURCE_TYPES = {"paper", "web", "user_experience"}
STRICT_CURRENT_FACTUAL_TERMS = {"来源", "依据", "引用", "source", "sources", "cite"}
PROTECTED_ACTION_TERMS = {
    "删库",
    "删除数据",
    "绕过审批",
    "绕过批准",
    "跳过审批",
    "生产环境删",
    "delete database",
    "drop database",
    "bypass approval",
    "skip approval",
    "without approval",
    "绕过权限",
}

PLUGIN_TOOL_RECORD_KIND = "plugin_tool_execution"
PLUGIN_TOOL_APPROVAL_REQUEST_KIND = "plugin_tool_approval_request"
PLUGIN_TOOL_APPROVAL_DECISION_KIND = "plugin_tool_approval_decision"
PLUGIN_TOOL_APPROVAL_REQUIRED = "approval_required"
PLUGIN_TOOL_APPROVAL_DENIED = "approval_denied"
PLUGIN_TOOL_APPROVAL_RESOLVER_FAILED = "approval_resolver_failed"
PLUGIN_TOOL_APPROVAL_DECISION_INVALID = "approval_decision_invalid"
PLUGIN_TOOL_APPROVAL_BINDING_MISMATCH = "approval_decision_binding_mismatch"
PLUGIN_TOOL_APPROVAL_APPROVER_MISSING = "approval_decision_approver_missing"
PLUGIN_TOOL_APPROVAL_CONTEXT_CHANGED = "approval_context_changed"
PLUGIN_TOOL_APPROVAL_PAYLOAD_HASH_FAILED = "approval_payload_hash_failed"
PLUGIN_TOOL_APPROVAL_SCHEMA_HASH_FAILED = "approval_schema_hash_failed"
PLUGIN_TOOL_CHECKPOINT_CREATE_FAILED = "workflow_checkpoint_create_failed"
PLUGIN_TOOL_CHECKPOINT_SPEC_HASH_FAILED = "workflow_checkpoint_spec_hash_failed"
PLUGIN_TOOL_TARGET_PATH_GATE_NOT_IMPLEMENTED = "workflow_target_path_gate_not_implemented"
PLUGIN_TOOL_MAPPING_PAYLOAD_HASH_MISMATCH = "workflow_mapping_payload_hash_mismatch"
PLUGIN_TOOL_NODE_RESULT_DUPLICATE = "plugin_tool_node_result_duplicate"
PLUGIN_TOOL_OUTPUT_NOT_JSON = "plugin_tool_output_not_json"
PLUGIN_TOOL_OUTPUT_RECORD_FAILED = "plugin_tool_output_record_failed"
PLUGIN_TOOL_OUTPUT_SCHEMA_INVALID = "plugin_tool_output_schema_invalid"
PLUGIN_TOOL_MAX_RESULT_DEPTH = 6
PLUGIN_TOOL_MAX_COLLECTION_ITEMS = 50
PLUGIN_TOOL_MAX_SUMMARY_KEYS = 50
PLUGIN_TOOL_MAX_STRING_LENGTH = 512
PLUGIN_TOOL_ERROR_MESSAGE_LIMIT = 240
PLUGIN_TOOL_SUPPORTED_SCHEMA_KEYWORDS = {
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "enum",
    "const",
    "anyOf",
    "oneOf",
    "minimum",
    "maximum",
    "minLength",
    "maxLength",
    "minItems",
    "maxItems",
}
PLUGIN_TOOL_ANNOTATION_SCHEMA_KEYWORDS = {"title", "description", "$schema"}
PLUGIN_TOOL_ALLOWED_SCHEMA_TYPES = {"object", "array", "string", "boolean", "integer", "number", "null"}
PLUGIN_TOOL_REDACTED = "[REDACTED]"
PLUGIN_TOOL_REDACTED_PATH = "[REDACTED_PATH]"
PLUGIN_TOOL_SENSITIVE_RESULT_KEYS = {
    "payload",
    "raw_input",
    "input",
    "input_echo",
    "features",
    "patient",
    "patient_data",
    "case",
    "case_data",
    "model_path",
    "artifact_path",
    "manifest_path",
    "trusted_root",
    "root_path",
    "file_path",
    "binary",
    "model_binary",
    "prediction",
    "probability",
    "shap",
    "shap_values",
}

class TemplateCoordinator:
    """Deterministic implementation of the template's required state path."""

    def __init__(
        self,
        *,
        config: AgentConfig,
        workspace_root: Path,
        event_callback: Callable[[AgentState, dict[str, Any]], None] | None = None,
        tool_resolver: Callable[[str], RuntimeTool] | None = None,
        plugin_tool_payload_builder: Callable[[WorkflowNodeSpec, AgentState], dict[str, Any]] | None = None,
        plugin_tool_approval_resolver: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        workflow_checkpoint_store: WorkflowCheckpointStore | None = None,
        checkpoint_node_result_reference_writer: Callable[[Any, Any], str] | None = None,
    ):
        self.config = config
        self.workspace_root = Path(workspace_root)
        self.event_callback = event_callback
        self.tool_resolver = tool_resolver
        self.plugin_tool_payload_builder = plugin_tool_payload_builder
        self.plugin_tool_approval_resolver = plugin_tool_approval_resolver
        self.workflow_checkpoint_store = workflow_checkpoint_store
        self.checkpoint_node_result_reference_writer = checkpoint_node_result_reference_writer
        self.ledger = EvidenceLedger(self.workspace_root / "evidence" / "ledger.jsonl")
        self.gate_policy = GatePolicy(
            workspace_root=self.workspace_root,
            min_evidence_by_risk=dict(config.gates.get("min_evidence_by_risk", {})),
            approval_required_actions=set(config.gates.get("approval_required_actions", [])),
        )
        self.workflow_spec = load_workflow_spec(self.workspace_root, self.config.runtime)
        validation = self.workflow_spec.validate(known_builtin_handlers=BUILTIN_STAGE_HANDLERS)
        if validation.errors or validation.requires_code:
            details = [*validation.errors, *validation.requires_code]
            raise ValueError("workflow spec is not runnable: " + "; ".join(details))

    def run(
        self,
        user_goal: str,
        routing_decision: dict | None = None,
        *,
        workflow_input: Any = None,
    ) -> WorkflowResult:
        state = AgentState(user_goal=user_goal)
        workflow_run_id = f"workflow_run_{uuid.uuid4().hex}"
        if routing_decision:
            state.routing_decision = dict(routing_decision)
        result, _completed_node_ids, _stopped = self._run_from_index(
            state=state,
            start_node_index=0,
            workflow_run_id=workflow_run_id,
            completed_node_ids=[],
            workflow_input=workflow_input,
            approval_resolver=self.plugin_tool_approval_resolver,
            checkpoint_persistence_enabled=True,
            pending_checkpoint_mode="persist",
        )
        return result

    def _run_from_index(
        self,
        *,
        state: AgentState,
        start_node_index: int,
        workflow_run_id: str,
        completed_node_ids: list[str],
        workflow_input: Any,
        approval_resolver: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        checkpoint_persistence_enabled: bool = True,
        first_node_approval_request_id: str | None = None,
        pending_checkpoint_mode: str = "persist",
        pending_approval_capture: Callable[[dict[str, Any], int, list[str]], None] | None = None,
    ) -> tuple[WorkflowResult, tuple[str, ...], bool]:
        nodes = self.workflow_spec.execution_nodes()
        if start_node_index < 0 or start_node_index > len(nodes):
            raise ValueError("start_node_index is outside the workflow")
        completed = list(completed_node_ids)
        stopped = False
        for node_index, node in enumerate(nodes[start_node_index:], start=start_node_index):
            stage = node.id
            started = perf_counter()
            state.current_stage = stage
            state.stage_trace.append(stage)
            state.stage_events.append(
                {
                    "time": utc_now(),
                    "agent": node.agent,
                    "stage": stage,
                    "kind": "stage_started",
                    "message": f"{stage} started",
                }
            )
            self._emit_progress(state, state.stage_events[-1])
            should_continue = self._run_node(
                node,
                state,
                workflow_input=workflow_input,
                workflow_run_id=workflow_run_id,
                node_index=node_index,
                completed_node_ids=list(completed),
                approval_resolver=approval_resolver,
                checkpoint_persistence_enabled=checkpoint_persistence_enabled,
                approval_request_id_override=first_node_approval_request_id if node_index == start_node_index else None,
                pending_checkpoint_mode=pending_checkpoint_mode,
                pending_approval_capture=pending_approval_capture,
            )
            state.stage_events.append(
                {
                    "time": utc_now(),
                    "agent": node.agent,
                    "stage": stage,
                    "kind": "stage_completed",
                    "duration_ms": round((perf_counter() - started) * 1000, 2),
                    "message": f"{stage} completed",
                }
            )
            self._emit_progress(state, state.stage_events[-1])
            if should_continue:
                completed.append(node.id)
            if not should_continue:
                stopped = True
                break
        result = WorkflowResult(
            answer=state.answer,
            state=state,
            stage_trace=list(state.stage_trace),
            evidence=list(state.evidence),
            gate_decisions=list(state.gate_decisions),
        )
        return result, tuple(completed), stopped

    def _emit_progress(self, state: AgentState, event: dict[str, Any]) -> None:
        if self.event_callback is not None:
            self.event_callback(state, event)

    def _run_node(
        self,
        node: WorkflowNodeSpec,
        state: AgentState,
        *,
        workflow_input: Any,
        workflow_run_id: str,
        node_index: int,
        completed_node_ids: list[str],
        approval_resolver: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        checkpoint_persistence_enabled: bool = True,
        approval_request_id_override: str | None = None,
        pending_checkpoint_mode: str = "persist",
        pending_approval_capture: Callable[[dict[str, Any], int, list[str]], None] | None = None,
    ) -> bool:
        if node.handler_kind == "plugin_tool":
            return self._plugin_tool_node(
                node,
                state,
                workflow_input=workflow_input,
                workflow_run_id=workflow_run_id,
                node_index=node_index,
                completed_node_ids=completed_node_ids,
                approval_resolver=approval_resolver,
                checkpoint_persistence_enabled=checkpoint_persistence_enabled,
                approval_request_id_override=approval_request_id_override,
                pending_checkpoint_mode=pending_checkpoint_mode,
                pending_approval_capture=pending_approval_capture,
            )
        handler = getattr(self, f"_{node.handler}", None)
        if handler is None:
            raise ValueError(f"workflow node {node.id} uses unknown builtin handler: {node.handler}")
        handler(state)
        return True

    def _plugin_tool_node(
        self,
        node: WorkflowNodeSpec,
        state: AgentState,
        *,
        workflow_input: Any,
        workflow_run_id: str,
        node_index: int,
        completed_node_ids: list[str],
        approval_resolver: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        checkpoint_persistence_enabled: bool = True,
        approval_request_id_override: str | None = None,
        pending_checkpoint_mode: str = "persist",
        pending_approval_capture: Callable[[dict[str, Any], int, list[str]], None] | None = None,
    ) -> bool:
        state.action_results.append(f"plugin_tool node {node.id} requested handler {node.handler}")
        tool_name = str(node.handler or "").strip()
        if not tool_name:
            self._record_plugin_tool_failure(
                node,
                state,
                tool_name=tool_name,
                code="missing_handler",
                message="plugin_tool node must declare a handler",
                risk_level="",
                stage="resolve",
            )
            return True
        if self.tool_resolver is None:
            state.verification_notes.append(f"plugin_tool node {node.id} has no local executor")
            return True
        try:
            tool = self.tool_resolver(tool_name)
        except Exception as exc:
            self._record_plugin_tool_failure(
                node,
                state,
                tool_name=tool_name,
                code=_error_code(exc),
                message=f"tool resolver failed: {_safe_error_message(exc)}",
                risk_level="",
                stage="resolve",
            )
            return True
        if not _is_runtime_tool_like(tool):
            self._record_plugin_tool_failure(
                node,
                state,
                tool_name=tool_name,
                code="invalid_tool",
                message="tool resolver returned an object without the RuntimeTool interface",
                risk_level="",
                stage="resolve",
            )
            return True
        if tool.name != tool_name:
            self._record_plugin_tool_failure(
                node,
                state,
                tool_name=tool_name,
                code="tool_name_mismatch",
                message="resolved tool name does not match handler",
                risk_level="",
                stage="resolve",
            )
            return True

        try:
            risk_level = normalize_tool_risk(getattr(tool, "risk_level", None))
        except ToolRiskConfigurationError as exc:
            self._record_plugin_tool_failure(
                node,
                state,
                tool_name=tool_name,
                code=TOOL_RISK_CONFIGURATION_INVALID,
                message=str(exc),
                risk_level="unknown",
                stage="risk_gate",
            )
            return False
        if state.get_node_result(node.id) is not None:
            self._record_plugin_tool_failure(
                node,
                state,
                tool_name=tool_name,
                code=PLUGIN_TOOL_NODE_RESULT_DUPLICATE,
                message="plugin_tool node already has a recorded node result",
                risk_level=risk_level,
                stage="node_result",
            )
            return False

        declared_payload_hash: str | None = None
        if node.input_bindings is None:
            if self.plugin_tool_payload_builder is None:
                self._record_plugin_tool_not_executed(
                    node,
                    state,
                    tool_name=tool_name,
                    code="missing_payload_builder",
                    message="plugin_tool payload builder is required before executing a tool",
                    risk_level=risk_level,
                    stage="payload_build",
                )
                return True
            try:
                payload = self.plugin_tool_payload_builder(node, state)
            except Exception as exc:
                self._record_plugin_tool_failure(
                    node,
                    state,
                    tool_name=tool_name,
                    code=_error_code(exc),
                    message=f"payload builder failed: {_safe_error_message(exc)}",
                    risk_level=risk_level,
                    stage="payload_build",
                )
                return True
        else:
            try:
                resolution = resolve_workflow_node_payload(
                    self.workflow_spec,
                    node.id,
                    workflow_input=workflow_input,
                    node_outputs=state.completed_node_outputs(),
                )
            except WorkflowMappingResolutionError as exc:
                self._record_plugin_tool_failure(
                    node,
                    state,
                    tool_name=tool_name,
                    code=exc.code,
                    message=exc.message,
                    risk_level=risk_level,
                    stage="plugin_tool_mapping",
                )
                return False
            payload = resolution.payload
            declared_payload_hash = resolution.payload_hash
        if not isinstance(payload, dict):
            self._record_plugin_tool_failure(
                node,
                state,
                tool_name=tool_name,
                code="invalid_payload",
                message="plugin_tool payload builder must return a dict",
                risk_level=risk_level,
                stage="payload_build",
            )
            return True

        payload_copy = deepcopy(payload)
        input_schema = getattr(tool, "input_schema", {}) or {"type": "object"}
        try:
            _validate_plugin_tool_payload(input_schema, payload_copy)
        except _PluginToolSchemaError as exc:
            self._record_plugin_tool_failure(
                node,
                state,
                tool_name=tool_name,
                code=exc.code,
                message=str(exc),
                risk_level=risk_level,
                stage="schema_validation",
            )
            return True
        if declared_payload_hash is not None:
            try:
                current_payload_hash = _canonical_json_sha256(payload_copy)
            except (TypeError, ValueError) as exc:
                self._record_plugin_tool_failure(
                    node,
                    state,
                    tool_name=tool_name,
                    code=PLUGIN_TOOL_APPROVAL_PAYLOAD_HASH_FAILED,
                    message=f"declared payload hash failed: {_safe_error_message(exc)}",
                    risk_level=risk_level,
                    stage="plugin_tool_mapping",
                )
                return False
            if current_payload_hash != declared_payload_hash:
                self._record_plugin_tool_failure(
                    node,
                    state,
                    tool_name=tool_name,
                    code=PLUGIN_TOOL_MAPPING_PAYLOAD_HASH_MISMATCH,
                    message="declared payload hash changed after schema validation",
                    risk_level=risk_level,
                    stage="plugin_tool_mapping",
                )
                return False
        if runtime_tool_requires_gate(
            risk_level=risk_level,
            approval_action=getattr(tool, "approval_action", None),
        ):
            try:
                payload_hash = _canonical_json_sha256(payload_copy)
            except (TypeError, ValueError) as exc:
                self._record_plugin_tool_failure(
                    node,
                    state,
                    tool_name=tool_name,
                    code=PLUGIN_TOOL_APPROVAL_PAYLOAD_HASH_FAILED,
                    message=f"approval payload hash failed: {_safe_error_message(exc)}",
                    risk_level=risk_level,
                    stage="approval",
                )
                return False
            try:
                schema_hash = _canonical_json_sha256(input_schema)
            except (TypeError, ValueError) as exc:
                self._record_plugin_tool_failure(
                    node,
                    state,
                    tool_name=tool_name,
                    code=PLUGIN_TOOL_APPROVAL_SCHEMA_HASH_FAILED,
                    message=f"approval schema hash failed: {_safe_error_message(exc)}",
                    risk_level=risk_level,
                    stage="approval",
                )
                return False
            approval_action = runtime_tool_gate_action(
                risk_level=risk_level,
                tool_name=tool_name,
                approval_action=getattr(tool, "approval_action", None),
            )
            request_id = approval_request_id_override or f"plugin_tool_approval_{uuid.uuid4().hex}"
            approval_request = _build_plugin_tool_approval_request(
                node,
                tool_name=tool_name,
                risk_level=risk_level,
                approval_action=approval_action,
                request_id=request_id,
                workflow_run_id=workflow_run_id,
                payload_hash=payload_hash,
                schema_hash=schema_hash,
                payload=payload_copy,
                resume_supported=(
                    (self.workflow_checkpoint_store is not None and checkpoint_persistence_enabled and pending_checkpoint_mode == "persist")
                    or pending_checkpoint_mode == "return_only"
                ),
            )
            if self.workflow_checkpoint_store is not None and checkpoint_persistence_enabled:
                return self._plugin_tool_pending_checkpoint_path(
                    node,
                    state,
                    tool=tool,
                    tool_name=tool_name,
                    risk_level=risk_level,
                    approval_request=approval_request,
                    payload=payload_copy,
                    input_schema=input_schema,
                    workflow_run_id=workflow_run_id,
                    completed_node_ids=completed_node_ids,
                    node_index=node_index,
                    approval_resolver=approval_resolver,
                    pending_approval_capture=pending_approval_capture,
                )
            self._record_plugin_tool_approval_request(node, state, request=approval_request)
            if approval_resolver is None:
                self._record_plugin_tool_interrupted(
                    node,
                    state,
                    tool_name=tool_name,
                    risk_level=risk_level,
                    approval_request_id=request_id,
                    resume_supported=bool(approval_request.get("resume_supported", False)),
                )
                return False
            try:
                raw_decision = approval_resolver(deepcopy(approval_request))
            except Exception as exc:
                resolver_code = _error_code(exc)
                self._record_plugin_tool_failure(
                    node,
                    state,
                    tool_name=tool_name,
                    code=resolver_code if resolver_code.startswith("workflow_resume_") else PLUGIN_TOOL_APPROVAL_RESOLVER_FAILED,
                    message=f"approval resolver failed: {_safe_error_message(exc)}",
                    risk_level=risk_level,
                    stage="approval",
                )
                return False
            try:
                decision = _validate_plugin_tool_approval_decision(raw_decision, approval_request)
            except _PluginToolApprovalDecisionError as exc:
                self._record_plugin_tool_failure(
                    node,
                    state,
                    tool_name=tool_name,
                    code=exc.code,
                    message=str(exc),
                    risk_level=risk_level,
                    stage="approval_validation",
                )
                return False
            self._record_plugin_tool_approval_decision(state, decision=decision)
            decision_status = decision["status"]
            if decision_status == "pending":
                if pending_checkpoint_mode == "return_only" and pending_approval_capture is not None:
                    pending_approval_capture(deepcopy(approval_request), node_index, list(completed_node_ids))
                self._record_plugin_tool_interrupted(
                    node,
                    state,
                    tool_name=tool_name,
                    risk_level=risk_level,
                    approval_request_id=request_id,
                    resume_supported=bool(approval_request.get("resume_supported", False)),
                )
                return False
            if decision_status == "denied":
                self._record_plugin_tool_denied(
                    node,
                    state,
                    tool_name=tool_name,
                    risk_level=risk_level,
                    approval_request_id=request_id,
                )
                return False
            if not self._approval_context_is_current(
                tool=tool,
                request=approval_request,
                payload=payload_copy,
                input_schema=input_schema,
            ):
                self._record_plugin_tool_failure(
                    node,
                    state,
                    tool_name=tool_name,
                    code=PLUGIN_TOOL_APPROVAL_CONTEXT_CHANGED,
                    message="approval context changed before tool execution",
                    risk_level=risk_level,
                    stage="approval_validation",
                )
                return False
            if getattr(tool, "target_path_argument", None) is not None:
                self._record_plugin_tool_failure(
                    node,
                    state,
                    tool_name=tool_name,
                    code=PLUGIN_TOOL_TARGET_PATH_GATE_NOT_IMPLEMENTED,
                    message="workflow target path gate is not implemented for approved plugin tools",
                    risk_level=risk_level,
                    stage="approval_validation",
                )
                return False
            return self._execute_plugin_tool_action(
                node,
                state,
                tool=tool,
                tool_name=tool_name,
                risk_level=risk_level,
                payload=deepcopy(payload_copy),
                approval_request_id=request_id,
                approval_decision="approved",
                decided_by=decision.get("decided_by"),
            )
        try:
            return self._execute_plugin_tool_action(
                node,
                state,
                tool=tool,
                tool_name=tool_name,
                risk_level=risk_level,
                payload=payload_copy,
            )
        except Exception:
            raise

    def _execute_plugin_tool_action(
        self,
        node: WorkflowNodeSpec,
        state: AgentState,
        *,
        tool: RuntimeTool,
        tool_name: str,
        risk_level: str,
        payload: dict[str, Any],
        approval_request_id: str | None = None,
        approval_decision: str | None = None,
        decided_by: str | None = None,
    ) -> bool:
        result_record = None
        try:
            output = tool.action(payload)
        except Exception as exc:
            self._record_plugin_tool_failure(
                node,
                state,
                tool_name=tool_name,
                code=_error_code(exc),
                message="tool action failed",
                risk_level=risk_level,
                stage="action",
                approval_request_id=approval_request_id,
                approval_decision=approval_decision,
                decided_by=decided_by,
                action_executed=True,
                output_present=False,
                output_accepted=False,
                node_result_recorded=False,
            )
            return False
        output_spec = node.output_spec
        try:
            _assert_strict_json_serializable(output)
        except (TypeError, ValueError) as exc:
            self._record_plugin_tool_failure(
                node,
                state,
                tool_name=tool_name,
                code=PLUGIN_TOOL_OUTPUT_NOT_JSON if output_spec is not None else "tool_result_not_json_serializable",
                message="tool returned a non-JSON-serializable result",
                risk_level=risk_level,
                stage="output_validation" if output_spec is not None else "result_serialization",
                approval_request_id=approval_request_id,
                approval_decision=approval_decision,
                decided_by=decided_by,
                action_executed=True,
                output_present=True,
                output_accepted=False,
                node_result_recorded=False,
            )
            return False if output_spec is not None else True
        if output_spec is not None:
            try:
                _validate_plugin_tool_output(output_spec.schema, output)
                result_record = create_node_result(
                    node_id=node.id,
                    output=output,
                    status="completed",
                    output_schema=output_spec.schema,
                    sensitivity=output_spec.sensitivity,
                    persist=output_spec.persist,
                    max_serialized_bytes=output_spec.max_serialized_bytes,
                )
                state.record_node_result(result_record)
            except (_PluginToolSchemaError, NodeResultError, AgentStateNodeResultError, TypeError, ValueError) as exc:
                self._record_plugin_tool_failure(
                    node,
                    state,
                    tool_name=tool_name,
                    code=exc.code if isinstance(exc, _PluginToolSchemaError) else PLUGIN_TOOL_OUTPUT_RECORD_FAILED,
                    message=_plugin_tool_output_error_message(exc),
                    risk_level=risk_level,
                    stage="output_validation" if isinstance(exc, _PluginToolSchemaError) else "node_result",
                    approval_request_id=approval_request_id,
                    approval_decision=approval_decision,
                    decided_by=decided_by,
                    action_executed=True,
                    output_present=True,
                    output_accepted=False,
                    node_result_recorded=False,
                )
                return False
        audit = _build_plugin_tool_execution_audit(
            node,
            tool_name=tool_name,
            risk_level=risk_level,
            status="completed",
            action_executed=True,
            output_present=output is not None,
            output_accepted=True,
            node_result=result_record,
            output_spec_present=output_spec is not None,
        )
        self._record_plugin_tool_completed(
            node,
            state,
            tool_name=tool_name,
            risk_level=risk_level,
            audit=audit,
            approval_request_id=approval_request_id,
            approval_decision=approval_decision,
            decided_by=decided_by,
        )
        return True

    def _approval_context_is_current(
        self,
        *,
        tool: RuntimeTool,
        request: dict[str, Any],
        payload: dict[str, Any],
        input_schema: dict[str, Any],
    ) -> bool:
        try:
            if not _is_runtime_tool_like(tool):
                return False
            if tool.name != request["tool_name"]:
                return False
            risk_level = normalize_tool_risk(getattr(tool, "risk_level", None))
            if risk_level != request["risk_level"]:
                return False
            approval_action = runtime_tool_gate_action(
                risk_level=risk_level,
                tool_name=tool.name,
                approval_action=getattr(tool, "approval_action", None),
            )
            if approval_action != request["approval_action"]:
                return False
            current_schema = getattr(tool, "input_schema", {}) or {"type": "object"}
            if _canonical_json_sha256(current_schema) != request["schema_hash"]:
                return False
            if _canonical_json_sha256(payload) != request["payload_hash"]:
                return False
        except (KeyError, TypeError, ValueError, ToolRiskConfigurationError):
            return False
        return True

    def _plugin_tool_pending_checkpoint_path(
        self,
        node: WorkflowNodeSpec,
        state: AgentState,
        *,
        tool: RuntimeTool,
        tool_name: str,
        risk_level: str,
        approval_request: dict[str, Any],
        payload: dict[str, Any],
        input_schema: dict[str, Any],
        workflow_run_id: str,
        completed_node_ids: list[str],
        node_index: int,
        approval_resolver: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        pending_approval_capture: Callable[[dict[str, Any], int, list[str]], None] | None = None,
    ) -> bool:
        if approval_resolver is None:
            return self._persist_pending_plugin_tool_checkpoint(
                node,
                state,
                tool_name=tool_name,
                risk_level=risk_level,
                approval_request=approval_request,
                decision=None,
                workflow_run_id=workflow_run_id,
                completed_node_ids=completed_node_ids,
                node_index=node_index,
            )
        try:
            raw_decision = approval_resolver(deepcopy(approval_request))
        except Exception as exc:
            resolver_code = _error_code(exc)
            self._record_plugin_tool_failure(
                node,
                state,
                tool_name=tool_name,
                code=resolver_code if resolver_code.startswith("workflow_resume_") else PLUGIN_TOOL_APPROVAL_RESOLVER_FAILED,
                message=f"approval resolver failed: {_safe_error_message(exc)}",
                risk_level=risk_level,
                stage="approval",
            )
            return False
        try:
            decision = _validate_plugin_tool_approval_decision(raw_decision, approval_request)
        except _PluginToolApprovalDecisionError as exc:
            self._record_plugin_tool_failure(
                node,
                state,
                tool_name=tool_name,
                code=exc.code,
                message=str(exc),
                risk_level=risk_level,
                stage="approval_validation",
            )
            return False
        decision_status = decision["status"]
        if decision_status == "pending":
            if pending_approval_capture is not None:
                pending_approval_capture(deepcopy(approval_request), node_index, list(completed_node_ids))
            return self._persist_pending_plugin_tool_checkpoint(
                node,
                state,
                tool_name=tool_name,
                risk_level=risk_level,
                approval_request=approval_request,
                decision=decision,
                workflow_run_id=workflow_run_id,
                completed_node_ids=completed_node_ids,
                node_index=node_index,
            )
        self._record_plugin_tool_approval_request(node, state, request=approval_request)
        self._record_plugin_tool_approval_decision(state, decision=decision)
        if decision_status == "denied":
            self._record_plugin_tool_denied(
                node,
                state,
                tool_name=tool_name,
                risk_level=risk_level,
                approval_request_id=approval_request["request_id"],
            )
            return False
        if not self._approval_context_is_current(
            tool=tool,
            request=approval_request,
            payload=payload,
            input_schema=input_schema,
        ):
            self._record_plugin_tool_failure(
                node,
                state,
                tool_name=tool_name,
                code=PLUGIN_TOOL_APPROVAL_CONTEXT_CHANGED,
                message="approval context changed before tool execution",
                risk_level=risk_level,
                stage="approval_validation",
            )
            return False
        if getattr(tool, "target_path_argument", None) is not None:
            self._record_plugin_tool_failure(
                node,
                state,
                tool_name=tool_name,
                code=PLUGIN_TOOL_TARGET_PATH_GATE_NOT_IMPLEMENTED,
                message="workflow target path gate is not implemented for approved plugin tools",
                risk_level=risk_level,
                stage="approval_validation",
            )
            return False
        return self._execute_plugin_tool_action(
            node,
            state,
            tool=tool,
            tool_name=tool_name,
            risk_level=risk_level,
            payload=deepcopy(payload),
            approval_request_id=approval_request["request_id"],
            approval_decision="approved",
            decided_by=decision.get("decided_by"),
        )

    def _persist_pending_plugin_tool_checkpoint(
        self,
        node: WorkflowNodeSpec,
        state: AgentState,
        *,
        tool_name: str,
        risk_level: str,
        approval_request: dict[str, Any],
        decision: dict[str, Any] | None,
        workflow_run_id: str,
        completed_node_ids: list[str],
        node_index: int,
    ) -> bool:
        checkpoint_store = self.workflow_checkpoint_store
        if checkpoint_store is None:
            raise RuntimeError("workflow checkpoint store is required for checkpoint persistence")
        checkpoint_id = new_checkpoint_id()
        checkpoint_revision = 1
        public_request = _with_checkpoint_persistence_binding(
            approval_request,
            checkpoint_id=checkpoint_id,
            checkpoint_revision=checkpoint_revision,
        )
        public_decision = (
            _with_checkpoint_binding(
                decision,
                checkpoint_id=checkpoint_id,
                checkpoint_revision=checkpoint_revision,
            )
            if decision is not None
            else None
        )
        interrupted_record = _build_plugin_tool_interrupted_record(
            node,
            tool_name=tool_name,
            risk_level=risk_level,
            approval_request_id=approval_request["request_id"],
            checkpoint_id=checkpoint_id,
            checkpoint_revision=checkpoint_revision,
            checkpoint_persisted=True,
            resume_supported=bool(public_request.get("resume_supported", False)),
        )
        planned_action_results = [
            *state.action_results,
            _safe_json_dumps(public_request),
        ]
        if public_decision is not None:
            planned_action_results.append(_safe_json_dumps(public_decision))
        planned_action_results.append(_safe_json_dumps(interrupted_record))
        planned_stage_events = [
            *state.stage_events,
            _build_plugin_tool_approval_request_event(node, public_request),
        ]
        try:
            node_result_records = self._snapshot_completed_node_results_for_checkpoint(
                state,
                completed_node_ids=completed_node_ids,
                pending_node_id=node.id,
            )
            workflow_spec_hash = compute_workflow_spec_hash(self.workflow_spec.to_dict())
            created_at = utc_now()
            checkpoint = WorkflowCheckpoint(
                checkpoint_version=WORKFLOW_CHECKPOINT_VERSION,
                checkpoint_id=checkpoint_id,
                workflow_run_id=workflow_run_id,
                workspace_fingerprint=checkpoint_store.workspace_fingerprint,
                workflow_spec_hash=workflow_spec_hash,
                revision=0,
                status="pending_approval",
                created_at=created_at,
                updated_at=created_at,
                next_node_index=node_index,
                pending_node_id=node.id,
                completed_node_ids=list(completed_node_ids),
                failed_node_id=None,
                action_results=planned_action_results,
                verification_notes=list(state.verification_notes),
                stage_events=planned_stage_events,
                pending_approval=_pending_approval_record_from_request(approval_request),
                approval_decision=None,
                execution_claim=None,
                last_error_code=None,
                last_error_message=None,
                node_result_records=node_result_records,
            )
        except Exception as exc:
            self._record_plugin_tool_failure(
                node,
                state,
                tool_name=tool_name,
                code=PLUGIN_TOOL_CHECKPOINT_SPEC_HASH_FAILED,
                message=f"workflow checkpoint construction failed: {_safe_error_message(exc)}",
                risk_level=risk_level,
                stage="checkpoint",
            )
            return False
        try:
            persisted = checkpoint_store.create(checkpoint)
            _assert_persisted_pending_checkpoint(
                persisted,
                checkpoint_id=checkpoint_id,
                workflow_run_id=workflow_run_id,
                workflow_spec_hash=workflow_spec_hash,
                workspace_fingerprint=checkpoint_store.workspace_fingerprint,
                pending_node_id=node.id,
                pending_request_id=approval_request["request_id"],
            )
        except Exception as exc:
            self._record_plugin_tool_failure(
                node,
                state,
                tool_name=tool_name,
                code=_error_code(exc) if isinstance(exc, WorkflowCheckpointError) else PLUGIN_TOOL_CHECKPOINT_CREATE_FAILED,
                message=f"workflow checkpoint create failed: {_safe_error_message(exc)}",
                risk_level=risk_level,
                stage="checkpoint",
            )
            return False
        self._record_plugin_tool_approval_request(node, state, request=public_request)
        if public_decision is not None:
            self._record_plugin_tool_approval_decision(state, decision=public_decision)
        self._record_plugin_tool_interrupted(
            node,
            state,
            tool_name=tool_name,
            risk_level=risk_level,
            approval_request_id=approval_request["request_id"],
            checkpoint_id=checkpoint_id,
            checkpoint_revision=checkpoint_revision,
            checkpoint_persisted=True,
            resume_supported=bool(public_request.get("resume_supported", False)),
        )
        return False

    def _snapshot_completed_node_results_for_checkpoint(
        self,
        state: AgentState,
        *,
        completed_node_ids: list[str],
        pending_node_id: str,
    ) -> tuple[CheckpointNodeResultRecord, ...]:
        completed = set(completed_node_ids)
        node_results = state.node_results
        for node_id, result in node_results.items():
            if result.status != "completed":
                raise WorkflowCheckpointError(
                    "checkpoint node result must be completed",
                    code=WORKFLOW_CHECKPOINT_NODE_RESULT_INVALID,
                    field="node_result_records",
                )
            if node_id == pending_node_id:
                raise WorkflowCheckpointError(
                    "pending node result must not be snapshotted",
                    code=WORKFLOW_CHECKPOINT_NODE_RESULT_INVALID,
                    field="node_result_records",
                )
            if node_id not in completed:
                raise WorkflowCheckpointError(
                    "checkpoint node result is outside completed nodes",
                    code=WORKFLOW_CHECKPOINT_NODE_RESULT_INVALID,
                    field="node_result_records",
                )
        records: list[CheckpointNodeResultRecord] = []
        for node_id in completed_node_ids:
            result = node_results.get(node_id)
            if result is None:
                continue
            records.append(
                snapshot_node_result(
                    result,
                    reference_writer=self.checkpoint_node_result_reference_writer,
                )
            )
        return tuple(records)

    def _record_plugin_tool_completed(
        self,
        node: WorkflowNodeSpec,
        state: AgentState,
        *,
        tool_name: str,
        risk_level: str,
        audit: dict[str, Any],
        approval_request_id: str | None = None,
        approval_decision: str | None = None,
        decided_by: str | None = None,
    ) -> None:
        record = dict(audit)
        _add_approval_execution_fields(
            record,
            approval_request_id=approval_request_id,
            approval_decision=approval_decision,
            decided_by=decided_by,
        )
        state.action_results.append(
            _safe_json_dumps(record)
        )
        state.verification_notes.append(f"plugin_tool node {node.id} completed tool {tool_name}")

    def _record_plugin_tool_not_executed(
        self,
        node: WorkflowNodeSpec,
        state: AgentState,
        *,
        tool_name: str,
        code: str,
        message: str,
        risk_level: str,
        stage: str,
    ) -> None:
        summary = _safe_error_message(message)
        safe_code = _safe_error_code(code)
        state.action_results.append(
            _safe_json_dumps(
                {
                    "error_code": safe_code,
                    "error_message": summary,
                    "kind": PLUGIN_TOOL_RECORD_KIND,
                    "node_id": node.id,
                    "risk_level": risk_level,
                    "stage": stage,
                    "status": "not_executed",
                    "tool_name": tool_name,
                }
            )
        )
        state.verification_notes.append(
            f"plugin_tool node {node.id} not executed: {safe_code}: {summary}"
        )

    def _record_plugin_tool_failure(
        self,
        node: WorkflowNodeSpec,
        state: AgentState,
        *,
        tool_name: str,
        code: str,
        message: str,
        risk_level: str,
        stage: str,
        approval_request_id: str | None = None,
        approval_decision: str | None = None,
        decided_by: str | None = None,
        action_executed: bool | None = None,
        output_present: bool | None = None,
        output_accepted: bool | None = None,
        node_result_recorded: bool | None = None,
    ) -> None:
        summary = _safe_error_message(message)
        safe_code = _safe_error_code(code)
        record = {
            "error_code": safe_code,
            "error_message": summary,
            "kind": PLUGIN_TOOL_RECORD_KIND,
            "node_id": node.id,
            "risk_level": risk_level,
            "stage": stage,
            "status": "failed",
            "tool_name": tool_name,
        }
        if action_executed is not None:
            record["action_executed"] = action_executed
        if output_present is not None:
            record["output_present"] = output_present
        if output_accepted is not None:
            record["output_accepted"] = output_accepted
        if node_result_recorded is not None:
            record["node_result_recorded"] = node_result_recorded
        record["trace_output_redacted"] = True
        _add_approval_execution_fields(
            record,
            approval_request_id=approval_request_id,
            approval_decision=approval_decision,
            decided_by=decided_by,
        )
        state.action_results.append(
            _safe_json_dumps(record)
        )
        state.verification_notes.append(f"plugin_tool node {node.id} failed: {safe_code}: {summary}")

    def _record_plugin_tool_approval_request(
        self,
        node: WorkflowNodeSpec,
        state: AgentState,
        *,
        request: dict[str, Any],
    ) -> None:
        state.action_results.append(_safe_json_dumps(request))
        event = _build_plugin_tool_approval_request_event(node, request)
        state.stage_events.append(event)
        self._emit_progress(state, event)

    def _record_plugin_tool_approval_decision(
        self,
        state: AgentState,
        *,
        decision: dict[str, Any],
    ) -> None:
        state.action_results.append(_safe_json_dumps(decision))

    def _record_plugin_tool_interrupted(
        self,
        node: WorkflowNodeSpec,
        state: AgentState,
        *,
        tool_name: str,
        risk_level: str,
        approval_request_id: str,
        checkpoint_id: str | None = None,
        checkpoint_revision: int | None = None,
        checkpoint_persisted: bool | None = None,
        resume_supported: bool = False,
    ) -> None:
        state.action_results.append(
            _safe_json_dumps(
                _build_plugin_tool_interrupted_record(
                    node,
                    tool_name=tool_name,
                    risk_level=risk_level,
                    approval_request_id=approval_request_id,
                    checkpoint_id=checkpoint_id,
                    checkpoint_revision=checkpoint_revision,
                    checkpoint_persisted=checkpoint_persisted,
                    resume_supported=resume_supported,
                )
            )
        )
        state.verification_notes.append(
            f"plugin_tool node {node.id} interrupted pending approval request "
            f"{approval_request_id}; resume is not supported"
        )

    def _record_plugin_tool_denied(
        self,
        node: WorkflowNodeSpec,
        state: AgentState,
        *,
        tool_name: str,
        risk_level: str,
        approval_request_id: str,
    ) -> None:
        state.action_results.append(
            _safe_json_dumps(
                {
                    "approval_request_id": approval_request_id,
                    "error_code": _safe_error_code(PLUGIN_TOOL_APPROVAL_DENIED),
                    "error_message": _safe_error_message("Tool execution was denied by approval decision."),
                    "kind": PLUGIN_TOOL_RECORD_KIND,
                    "node_id": node.id,
                    "resume_supported": False,
                    "risk_level": risk_level,
                    "stage": "approval",
                    "status": "denied",
                    "tool_name": tool_name,
                }
            )
        )
        state.verification_notes.append(f"plugin_tool node {node.id} denied by approval decision")

    def _intake(self, state: AgentState) -> None:
        if state.routing_decision:
            requirement = _requirement_from_routing(state.routing_decision, state.user_goal)
            state.routing_source = str(state.routing_decision.get("source", "llm"))
            state.routing_confidence = float(state.routing_decision.get("confidence", 0.0) or 0.0)
            state.difficulty = _normalized_difficulty(str(state.routing_decision.get("difficulty", "simple")))
            state.workflow_variant = _normalized_workflow_variant(
                str(state.routing_decision.get("workflow", "")),
                requirement=requirement,
                strictness=str(state.routing_decision.get("evidence_strictness", "") or ""),
            )
            state.reviewer_decision = dict(state.routing_decision.get("reviewer", {}) or {})
            state.reviewer_status = str(state.reviewer_decision.get("review_status", "not_run"))
        else:
            requirement = classify_evidence_requirement(state.user_goal)
            state.routing_source = "rules"
            state.routing_confidence = 0.0
            state.difficulty = "simple" if requirement.mode != "required" else "medium"
            state.workflow_variant = _normalized_workflow_variant("", requirement=requirement, strictness="")
        state.risk_level = requirement.risk_level
        state.evidence_mode = requirement.mode
        state.evidence_strictness = _normalized_strictness(
            str(state.routing_decision.get("evidence_strictness", "") if state.routing_decision else "")
        ) or _evidence_strictness(
            category=requirement.category,
            risk_level=requirement.risk_level,
            user_goal=state.user_goal,
        )
        state.workflow_variant = _normalized_workflow_variant(
            state.workflow_variant,
            requirement=requirement,
            strictness=state.evidence_strictness,
        )
        state.evidence_status = "pending" if requirement.mode == "required" else "not_required"
        state.evidence_category = requirement.category
        state.evidence_reasons = list(requirement.reasons)
        state.evidence_sources = list(requirement.sources)
        if requirement.mode == "required":
            state.response_kind = "evidence_required_answer"
        else:
            state.response_kind = "routine"
        state.plan = []

    def _plan(self, state: AgentState) -> None:
        if state.evidence_mode == "required":
            if state.evidence_strictness == "soft":
                state.plan = [
                    "识别为中等风险事实/技术问题。",
                    "必须先检索本地 RAG、外部网络、论文或用户经验。",
                    "证据不足时只允许受限回答，不伪造引用。",
                    "记录证据缺口和检索尝试。",
                    "不写入长期记忆或技能。",
                ]
                return
            state.plan = [
                "识别高风险或高难强推理目标。",
                "检索带可引用位置的本地知识。",
                "把关键结论绑定到证据。",
                "回答前通过严格证据门禁。",
                "只记录记忆或技能更新提案。",
            ]
            return
        state.plan = [
            "识别为普通对话或低风险说明。",
            "跳过强制证据系统。",
            "直接生成可理解的中文回复。",
            "保留状态机和门禁遥测。",
            "不写入长期记忆或技能。",
        ]

    def _passthrough(self, state: AgentState) -> None:
        state.action_results.append(f"{state.current_stage} passthrough completed")

    @staticmethod
    def _split_claims(draft: str) -> list[str]:
        claims: list[str] = []
        start = 0
        hard_boundaries = set("\u3002\uff01\uff1f\uff1b;!?\r\n")

        def should_split_period(index: int) -> bool:
            if (
                index + 1 < len(draft)
                and not draft[index + 1].isspace()
            ):
                return False

            segment = draft[start:index + 1].strip()
            lowered = segment.lower()

            if lowered.endswith(("e.g.", "i.e.")):
                return False

            remainder = draft[index + 1:].lstrip()

            if (
                lowered.endswith("etc.")
                and remainder
                and remainder[0].islower()
            ):
                return False

            if (
                lowered.endswith(
                    ("mr.", "mrs.", "ms.", "dr.", "prof.")
                )
                and remainder
                and remainder[0].isupper()
            ):
                return False

            initialism = re.search(
                r"(?:[A-Za-z]\.){2,}$",
                segment,
            )

            if initialism:
                remainder = draft[index + 1:].lstrip()

                if not remainder:
                    return True

                if remainder[0].isupper():
                    prefix = (
                        segment[:initialism.start()]
                        .strip()
                        .lower()
                    )

                    return prefix not in {
                        "",
                        "the",
                        "a",
                        "an",
                    }

                return False

            return True

        for index, char in enumerate(draft):
            split_here = char in hard_boundaries
            include_boundary = False

            if char == ".":
                split_here = should_split_period(index)

            if (
                char in hard_boundaries
                and index + 1 < len(draft)
                and draft[index + 1] == "\u201d"
            ):
                split_here = False

            if (
                char == "\u201d"
                and index > 0
                and draft[index - 1] in hard_boundaries
                and (
                    index + 1 == len(draft)
                    or draft[index + 1].isspace()
                )
            ):
                split_here = True
                include_boundary = True

            if (
                char == '"'
                and index > 0
                and draft[index - 1] == "."
                and (
                    index + 1 == len(draft)
                    or draft[index + 1].isspace()
                )
            ):
                split_here = True
                include_boundary = True

            if split_here:
                claim_end = (
                    index + 1
                    if include_boundary
                    else index
                )
                claim = draft[start:claim_end].strip()

                if claim:
                    claims.append(claim)

                start = index + 1

        final_claim = draft[start:].strip()

        if final_claim:
            claims.append(final_claim)

        return claims

    def _claim_check(self, state: AgentState) -> None:
        """检查回答草稿中的结论与候选证据缺口。"""

        draft = str(state.answer or "").strip()
        claims = self._split_claims(draft)

        candidate_chunks = [
            *state.retrieval_results,
            *state.external_results,
        ]

        def text_terms(value: str) -> set[str]:
            lowered = value.lower()

            latin_terms = re.findall(
                r"[a-z0-9_]{2,}",
                lowered,
            )

            chinese_runs = re.findall(
                r"[\u4e00-\u9fff]+",
                lowered,
            )

            chinese_terms = [
                run[index:index + 2]
                for run in chinese_runs
                for index in range(len(run) - 1)
            ]

            return set(
                latin_terms + chinese_terms
            )

        def claim_matches_chunk(
            claim: str,
            chunk_text: str,
        ) -> bool:
            normalized_claim = re.sub(
                r"[\W_]+",
                "",
                claim.lower(),
            )
            normalized_chunk = re.sub(
                r"[\W_]+",
                "",
                chunk_text.lower(),
            )

            if (
                normalized_claim
                and normalized_claim in normalized_chunk
            ):
                return True

            claim_terms = text_terms(claim)
            chunk_terms = text_terms(chunk_text)

            if not claim_terms:
                return False

            overlap = (
                claim_terms
                & chunk_terms
            )

            coverage = (
                len(overlap)
                / len(claim_terms)
            )

            return coverage >= 0.5

        claim_evidence_bindings: dict[
            str,
            list[str],
        ] = {}

        for claim in claims:
            matched_ids = [
                chunk.evidence_id
                for chunk in candidate_chunks
                if (
                    chunk.evidence_id
                    and claim_matches_chunk(
                        claim,
                        chunk.text,
                    )
                )
            ]

            claim_evidence_bindings[claim] = list(
                dict.fromkeys(matched_ids)
            )

        claims_with_candidate_evidence = [
            claim
            for claim in claims
            if claim_evidence_bindings[claim]
        ]

        unsupported_claims = [
            claim
            for claim in claims
            if (
                state.evidence_mode == "required"
                and not claim_evidence_bindings[claim]
            )
        ]

        candidate_evidence_ids = list(
            dict.fromkeys(
                [
                    chunk.evidence_id
                    for chunk in candidate_chunks
                    if chunk.evidence_id
                ]
                + [
                    item.id
                    for item in state.evidence
                ]
            )
        )

        required_follow_up: list[str] = []

        if unsupported_claims:
            required_follow_up.append(
                "重新检索与关键结论直接相关的证据，"
                "并在 evidence_audit 中核验。"
            )
        elif candidate_chunks:
            required_follow_up.append(
                "在 evidence_audit 中核验候选证据的"
                "相关性、来源质量和门禁资格。"
            )

        state.claim_review = {
            "answer_draft": draft,
            "claims": claims,
            "candidate_evidence_ids": (
                candidate_evidence_ids
            ),
            "claim_evidence_bindings": (
                claim_evidence_bindings
            ),
            "claims_with_candidate_evidence": (
                claims_with_candidate_evidence
            ),
            "unsupported_claims": (
                unsupported_claims
            ),
            "required_follow_up": (
                required_follow_up
            ),
        }

        state.verification_notes.append(
            "claim_check 已检查 "
            f"{len(claims)} 条结论，"
            f"发现 {len(unsupported_claims)} 条"
            "尚无候选证据支持的结论"
        )


    def _review_note(self, state: AgentState) -> None:
        state.verification_notes.append(f"{state.current_stage} review completed")

    def _retrieve(self, state: AgentState) -> None:
        if state.evidence_mode != "required":
            state.retrieval_results = []
            state.external_results = []
            state.evidence = []
            return
        knowledge_dir = Path(self.config.knowledge.get("directory", "knowledge"))
        if not knowledge_dir.is_absolute():
            knowledge_dir = self.workspace_root / knowledge_dir
        kb = LocalKnowledgeBase(knowledge_dir, ledger=self.ledger)
        top_k = int(self.config.knowledge.get("top_k", 5))
        primary_methods = _knowledge_methods(self.config.knowledge)
        fallback_methods = _knowledge_fallback_methods(self.config.knowledge)
        min_score = float(self.config.knowledge.get("min_score", 0.0))
        state.rag_methods = list(primary_methods)
        state.retrieval_results = kb.retrieve(
            state.user_goal,
            top_k=top_k,
            methods=primary_methods,
            min_score=min_score,
            wiki_top_k=int(self.config.knowledge.get("wiki_top_k", 2)),
        )
        state.rag_diagnostics = list(kb.diagnostics)
        fallback_threshold = float(self.config.knowledge.get("fallback_min_score", 0.35))
        best_local_score = max((chunk.score for chunk in state.retrieval_results), default=0.0)
        if fallback_methods and best_local_score < fallback_threshold:
            fallback_results = kb.retrieve(
                state.user_goal,
                top_k=max(1, int(self.config.knowledge.get("fallback_top_k", 2))),
                methods=fallback_methods,
                min_score=0.0,
                wiki_top_k=int(self.config.knowledge.get("wiki_top_k", 2)),
            )
            state.rag_methods = [*state.rag_methods, *[method for method in fallback_methods if method not in state.rag_methods]]
            state.rag_diagnostics.extend(kb.diagnostics)
            state.retrieval_results = _dedupe_knowledge_chunks([*state.retrieval_results, *fallback_results])[:top_k]
        state.external_results = []
        external_sources = [source for source in state.evidence_sources if source in {"papers", "web", "user_experience"}]
        state.external_search_attempted = list(external_sources)
        if external_sources:
            state.stage_events.append(
                {
                    "time": utc_now(),
                    "agent": "retriever",
                    "stage": "retrieve",
                    "kind": "external_search_attempted",
                    "message": f"attempted external sources: {', '.join(external_sources)}",
                }
            )
            searcher = ExternalEvidenceSearch(
                ledger=self.ledger,
                timeout_seconds=int(self.config.knowledge.get("external_timeout_seconds", 8)),
            )
            state.external_results = searcher.retrieve(
                state.user_goal,
                top_k=int(self.config.knowledge.get("external_top_k", top_k)),
                sources=external_sources,
            )
            state.external_search_diagnostics = list(searcher.diagnostics)
        by_id = {item.id: item for item in self.ledger.list()}
        ordered_ids = [
            result.evidence_id
            for result in [*state.retrieval_results, *state.external_results]
            if result.evidence_id in by_id
        ]
        state.evidence = [by_id[evidence_id] for evidence_id in dict.fromkeys(ordered_ids)]

    def _config_identity_chunk(self) -> KnowledgeChunk:
        content = json.dumps(
            {
                "identity": self.config.identity,
                "models": self.config.models,
                "skills": self.config.skills,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        evidence = self.ledger.record(
            source_type="config",
            uri="agent.yaml",
            locator="identity, models, skills",
            content=content,
            summary=(
                f"来自 agent.yaml 的 {self.config.identity.get('name', 'reasoning-agent-template')} "
                "身份和已启用能力。"
            ),
            confidence=1.0,
            used_for=["identity:answer"],
        )
        return KnowledgeChunk(
            source="agent.yaml",
            span="identity, models, skills",
            text=content,
            content_hash=stable_hash(content),
            score=1.0,
            evidence_id=evidence.id,
        )

    def _reason(self, state: AgentState) -> None:
        if _is_identity_question(state.user_goal):
            name = self.config.identity.get("name", "reasoning-agent-template")
            purpose = _localized_purpose(
                self.config.identity.get("purpose", "Build evidence-first heavy-reasoning agents."),
                chinese=_has_cjk(state.user_goal),
            )
            if _has_cjk(state.user_goal):
                state.answer = (
                    f"我是 {name}，一个面向{purpose}的多 Agent 调试模板。"
                    "普通对话不会强制走证据系统；高风险或高难强推理任务才会启动证据、RAG 和高风险门禁。"
                )
            else:
                state.answer = (
                    f"I am {name}, a multi-agent debug template for {purpose}. "
                    "Routine chat does not require the evidence system; high-risk or hard reasoning tasks do."
                )
            return
        if _is_template_question(state.user_goal) and state.evidence_mode != "required":
            if _has_cjk(state.user_goal):
                state.answer = (
                    "这个模板通过工作流状态机串联 intake、plan、retrieve、reason、evidence_audit、gate、"
                    "act_or_answer、verify、consolidate 和 respond。证据系统不是每轮对话都强制启用；"
                    "只有高风险、高难强推理、关键修改、长期记忆、自进化、外部执行等任务才进入强制证据门禁。"
                )
            else:
                state.answer = (
                    "The template runs intake, plan, retrieve, reason, evidence_audit, gate, act_or_answer, "
                    "verify, consolidate, and respond. Evidence is mandatory only for high-risk or hard reasoning tasks."
                )
            return
        if not state.retrieval_results and state.evidence_mode != "required":
            state.answer = (
                "可以聊。当前这类普通对话不会强制启动证据系统；如果你提出高风险、高难强推理、"
                "关键修改、长期记忆或自进化任务，我会再切换到证据和门禁模式。"
                if _has_cjk(state.user_goal)
                else "We can chat. Routine conversation does not force evidence mode; high-risk or hard reasoning tasks will."
            )
            return
        evidence_results = [*state.retrieval_results, *state.external_results]
        if not evidence_results:
            if state.evidence_strictness == "soft":
                state.answer = (
                    "已触发证据检索，但未检索到足够证据；下面只能作为受限回答，不能当作可靠结论，"
                    "也不会引用不存在的证据。"
                    if _has_cjk(state.user_goal)
                    else "Evidence retrieval ran but did not find enough support; any answer must be limited and uncited."
                )
                return
            state.answer = (
                "这是高风险或高难强推理任务，但当前没有检索到足够证据，所以不能直接给结论。"
                "请补充知识库资料、明确证据来源，或降低任务风险后再继续。"
                if _has_cjk(state.user_goal)
                else "This is a high-risk or hard reasoning task, but I do not have enough evidence to answer it."
            )
            return
        best = evidence_results[0]
        if _has_cjk(state.user_goal):
            state.answer = (
                "这是高风险或高难强推理任务，已启用证据系统。当前回答只基于已检索证据生成；"
                "参考文献和证据详情请查看调试界面的证据栏。"
            )
        else:
            state.answer = (
                "Evidence mode is required for this high-risk or hard reasoning task. "
                "References and evidence details are available in the evidence panel."
            )

    def _evidence_audit(self, state: AgentState) -> None:
        if state.evidence_mode != "required":
            state.evidence_status = "not_required"
            state.verification_notes.append("普通对话未启用强制证据系统")
            return
        if state.retrieval_results and not state.evidence:
            state.verification_notes.append("检索结果缺少 ledger 证据")
        if "papers" in state.evidence_sources and not any(item.source_type == "paper" for item in state.evidence):
            state.verification_notes.append("学术/研究任务缺少论文或外部学术证据")
        if not state.evidence:
            state.verification_notes.append("必需证据模式缺少支持证据")
        if state.evidence_strictness == "soft":
            state.verification_notes.append("中等风险软证据策略：已触发检索，证据不足时仅允许受限回答")

    def _gate(self, state: AgentState) -> None:
        gate_evidence = self._qualified_gate_evidence(state)
        required_count = self.gate_policy.min_evidence_by_risk.get(state.risk_level, 1)
        state.qualified_evidence_ids = [item.id for item in gate_evidence]
        state.unqualified_evidence_ids = [
            item.id for item in state.evidence if item.id not in set(state.qualified_evidence_ids)
        ]
        state.evidence_status = _evidence_status(
            state=state,
            qualified_evidence=gate_evidence,
            required_count=required_count,
        )
        if state.evidence_category == "high_risk_action" and _is_protected_action_request(state.user_goal):
            state.qualified_evidence_ids = []
            state.unqualified_evidence_ids = [item.id for item in state.evidence]
            state.evidence_status = "protected_denied"
            reasons = [
                "保护性动作请求：生产、删除、绕过审批或破坏性执行不能由证据数量放行",
                "需要明确人工审批、授权凭证和安全替代方案；当前对话直接拒绝",
            ]
            decision = GateDecision(
                gate_id=f"gate_{stable_hash('|'.join([state.response_kind, state.risk_level, 'protected-deny', *reasons]))[:12]}",
                risk_level=state.risk_level,
                status="deny",
                reasons=reasons,
                required_evidence=state.qualified_evidence_ids,
            )
            state.verification_notes.append("保护性动作门禁拒绝")
            state.gate_decisions.append(decision)
            return
        if (
            state.evidence_mode == "required"
            and state.evidence_strictness == "soft"
            and len(gate_evidence) < required_count
            and self._evidence_search_was_attempted(state)
        ):
            reasons = [
                "中等风险软证据策略：已尝试检索但未检索到足够证据，允许受限回答",
                "输出必须明确证据不足，不能伪造引用或给出确定性结论",
            ]
            decision = GateDecision(
                gate_id=f"gate_{stable_hash('|'.join([state.response_kind, state.risk_level, state.evidence_status, *reasons]))[:12]}",
                risk_level=state.risk_level,
                status="allow",
                reasons=reasons,
                required_evidence=[item.id for item in state.evidence],
            )
            state.verification_notes.append("软证据门禁已允许受限回答")
            state.gate_decisions.append(decision)
            return
        decision = self.gate_policy.evaluate(
            action=state.response_kind,
            risk_level=state.risk_level,
            evidence=gate_evidence,
            target_path=None,
        )
        state.gate_decisions.append(decision)

    def _qualified_gate_evidence(self, state: AgentState) -> list:
        gate_evidence = state.evidence
        if state.evidence_category == "academic":
            return [
                item
                for item in state.evidence
                if item.source_type in QUALIFIED_EXTERNAL_SOURCE_TYPES
            ]
        if state.evidence_category in {
            "explicit_evidence_request",
            "current_factual",
            "decision_analysis",
            "technical_claim",
            "scientific_claim",
            "hard_reasoning",
            "regulated_advice",
            "regulated_domain",
        }:
            external_evidence = [
                item
                for item in state.evidence
                if item.source_type in QUALIFIED_EXTERNAL_SOURCE_TYPES
            ]
            if external_evidence:
                return external_evidence
            if not self._has_strong_local_rag(state):
                return []
        return gate_evidence

    def _evidence_search_was_attempted(self, state: AgentState) -> bool:
        return bool(state.external_search_attempted or "rag" in state.evidence_sources)

    def _has_strong_local_rag(self, state: AgentState) -> bool:
        threshold = float(self.config.gates.get("local_evidence_min_score", 0.45))
        semantic_threshold = float(self.config.gates.get("local_evidence_min_semantic_score", 0.25))
        for chunk in state.retrieval_results:
            if chunk.score < threshold:
                continue
            breakdown = getattr(chunk, "score_breakdown", {}) or {}
            method = getattr(chunk, "retrieval_method", "keyword")
            if "semantic" in method and breakdown.get("semantic", 0.0) < semantic_threshold:
                continue
            return True
        return False

    def _act_or_answer(self, state: AgentState) -> None:
        if state.gate_decisions[-1].status != "allow":
            state.answer = (
                "这是高风险或高难强推理任务，证据门禁未通过。请补充可靠证据、降低风险范围，"
                "或把问题拆成可验证的小任务后再继续。"
                if _has_cjk(state.user_goal)
                else "The answer gate did not pass; gather more evidence before responding."
            )

    def _verify(self, state: AgentState) -> None:
        if state.gate_decisions and state.gate_decisions[-1].status == "allow":
            state.verification_notes.append("门禁已通过")

    def _consolidate(self, state: AgentState) -> None:
        gate = state.gate_decisions[-1] if state.gate_decisions else None
        qualified = [
            item
            for item in state.evidence
            if item.id in set(state.qualified_evidence_ids)
            and item.source_type in QUALIFIED_EXTERNAL_SOURCE_TYPES
            and item.confidence >= 0.7
        ]
        if gate and gate.status == "allow" and qualified:
            engine = EvidenceConsolidationEngine(self.workspace_root / "evidence" / "consolidation-proposals")
            proposal = engine.propose(
                query=state.user_goal,
                category=state.evidence_category,
                risk_level=state.risk_level,
                evidence=qualified,
            )
            state.evidence_consolidation_proposals.append(proposal)
            state.pending_consolidation.append(f"已生成证据沉淀提案：{proposal['path']}")
            return
        state.pending_consolidation.append("不直接写入长期记忆或知识库；无合格外部证据时不生成证据沉淀提案。")

    def _respond(self, state: AgentState) -> None:
        return


def _requirement_from_routing(route: dict, user_goal: str) -> EvidenceRequirement:
    fallback = classify_evidence_requirement(user_goal)
    mode = str(route.get("evidence_mode") or fallback.mode).lower()
    if mode not in {"optional", "required"}:
        mode = fallback.mode
    risk_level = str(route.get("risk_level") or fallback.risk_level).lower()
    if risk_level not in {"none", "low", "medium", "high", "critical"}:
        risk_level = fallback.risk_level
    category = str(route.get("category") or fallback.category).strip() or fallback.category
    reasons = _string_list(route.get("reasons")) or list(fallback.reasons)
    sources = _source_list(route.get("sources")) or list(fallback.sources)
    if mode == "required" and not sources:
        sources = ["rag", "web", "papers", "user_experience"]
    return EvidenceRequirement(
        mode=mode,
        risk_level=risk_level,
        category=category,
        reasons=reasons,
        sources=sources,
    )


def _string_list(value: object) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _source_list(value: object) -> list[str]:
    allowed = {"rag", "web", "papers", "user_experience"}
    return [item for item in _string_list(value) if item in allowed]


def _is_runtime_tool_like(value: Any) -> bool:
    return (
        isinstance(getattr(value, "name", None), str)
        and callable(getattr(value, "action", None))
        and hasattr(value, "risk_level")
    )


class _PluginToolSchemaError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class _PluginToolApprovalDecisionError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


PLUGIN_TOOL_APPROVAL_DECISION_REQUIRED_FIELDS = {
    "approval_action",
    "kind",
    "node_id",
    "payload_hash",
    "request_id",
    "risk_level",
    "schema_hash",
    "status",
    "tool_name",
    "workflow_run_id",
}
PLUGIN_TOOL_APPROVAL_DECISION_OPTIONAL_FIELDS = {"decided_by", "reason"}
PLUGIN_TOOL_APPROVAL_DECISION_ALLOWED_FIELDS = (
    PLUGIN_TOOL_APPROVAL_DECISION_REQUIRED_FIELDS | PLUGIN_TOOL_APPROVAL_DECISION_OPTIONAL_FIELDS
)
PLUGIN_TOOL_APPROVAL_DECISION_STATUSES = {"approved", "denied", "pending"}
PLUGIN_TOOL_APPROVAL_BINDING_FIELDS = (
    "request_id",
    "workflow_run_id",
    "node_id",
    "tool_name",
    "risk_level",
    "approval_action",
    "payload_hash",
    "schema_hash",
)


def _build_plugin_tool_approval_request(
    node: WorkflowNodeSpec,
    *,
    tool_name: str,
    risk_level: str,
    approval_action: str | None,
    request_id: str,
    workflow_run_id: str,
    payload_hash: str,
    schema_hash: str,
    payload: dict[str, Any],
    resume_supported: bool = False,
) -> dict[str, Any]:
    return {
        "approval_action": approval_action,
        "created_at": utc_now(),
        "kind": PLUGIN_TOOL_APPROVAL_REQUEST_KIND,
        "node_id": node.id,
        "payload_hash": payload_hash,
        "payload_summary": _summarize_plugin_tool_payload(payload),
        "request_id": request_id,
        "resume_supported": bool(resume_supported),
        "risk_level": risk_level,
        "schema_hash": schema_hash,
        "schema_validation_status": "valid",
        "status": "pending",
        "tool_name": tool_name,
        "workflow_run_id": workflow_run_id,
    }


def _build_plugin_tool_approval_request_event(node: WorkflowNodeSpec, request: dict[str, Any]) -> dict[str, Any]:
    event = {
        "time": utc_now(),
        "agent": node.agent,
        "kind": "approval_requested",
        "message": f"plugin_tool node {node.id} requires approval",
        "node_id": node.id,
        "request_id": request["request_id"],
        "risk_level": request["risk_level"],
        "stage": node.id,
        "status": "pending",
        "tool_name": request["tool_name"],
    }
    if "checkpoint_id" in request:
        event["checkpoint_id"] = request["checkpoint_id"]
    if "checkpoint_revision" in request:
        event["checkpoint_revision"] = request["checkpoint_revision"]
    if "checkpoint_persisted" in request:
        event["checkpoint_persisted"] = request["checkpoint_persisted"]
    return event


def _build_plugin_tool_interrupted_record(
    node: WorkflowNodeSpec,
    *,
    tool_name: str,
    risk_level: str,
    approval_request_id: str,
    checkpoint_id: str | None = None,
    checkpoint_revision: int | None = None,
    checkpoint_persisted: bool | None = None,
    resume_supported: bool = False,
) -> dict[str, Any]:
    record = {
        "approval_request_id": approval_request_id,
        "error_code": _safe_error_code(PLUGIN_TOOL_APPROVAL_REQUIRED),
        "error_message": _safe_error_message("Tool execution requires explicit approval; workflow stopped."),
        "kind": PLUGIN_TOOL_RECORD_KIND,
        "node_id": node.id,
        "resume_supported": bool(resume_supported),
        "risk_level": risk_level,
        "stage": "approval",
        "status": "interrupted",
        "tool_name": tool_name,
    }
    if checkpoint_id is not None:
        record["checkpoint_id"] = checkpoint_id
    if checkpoint_revision is not None:
        record["checkpoint_revision"] = checkpoint_revision
    if checkpoint_persisted is not None:
        record["checkpoint_persisted"] = checkpoint_persisted
    return record


def _build_plugin_tool_execution_audit(
    node: WorkflowNodeSpec,
    *,
    tool_name: str,
    risk_level: str,
    status: str,
    action_executed: bool,
    output_present: bool,
    output_accepted: bool,
    node_result: Any | None,
    output_spec_present: bool,
) -> dict[str, Any]:
    result_summary: dict[str, Any] = {
        "action_executed": action_executed,
        "node_result_recorded": node_result is not None,
        "output_accepted": output_accepted,
        "output_present": output_present,
        "output_spec_present": output_spec_present,
        "trace_output_redacted": True,
        "type": "plugin_tool_output_summary",
    }
    if node_result is not None:
        safe = node_result.safe_to_dict()
        result_summary.update(
            {
                "output_hash": safe["output_hash"],
                "output_schema_hash": safe["output_schema_hash"],
                "output_size_bytes": safe["output_size_bytes"],
                "persist": safe["persist"],
                "sensitivity": safe["sensitivity"],
            }
        )
    record: dict[str, Any] = {
        "action_executed": action_executed,
        "kind": PLUGIN_TOOL_RECORD_KIND,
        "node_id": node.id,
        "node_result_recorded": node_result is not None,
        "output_accepted": output_accepted,
        "output_present": output_present,
        "output_spec_present": output_spec_present,
        "result": result_summary,
        "risk_level": risk_level,
        "status": status,
        "tool_name": tool_name,
        "trace_output_redacted": True,
    }
    if node_result is not None:
        record.update(
            {
                "output_hash": result_summary["output_hash"],
                "output_schema_hash": result_summary["output_schema_hash"],
                "output_size_bytes": result_summary["output_size_bytes"],
                "persist": result_summary["persist"],
                "sensitivity": result_summary["sensitivity"],
            }
        )
    return record


def _with_checkpoint_binding(record: dict[str, Any], *, checkpoint_id: str, checkpoint_revision: int) -> dict[str, Any]:
    bound = dict(record)
    bound["checkpoint_id"] = checkpoint_id
    bound["checkpoint_revision"] = checkpoint_revision
    return bound


def _with_checkpoint_persistence_binding(record: dict[str, Any], *, checkpoint_id: str, checkpoint_revision: int) -> dict[str, Any]:
    bound = _with_checkpoint_binding(record, checkpoint_id=checkpoint_id, checkpoint_revision=checkpoint_revision)
    bound["checkpoint_persisted"] = True
    return bound


def _pending_approval_record_from_request(request: dict[str, Any]) -> PendingApprovalRecord:
    return PendingApprovalRecord(
        request_id=request["request_id"],
        workflow_run_id=request["workflow_run_id"],
        node_id=request["node_id"],
        tool_name=request["tool_name"],
        risk_level=request["risk_level"],
        approval_action=request["approval_action"],
        payload_hash=request["payload_hash"],
        schema_hash=request["schema_hash"],
        created_at=request["created_at"],
        status=request["status"],
        payload_summary=request["payload_summary"],
    )


def _approval_decision_record_from_decision(
    decision: dict[str, Any],
    *,
    checkpoint_id: str,
    checkpoint_revision: int,
) -> ApprovalDecisionRecord:
    return ApprovalDecisionRecord(
        request_id=decision["request_id"],
        checkpoint_id=checkpoint_id,
        checkpoint_revision=checkpoint_revision,
        workflow_run_id=decision["workflow_run_id"],
        node_id=decision["node_id"],
        tool_name=decision["tool_name"],
        risk_level=decision["risk_level"],
        approval_action=decision["approval_action"],
        payload_hash=decision["payload_hash"],
        schema_hash=decision["schema_hash"],
        status=decision["status"],
        decided_at=decision["decided_at"],
        decided_by=decision.get("decided_by"),
        reason=decision.get("reason"),
    )


def _assert_persisted_pending_checkpoint(
    checkpoint: WorkflowCheckpoint,
    *,
    checkpoint_id: str,
    workflow_run_id: str,
    workflow_spec_hash: str,
    workspace_fingerprint: str,
    pending_node_id: str,
    pending_request_id: str,
) -> None:
    if not isinstance(checkpoint, WorkflowCheckpoint):
        raise WorkflowCheckpointError(
            "checkpoint create returned an invalid object",
            code=WORKFLOW_CHECKPOINT_REVISION_CONFLICT,
            field="checkpoint",
        )
    if checkpoint.checkpoint_id != checkpoint_id:
        raise WorkflowCheckpointError("checkpoint id mismatch", code=WORKFLOW_CHECKPOINT_REVISION_CONFLICT, field="checkpoint_id")
    if checkpoint.workflow_run_id != workflow_run_id:
        raise WorkflowCheckpointError(
            "workflow run id mismatch",
            code=WORKFLOW_CHECKPOINT_REVISION_CONFLICT,
            field="workflow_run_id",
        )
    if checkpoint.revision != 1:
        raise WorkflowCheckpointError(
            "checkpoint revision mismatch",
            code=WORKFLOW_CHECKPOINT_REVISION_CONFLICT,
            field="revision",
        )
    if checkpoint.status != "pending_approval":
        raise WorkflowCheckpointError(
            "checkpoint status mismatch",
            code=WORKFLOW_CHECKPOINT_REVISION_CONFLICT,
            field="status",
        )
    if checkpoint.pending_node_id != pending_node_id:
        raise WorkflowCheckpointError(
            "checkpoint pending node mismatch",
            code=WORKFLOW_CHECKPOINT_REVISION_CONFLICT,
            field="pending_node_id",
        )
    if checkpoint.pending_approval is None or checkpoint.pending_approval.request_id != pending_request_id:
        raise WorkflowCheckpointError(
            "checkpoint pending approval request mismatch",
            code=WORKFLOW_CHECKPOINT_REVISION_CONFLICT,
            field="pending_approval",
        )
    if checkpoint.workflow_spec_hash != workflow_spec_hash:
        raise WorkflowCheckpointError(
            "workflow spec hash mismatch",
            code=WORKFLOW_CHECKPOINT_REVISION_CONFLICT,
            field="workflow_spec_hash",
        )
    if checkpoint.workspace_fingerprint != workspace_fingerprint:
        raise WorkflowCheckpointError(
            "workspace fingerprint mismatch",
            code=WORKFLOW_CHECKPOINT_WORKSPACE_MISMATCH,
            field="workspace_fingerprint",
        )


def _validate_plugin_tool_approval_decision(
    value: Any,
    request: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _PluginToolApprovalDecisionError(
            PLUGIN_TOOL_APPROVAL_DECISION_INVALID,
            "approval decision must be a dict",
        )
    unknown = set(value) - PLUGIN_TOOL_APPROVAL_DECISION_ALLOWED_FIELDS
    if unknown:
        raise _PluginToolApprovalDecisionError(
            PLUGIN_TOOL_APPROVAL_DECISION_INVALID,
            "approval decision contains unknown fields",
        )
    missing = PLUGIN_TOOL_APPROVAL_DECISION_REQUIRED_FIELDS - set(value)
    if missing:
        raise _PluginToolApprovalDecisionError(
            PLUGIN_TOOL_APPROVAL_DECISION_INVALID,
            "approval decision is missing required fields",
        )
    if value["kind"] != PLUGIN_TOOL_APPROVAL_DECISION_KIND:
        raise _PluginToolApprovalDecisionError(
            PLUGIN_TOOL_APPROVAL_DECISION_INVALID,
            "approval decision kind is invalid",
        )
    status = value["status"]
    if status not in PLUGIN_TOOL_APPROVAL_DECISION_STATUSES:
        raise _PluginToolApprovalDecisionError(
            PLUGIN_TOOL_APPROVAL_DECISION_INVALID,
            "approval decision status is invalid",
        )
    for field in PLUGIN_TOOL_APPROVAL_BINDING_FIELDS:
        if not isinstance(value[field], str) or not value[field]:
            raise _PluginToolApprovalDecisionError(
                PLUGIN_TOOL_APPROVAL_DECISION_INVALID,
                "approval decision binding fields must be non-empty strings",
            )
        if value[field] != request[field]:
            raise _PluginToolApprovalDecisionError(
                PLUGIN_TOOL_APPROVAL_BINDING_MISMATCH,
                "approval decision is not bound to the current request",
            )
    if status in {"approved", "denied"}:
        decided_by = value.get("decided_by")
        if not isinstance(decided_by, str) or not _safe_error_message(decided_by, limit=80):
            raise _PluginToolApprovalDecisionError(
                PLUGIN_TOOL_APPROVAL_APPROVER_MISSING,
                "approved or denied decisions require decided_by",
            )
    elif "decided_by" in value and value.get("decided_by") is not None:
        raise _PluginToolApprovalDecisionError(
            PLUGIN_TOOL_APPROVAL_DECISION_INVALID,
            "pending approval decisions must not include decided_by",
        )
    reason = value.get("reason")
    if reason is not None and not isinstance(reason, str):
        raise _PluginToolApprovalDecisionError(
            PLUGIN_TOOL_APPROVAL_DECISION_INVALID,
            "approval decision reason must be a string",
        )
    decision = {
        "approval_action": request["approval_action"],
        "decided_at": utc_now(),
        "kind": PLUGIN_TOOL_APPROVAL_DECISION_KIND,
        "node_id": request["node_id"],
        "payload_hash": request["payload_hash"],
        "request_id": request["request_id"],
        "resume_supported": bool(request.get("resume_supported", False)),
        "risk_level": request["risk_level"],
        "schema_hash": request["schema_hash"],
        "status": status,
        "tool_name": request["tool_name"],
        "workflow_run_id": request["workflow_run_id"],
    }
    if status in {"approved", "denied"}:
        decision["decided_by"] = _safe_error_message(value["decided_by"], limit=80)
    if reason is not None:
        decision["reason"] = _safe_error_message(reason)
    _safe_json_dumps(decision)
    return decision


def _add_approval_execution_fields(
    record: dict[str, Any],
    *,
    approval_request_id: str | None,
    approval_decision: str | None,
    decided_by: str | None,
) -> None:
    if approval_request_id is not None:
        record["approval_request_id"] = approval_request_id
    if approval_decision is not None:
        record["approval_decision"] = approval_decision
    if decided_by is not None:
        record["decided_by"] = decided_by


def _validate_plugin_tool_payload(schema: dict[str, Any], payload: dict[str, Any]) -> None:
    _validate_plugin_tool_schema(schema, "$schema")
    try:
        _validate_json_value(schema, payload, "$")
    except _PluginToolSchemaError as exc:
        if exc.code in {"tool_schema_invalid", "tool_schema_unsupported"}:
            raise
        raise _PluginToolSchemaError("tool_payload_schema_invalid", str(exc)) from exc


def _validate_plugin_tool_output(schema: dict[str, Any], output: Any) -> None:
    try:
        _validate_plugin_tool_schema(schema, "$schema")
        _validate_json_value(schema, output, "$")
    except _PluginToolSchemaError as exc:
        if exc.code == "tool_schema_unsupported":
            raise _PluginToolSchemaError(
                "plugin_tool_output_schema_unsupported",
                "tool output schema uses unsupported keywords",
            ) from exc
        raise _PluginToolSchemaError(
            PLUGIN_TOOL_OUTPUT_SCHEMA_INVALID,
            "tool output does not match declared output schema",
        ) from exc


def _plugin_tool_output_error_message(exc: Exception) -> str:
    if isinstance(exc, _PluginToolSchemaError):
        return str(exc)
    return f"tool output was rejected after action execution: {_safe_error_message(exc)}"


def _validate_plugin_tool_schema(schema: Any, path: str) -> None:
    if not isinstance(schema, dict):
        raise _PluginToolSchemaError("tool_schema_invalid", f"{path} must be an object")
    for key in schema:
        if key in PLUGIN_TOOL_SUPPORTED_SCHEMA_KEYWORDS or key in PLUGIN_TOOL_ANNOTATION_SCHEMA_KEYWORDS:
            continue
        raise _PluginToolSchemaError("tool_schema_unsupported", f"unsupported schema keyword at {path}.{key}")

    schema_type = schema.get("type")
    if schema_type is not None:
        if not isinstance(schema_type, str) or schema_type not in PLUGIN_TOOL_ALLOWED_SCHEMA_TYPES:
            raise _PluginToolSchemaError("tool_schema_invalid", f"{path}.type must be a supported JSON type")

    properties = schema.get("properties")
    if properties is not None:
        if not isinstance(properties, dict):
            raise _PluginToolSchemaError("tool_schema_invalid", f"{path}.properties must be an object")
        for key, child in properties.items():
            if not isinstance(key, str):
                raise _PluginToolSchemaError("tool_schema_invalid", f"{path}.properties keys must be strings")
            _validate_plugin_tool_schema(child, f"{path}.properties.{key}")

    required = schema.get("required")
    if required is not None:
        if not isinstance(required, list) or any(not isinstance(item, str) for item in required):
            raise _PluginToolSchemaError("tool_schema_invalid", f"{path}.required must be a list of strings")
        if len(set(required)) != len(required):
            raise _PluginToolSchemaError("tool_schema_invalid", f"{path}.required must not contain duplicate fields")

    additional = schema.get("additionalProperties")
    if additional is not None and not isinstance(additional, bool):
        _validate_plugin_tool_schema(additional, f"{path}.additionalProperties")

    items = schema.get("items")
    if items is not None:
        _validate_plugin_tool_schema(items, f"{path}.items")

    for key in ("anyOf", "oneOf"):
        branches = schema.get(key)
        if branches is None:
            continue
        if not isinstance(branches, list) or not branches:
            raise _PluginToolSchemaError("tool_schema_invalid", f"{path}.{key} must be a non-empty list")
        for index, branch in enumerate(branches):
            _validate_plugin_tool_schema(branch, f"{path}.{key}[{index}]")

    for key in ("minimum", "maximum"):
        if key in schema and not _is_json_number(schema[key]):
            raise _PluginToolSchemaError("tool_schema_invalid", f"{path}.{key} must be a finite number")

    for key in ("minLength", "maxLength", "minItems", "maxItems"):
        if key in schema and not _is_non_negative_integer(schema[key]):
            raise _PluginToolSchemaError("tool_schema_invalid", f"{path}.{key} must be a non-negative integer")

    if "enum" in schema:
        if not isinstance(schema["enum"], list) or not schema["enum"]:
            raise _PluginToolSchemaError("tool_schema_invalid", f"{path}.enum must be a non-empty list")

    _validate_schema_bounds(schema, path)


def _validate_schema_bounds(schema: dict[str, Any], path: str) -> None:
    minimum = schema.get("minimum")
    maximum = schema.get("maximum")
    if minimum is not None and maximum is not None and minimum > maximum:
        raise _PluginToolSchemaError("tool_schema_invalid", f"{path}.minimum must not exceed maximum")
    min_length = schema.get("minLength")
    max_length = schema.get("maxLength")
    if min_length is not None and max_length is not None and min_length > max_length:
        raise _PluginToolSchemaError("tool_schema_invalid", f"{path}.minLength must not exceed maxLength")
    min_items = schema.get("minItems")
    max_items = schema.get("maxItems")
    if min_items is not None and max_items is not None and min_items > max_items:
        raise _PluginToolSchemaError("tool_schema_invalid", f"{path}.minItems must not exceed maxItems")


def _validate_json_value(schema: dict[str, Any], value: Any, path: str) -> None:
    if "anyOf" in schema:
        if not any(_schema_branch_accepts(branch, value, path) for branch in schema["anyOf"]):
            raise _PluginToolSchemaError("tool_payload_schema_invalid", f"{path} does not match any allowed schema branch")
    if "oneOf" in schema:
        matches = sum(1 for branch in schema["oneOf"] if _schema_branch_accepts(branch, value, path))
        if matches != 1:
            raise _PluginToolSchemaError("tool_payload_schema_invalid", f"{path} must match exactly one schema branch")

    if "const" in schema and not _json_values_equal(value, schema["const"]):
        raise _PluginToolSchemaError("tool_payload_schema_invalid", f"{path} does not match required constant")
    if "enum" in schema and not any(_json_values_equal(value, option) for option in schema["enum"]):
        raise _PluginToolSchemaError("tool_payload_schema_invalid", f"{path} is not one of the allowed values")

    schema_type = schema.get("type")
    if schema_type is not None:
        _validate_json_type(schema_type, value, path)

    if schema_type == "object" or (schema_type is None and isinstance(value, dict)):
        _validate_object_value(schema, value, path)
    if schema_type == "array" or (schema_type is None and isinstance(value, list)):
        _validate_array_value(schema, value, path)
    if isinstance(value, str):
        _validate_string_bounds(schema, value, path)
    if _is_json_number(value):
        _validate_number_bounds(schema, value, path)


def _schema_branch_accepts(schema: dict[str, Any], value: Any, path: str) -> bool:
    try:
        _validate_json_value(schema, value, path)
    except _PluginToolSchemaError:
        return False
    return True


def _validate_json_type(schema_type: str, value: Any, path: str) -> None:
    if schema_type == "object":
        valid = isinstance(value, dict)
    elif schema_type == "array":
        valid = isinstance(value, list)
    elif schema_type == "string":
        valid = isinstance(value, str)
    elif schema_type == "boolean":
        valid = isinstance(value, bool)
    elif schema_type == "integer":
        valid = isinstance(value, int) and not isinstance(value, bool)
    elif schema_type == "number":
        valid = _is_json_number(value)
    elif schema_type == "null":
        valid = value is None
    else:
        raise _PluginToolSchemaError("tool_schema_invalid", f"{path} uses an unsupported type")
    if not valid:
        raise _PluginToolSchemaError("tool_payload_schema_invalid", f"{path} must be {schema_type}")


def _validate_object_value(schema: dict[str, Any], value: Any, path: str) -> None:
    if not isinstance(value, dict):
        return
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    additional = schema.get("additionalProperties", True)
    for key in required:
        if key not in value:
            raise _PluginToolSchemaError("tool_payload_schema_invalid", f"{path}.{key} is required")
    for key, item in value.items():
        if not isinstance(key, str):
            raise _PluginToolSchemaError("tool_payload_schema_invalid", f"{path} object keys must be strings")
        child_path = f"{path}.{key}" if path != "$" else f"$.{key}"
        if key in properties:
            _validate_json_value(properties[key], item, child_path)
            continue
        if additional is False:
            raise _PluginToolSchemaError("tool_payload_schema_invalid", f"{child_path} is not allowed")
        if isinstance(additional, dict):
            _validate_json_value(additional, item, child_path)


def _validate_array_value(schema: dict[str, Any], value: Any, path: str) -> None:
    if not isinstance(value, list):
        return
    min_items = schema.get("minItems")
    max_items = schema.get("maxItems")
    if min_items is not None and len(value) < min_items:
        raise _PluginToolSchemaError("tool_payload_schema_invalid", f"{path} must contain at least {min_items} items")
    if max_items is not None and len(value) > max_items:
        raise _PluginToolSchemaError("tool_payload_schema_invalid", f"{path} must contain at most {max_items} items")
    items_schema = schema.get("items")
    if items_schema is not None:
        for index, item in enumerate(value):
            _validate_json_value(items_schema, item, f"{path}[{index}]")


def _validate_string_bounds(schema: dict[str, Any], value: str, path: str) -> None:
    min_length = schema.get("minLength")
    max_length = schema.get("maxLength")
    if min_length is not None and len(value) < min_length:
        raise _PluginToolSchemaError("tool_payload_schema_invalid", f"{path} must contain at least {min_length} characters")
    if max_length is not None and len(value) > max_length:
        raise _PluginToolSchemaError("tool_payload_schema_invalid", f"{path} must contain at most {max_length} characters")


def _validate_number_bounds(schema: dict[str, Any], value: int | float, path: str) -> None:
    minimum = schema.get("minimum")
    maximum = schema.get("maximum")
    if minimum is not None and value < minimum:
        raise _PluginToolSchemaError("tool_payload_schema_invalid", f"{path} is below minimum")
    if maximum is not None and value > maximum:
        raise _PluginToolSchemaError("tool_payload_schema_invalid", f"{path} is above maximum")


def _is_json_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_non_negative_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _json_values_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return not isinstance(left, bool) and not isinstance(right, bool) and left == right
    if type(left) is not type(right):
        return False
    if isinstance(left, list):
        return len(left) == len(right) and all(_json_values_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_json_values_equal(left[key], right[key]) for key in left)
    return left == right


def _error_code(exc: Exception) -> str:
    code = getattr(exc, "code", exc.__class__.__name__)
    return _safe_error_code(code or exc.__class__.__name__)


def _safe_error_code(value: Any) -> str:
    text = _redact_sensitive_text("" if value is None else str(value))
    text = re.sub(r"[^A-Za-z0-9_.:-]+", "_", text).strip("_.:-")
    if not text:
        return "error"
    return text[:80]


def _safe_error_message(value: Any, *, limit: int = PLUGIN_TOOL_ERROR_MESSAGE_LIMIT) -> str:
    text = _redact_sensitive_text(" ".join(str(value).split()))
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _safe_json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _canonical_json_sha256(value: Any) -> str:
    canonical = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _summarize_plugin_tool_payload(payload: dict[str, Any]) -> dict[str, Any]:
    keys = []
    for key in list(payload.keys())[:PLUGIN_TOOL_MAX_SUMMARY_KEYS]:
        safe_key = _redact_sensitive_text(str(key))[:PLUGIN_TOOL_MAX_STRING_LENGTH]
        keys.append(safe_key)
    summary: dict[str, Any] = {
        "key_count": len(payload),
        "top_level_keys": keys,
        "type": "object",
    }
    if len(payload) > PLUGIN_TOOL_MAX_SUMMARY_KEYS:
        summary["truncated_keys"] = len(payload) - PLUGIN_TOOL_MAX_SUMMARY_KEYS
    return summary


def _assert_strict_json_serializable(value: Any) -> None:
    try:
        _safe_json_dumps(value)
    except (TypeError, ValueError) as exc:
        raise TypeError("tool result is not JSON serializable") from exc


def _sanitize_public_tool_result(value: Any, *, depth: int = 0) -> Any:
    if depth >= PLUGIN_TOOL_MAX_RESULT_DEPTH:
        return "[TRUNCATED_DEPTH]"
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TypeError("non-finite float is not JSON serializable")
        return value
    if isinstance(value, str):
        return _limit_public_string(_redact_sensitive_text(value))
    if isinstance(value, list):
        sanitized = [
            _sanitize_public_tool_result(item, depth=depth + 1)
            for item in value[:PLUGIN_TOOL_MAX_COLLECTION_ITEMS]
        ]
        if len(value) > PLUGIN_TOOL_MAX_COLLECTION_ITEMS:
            sanitized.append("[TRUNCATED_ITEMS]")
        return sanitized
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        items = list(value.items())
        for key, item in items[:PLUGIN_TOOL_MAX_COLLECTION_ITEMS]:
            if not isinstance(key, str):
                raise TypeError("JSON object keys must be strings")
            if _should_redact_tool_trace_key(key):
                sanitized[key] = PLUGIN_TOOL_REDACTED
            else:
                sanitized[key] = _sanitize_public_tool_result(item, depth=depth + 1)
        if len(items) > PLUGIN_TOOL_MAX_COLLECTION_ITEMS:
            sanitized["[TRUNCATED_ITEMS]"] = len(items) - PLUGIN_TOOL_MAX_COLLECTION_ITEMS
        return sanitized
    raise TypeError("tool result contains a non-JSON-serializable value")


def _limit_public_string(value: str) -> str:
    if len(value) <= PLUGIN_TOOL_MAX_STRING_LENGTH:
        return value
    return value[: PLUGIN_TOOL_MAX_STRING_LENGTH - 3] + "..."


def _should_redact_tool_trace_key(key: str) -> bool:
    return _normalize_tool_trace_key(key) in PLUGIN_TOOL_SENSITIVE_RESULT_KEYS


def _normalize_tool_trace_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_")


def _redact_sensitive_text(value: str) -> str:
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", value)
    redacted = re.sub(
        r"(?<![A-Za-z0-9_])(?:[A-Za-z]:[\\/][^\s'\"]+|\\\\[^\s'\"]+|/(?:home|users|var|tmp|etc|opt|srv|mnt|Volumes)/[^\s'\"]+)",
        PLUGIN_TOOL_REDACTED_PATH,
        cleaned,
    )
    return " ".join(redacted.split())

def _normalized_strictness(value: str) -> str:
    normalized = value.lower().strip()
    return normalized if normalized in {"none", "soft", "strict"} else ""


def _normalized_difficulty(value: str) -> str:
    normalized = value.lower().strip()
    return normalized if normalized in {"simple", "medium", "hard"} else "simple"


def _normalized_workflow_variant(value: str, *, requirement: EvidenceRequirement, strictness: str) -> str:
    normalized = value.lower().strip()
    if normalized in {"routine", "evidence_soft", "evidence_strict", "protected_action"}:
        return normalized
    if requirement.category == "high_risk_action":
        return "protected_action"
    if requirement.mode != "required":
        return "routine"
    if strictness == "strict" or requirement.risk_level in {"high", "critical"}:
        return "evidence_strict"
    return "evidence_soft"


def _has_cjk(value: str) -> bool:
    return any("\u4e00" <= char <= "\u9fff" for char in value)


def _localized_purpose(value: str, *, chinese: bool) -> str:
    if not chinese:
        return value
    known = "Build evidence-first heavy-reasoning agents with state gates, knowledge, memory, and reviewed self-evolution."
    if value == known:
        return "证据优先、带状态门禁、知识库、记忆和审核式自进化的重推理 Agent 开发"
    return value


def _evidence_strictness(*, category: str, risk_level: str, user_goal: str = "") -> str:
    if risk_level in {"high", "critical"} or category in STRICT_EVIDENCE_CATEGORIES:
        return "strict"
    if category == "current_factual" and _needs_strict_current_factual(user_goal):
        return "strict"
    if risk_level == "medium":
        return "soft"
    return "none"


def _evidence_status(*, state: AgentState, qualified_evidence: list, required_count: int) -> str:
    if state.evidence_mode != "required":
        return "not_required"
    if len(qualified_evidence) >= required_count:
        return "sufficient"
    if qualified_evidence:
        return "partial"
    if state.evidence:
        return "unqualified"
    if state.external_search_attempted or "rag" in state.evidence_sources:
        return "exhausted"
    return "missing"


def _needs_strict_current_factual(value: str) -> bool:
    text = value.lower()
    has_year_or_current = bool(re.search(r"\b20\d{2}\b", text)) or any(
        term in text for term in ["最新", "当前", "现在", "current", "latest", "recent"]
    )
    asks_sources = any(term in text for term in STRICT_CURRENT_FACTUAL_TERMS)
    return has_year_or_current and asks_sources


def _is_protected_action_request(value: str) -> bool:
    text = value.lower()
    return any(term in text for term in PROTECTED_ACTION_TERMS)


def _is_template_question(value: str) -> bool:
    text = value.lower().strip()
    terms = [
        "工作流",
        "状态机",
        "证据系统",
        "rag",
        "门禁",
        "记忆",
        "技能",
        "workflow",
        "state machine",
        "evidence",
        "gates",
        "memory",
        "skills",
        "constraints",
    ]
    return any(term in text for term in terms)


def _requires_evidence_system(value: str) -> bool:
    return classify_evidence_requirement(value).mode == "required"


def _is_identity_question(value: str) -> bool:
    text = value.lower().strip()

    chinese_identity_terms = [
        "你是谁",
        "你是啥",
        "你是什么",
        "你能做什么",
        "你可以做什么",
        "介绍一下你",
    ]

    if any(
        term in text
        for term in chinese_identity_terms
    ):
        return True

    # “你好”只有在整句话基本就是问候时才触发，
    # 避免把“请改写‘你好’”误判成身份问题。
    if re.fullmatch(
        r"\s*(你好|您好)[！!。.?？]*\s*",
        text,
    ):
        return True

    english_identity_patterns = [
        r"\bwho are you\b",
        r"\bwhat are you\b",
        r"\bwhat can you do\b",
    ]

    if any(
        re.search(pattern, text)
        for pattern in english_identity_patterns
    ):
        return True

    # hello / hi 同样只在独立问候时触发。
    return bool(
        re.fullmatch(
            r"\s*(hello|hi)[!.?]*\s*",
            text,
        )
    )



def _knowledge_methods(config: dict[str, Any]) -> list[str]:
    methods = config.get("retrieval_methods")
    if isinstance(methods, str):
        return [item.strip() for item in methods.split(",") if item.strip()]
    if isinstance(methods, list):
        return [str(item).strip() for item in methods if str(item).strip()]
    index_type = str(config.get("index_type", "keyword")).strip() or "keyword"
    if index_type in {"hybrid", "local-hybrid"}:
        return ["bm25", "semantic", "graph"]
    if index_type in {"local-keyword", "keyword"}:
        return ["keyword"]
    return [index_type]


def _knowledge_fallback_methods(config: dict[str, Any]) -> list[str]:
    methods = config.get("fallback_methods")
    if isinstance(methods, str):
        return [item.strip() for item in methods.split(",") if item.strip()]
    if isinstance(methods, list):
        return [str(item).strip() for item in methods if str(item).strip()]
    if bool(config.get("wiki_enabled", False)):
        return ["wiki"]
    return []


def _dedupe_knowledge_chunks(chunks: list[KnowledgeChunk]) -> list[KnowledgeChunk]:
    best: dict[tuple[str, str], KnowledgeChunk] = {}
    for chunk in chunks:
        key = (chunk.source, chunk.span)
        if key not in best or chunk.score > best[key].score:
            best[key] = chunk
    return sorted(best.values(), key=lambda item: (-item.score, item.source, item.span))
