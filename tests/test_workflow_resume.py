from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from reasoning_agent_template.models import create_node_result, stable_hash, utc_now
from reasoning_agent_template.workflow_checkpoints import (
    ApprovalDecisionRecord,
    PendingApprovalRecord,
    WorkflowCheckpoint,
    WorkflowCheckpointError,
    WorkflowCheckpointStore,
    WORKFLOW_CHECKPOINT_VERSION,
    compute_workflow_spec_hash,
)
from reasoning_agent_template.workflow_node_result_checkpoints import CheckpointNodeResultRecord, snapshot_node_result
from reasoning_agent_template.workflow_resume import (
    WORKFLOW_RESUME_APPROVAL_INVALID,
    WORKFLOW_RESUME_CHECKPOINT_INVALID,
    WORKFLOW_RESUME_CHECKPOINT_NOT_FOUND,
    WORKFLOW_RESUME_CHECKPOINT_NOT_PENDING,
    WORKFLOW_RESUME_CONTEXT_INVALID,
    WORKFLOW_RESUME_DEPENDENCY_INVALID,
    WORKFLOW_RESUME_LEGACY_MAPPING_UNSUPPORTED,
    WORKFLOW_RESUME_NODE_MISMATCH,
    WORKFLOW_RESUME_NODE_RESULT_MISSING,
    WORKFLOW_RESUME_NODE_RESULT_NOT_RESTORABLE,
    WORKFLOW_RESUME_NODE_RESULT_RESTORE_FAILED,
    WORKFLOW_RESUME_NODE_RESULT_STATUS_INVALID,
    WORKFLOW_RESUME_NODE_RESULT_UNEXPECTED,
    WORKFLOW_RESUME_PAYLOAD_HASH_MISMATCH,
    WORKFLOW_RESUME_REFERENCE_READER_REQUIRED,
    WORKFLOW_RESUME_REQUEST_INVALID,
    WORKFLOW_RESUME_REVISION_CONFLICT,
    WORKFLOW_RESUME_SPEC_MISMATCH,
    WORKFLOW_RESUME_VALIDATION_KIND,
    WORKFLOW_RESUME_WORKSPACE_MISMATCH,
    WorkflowResumeError,
    WorkflowResumeRequest,
    WorkflowResumeValidationResult,
    validate_workflow_resume_request,
)
from reasoning_agent_template.workflow_spec import (
    WorkflowEdgeSpec,
    WorkflowInputBinding,
    WorkflowInputSpec,
    WorkflowNodeOutputSpec,
    WorkflowNodeSpec,
    WorkflowSpec,
    WorkflowValueSource,
)


ROOT = Path(__file__).resolve().parents[1]
ZERO_HASH = "0" * 64
ONE_HASH = "1" * 64
EMPTY_OBJECT_HASH = stable_hash("{}")


class CountingWorkflowCheckpointStore(WorkflowCheckpointStore):
    def __init__(self, root: Path):
        super().__init__(root)
        self.load_calls: list[str] = []
        self.save_calls: list[tuple[WorkflowCheckpoint, int]] = []
        self.create_calls: list[WorkflowCheckpoint] = []

    def load(self, checkpoint_id: str):
        self.load_calls.append(checkpoint_id)
        return super().load(checkpoint_id)

    def save(self, checkpoint: WorkflowCheckpoint, *, expected_revision: int):
        self.save_calls.append((checkpoint, expected_revision))
        return super().save(checkpoint, expected_revision=expected_revision)

    def create(self, checkpoint: WorkflowCheckpoint):
        self.create_calls.append(checkpoint)
        return super().create(checkpoint)


class ResumeValidationContext(SimpleNamespace):
    def __del__(self):
        temporary_directory = getattr(self, "_temporary_directory", None)
        if temporary_directory is not None:
            temporary_directory.cleanup()


class WorkflowResumeTests(unittest.TestCase):
    def test_resume_request_round_trip(self):
        request = _resume_request()
        restored = WorkflowResumeRequest.from_dict(json.loads(json.dumps(request.to_dict(), sort_keys=True)))
        self.assertEqual(restored, request)

    def test_resume_request_rejects_unknown_field(self):
        with self.assertRaises(WorkflowResumeError) as ctx:
            WorkflowResumeRequest.from_dict({"checkpoint_id": "chk_1", "expected_revision": 1, "status": "pending", "extra": True})
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_REQUEST_INVALID)

    def test_resume_request_rejects_binding_fields(self):
        with self.assertRaises(WorkflowResumeError) as ctx:
            WorkflowResumeRequest.from_dict({"checkpoint_id": "chk_1", "expected_revision": 1, "status": "pending", "workflow_run_id": "run"})
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_REQUEST_INVALID)

    def test_resume_request_rejects_invalid_checkpoint_id(self):
        with self.assertRaises(WorkflowResumeError) as ctx:
            WorkflowResumeRequest.from_dict({"checkpoint_id": "../bad", "expected_revision": 1, "status": "pending"})
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_REQUEST_INVALID)

    def test_resume_request_rejects_negative_revision(self):
        with self.assertRaises(WorkflowResumeError) as ctx:
            WorkflowResumeRequest.from_dict({"checkpoint_id": "chk_1", "expected_revision": -1, "status": "pending"})
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_REQUEST_INVALID)

    def test_resume_request_rejects_bool_revision(self):
        with self.assertRaises(WorkflowResumeError) as ctx:
            WorkflowResumeRequest.from_dict({"checkpoint_id": "chk_1", "expected_revision": True, "status": "pending"})
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_REQUEST_INVALID)

    def test_resume_request_rejects_invalid_status(self):
        with self.assertRaises(WorkflowResumeError) as ctx:
            WorkflowResumeRequest.from_dict({"checkpoint_id": "chk_1", "expected_revision": 1, "status": "ready"})
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_REQUEST_INVALID)

    def test_resume_request_rejects_status_case_variant(self):
        with self.assertRaises(WorkflowResumeError) as ctx:
            WorkflowResumeRequest.from_dict({"checkpoint_id": "chk_1", "expected_revision": 1, "status": "Approved"})
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_REQUEST_INVALID)

    def test_approved_requires_decided_by(self):
        with self.assertRaises(WorkflowResumeError) as ctx:
            WorkflowResumeRequest.from_dict({"checkpoint_id": "chk_1", "expected_revision": 1, "status": "approved"})
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_REQUEST_INVALID)

    def test_denied_requires_decided_by(self):
        with self.assertRaises(WorkflowResumeError) as ctx:
            WorkflowResumeRequest.from_dict({"checkpoint_id": "chk_1", "expected_revision": 1, "status": "denied"})
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_REQUEST_INVALID)

    def test_pending_rejects_decided_by(self):
        with self.assertRaises(WorkflowResumeError) as ctx:
            WorkflowResumeRequest.from_dict({"checkpoint_id": "chk_1", "expected_revision": 1, "status": "pending", "decided_by": "reviewer"})
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_REQUEST_INVALID)

    def test_reason_must_be_string(self):
        with self.assertRaises(WorkflowResumeError) as ctx:
            WorkflowResumeRequest.from_dict({"checkpoint_id": "chk_1", "expected_revision": 1, "status": "pending", "reason": 1})
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_REQUEST_INVALID)

    def test_decided_by_control_character_rejected(self):
        with self.assertRaises(WorkflowResumeError) as ctx:
            WorkflowResumeRequest.from_dict({"checkpoint_id": "chk_1", "expected_revision": 1, "status": "approved", "decided_by": "bad\nvalue"})
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_REQUEST_INVALID)

    def test_reason_control_character_rejected(self):
        with self.assertRaises(WorkflowResumeError) as ctx:
            WorkflowResumeRequest.from_dict({"checkpoint_id": "chk_1", "expected_revision": 1, "status": "pending", "reason": "bad\nvalue"})
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_REQUEST_INVALID)

    def test_missing_checkpoint_rejected(self):
        with _workspace() as root:
            store = CountingWorkflowCheckpointStore(root)
            spec = _workflow_spec()
            with self.assertRaises(WorkflowResumeError) as ctx:
                validate_workflow_resume_request(_resume_request(checkpoint_id="chk_missing"), checkpoint_store=store, workflow_spec=spec)
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_CHECKPOINT_NOT_FOUND)

    def test_corrupt_checkpoint_rejected(self):
        with _workspace() as root:
            store = CountingWorkflowCheckpointStore(root)
            spec = _workflow_spec()
            path = store._checkpoint_path("chk_corrupt")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{not-json}", encoding="utf-8")
            with self.assertRaises(WorkflowResumeError) as ctx:
                validate_workflow_resume_request(_resume_request(checkpoint_id="chk_corrupt"), checkpoint_store=store, workflow_spec=spec)
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_CHECKPOINT_INVALID)

    def test_workspace_mismatch_rejected(self):
        with _workspace() as root_a, _workspace() as root_b:
            spec = _workflow_spec()
            store_a = CountingWorkflowCheckpointStore(root_a)
            store_b = CountingWorkflowCheckpointStore(root_b)
            checkpoint = _pending_checkpoint(root_a, spec)
            store_a.create(checkpoint)
            checkpoint_path = store_a._checkpoint_path(checkpoint.checkpoint_id)
            store_b_path = store_b._checkpoint_path(checkpoint.checkpoint_id)
            store_b_path.parent.mkdir(parents=True, exist_ok=True)
            store_b_path.write_text(checkpoint_path.read_text(encoding="utf-8"), encoding="utf-8")
            with self.assertRaises(WorkflowResumeError) as ctx:
                validate_workflow_resume_request(_resume_request(checkpoint_id=checkpoint.checkpoint_id), checkpoint_store=store_b, workflow_spec=spec)
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_WORKSPACE_MISMATCH)

    def test_unsupported_checkpoint_version_rejected(self):
        with _workspace() as root:
            store = CountingWorkflowCheckpointStore(root)
            spec = _workflow_spec()
            checkpoint = _pending_checkpoint(root, spec)
            store.create(checkpoint)
            path = store._checkpoint_path(checkpoint.checkpoint_id)
            data = json.loads(path.read_text(encoding="utf-8"))
            data["checkpoint_version"] = 999
            path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True), encoding="utf-8")
            with self.assertRaises(WorkflowResumeError) as ctx:
                validate_workflow_resume_request(_resume_request(checkpoint_id=checkpoint.checkpoint_id), checkpoint_store=store, workflow_spec=spec)
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_CHECKPOINT_INVALID)

    def test_stale_revision_rejected(self):
        result = _validate_pending_result()
        with self.assertRaises(WorkflowResumeError) as ctx:
            validate_workflow_resume_request(_resume_request(checkpoint_id=result.checkpoint_id, expected_revision=result.checkpoint_revision + 1), checkpoint_store=result.store, workflow_spec=result.spec)
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_REVISION_CONFLICT)

    def test_future_revision_rejected(self):
        result = _validate_pending_result()
        with self.assertRaises(WorkflowResumeError) as ctx:
            validate_workflow_resume_request(_resume_request(checkpoint_id=result.checkpoint_id, expected_revision=max(0, result.checkpoint_revision - 1)), checkpoint_store=result.store, workflow_spec=result.spec)
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_REVISION_CONFLICT)

    def test_non_pending_checkpoint_rejected(self):
        result = _non_pending_result()
        with self.assertRaises(WorkflowResumeError) as ctx:
            validate_workflow_resume_request(_resume_request(checkpoint_id=result.checkpoint_id, expected_revision=result.revision), checkpoint_store=result.store, workflow_spec=result.spec)
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_CHECKPOINT_NOT_PENDING)

    def test_pending_checkpoint_accepted(self):
        result = _validate_pending_result(status="approved", decided_by="reviewer")
        self.assertEqual(result.status, "ready_for_payload_validation")
        self.assertEqual(result.next_validation_stage, "tool_contract_and_payload")
        self.assertFalse(result.action_permitted)
        self.assertFalse(result.checkpoint_mutated)
        self.assertTrue(result.dry_run_only)
        self.assertFalse(result.resume_supported)

    def test_matching_workflow_spec_accepted(self):
        result = _validate_pending_result()
        self.assertEqual(result.workflow_spec_hash, result.store.load(result.checkpoint_id).workflow_spec_hash)

    def test_workflow_spec_hash_mismatch_rejected(self):
        result = _validate_pending_result(spec=_workflow_spec(description="changed"))
        with self.assertRaises(WorkflowResumeError) as ctx:
            validate_workflow_resume_request(_resume_request(checkpoint_id=result.checkpoint_id, expected_revision=result.revision), checkpoint_store=result.store, workflow_spec=_workflow_spec())
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_SPEC_MISMATCH)

    def test_next_node_index_out_of_range_rejected(self):
        with _workspace() as root:
            spec = _workflow_spec()
            store = CountingWorkflowCheckpointStore(root)
            checkpoint = store.create(_pending_checkpoint(root, spec, next_node_index=9))
            with self.assertRaises(WorkflowResumeError) as ctx:
                validate_workflow_resume_request(_resume_request(checkpoint_id=checkpoint.checkpoint_id, expected_revision=checkpoint.revision), checkpoint_store=store, workflow_spec=spec)
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_NODE_MISMATCH)

    def test_pending_node_id_mismatch_rejected(self):
        with _workspace() as root:
            spec = _workflow_spec()
            store = CountingWorkflowCheckpointStore(root)
            checkpoint = store.create(_pending_checkpoint(root, spec, pending_node_id="other_node", pending_record_node_id="other_node"))
            with self.assertRaises(WorkflowResumeError) as ctx:
                validate_workflow_resume_request(_resume_request(checkpoint_id=checkpoint.checkpoint_id, expected_revision=checkpoint.revision), checkpoint_store=store, workflow_spec=spec)
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_NODE_MISMATCH)

    def test_pending_node_in_completed_nodes_rejected(self):
        with _workspace() as root:
            spec = _workflow_spec()
            store = CountingWorkflowCheckpointStore(root)
            checkpoint = _pending_checkpoint(root, spec)
            checkpoint = store.create(checkpoint)
            path = store._checkpoint_path(checkpoint.checkpoint_id)
            data = json.loads(path.read_text(encoding="utf-8"))
            data["completed_node_ids"] = ["pending_node"]
            path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True), encoding="utf-8")
            with self.assertRaises(WorkflowResumeError) as ctx:
                validate_workflow_resume_request(_resume_request(checkpoint_id=checkpoint.checkpoint_id, expected_revision=checkpoint.revision), checkpoint_store=store, workflow_spec=spec)
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_CHECKPOINT_INVALID)

    def test_pending_record_run_id_mismatch_rejected(self):
        with _workspace() as root:
            spec = _workflow_spec()
            store = CountingWorkflowCheckpointStore(root)
            checkpoint = _pending_checkpoint(root, spec)
            checkpoint = store.create(checkpoint)
            path = store._checkpoint_path(checkpoint.checkpoint_id)
            data = json.loads(path.read_text(encoding="utf-8"))
            data["pending_approval"]["workflow_run_id"] = "other_run"
            path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True), encoding="utf-8")
            with self.assertRaises(WorkflowResumeError) as ctx:
                validate_workflow_resume_request(_resume_request(checkpoint_id=checkpoint.checkpoint_id, expected_revision=checkpoint.revision), checkpoint_store=store, workflow_spec=spec)
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_CHECKPOINT_INVALID)

    def test_pending_record_node_id_mismatch_rejected(self):
        with _workspace() as root:
            spec = _workflow_spec()
            store = CountingWorkflowCheckpointStore(root)
            checkpoint = _pending_checkpoint(root, spec)
            checkpoint = store.create(checkpoint)
            path = store._checkpoint_path(checkpoint.checkpoint_id)
            data = json.loads(path.read_text(encoding="utf-8"))
            data["pending_approval"]["node_id"] = "other_node"
            path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True), encoding="utf-8")
            with self.assertRaises(WorkflowResumeError) as ctx:
                validate_workflow_resume_request(_resume_request(checkpoint_id=checkpoint.checkpoint_id, expected_revision=checkpoint.revision), checkpoint_store=store, workflow_spec=spec)
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_CHECKPOINT_INVALID)

    def test_approved_builds_bound_decision(self):
        result = _validate_pending_result(status="approved", decided_by="reviewer")
        self.assertEqual(result.approval_decision.status, "approved")
        self.assertEqual(result.approval_decision.checkpoint_id, result.checkpoint_id)

    def test_denied_builds_bound_decision(self):
        result = _validate_pending_result(status="denied", decided_by="reviewer")
        self.assertEqual(result.approval_decision.status, "denied")

    def test_pending_builds_bound_decision(self):
        result = _validate_pending_result(status="pending")
        self.assertEqual(result.approval_decision.status, "pending")
        self.assertIsNone(result.approval_decision.decided_by)

    def test_decision_request_id_comes_from_checkpoint(self):
        result = _validate_pending_result()
        self.assertEqual(result.approval_decision.request_id, result.request_id)

    def test_decision_workflow_run_id_comes_from_checkpoint(self):
        result = _validate_pending_result()
        self.assertEqual(result.approval_decision.workflow_run_id, result.workflow_run_id)

    def test_decision_tool_name_comes_from_checkpoint(self):
        result = _validate_pending_result()
        self.assertEqual(result.approval_decision.tool_name, result.tool_name)

    def test_decision_risk_comes_from_checkpoint(self):
        result = _validate_pending_result()
        self.assertEqual(result.approval_decision.risk_level, result.risk_level)

    def test_decision_action_comes_from_checkpoint(self):
        result = _validate_pending_result()
        self.assertEqual(result.approval_decision.approval_action, result.approval_action)

    def test_decision_payload_hash_comes_from_checkpoint(self):
        result = _validate_pending_result()
        self.assertEqual(result.approval_decision.payload_hash, result.payload_hash)

    def test_decision_schema_hash_comes_from_checkpoint(self):
        result = _validate_pending_result()
        self.assertEqual(result.approval_decision.schema_hash, result.schema_hash)

    def test_decision_checkpoint_revision_comes_from_loaded_checkpoint(self):
        result = _validate_pending_result()
        self.assertEqual(result.approval_decision.checkpoint_revision, result.checkpoint_revision)

    def test_caller_cannot_override_bound_fields(self):
        result = _validate_pending_result()
        request = result.request
        self.assertEqual(request.checkpoint_id, result.checkpoint_id)
        self.assertEqual(request.expected_revision, result.revision)

    def test_decided_at_is_generated_by_validator(self):
        result = _validate_pending_result()
        self.assertRegex(result.approval_decision.decided_at, r"^\d{4}-\d{2}-\d{2}T")

    def test_approved_result_is_ready_for_payload_validation(self):
        result = _validate_pending_result(status="approved", decided_by="reviewer")
        self.assertEqual(result.status, "ready_for_payload_validation")
        self.assertEqual(result.next_validation_stage, "tool_contract_and_payload")

    def test_approved_result_does_not_permit_action(self):
        result = _validate_pending_result(status="approved", decided_by="reviewer")
        self.assertFalse(result.action_permitted)

    def test_denied_result_does_not_permit_action(self):
        result = _validate_pending_result(status="denied", decided_by="reviewer")
        self.assertFalse(result.action_permitted)

    def test_pending_result_does_not_permit_action(self):
        result = _validate_pending_result(status="pending")
        self.assertFalse(result.action_permitted)

    def test_result_marks_checkpoint_unmodified(self):
        result = _validate_pending_result()
        self.assertFalse(result.checkpoint_mutated)

    def test_result_marks_dry_run_only(self):
        result = _validate_pending_result()
        self.assertTrue(result.dry_run_only)

    def test_result_marks_resume_unsupported(self):
        result = _validate_pending_result()
        self.assertFalse(result.resume_supported)

    def test_result_is_valid_json(self):
        result = _validate_pending_result()
        json.dumps(result.to_dict(), ensure_ascii=False, sort_keys=True, allow_nan=False)

    def test_result_contains_no_payload(self):
        result = _validate_pending_result()
        text = json.dumps(result.to_dict(), ensure_ascii=False)
        self.assertNotIn('"payload":', text)
        self.assertNotIn('"tool_payload":', text)

    def test_result_contains_no_workspace_path(self):
        result = _validate_pending_result()
        text = json.dumps(result.to_dict(), ensure_ascii=False)
        self.assertNotIn("workspace_root", text)

    def test_result_contains_no_checkpoint_file_path(self):
        result = _validate_pending_result()
        text = json.dumps(result.to_dict(), ensure_ascii=False)
        self.assertNotIn(".runtime/workflow_checkpoints", text)

    def test_result_contains_no_action_results(self):
        result = _validate_pending_result()
        text = json.dumps(result.to_dict(), ensure_ascii=False)
        self.assertNotIn("action_results", text)

    def test_validation_does_not_save_checkpoint(self):
        result = _validate_pending_result()
        self.assertEqual(result.store.save_calls, [])
        self.assertEqual(result.store.create_calls, [])

    def test_validation_does_not_change_revision(self):
        result = _validate_pending_result()
        checkpoint = result.store.load(result.checkpoint_id)
        self.assertEqual(checkpoint.revision, result.revision)

    def test_validation_does_not_create_execution_claim(self):
        result = _validate_pending_result()
        checkpoint = result.store.load(result.checkpoint_id)
        self.assertIsNone(checkpoint.execution_claim)

    def test_validation_does_not_execute_nodes(self):
        result = _validate_pending_result()
        self.assertEqual(result.store.load_calls, [result.checkpoint_id])

    def test_validation_does_not_import_runtime_tool(self):
        text = Path("src/reasoning_agent_template/workflow_resume.py").read_text(encoding="utf-8")
        self.assertNotIn("RuntimeTool", text)

    def test_module_contains_no_hcc_tool_names(self):
        text = Path("src/reasoning_agent_template/workflow_resume.py").read_text(encoding="utf-8")
        self.assertNotIn("hcc_", text.lower())

    def test_evidence_ledger_is_unchanged(self):
        ledger = ROOT / "evidence" / "ledger.jsonl"
        before = ledger.read_text(encoding="utf-8") if ledger.exists() else None
        _validate_pending_result()
        after = ledger.read_text(encoding="utf-8") if ledger.exists() else None
        self.assertEqual(before, after)

    def test_result_includes_safe_payload_plan_for_empty_declared_bindings(self):
        result = _validate_pending_result()
        payload = result.to_dict()
        self.assertTrue(payload["payload_reconstructed"])
        self.assertEqual(payload["reconstructed_payload_hash"], EMPTY_OBJECT_HASH)
        self.assertEqual(payload["required_prior_node_ids"], [])
        self.assertEqual(payload["pending_direct_source_node_ids"], [])
        self.assertEqual(payload["restored_node_ids"], [])
        self.assertTrue(payload["resume_data_complete"])

    def test_workflow_input_is_keyword_only_and_not_persisted_or_returned(self):
        secret = {"case": {"token": "WORKFLOW_INPUT_SECRET"}}
        spec = _workflow_spec(
            pending_bindings=(
                WorkflowInputBinding(
                    target="case_token",
                    source=WorkflowValueSource(kind="workflow_input", path="/case/token"),
                ),
            ),
            input_spec=WorkflowInputSpec(schema={"type": "object"}),
        )
        result = _validate_pending_result(
            spec=spec,
            payload_hash=stable_hash('{"case_token":"WORKFLOW_INPUT_SECRET"}'),
            workflow_input=secret,
        )
        text = json.dumps(result.to_dict(), ensure_ascii=False)
        self.assertNotIn("WORKFLOW_INPUT_SECRET", text)
        self.assertEqual(result.reconstructed_payload_hash, stable_hash('{"case_token":"WORKFLOW_INPUT_SECRET"}'))

    def test_v1_declared_workflow_input_and_literal_can_reconstruct(self):
        spec = _workflow_spec(
            pending_bindings=(
                WorkflowInputBinding(target="from_input", source=WorkflowValueSource(kind="workflow_input", path="/value")),
                WorkflowInputBinding(target="literal_value", source=WorkflowValueSource(kind="literal", value=3)),
            ),
            input_spec=WorkflowInputSpec(schema={"type": "object"}),
        )
        result = _validate_pending_result(
            spec=spec,
            workflow_input={"value": "alpha"},
            payload_hash=stable_hash('{"from_input":"alpha","literal_value":3}'),
        )
        self.assertTrue(result.resume_data_complete)

    def test_v1_required_node_output_missing_fails_closed(self):
        spec = _workflow_spec(
            pending_bindings=(
                WorkflowInputBinding(target="value", source=WorkflowValueSource(kind="node_output", node_id="start_node", path="/value")),
            ),
            start_output_spec=True,
        )
        with self.assertRaises(WorkflowResumeError) as ctx:
            _validate_pending_result(spec=spec, payload_hash=stable_hash('{"value":1}'))
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_NODE_RESULT_MISSING)

    def test_v1_does_not_recover_from_action_results(self):
        spec = _workflow_spec(
            pending_bindings=(
                WorkflowInputBinding(target="value", source=WorkflowValueSource(kind="node_output", node_id="start_node", path="/value")),
            ),
            start_output_spec=True,
        )
        with self.assertRaises(WorkflowResumeError) as ctx:
            _validate_pending_result(
                spec=spec,
                payload_hash=stable_hash('{"value":"from_action_results"}'),
                action_results=['{"start_node":{"value":"from_action_results"}}'],
            )
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_NODE_RESULT_MISSING)

    def test_v2_inline_prior_result_reconstructs_pending_payload(self):
        spec = _workflow_spec(
            pending_bindings=(
                WorkflowInputBinding(target="value", source=WorkflowValueSource(kind="node_output", node_id="start_node", path="/value")),
            ),
            start_output_spec=True,
        )
        record = _record_for_node("start_node", {"value": 7}, persist="inline")
        result = _validate_pending_result(
            spec=spec,
            checkpoint_version=WORKFLOW_CHECKPOINT_VERSION,
            node_result_records=(record,),
            payload_hash=stable_hash('{"value":7}'),
        )
        self.assertEqual(result.required_prior_node_ids, ("start_node",))
        self.assertEqual(result.pending_direct_source_node_ids, ("start_node",))
        self.assertEqual(result.restored_node_ids, ("start_node",))

    def test_v2_inline_output_none_reconstructs_pending_payload(self):
        spec = _workflow_spec(
            pending_bindings=(
                WorkflowInputBinding(target="value", source=WorkflowValueSource(kind="node_output", node_id="start_node", path="")),
            ),
            start_output_spec=True,
        )
        record = _record_for_node("start_node", None, persist="inline")
        result = _validate_pending_result(
            spec=spec,
            checkpoint_version=WORKFLOW_CHECKPOINT_VERSION,
            node_result_records=(record,),
            payload_hash=stable_hash('{"value":null}'),
        )
        self.assertTrue(result.resume_data_complete)

    def test_v2_inline_hash_mismatch_fails_without_leaking_output(self):
        spec = _workflow_spec(
            pending_bindings=(
                WorkflowInputBinding(target="value", source=WorkflowValueSource(kind="node_output", node_id="start_node", path="/secret")),
            ),
            start_output_spec=True,
        )
        with _workspace() as root:
            store = CountingWorkflowCheckpointStore(root)
            checkpoint = store.create(
                _pending_checkpoint(
                    root,
                    spec,
                    checkpoint_version=WORKFLOW_CHECKPOINT_VERSION,
                    node_result_records=(_record_for_node("start_node", {"secret": "RAW_OUTPUT_SECRET"}, persist="inline"),),
                    payload_hash=stable_hash('{"value":"RAW_OUTPUT_SECRET"}'),
                )
            )
            path = store._checkpoint_path(checkpoint.checkpoint_id)
            data = json.loads(path.read_text(encoding="utf-8"))
            data["node_result_records"][0]["output_hash"] = ONE_HASH
            path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True), encoding="utf-8")
            request = _resume_request(checkpoint_id=checkpoint.checkpoint_id, expected_revision=checkpoint.revision)
            with self.assertRaises(WorkflowResumeError) as ctx:
                validate_workflow_resume_request(request, checkpoint_store=store, workflow_spec=spec)
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_CHECKPOINT_INVALID)
        self.assertNotIn("RAW_OUTPUT_SECRET", str(ctx.exception))

    def test_v2_reference_reader_success_and_called_once(self):
        spec = _workflow_spec(
            pending_bindings=(
                WorkflowInputBinding(target="value", source=WorkflowValueSource(kind="node_output", node_id="start_node", path="/value")),
            ),
            start_output_spec=True,
        )
        record = _record_for_node("start_node", {"value": "from_reference"}, persist="reference")
        calls: list[str] = []

        def reader(reference_id, metadata):
            calls.append(reference_id)
            return {"value": "from_reference"}

        result = _validate_pending_result(
            spec=spec,
            checkpoint_version=WORKFLOW_CHECKPOINT_VERSION,
            node_result_records=(record,),
            payload_hash=stable_hash('{"value":"from_reference"}'),
            checkpoint_node_result_reference_reader=reader,
        )
        self.assertTrue(result.resume_data_complete)
        self.assertEqual(len(calls), 1)

    def test_v2_reference_reader_missing_fails_closed(self):
        spec = _workflow_spec(
            pending_bindings=(
                WorkflowInputBinding(target="value", source=WorkflowValueSource(kind="node_output", node_id="start_node", path="/value")),
            ),
            start_output_spec=True,
        )
        record = _record_for_node("start_node", {"value": "from_reference"}, persist="reference")
        with self.assertRaises(WorkflowResumeError) as ctx:
            _validate_pending_result(
                spec=spec,
                checkpoint_version=WORKFLOW_CHECKPOINT_VERSION,
                node_result_records=(record,),
                payload_hash=stable_hash('{"value":"from_reference"}'),
            )
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_REFERENCE_READER_REQUIRED)

    def test_v2_reference_reader_exception_is_safely_wrapped(self):
        spec = _workflow_spec(
            pending_bindings=(
                WorkflowInputBinding(target="value", source=WorkflowValueSource(kind="node_output", node_id="start_node", path="/value")),
            ),
            start_output_spec=True,
        )
        record = _record_for_node("start_node", {"value": "from_reference"}, persist="reference")

        def reader(reference_id, metadata):
            raise RuntimeError("REFERENCE_ID_AND_SECRET")

        with self.assertRaises(WorkflowResumeError) as ctx:
            _validate_pending_result(
                spec=spec,
                checkpoint_version=WORKFLOW_CHECKPOINT_VERSION,
                node_result_records=(record,),
                payload_hash=stable_hash('{"value":"from_reference"}'),
                checkpoint_node_result_reference_reader=reader,
            )
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_NODE_RESULT_RESTORE_FAILED)
        self.assertNotIn("REFERENCE_ID_AND_SECRET", str(ctx.exception))

    def test_v2_reference_hash_mismatch_fails_without_reference_leak(self):
        spec = _workflow_spec(
            pending_bindings=(
                WorkflowInputBinding(target="value", source=WorkflowValueSource(kind="node_output", node_id="start_node", path="/value")),
            ),
            start_output_spec=True,
        )
        record = _record_for_node("start_node", {"value": "expected"}, persist="reference")

        with self.assertRaises(WorkflowResumeError) as ctx:
            _validate_pending_result(
                spec=spec,
                checkpoint_version=WORKFLOW_CHECKPOINT_VERSION,
                node_result_records=(record,),
                payload_hash=stable_hash('{"value":"expected"}'),
                checkpoint_node_result_reference_reader=lambda reference_id, metadata: {"value": "wrong"},
            )
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_NODE_RESULT_RESTORE_FAILED)
        self.assertNotIn("ref_start_node", str(ctx.exception))

    def test_non_required_reference_record_does_not_call_reader(self):
        spec = _workflow_spec()
        record = _record_for_node("start_node", {"unused": True}, persist="reference")

        def reader(reference_id, metadata):
            raise AssertionError("reader must not be called")

        result = _validate_pending_result(
            spec=spec,
            checkpoint_version=WORKFLOW_CHECKPOINT_VERSION,
            node_result_records=(record,),
            checkpoint_node_result_reference_reader=reader,
        )
        self.assertEqual(result.restored_node_ids, ())

    def test_required_hash_record_is_not_restorable(self):
        self._assert_required_record_storage_fails("hash", WORKFLOW_RESUME_NODE_RESULT_NOT_RESTORABLE)

    def test_required_none_record_is_not_restorable(self):
        self._assert_required_record_storage_fails("none", WORKFLOW_RESUME_NODE_RESULT_NOT_RESTORABLE)

    def test_non_required_hash_and_none_records_do_not_block(self):
        result = _validate_pending_result(
            checkpoint_version=WORKFLOW_CHECKPOINT_VERSION,
            node_result_records=(
                _record_for_node("start_node", {"unused": 1}, persist="hash"),
            ),
        )
        self.assertTrue(result.payload_reconstructed)

    def test_dependency_closure_includes_later_node_prior_dependency(self):
        spec = _workflow_spec_with_following_node()
        record = _record_for_node("start_node", {"value": 5}, persist="inline")
        result = _validate_pending_result(
            spec=spec,
            checkpoint_version=WORKFLOW_CHECKPOINT_VERSION,
            node_result_records=(record,),
            payload_hash=EMPTY_OBJECT_HASH,
        )
        self.assertEqual(result.required_prior_node_ids, ("start_node",))
        self.assertEqual(result.pending_direct_source_node_ids, ())

    def test_dependency_closure_ignores_sources_produced_after_pending(self):
        spec = _workflow_spec_with_following_node(source_for_following="pending_node")
        result = _validate_pending_result(spec=spec, payload_hash=EMPTY_OBJECT_HASH)
        self.assertEqual(result.required_prior_node_ids, ())

    def test_dependency_closure_order_is_deterministic_and_deduplicated(self):
        spec = _workflow_spec(
            pending_bindings=(
                WorkflowInputBinding(target="first", source=WorkflowValueSource(kind="node_output", node_id="start_node", path="/value")),
                WorkflowInputBinding(target="second", source=WorkflowValueSource(kind="node_output", node_id="start_node", path="/value")),
            ),
            start_output_spec=True,
        )
        record = _record_for_node("start_node", {"value": 1}, persist="inline")
        result = _validate_pending_result(
            spec=spec,
            checkpoint_version=WORKFLOW_CHECKPOINT_VERSION,
            node_result_records=(record,),
            payload_hash=stable_hash('{"first":1,"second":1}'),
        )
        self.assertEqual(result.required_prior_node_ids, ("start_node",))

    def test_unknown_source_dependency_fails_closed(self):
        spec = _workflow_spec(
            pending_bindings=(
                WorkflowInputBinding(target="value", source=WorkflowValueSource(kind="node_output", node_id="missing_node", path="/value")),
            )
        )
        with self.assertRaises(WorkflowResumeError) as ctx:
            _validate_pending_result(spec=spec, payload_hash=stable_hash('{"value":1}'))
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_DEPENDENCY_INVALID)

    def test_forward_dependency_fails_closed(self):
        spec = _workflow_spec_with_following_node(source_for_pending="after_node")
        with self.assertRaises(WorkflowResumeError) as ctx:
            _validate_pending_result(spec=spec, payload_hash=stable_hash('{"value":1}'))
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_DEPENDENCY_INVALID)

    def test_record_not_in_completed_node_ids_fails_closed(self):
        record = _record_for_node("start_node", {"value": 1}, persist="inline")
        with self.assertRaises(WorkflowResumeError) as ctx:
            _validate_pending_result(
                checkpoint_version=WORKFLOW_CHECKPOINT_VERSION,
                completed_node_ids=[],
                node_result_records=(record,),
            )
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_NODE_RESULT_UNEXPECTED)

    def test_pending_node_record_fails_closed(self):
        record = _record_for_node("pending_node", {"value": 1}, persist="inline")
        with self.assertRaises(WorkflowResumeError) as ctx:
            _validate_pending_result(
                checkpoint_version=WORKFLOW_CHECKPOINT_VERSION,
                node_result_records=(record,),
            )
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_NODE_RESULT_UNEXPECTED)

    def test_non_completed_record_fails_closed(self):
        record = _record_for_node("start_node", None, status="failed", persist="hash")
        with self.assertRaises(WorkflowResumeError) as ctx:
            _validate_pending_result(
                checkpoint_version=WORKFLOW_CHECKPOINT_VERSION,
                node_result_records=(record,),
            )
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_NODE_RESULT_STATUS_INVALID)

    def test_default_omit_and_explicit_null_mapping_reconstruct(self):
        spec = _workflow_spec(
            pending_bindings=(
                WorkflowInputBinding(
                    target="with_default",
                    source=WorkflowValueSource(kind="workflow_input", path="/missing"),
                    required=False,
                    default="fallback",
                ),
                WorkflowInputBinding(
                    target="omitted",
                    source=WorkflowValueSource(kind="workflow_input", path="/missing2"),
                    required=False,
                ),
                WorkflowInputBinding(target="null_value", source=WorkflowValueSource(kind="literal", value=None)),
            ),
            input_spec=WorkflowInputSpec(schema={"type": "object"}),
        )
        result = _validate_pending_result(
            spec=spec,
            workflow_input={},
            payload_hash=stable_hash('{"null_value":null,"with_default":"fallback"}'),
        )
        self.assertTrue(result.resume_data_complete)

    def test_resolver_failure_is_safely_wrapped(self):
        spec = _workflow_spec(
            pending_bindings=(
                WorkflowInputBinding(target="bad", source=WorkflowValueSource(kind="workflow_input", path="/secret")),
            ),
            input_spec=WorkflowInputSpec(schema={"type": "object"}),
        )
        with self.assertRaises(WorkflowResumeError) as ctx:
            _validate_pending_result(
                spec=spec,
                workflow_input={"other": "WORKFLOW_INPUT_SECRET"},
                payload_hash=stable_hash('{"bad":"x"}'),
            )
        self.assertNotIn("WORKFLOW_INPUT_SECRET", str(ctx.exception))

    def test_legacy_pending_fails_closed_and_does_not_call_builder(self):
        spec = _workflow_spec(pending_bindings=None)
        with self.assertRaises(WorkflowResumeError) as ctx:
            _validate_pending_result(spec=spec)
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_LEGACY_MAPPING_UNSUPPORTED)

    def test_payload_hash_mismatch_fails_closed_without_payload_leak(self):
        spec = _workflow_spec(
            pending_bindings=(
                WorkflowInputBinding(target="value", source=WorkflowValueSource(kind="workflow_input", path="/value")),
            ),
            input_spec=WorkflowInputSpec(schema={"type": "object"}),
        )
        with self.assertRaises(WorkflowResumeError) as ctx:
            _validate_pending_result(
                spec=spec,
                workflow_input={"value": "PAYLOAD_SECRET"},
                payload_hash=EMPTY_OBJECT_HASH,
            )
        self.assertEqual(ctx.exception.code, WORKFLOW_RESUME_PAYLOAD_HASH_MISMATCH)
        self.assertNotIn("PAYLOAD_SECRET", str(ctx.exception))

    def test_no_store_mutation_tool_or_approval_resolver_side_effects(self):
        result = _validate_pending_result()
        self.assertEqual(result.store.save_calls, [])
        self.assertEqual(result.store.create_calls, [])
        self.assertFalse(result.action_permitted)
        self.assertFalse(result.checkpoint_mutated)
        self.assertTrue(result.dry_run_only)
        self.assertFalse(result.resume_supported)

    def _assert_required_record_storage_fails(self, persist: str, code: str):
        spec = _workflow_spec(
            pending_bindings=(
                WorkflowInputBinding(target="value", source=WorkflowValueSource(kind="node_output", node_id="start_node", path="/value")),
            ),
            start_output_spec=True,
        )
        record = _record_for_node("start_node", {"value": 1}, persist=persist)
        with self.assertRaises(WorkflowResumeError) as ctx:
            _validate_pending_result(
                spec=spec,
                checkpoint_version=WORKFLOW_CHECKPOINT_VERSION,
                node_result_records=(record,),
                payload_hash=stable_hash('{"value":1}'),
            )
        self.assertEqual(ctx.exception.code, code)


def _validate_pending_result(
    *,
    status: str = "approved",
    decided_by: str | None = "reviewer",
    spec: WorkflowSpec | None = None,
    workflow_input: object = None,
    checkpoint_node_result_reference_reader=None,
    checkpoint_version: int = 1,
    next_node_index: int = 1,
    pending_node_id: str = "pending_node",
    completed_node_ids: list[str] | None = None,
    pending_run_id: str | None = None,
    pending_record_node_id: str | None = None,
    payload_hash: str | None = None,
    node_result_records: tuple[CheckpointNodeResultRecord, ...] = (),
    action_results: list[object] | None = None,
) -> Any:
    temporary_directory = _workspace()
    root = Path(temporary_directory.name)
    active_spec = spec or _workflow_spec(pending_node_id=pending_node_id)
    store = CountingWorkflowCheckpointStore(root)
    checkpoint = _pending_checkpoint(
        root,
        active_spec,
        checkpoint_version=checkpoint_version,
        next_node_index=next_node_index,
        pending_node_id=pending_node_id,
        completed_node_ids=completed_node_ids,
        pending_run_id=pending_run_id,
        pending_record_node_id=pending_record_node_id,
        payload_hash=payload_hash,
        node_result_records=node_result_records,
        action_results=action_results,
    )
    checkpoint = store.create(checkpoint)
    store.load_calls.clear()
    store.save_calls.clear()
    store.create_calls.clear()
    request_decided_by = None if status == "pending" else decided_by
    request = _resume_request(checkpoint_id=checkpoint.checkpoint_id, expected_revision=checkpoint.revision, status=status, decided_by=request_decided_by)
    try:
        result = validate_workflow_resume_request(
            request,
            checkpoint_store=store,
            workflow_spec=active_spec,
            workflow_input=workflow_input,
            checkpoint_node_result_reference_reader=checkpoint_node_result_reference_reader,
        )
    except Exception:
        temporary_directory.cleanup()
        raise
    return ResumeValidationContext(
        result=result,
        to_dict=result.to_dict,
        status=result.status,
        next_validation_stage=result.next_validation_stage,
        action_permitted=result.action_permitted,
        checkpoint_mutated=result.checkpoint_mutated,
        dry_run_only=result.dry_run_only,
        resume_supported=result.resume_supported,
        payload_reconstructed=result.payload_reconstructed,
        reconstructed_payload_hash=result.reconstructed_payload_hash,
        required_prior_node_ids=result.required_prior_node_ids,
        pending_direct_source_node_ids=result.pending_direct_source_node_ids,
        restored_node_ids=result.restored_node_ids,
        resume_data_complete=result.resume_data_complete,
        workflow_spec_hash=result.workflow_spec_hash,
        next_node_index=result.next_node_index,
        pending_node_id=result.pending_node_id,
        request_id=result.request_id,
        approval_decision=result.approval_decision,
        store=store,
        spec=active_spec,
        checkpoint_id=checkpoint.checkpoint_id,
        request=request,
        revision=checkpoint.revision,
        checkpoint_revision=checkpoint.revision,
        workflow_run_id=checkpoint.workflow_run_id,
        tool_name=checkpoint.pending_approval.tool_name,
        risk_level=checkpoint.pending_approval.risk_level,
        approval_action=checkpoint.pending_approval.approval_action,
        payload_hash=checkpoint.pending_approval.payload_hash,
        schema_hash=checkpoint.pending_approval.schema_hash,
        checkpoint=checkpoint,
        _temporary_directory=temporary_directory,
    )


def _non_pending_result() -> Any:
    temporary_directory = _workspace()
    root = Path(temporary_directory.name)
    spec = _workflow_spec()
    store = CountingWorkflowCheckpointStore(root)
    checkpoint = _pending_checkpoint(root, spec, status="created", pending_approval=None, pending_node_id=None, approval_decision=None)
    checkpoint = store.create(checkpoint)
    store.load_calls.clear()
    store.save_calls.clear()
    store.create_calls.clear()
    return ResumeValidationContext(
        store=store,
        spec=spec,
        checkpoint_id=checkpoint.checkpoint_id,
        revision=checkpoint.revision,
        _temporary_directory=temporary_directory,
    )


def _resume_request(
    *,
    checkpoint_id: str = "chk_resume_1",
    expected_revision: int = 1,
    status: str = "approved",
    decided_by: str | None = "reviewer",
    reason: str | None = "resume intent",
) -> WorkflowResumeRequest:
    return WorkflowResumeRequest(
        checkpoint_id=checkpoint_id,
        expected_revision=expected_revision,
        status=status,
        decided_by=decided_by,
        reason=reason,
    )


def _workflow_spec(
    *,
    pending_node_id: str = "pending_node",
    description: str = "pending",
    pending_bindings: tuple[WorkflowInputBinding, ...] | None = (),
    input_spec: WorkflowInputSpec | None = None,
    start_output_spec: bool = False,
) -> WorkflowSpec:
    nodes = [
        WorkflowNodeSpec(
            id="start_node",
            label="start_node",
            agent="coordinator",
            description="Start",
            work="start",
            input_contract="input",
            output_contract="output",
            handler_kind="builtin",
            handler="intake",
            output_spec=(
                WorkflowNodeOutputSpec(schema={"type": "object"}, sensitivity="internal", persist="inline")
                if start_output_spec
                else None
            ),
        ),
        WorkflowNodeSpec(
            id=pending_node_id,
            label=pending_node_id,
            agent="coordinator",
            description=description,
            work="approve",
            input_contract="input",
            output_contract="output",
            handler_kind="plugin_tool",
            handler="demo_tool",
            checkpoint=True,
            input_bindings=pending_bindings,
        ),
    ]
    edges = [WorkflowEdgeSpec(id="start_to_pending", from_node="start_node", to_node=pending_node_id)]
    return WorkflowSpec(
        version="1.0",
        name="resume-workflow",
        revision="dev",
        start_node="start_node",
        terminal_nodes=[pending_node_id],
        nodes=nodes,
        edges=edges,
        protected_nodes=[],
        input_spec=input_spec,
    )


def _pending_checkpoint(
    root: Path,
    spec: WorkflowSpec,
    *,
    checkpoint_version: int = 1,
    status: str = "pending_approval",
    next_node_index: int = 1,
    pending_node_id: str = "pending_node",
    completed_node_ids: list[str] | None = None,
    pending_run_id: str | None = None,
    pending_record_node_id: str | None = None,
    payload_hash: str | None = None,
    node_result_records: tuple[CheckpointNodeResultRecord, ...] = (),
    action_results: list[object] | None = None,
    pending_approval: PendingApprovalRecord | None = None,
    approval_decision: ApprovalDecisionRecord | None = None,
) -> WorkflowCheckpoint:
    store = WorkflowCheckpointStore(root)
    pending = None
    if status == "pending_approval":
        pending = pending_approval or _pending_record(
            checkpoint_id="chk_resume_1",
            workflow_run_id=pending_run_id or "workflow_run_resume",
            node_id=pending_record_node_id or pending_node_id,
            tool_name="resume_tool",
            payload_hash=EMPTY_OBJECT_HASH if payload_hash is None else payload_hash,
        )
    decision = approval_decision
    if decision is None and status == "pending_approval" and checkpoint_version != WORKFLOW_CHECKPOINT_VERSION:
        decision = _decision_record("pending", checkpoint_id="chk_resume_1", workflow_run_id=pending.workflow_run_id, node_id=pending.node_id, tool_name=pending.tool_name)
    checkpoint = WorkflowCheckpoint(
        checkpoint_version=checkpoint_version,
        checkpoint_id="chk_resume_1",
        workflow_run_id=pending.workflow_run_id if pending is not None else "workflow_run_resume",
        workspace_fingerprint=store.workspace_fingerprint,
        workflow_spec_hash=compute_workflow_spec_hash(spec.to_dict()),
        revision=0,
        status=status,
        created_at=utc_now(),
        updated_at=utc_now(),
        next_node_index=next_node_index,
        pending_node_id=pending_node_id if status == "pending_approval" else None,
        completed_node_ids=completed_node_ids if completed_node_ids is not None else ["start_node"] if status == "pending_approval" else [],
        failed_node_id=None,
        action_results=action_results or [],
        verification_notes=[],
        stage_events=[],
        pending_approval=pending if status == "pending_approval" else None,
        approval_decision=decision,
        execution_claim=None,
        last_error_code=None,
        last_error_message=None,
        node_result_records=node_result_records,
    )
    if status != "pending_approval":
        checkpoint = replace(checkpoint, pending_node_id=None, pending_approval=None, approval_decision=None)
    return checkpoint


def _pending_record(
    *,
    checkpoint_id: str = "chk_resume_1",
    workflow_run_id: str = "workflow_run_resume",
    node_id: str = "pending_node",
    tool_name: str = "resume_tool",
    risk_level: str = "high",
    approval_action: str = "review_resume",
    payload_hash: str = EMPTY_OBJECT_HASH,
    schema_hash: str = ONE_HASH,
) -> PendingApprovalRecord:
    return PendingApprovalRecord(
        request_id="req_resume_1",
        workflow_run_id=workflow_run_id,
        node_id=node_id,
        tool_name=tool_name,
        risk_level=risk_level,
        approval_action=approval_action,
        payload_hash=payload_hash,
        schema_hash=schema_hash,
        created_at=utc_now(),
        status="pending",
        payload_summary={"type": "object", "key_count": 0, "top_level_keys": []},
    )


def _decision_record(
    status: str,
    *,
    checkpoint_id: str = "chk_resume_1",
    checkpoint_revision: int = 1,
    workflow_run_id: str = "workflow_run_resume",
    node_id: str = "pending_node",
    tool_name: str = "resume_tool",
    risk_level: str = "high",
    approval_action: str = "review_resume",
    payload_hash: str = EMPTY_OBJECT_HASH,
    schema_hash: str = ONE_HASH,
    decided_by: str | None = None,
) -> ApprovalDecisionRecord:
    return ApprovalDecisionRecord(
        request_id="req_resume_1",
        checkpoint_id=checkpoint_id,
        checkpoint_revision=checkpoint_revision,
        workflow_run_id=workflow_run_id,
        node_id=node_id,
        tool_name=tool_name,
        risk_level=risk_level,
        approval_action=approval_action,
        payload_hash=payload_hash,
        schema_hash=schema_hash,
        status=status,
        decided_at=utc_now(),
        decided_by=decided_by,
        reason=None,
    )


def _record_for_node(
    node_id: str,
    output,
    *,
    persist: str = "inline",
    status: str = "completed",
    sensitivity: str = "internal",
) -> CheckpointNodeResultRecord:
    result = create_node_result(
        node_id=node_id,
        status=status,
        output=output,
        sensitivity=sensitivity,
        persist=persist,
        created_at="2026-01-01T00:00:00Z",
    )
    if persist == "reference":
        return snapshot_node_result(result, reference_writer=lambda value, metadata: f"ref_{node_id}")
    return snapshot_node_result(result)


def _workflow_spec_with_following_node(
    *,
    source_for_pending: str | None = None,
    source_for_following: str = "start_node",
) -> WorkflowSpec:
    pending_bindings: tuple[WorkflowInputBinding, ...] = ()
    if source_for_pending is not None:
        pending_bindings = (
            WorkflowInputBinding(
                target="value",
                source=WorkflowValueSource(kind="node_output", node_id=source_for_pending, path="/value"),
            ),
        )
    nodes = [
        WorkflowNodeSpec(
            id="start_node",
            label="start_node",
            agent="coordinator",
            description="Start",
            work="start",
            input_contract="input",
            output_contract="output",
            handler_kind="builtin",
            handler="intake",
            output_spec=WorkflowNodeOutputSpec(schema={"type": "object"}, sensitivity="internal", persist="inline"),
        ),
        WorkflowNodeSpec(
            id="pending_node",
            label="pending_node",
            agent="coordinator",
            description="pending",
            work="approve",
            input_contract="input",
            output_contract="output",
            handler_kind="plugin_tool",
            handler="demo_tool",
            checkpoint=True,
            input_bindings=pending_bindings,
            output_spec=WorkflowNodeOutputSpec(schema={"type": "object"}, sensitivity="internal", persist="inline"),
        ),
        WorkflowNodeSpec(
            id="after_node",
            label="after_node",
            agent="coordinator",
            description="after",
            work="after",
            input_contract="input",
            output_contract="output",
            handler_kind="plugin_tool",
            handler="after_tool",
            input_bindings=(
                WorkflowInputBinding(
                    target="later_value",
                    source=WorkflowValueSource(kind="node_output", node_id=source_for_following, path="/value"),
                    required=False,
                ),
            ),
        ),
    ]
    return WorkflowSpec(
        version="1.0",
        name="resume-workflow",
        revision="dev",
        start_node="start_node",
        terminal_nodes=["after_node"],
        nodes=nodes,
        edges=[
            WorkflowEdgeSpec(id="start_to_pending", from_node="start_node", to_node="pending_node"),
            WorkflowEdgeSpec(id="pending_to_after", from_node="pending_node", to_node="after_node"),
        ],
        protected_nodes=[],
    )


def _workspace():
    return tempfile.TemporaryDirectory()


if __name__ == "__main__":
    unittest.main()
