import json
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from reasoning_agent_template.workflow_checkpoints import (
    CHECKPOINT_DIRECTORY_NAME,
    DEFAULT_MAX_CHECKPOINT_BYTES,
    WORKFLOW_APPROVAL_CYCLE_DUPLICATE,
    WORKFLOW_APPROVAL_CYCLE_INVALID,
    WORKFLOW_CHECKPOINT_NODE_RESULT_DUPLICATE,
    WORKFLOW_CHECKPOINT_NODE_RESULT_INVALID,
    WORKFLOW_CHECKPOINT_NODE_RESULTS_VERSION,
    WORKFLOW_CHECKPOINT_VERSION,
    ApprovalDecisionRecord,
    ExecutionClaim,
    PendingApprovalRecord,
    WorkflowApprovalCycleRecord,
    WorkflowCheckpoint,
    WorkflowCheckpointError,
    WorkflowCheckpointStore,
    canonical_json_bytes,
    canonical_json_sha256,
    compute_workspace_fingerprint,
    compute_workflow_spec_hash,
    new_checkpoint_id,
    validate_checkpoint_transition,
)
from reasoning_agent_template.models import create_node_result
from reasoning_agent_template.workflow_node_result_checkpoints import snapshot_node_result


ROOT = Path(__file__).resolve().parents[1]
ZERO_HASH = "0" * 64
ONE_HASH = "1" * 64
TWO_HASH = "2" * 64
T0 = "2026-01-01T00:00:00Z"
T1 = "2026-01-01T00:00:01Z"
T2 = "2026-01-01T00:00:02Z"
T3 = "2026-01-01T00:00:03Z"


class WorkflowCheckpointTests(unittest.TestCase):
    def test_new_checkpoint_default_version_is_v3(self):
        checkpoint = _checkpoint()

        self.assertEqual(WORKFLOW_CHECKPOINT_VERSION, 3)
        self.assertEqual(checkpoint.checkpoint_version, 3)
        self.assertIn("node_result_records", checkpoint.to_dict())
        self.assertIn("approval_cycle_history", checkpoint.to_dict())

    def test_v3_empty_history_round_trip(self):
        checkpoint = _checkpoint(approval_cycle_history=())
        restored = WorkflowCheckpoint.from_dict(json.loads(json.dumps(checkpoint.to_dict(), sort_keys=True)))

        self.assertEqual(restored.approval_cycle_history, ())
        self.assertEqual(restored.to_dict()["approval_cycle_history"], [])

    def test_v3_multiple_cycle_round_trip(self):
        cycles = (_cycle_record(0), _cycle_record(1, request_id="request_2", execution_id="exec_2"))
        checkpoint = _checkpoint(approval_cycle_history=cycles)
        restored = WorkflowCheckpoint.from_dict(json.loads(json.dumps(checkpoint.to_dict(), sort_keys=True)))

        self.assertEqual(restored.approval_cycle_history, cycles)

    def test_v3_duplicate_cycle_index_rejected(self):
        with self.assertRaises(WorkflowCheckpointError) as ctx:
            _checkpoint(approval_cycle_history=(_cycle_record(0), _cycle_record(0, request_id="request_2", execution_id="exec_2")))

        self.assertEqual(ctx.exception.code, WORKFLOW_APPROVAL_CYCLE_INVALID)

    def test_v3_duplicate_request_id_rejected(self):
        with self.assertRaises(WorkflowCheckpointError) as ctx:
            _checkpoint(approval_cycle_history=(_cycle_record(0), _cycle_record(1, execution_id="exec_2")))

        self.assertEqual(ctx.exception.code, WORKFLOW_APPROVAL_CYCLE_DUPLICATE)

    def test_v3_duplicate_claim_id_rejected(self):
        with self.assertRaises(WorkflowCheckpointError) as ctx:
            _checkpoint(approval_cycle_history=(_cycle_record(0), _cycle_record(1, request_id="request_2")))

        self.assertEqual(ctx.exception.code, WORKFLOW_APPROVAL_CYCLE_DUPLICATE)

    def test_current_request_cannot_duplicate_history(self):
        with self.assertRaises(WorkflowCheckpointError) as ctx:
            _checkpoint(
                status="pending_approval",
                pending_node_id="node-1",
                pending_approval=_pending_record(request_id="request_1"),
                approval_cycle_history=(_cycle_record(0),),
            )

        self.assertEqual(ctx.exception.code, WORKFLOW_APPROVAL_CYCLE_DUPLICATE)

    def test_v3_missing_history_rejected(self):
        data = _checkpoint().to_dict()
        del data["approval_cycle_history"]

        with self.assertRaises(WorkflowCheckpointError) as ctx:
            WorkflowCheckpoint.from_dict(data)

        self.assertEqual(ctx.exception.code, "workflow_checkpoint_invalid")

    def test_v1_v2_history_field_rejected(self):
        for version in (1, WORKFLOW_CHECKPOINT_NODE_RESULTS_VERSION):
            data = _checkpoint(checkpoint_version=version).to_dict()
            data["approval_cycle_history"] = []
            with self.assertRaises(WorkflowCheckpointError):
                WorkflowCheckpoint.from_dict(data)

    def test_checkpoint_round_trip(self):
        checkpoint = _checkpoint()
        restored = WorkflowCheckpoint.from_dict(json.loads(json.dumps(checkpoint.to_dict(), sort_keys=True)))
        self.assertEqual(restored, checkpoint)
        self.assertEqual(restored.to_dict(), checkpoint.to_dict())

    def test_v2_empty_node_result_records_round_trip(self):
        checkpoint = _checkpoint(checkpoint_version=WORKFLOW_CHECKPOINT_NODE_RESULTS_VERSION, node_result_records=())
        restored = WorkflowCheckpoint.from_dict(json.loads(json.dumps(checkpoint.to_dict(), sort_keys=True)))

        self.assertEqual(restored.node_result_records, ())
        self.assertEqual(restored.to_dict()["node_result_records"], [])

    def test_v2_multiple_node_result_records_round_trip(self):
        records = (_node_record("first", output={"value": 1}), _node_record("second", output=None))
        checkpoint = _checkpoint(checkpoint_version=WORKFLOW_CHECKPOINT_NODE_RESULTS_VERSION, node_result_records=records)
        restored = WorkflowCheckpoint.from_dict(json.loads(json.dumps(checkpoint.to_dict(), sort_keys=True)))

        self.assertEqual(restored.node_result_records, records)

    def test_v2_node_result_record_order_is_preserved(self):
        checkpoint = _checkpoint(checkpoint_version=WORKFLOW_CHECKPOINT_NODE_RESULTS_VERSION, node_result_records=(_node_record("first"), _node_record("second")))
        restored = WorkflowCheckpoint.from_dict(checkpoint.to_dict())

        self.assertEqual([record.node_id for record in restored.node_result_records], ["first", "second"])

    def test_v2_duplicate_node_result_record_ids_rejected(self):
        with self.assertRaises(WorkflowCheckpointError) as ctx:
            _checkpoint(node_result_records=(_node_record("first"), _node_record("first")))

        self.assertEqual(ctx.exception.code, WORKFLOW_CHECKPOINT_NODE_RESULT_DUPLICATE)

    def test_v2_node_result_record_type_error_rejected(self):
        with self.assertRaises(WorkflowCheckpointError) as ctx:
            _checkpoint(node_result_records=[_node_record("first")])

        self.assertEqual(ctx.exception.code, WORKFLOW_CHECKPOINT_NODE_RESULT_INVALID)

    def test_v2_invalid_node_result_record_rejected(self):
        data = _checkpoint().to_dict()
        data["node_result_records"] = [{"not": "a checkpoint node result"}]

        with self.assertRaises(WorkflowCheckpointError) as ctx:
            WorkflowCheckpoint.from_dict(data)

        self.assertEqual(ctx.exception.code, WORKFLOW_CHECKPOINT_NODE_RESULT_INVALID)

    def test_v2_missing_node_result_records_rejected(self):
        data = _checkpoint().to_dict()
        del data["node_result_records"]

        with self.assertRaises(WorkflowCheckpointError) as ctx:
            WorkflowCheckpoint.from_dict(data)

        self.assertEqual(ctx.exception.code, "workflow_checkpoint_invalid")

    def test_v1_old_payload_still_loads_with_empty_records(self):
        legacy = _checkpoint(checkpoint_version=1).to_dict()
        restored = WorkflowCheckpoint.from_dict(legacy)

        self.assertEqual(restored.checkpoint_version, 1)
        self.assertEqual(restored.node_result_records, ())

    def test_v1_to_dict_does_not_output_node_result_records(self):
        legacy = _checkpoint(checkpoint_version=1)

        self.assertNotIn("node_result_records", legacy.to_dict())

    def test_v1_with_node_result_records_field_rejected(self):
        legacy = _checkpoint(checkpoint_version=1).to_dict()
        legacy["node_result_records"] = []

        with self.assertRaises(WorkflowCheckpointError) as ctx:
            WorkflowCheckpoint.from_dict(legacy)

        self.assertEqual(ctx.exception.code, "workflow_checkpoint_invalid")

    def test_pending_approval_round_trip(self):
        record = _pending_record()
        restored = PendingApprovalRecord.from_dict(json.loads(json.dumps(record.to_dict(), sort_keys=True)))
        self.assertEqual(restored, record)

    def test_approval_decision_round_trip(self):
        record = _decision_record("approved")
        restored = ApprovalDecisionRecord.from_dict(json.loads(json.dumps(record.to_dict(), sort_keys=True)))
        self.assertEqual(restored, record)

    def test_execution_claim_round_trip(self):
        record = _claim_record("claimed")
        restored = ExecutionClaim.from_dict(json.loads(json.dumps(record.to_dict(), sort_keys=True)))
        self.assertEqual(restored, record)

    def test_approval_cycle_record_round_trip_and_safe_summary(self):
        record = _cycle_record(0)
        restored = WorkflowApprovalCycleRecord.from_dict(json.loads(json.dumps(record.to_dict(), sort_keys=True)))

        self.assertEqual(restored, record)
        summary = restored.safe_to_dict()
        self.assertEqual(summary["cycle_index"], 0)
        self.assertEqual(summary["request_id"], "request_1")
        self.assertNotIn("payload_summary", summary)

    def test_approval_cycle_binding_mismatch_rejected(self):
        with self.assertRaises(WorkflowCheckpointError) as ctx:
            _cycle_record(0, decision_overrides={"payload_hash": ONE_HASH})

        self.assertEqual(ctx.exception.code, WORKFLOW_APPROVAL_CYCLE_INVALID)

    def test_approval_cycle_decision_must_be_approved(self):
        with self.assertRaises(WorkflowCheckpointError) as ctx:
            _cycle_record(0, approval_decision=_decision_record("denied"))

        self.assertEqual(ctx.exception.code, WORKFLOW_APPROVAL_CYCLE_INVALID)

    def test_approval_cycle_invalid_revision_range_rejected(self):
        with self.assertRaises(WorkflowCheckpointError) as ctx:
            _cycle_record(0, started_revision=2, ended_revision=2)

        self.assertEqual(ctx.exception.code, WORKFLOW_APPROVAL_CYCLE_INVALID)

    def test_unknown_checkpoint_field_rejected(self):
        data = _checkpoint().to_dict()
        data["extra"] = True
        with self.assertRaises(WorkflowCheckpointError) as ctx:
            WorkflowCheckpoint.from_dict(data)
        self.assertEqual(ctx.exception.code, "workflow_checkpoint_invalid")

    def test_unknown_nested_field_rejected(self):
        data = _checkpoint(
            status="pending_approval",
            pending_node_id="node-1",
            pending_approval=_pending_record(node_id="node-1"),
        ).to_dict()
        data["pending_approval"]["extra"] = "nope"
        with self.assertRaises(WorkflowCheckpointError) as ctx:
            WorkflowCheckpoint.from_dict(data)
        self.assertEqual(ctx.exception.field, "pending_approval")

    def test_unsupported_version_rejected(self):
        data = _checkpoint().to_dict()
        data["checkpoint_version"] = 4
        with self.assertRaises(WorkflowCheckpointError) as ctx:
            WorkflowCheckpoint.from_dict(data)
        self.assertEqual(ctx.exception.code, "workflow_checkpoint_version_unsupported")

    def test_bool_checkpoint_version_rejected(self):
        data = _checkpoint().to_dict()
        data["checkpoint_version"] = True

        with self.assertRaises(WorkflowCheckpointError) as ctx:
            WorkflowCheckpoint.from_dict(data)

        self.assertEqual(ctx.exception.code, "workflow_checkpoint_version_unsupported")

    def test_record_inline_none_round_trip(self):
        checkpoint = _checkpoint(node_result_records=(_node_record("first", output=None, persist="inline"),))
        restored = WorkflowCheckpoint.from_dict(json.loads(json.dumps(checkpoint.to_dict(), sort_keys=True)))

        self.assertTrue(restored.node_result_records[0].has_inline_output)
        self.assertIsNone(restored.node_result_records[0].inline_output)

    def test_record_safe_summary_does_not_leak_output_or_reference(self):
        checkpoint = _checkpoint(node_result_records=(_node_record("first", output={"secret": "PATIENT-123"}, persist="reference"),))
        safe = checkpoint.node_result_records[0].safe_to_dict()

        self.assertNotIn("PATIENT-123", json.dumps(safe))
        self.assertNotIn("output_reference", safe)

    def test_checkpoint_repr_and_error_do_not_leak_node_result_output_or_reference(self):
        checkpoint = _checkpoint(node_result_records=(_node_record("first", output={"secret": "PATIENT-123"}, persist="reference"),))
        self.assertNotIn("PATIENT-123", repr(checkpoint))
        self.assertNotIn("ref_secret", repr(checkpoint))

        data = checkpoint.to_dict()
        data["node_result_records"][0]["inline_output"] = {"secret": "PATIENT-123"}
        with self.assertRaises(WorkflowCheckpointError) as ctx:
            WorkflowCheckpoint.from_dict(data)
        self.assertNotIn("PATIENT-123", str(ctx.exception))
        self.assertNotIn("ref_secret", str(ctx.exception))

    def test_v2_node_result_records_participate_in_size_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = WorkflowCheckpointStore(root, max_checkpoint_bytes=600)
            checkpoint = _checkpoint(
                workspace_root=root,
                node_result_records=(_node_record("first", output="x" * 700, persist="inline"),),
            )
            with self.assertRaises(WorkflowCheckpointError) as ctx:
                store.create(checkpoint)

        self.assertEqual(ctx.exception.code, "workflow_checkpoint_too_large")

    def test_v2_node_result_records_participate_in_sensitive_scan(self):
        checkpoint = _checkpoint(node_result_records=(_node_record("first", output={"features": {"value": 1}}, persist="inline"),))

        with self.assertRaises(WorkflowCheckpointError):
            checkpoint.to_dict()

    def test_invalid_status_rejected(self):
        data = _checkpoint().to_dict()
        data["status"] = "paused"
        with self.assertRaises(WorkflowCheckpointError):
            WorkflowCheckpoint.from_dict(data)

    def test_invalid_identifier_rejected(self):
        with self.assertRaises(WorkflowCheckpointError):
            _checkpoint(checkpoint_id="../escape")

    def test_path_separator_identifier_rejected(self):
        with self.assertRaises(WorkflowCheckpointError):
            _checkpoint(workflow_run_id="bad/run")

    def test_invalid_hash_rejected(self):
        with self.assertRaises(WorkflowCheckpointError):
            _checkpoint(workspace_fingerprint="abc")

    def test_naive_timestamp_rejected(self):
        with self.assertRaises(WorkflowCheckpointError):
            _checkpoint(created_at="2026-01-01T00:00:00")

    def test_invalid_timestamp_order_rejected(self):
        with self.assertRaises(WorkflowCheckpointError):
            _checkpoint(created_at=T1, updated_at=T0)

    def test_bool_rejected_for_revision(self):
        with self.assertRaises(WorkflowCheckpointError):
            _checkpoint(revision=True)

    def test_bool_rejected_for_node_index(self):
        with self.assertRaises(WorkflowCheckpointError):
            _checkpoint(next_node_index=True)

    def test_duplicate_completed_node_ids_rejected(self):
        with self.assertRaises(WorkflowCheckpointError):
            _checkpoint(completed_node_ids=["node-1", "node-1"])

    def test_pending_status_requires_pending_record(self):
        with self.assertRaises(WorkflowCheckpointError):
            _checkpoint(status="pending_approval", pending_node_id="node-1")

    def test_v2_pending_status_allows_pending_decision_record(self):
        checkpoint = _checkpoint(
            checkpoint_version=WORKFLOW_CHECKPOINT_NODE_RESULTS_VERSION,
            status="pending_approval",
            pending_node_id="node-1",
            pending_approval=_pending_record(node_id="node-1"),
            approval_decision=_decision_record("pending", node_id="node-1"),
        )

        restored = WorkflowCheckpoint.from_dict(json.loads(json.dumps(checkpoint.to_dict(), sort_keys=True)))

        self.assertEqual(restored.approval_decision.status, "pending")

    def test_v3_pending_status_rejects_pending_decision_record(self):
        with self.assertRaises(WorkflowCheckpointError):
            _checkpoint(
                status="pending_approval",
                pending_node_id="node-1",
                pending_approval=_pending_record(node_id="node-1"),
                approval_decision=_decision_record("pending", node_id="node-1"),
            )

    def test_executing_status_requires_claim(self):
        with self.assertRaises(WorkflowCheckpointError):
            _checkpoint(status="executing_tool", pending_node_id="node-1", approval_decision=_decision_record("approved"))

    def test_pending_to_executing_transition_is_allowed_for_atomic_claim(self):
        validate_checkpoint_transition("pending_approval", "executing_tool")

    def test_executing_status_requires_pending_approval_binding(self):
        with self.assertRaises(WorkflowCheckpointError):
            _checkpoint(
                status="executing_tool",
                pending_node_id="node-1",
                approval_decision=_decision_record("approved"),
                execution_claim=_claim_record("claimed"),
            )

    def test_executing_status_rejects_decision_binding_mismatch(self):
        with self.assertRaises(WorkflowCheckpointError) as ctx:
            _checkpoint(
                status="executing_tool",
                pending_node_id="node-1",
                pending_approval=_pending_record(node_id="node-1", payload_hash=ZERO_HASH),
                approval_decision=_decision_record("approved", node_id="node-1", payload_hash=ONE_HASH),
                execution_claim=_claim_record("claimed", node_id="node-1"),
            )

        self.assertEqual(ctx.exception.field, "approval_decision")

    def test_executing_status_rejects_claim_revision_mismatch(self):
        with self.assertRaises(WorkflowCheckpointError) as ctx:
            _checkpoint(
                status="executing_tool",
                pending_node_id="node-1",
                pending_approval=_pending_record(node_id="node-1"),
                approval_decision=_decision_record("approved", node_id="node-1", checkpoint_revision=1),
                execution_claim=_claim_record("claimed", node_id="node-1", claim_revision=2),
            )

        self.assertEqual(ctx.exception.field, "execution_claim")

    def test_pending_to_executing_save_writes_decision_and_claim_atomically(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = WorkflowCheckpointStore(root)
            pending = store.create(
                _checkpoint(
                    workspace_root=root,
                    status="pending_approval",
                    pending_node_id="node-1",
                    pending_approval=_pending_record(node_id="node-1"),
                )
            )
            saved = store.save(
                replace(
                    pending,
                    revision=1,
                    status="executing_tool",
                    approval_decision=_decision_record("approved", node_id="node-1", checkpoint_revision=1),
                    execution_claim=_claim_record("claimed", node_id="node-1", claim_revision=1),
                ),
                expected_revision=1,
            )

        self.assertEqual(saved.status, "executing_tool")
        self.assertEqual(saved.revision, 2)
        self.assertEqual(saved.approval_decision.status, "approved")
        self.assertEqual(saved.execution_claim.status, "claimed")

    def test_completed_status_rejects_active_claim(self):
        with self.assertRaises(WorkflowCheckpointError):
            _checkpoint(
                status="completed",
                pending_node_id="node-1",
                approval_decision=_decision_record("approved"),
                execution_claim=_claim_record("claimed"),
            )

    def test_v3_completed_allows_archived_history_and_clear_active_fields(self):
        checkpoint = _checkpoint(status="completed", next_node_index=1, completed_node_ids=["node-1"], approval_cycle_history=(_cycle_record(0),))

        self.assertIsNone(checkpoint.pending_approval)
        self.assertIsNone(checkpoint.approval_decision)
        self.assertIsNone(checkpoint.execution_claim)

    def test_v3_failed_rejects_active_approval_fields(self):
        with self.assertRaises(WorkflowCheckpointError):
            _checkpoint(
                status="failed",
                last_error_code="safe_error",
                pending_node_id="node-1",
                pending_approval=_pending_record(),
                approval_decision=_decision_record("approved"),
                execution_claim=_claim_record("claimed"),
            )

    def test_denied_preserves_current_denied_fields(self):
        checkpoint = _checkpoint(
            status="denied",
            pending_node_id="node-1",
            pending_approval=_pending_record(),
            approval_decision=_decision_record("denied"),
        )

        self.assertEqual(checkpoint.approval_decision.status, "denied")
        self.assertIsNone(checkpoint.execution_claim)

    def test_failed_status_requires_error_code(self):
        with self.assertRaises(WorkflowCheckpointError):
            _checkpoint(status="failed")

    def test_payload_field_rejected(self):
        with self.assertRaises(WorkflowCheckpointError):
            _checkpoint(action_results=[{"payload": {"value": "secret"}}])

    def test_nested_raw_input_rejected(self):
        with self.assertRaises(WorkflowCheckpointError):
            _checkpoint(stage_events=[{"outer": {"raw_input": "secret"}}])

    def test_input_echo_rejected(self):
        with self.assertRaises(WorkflowCheckpointError):
            _checkpoint(action_results=[{"meta": {"input_echo": "secret"}}])

    def test_features_value_field_rejected(self):
        with self.assertRaises(WorkflowCheckpointError):
            _checkpoint(stage_events=[{"details": {"features": {"a": 1}}}])

    def test_prediction_field_rejected(self):
        with self.assertRaises(WorkflowCheckpointError):
            _checkpoint(stage_events=[{"prediction": {"label": "high"}}])

    def test_model_path_field_rejected(self):
        with self.assertRaises(WorkflowCheckpointError):
            _checkpoint(stage_events=[{"trace": {"model_path": r"C:\tmp\model.joblib"}}])

    def test_payload_hash_allowed(self):
        checkpoint = _checkpoint(action_results=[{"payload_hash": ZERO_HASH, "status": "ok"}])
        self.assertEqual(checkpoint.action_results[0]["payload_hash"], ZERO_HASH)

    def test_safe_action_result_strings_round_trip(self):
        checkpoint = _checkpoint(action_results=["plugin_tool node tool_node requested handler demo_tool"])
        restored = WorkflowCheckpoint.from_dict(json.loads(json.dumps(checkpoint.to_dict(), sort_keys=True)))
        self.assertEqual(restored.action_results, checkpoint.action_results)

    def test_payload_summary_allowed(self):
        record = _pending_record(
            payload_summary={
                "type": "object",
                "key_count": 2,
                "top_level_keys": ["payload_hash", "value"],
                "missing_features": ["afp_ng_ml"],
                "features_used": ["tumor_size_cm"],
                "model_name": "hcc_pathological_grade_rf",
                "model_version": "1",
                "artifact_id": "artifact-1",
                "prediction_status": "pending",
            }
        )
        self.assertEqual(record.to_dict()["payload_summary"]["key_count"], 2)

    def test_missing_features_allowed(self):
        record = _pending_record(payload_summary={"type": "object", "key_count": 0, "top_level_keys": [], "missing_features": []})
        self.assertEqual(record.payload_summary["missing_features"], [])

    def test_features_used_allowed(self):
        record = _pending_record(payload_summary={"type": "object", "key_count": 1, "top_level_keys": ["features_used"], "features_used": ["tumor_size_cm"]})
        self.assertEqual(record.payload_summary["features_used"], ["tumor_size_cm"])

    def test_canonical_hash_is_key_order_stable(self):
        left = {"b": 2, "a": 1}
        right = {"a": 1, "b": 2}
        self.assertEqual(canonical_json_sha256(left), canonical_json_sha256(right))
        self.assertEqual(compute_workflow_spec_hash(left), compute_workflow_spec_hash(right))

    def test_canonical_hash_changes_on_value_change(self):
        self.assertNotEqual(canonical_json_sha256({"a": 1}), canonical_json_sha256({"a": 2}))

    def test_workflow_spec_hash_is_stable(self):
        spec = {"name": "workflow", "nodes": [{"id": "start"}], "version": "1.0"}
        self.assertEqual(compute_workflow_spec_hash(spec), compute_workflow_spec_hash(json.loads(json.dumps(spec))))

    def test_workflow_spec_hash_changes_on_spec_change(self):
        base = {"name": "workflow", "nodes": [{"id": "start"}], "version": "1.0"}
        changed = {"name": "workflow", "nodes": [{"id": "start", "handler": "different"}], "version": "1.0"}
        self.assertNotEqual(compute_workflow_spec_hash(base), compute_workflow_spec_hash(changed))

    def test_non_finite_json_rejected(self):
        with self.assertRaises(ValueError):
            canonical_json_bytes({"value": float("nan")})

    def test_custom_object_rejected(self):
        with self.assertRaises(TypeError):
            canonical_json_bytes({"value": object()})

    def test_valid_state_transitions(self):
        for previous, next_status in [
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
        ]:
            validate_checkpoint_transition(previous, next_status)

    def test_invalid_state_transition_rejected(self):
        with self.assertRaises(WorkflowCheckpointError):
            validate_checkpoint_transition("created", "completed")

    def test_terminal_state_transition_rejected(self):
        with self.assertRaises(WorkflowCheckpointError):
            validate_checkpoint_transition("completed", "running")

    def test_store_constructor_creates_no_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = WorkflowCheckpointStore(root)
            self.assertFalse((root / CHECKPOINT_DIRECTORY_NAME).exists())
            self.assertEqual(store.workspace_root, root.resolve())

    def test_create_persists_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = WorkflowCheckpointStore(Path(tmp))
            checkpoint = _checkpoint(workspace_root=Path(tmp))
            persisted = store.create(checkpoint)
            loaded = store.load(checkpoint.checkpoint_id)
            self.assertTrue((Path(tmp) / CHECKPOINT_DIRECTORY_NAME).exists())

        self.assertEqual(persisted.revision, 1)
        self.assertEqual(loaded, persisted)

    def test_create_returns_revision_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = WorkflowCheckpointStore(Path(tmp))
            persisted = store.create(_checkpoint(workspace_root=Path(tmp)))
        self.assertEqual(persisted.revision, 1)

    def test_create_allows_initial_pending_approval_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = WorkflowCheckpointStore(root)
            checkpoint = _checkpoint(
                workspace_root=root,
                status="pending_approval",
                pending_node_id="node-1",
                pending_approval=_pending_record(node_id="node-1"),
            )
            persisted = store.create(checkpoint)

        self.assertEqual(persisted.status, "pending_approval")
        self.assertEqual(persisted.revision, 1)

    def test_create_does_not_mutate_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = WorkflowCheckpointStore(root)
            checkpoint = _checkpoint(workspace_root=root)
            before = checkpoint.to_dict()
            store.create(checkpoint)
            self.assertEqual(checkpoint.to_dict(), before)

    def test_duplicate_create_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = WorkflowCheckpointStore(root)
            checkpoint = _checkpoint(workspace_root=root)
            store.create(checkpoint)
            with self.assertRaises(WorkflowCheckpointError) as ctx:
                store.create(checkpoint)
        self.assertEqual(ctx.exception.code, "workflow_checkpoint_revision_conflict")

    def test_load_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = WorkflowCheckpointStore(root)
            checkpoint = _checkpoint(
                workspace_root=root,
                status="pending_approval",
                pending_node_id="node-1",
                pending_approval=_pending_record(workflow_run_id="workflow_run_1", node_id="node-1"),
            )
            store.create(replace(checkpoint, status="created", pending_approval=None, pending_node_id=None, approval_decision=None, execution_claim=None))
            running = store.save(replace(checkpoint, revision=1, status="running", pending_approval=None, pending_node_id=None, approval_decision=None, execution_claim=None), expected_revision=1)
            saved = store.save(
                replace(
                    running,
                    revision=2,
                    status="pending_approval",
                    pending_node_id="node-1",
                    pending_approval=_pending_record(workflow_run_id="workflow_run_1", node_id="node-1"),
                ),
                expected_revision=2,
            )
            loaded = store.load(checkpoint.checkpoint_id)

        self.assertEqual(saved, loaded)
        self.assertIsInstance(loaded.pending_approval, PendingApprovalRecord)

    def test_missing_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = WorkflowCheckpointStore(Path(tmp))
            with self.assertRaises(WorkflowCheckpointError) as ctx:
                store.load("missing")
        self.assertEqual(ctx.exception.code, "workflow_checkpoint_not_found")

    def test_save_increments_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = WorkflowCheckpointStore(root)
            checkpoint = store.create(_checkpoint(workspace_root=root))
            saved = store.save(replace(checkpoint, revision=1, status="running"), expected_revision=1)
        self.assertEqual(saved.revision, 2)
        self.assertEqual(saved.status, "running")

    def test_save_does_not_mutate_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = WorkflowCheckpointStore(root)
            checkpoint = store.create(_checkpoint(workspace_root=root))
            candidate = replace(checkpoint, revision=1, status="running")
            before = candidate.to_dict()
            store.save(candidate, expected_revision=1)
            self.assertEqual(candidate.to_dict(), before)

    def test_stale_revision_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = WorkflowCheckpointStore(root)
            checkpoint = store.create(_checkpoint(workspace_root=root))
            candidate = replace(checkpoint, revision=1, status="running")
            store.save(candidate, expected_revision=1)
            with self.assertRaises(WorkflowCheckpointError) as ctx:
                store.save(candidate, expected_revision=1)
        self.assertEqual(ctx.exception.code, "workflow_checkpoint_revision_conflict")

    def test_workflow_run_id_change_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = WorkflowCheckpointStore(root)
            checkpoint = store.create(_checkpoint(workspace_root=root))
            candidate = replace(checkpoint, revision=1, status="running", workflow_run_id="workflow_run_other")
            with self.assertRaises(WorkflowCheckpointError) as ctx:
                store.save(candidate, expected_revision=1)
        self.assertEqual(ctx.exception.code, "workflow_checkpoint_revision_conflict")

    def test_spec_hash_change_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = WorkflowCheckpointStore(root)
            checkpoint = store.create(_checkpoint(workspace_root=root))
            candidate = replace(checkpoint, revision=1, status="running", workflow_spec_hash=TWO_HASH)
            with self.assertRaises(WorkflowCheckpointError) as ctx:
                store.save(candidate, expected_revision=1)
        self.assertEqual(ctx.exception.code, "workflow_checkpoint_revision_conflict")

    def test_workspace_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp_a, tempfile.TemporaryDirectory() as tmp_b:
            root_a = Path(tmp_a)
            root_b = Path(tmp_b)
            store_a = WorkflowCheckpointStore(root_a)
            store_b = WorkflowCheckpointStore(root_b)
            checkpoint = _checkpoint(workspace_root=root_a)
            path = store_b._checkpoint_path(checkpoint.checkpoint_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(replace(checkpoint, workspace_fingerprint=store_a.workspace_fingerprint).to_dict(), sort_keys=True), encoding="utf-8")
            with self.assertRaises(WorkflowCheckpointError) as ctx:
                store_b.load(checkpoint.checkpoint_id)
        self.assertEqual(ctx.exception.code, "workflow_checkpoint_workspace_mismatch")

    def test_corrupt_json_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = WorkflowCheckpointStore(Path(tmp))
            path = store._checkpoint_path("chk_corrupt")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{not-json", encoding="utf-8")
            with self.assertRaises(WorkflowCheckpointError) as ctx:
                store.load("chk_corrupt")
        self.assertEqual(ctx.exception.code, "workflow_checkpoint_corrupt")

    def test_oversized_file_rejected_before_json_parse(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = WorkflowCheckpointStore(Path(tmp), max_checkpoint_bytes=32)
            path = store._checkpoint_path("chk_big")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{" + "\"x\":0," * 100 + "}", encoding="utf-8")
            with self.assertRaises(WorkflowCheckpointError) as ctx:
                store.load("chk_big")
        self.assertEqual(ctx.exception.code, "workflow_checkpoint_too_large")

    def test_oversized_write_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = WorkflowCheckpointStore(root, max_checkpoint_bytes=64)
            checkpoint = _checkpoint(
                workspace_root=root,
                action_results=[{"kind": "summary", "value": "x" * 200}],
            )
            with self.assertRaises(WorkflowCheckpointError) as ctx:
                store.create(checkpoint)
        self.assertEqual(ctx.exception.code, "workflow_checkpoint_too_large")

    def test_atomic_write_leaves_no_temp_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = WorkflowCheckpointStore(root)
            store.create(_checkpoint(workspace_root=root))
            temp_files = list((root / CHECKPOINT_DIRECTORY_NAME).glob("*.tmp"))
        self.assertEqual(temp_files, [])

    def test_failed_write_preserves_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = WorkflowCheckpointStore(root)
            checkpoint = store.create(_checkpoint(workspace_root=root))
            candidate = replace(checkpoint, revision=1, status="running")
            with patch("reasoning_agent_template.workflow_checkpoints.os.replace", side_effect=OSError("boom")):
                with self.assertRaises(WorkflowCheckpointError) as ctx:
                    store.save(candidate, expected_revision=1)
            loaded = store.load(checkpoint.checkpoint_id)
        self.assertEqual(ctx.exception.code, "workflow_checkpoint_write_failed")
        self.assertEqual(loaded.status, "created")

    def test_checkpoint_path_stays_under_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = WorkflowCheckpointStore(Path(tmp))
            path = store._checkpoint_path("chk_safe")
            self.assertTrue(path.resolve().is_relative_to(Path(tmp).resolve()))

    def test_path_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = WorkflowCheckpointStore(Path(tmp))
            with self.assertRaises(WorkflowCheckpointError):
                store._checkpoint_path("../escape")

    def test_symlink_escape_rejected_or_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = WorkflowCheckpointStore(root)
            external = root / f"workflow_checkpoint_external_{new_checkpoint_id()}.json"
            external.write_text("{}", encoding="utf-8")
            link = store._checkpoint_path("chk_link")
            link.parent.mkdir(parents=True, exist_ok=True)
            try:
                link.symlink_to(external)
            except OSError as exc:
                self.skipTest(f"symlink creation is unavailable: {exc}")
            with self.assertRaises(WorkflowCheckpointError) as ctx:
                store.load("chk_link")
        self.assertEqual(ctx.exception.code, "workflow_checkpoint_symlink_escape")

    def test_concurrent_stale_save_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = WorkflowCheckpointStore(root)
            checkpoint = store.create(_checkpoint(workspace_root=root))
            candidate = replace(checkpoint, revision=1, status="running")
            barrier = threading.Barrier(2)
            results: list[tuple[str, str | None]] = []

            def worker():
                try:
                    barrier.wait()
                    store.save(candidate, expected_revision=1)
                    results.append(("ok", None))
                except Exception as exc:  # noqa: BLE001
                    results.append(("error", getattr(exc, "code", exc.__class__.__name__)))

            threads = [threading.Thread(target=worker) for _ in range(2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

        self.assertEqual(sorted(results), [("error", "workflow_checkpoint_revision_conflict"), ("ok", None)])

    def test_checkpoint_json_contains_no_workspace_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = WorkflowCheckpointStore(root)
            store.create(_checkpoint(workspace_root=root))
            text = (store._checkpoint_path("chk_1").read_text(encoding="utf-8"))
        self.assertNotIn(str(root.resolve()), text)

    def test_checkpoint_json_contains_no_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = WorkflowCheckpointStore(root)
            checkpoint = _checkpoint(
                workspace_root=root,
                status="pending_approval",
                pending_node_id="node-1",
                pending_approval=_pending_record(workflow_run_id="workflow_run_1", node_id="node-1"),
            )
            store.create(replace(checkpoint, status="created", pending_approval=None, pending_node_id=None, approval_decision=None, execution_claim=None))
            running = store.save(
                replace(checkpoint, revision=1, status="running", pending_approval=None, pending_node_id=None),
                expected_revision=1,
            )
            store.save(
                replace(
                    running,
                    revision=2,
                    status="pending_approval",
                    pending_node_id="node-1",
                    pending_approval=_pending_record(workflow_run_id="workflow_run_1", node_id="node-1"),
                ),
                expected_revision=2,
            )
            text = store._checkpoint_path(checkpoint.checkpoint_id).read_text(encoding="utf-8")
        self.assertNotIn('"payload":', text)
        self.assertNotIn('"raw_input":', text)

    def test_evidence_ledger_is_unchanged(self):
        ledger = ROOT / "evidence" / "ledger.jsonl"
        before = ledger.read_text(encoding="utf-8") if ledger.exists() else None
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = WorkflowCheckpointStore(root)
            store.create(_checkpoint(workspace_root=root))
        after = ledger.read_text(encoding="utf-8") if ledger.exists() else None
        self.assertEqual(before, after)


def _checkpoint(*, workspace_root: Path | None = None, **overrides):
    root = workspace_root or ROOT
    data = {
        "action_results": [],
        "approval_decision": None,
        "checkpoint_id": "chk_1",
        "checkpoint_version": WORKFLOW_CHECKPOINT_VERSION,
        "completed_node_ids": [],
        "created_at": T0,
        "execution_claim": None,
        "failed_node_id": None,
        "last_error_code": None,
        "last_error_message": None,
        "node_result_records": (),
        "next_node_index": 0,
        "pending_approval": None,
        "pending_node_id": None,
        "revision": 0,
        "stage_events": [],
        "status": "created",
        "updated_at": T0,
        "verification_notes": [],
        "workflow_run_id": "workflow_run_1",
        "workflow_spec_hash": compute_workflow_spec_hash({"name": "workflow", "nodes": [{"id": "node-1"}], "version": "1.0"}),
        "workspace_fingerprint": compute_workspace_fingerprint(root),
    }
    data.update(overrides)
    return WorkflowCheckpoint(**data)


def _node_record(node_id: str, *, output=None, persist="hash"):
    result = create_node_result(
        node_id=node_id,
        status="completed",
        output=output,
        output_schema={"type": "object"} if isinstance(output, dict) else None,
        sensitivity="internal",
        persist=persist,
        created_at=T0,
    )
    return snapshot_node_result(result, reference_writer=lambda _output, _metadata: "ref_secret")


def _pending_record(**overrides):
    data = {
        "approval_action": "execute_runtime_tool",
        "created_at": T0,
        "node_id": "node-1",
        "payload_hash": ZERO_HASH,
        "payload_summary": {"key_count": 1, "top_level_keys": ["value"], "type": "object"},
        "request_id": "request_1",
        "risk_level": "medium",
        "schema_hash": ONE_HASH,
        "status": "pending",
        "tool_name": "demo_tool",
        "workflow_run_id": "workflow_run_1",
    }
    data.update(overrides)
    return PendingApprovalRecord(**data)


def _decision_record(status: str, **overrides):
    data = {
        "approval_action": "execute_runtime_tool",
        "checkpoint_id": "chk_1",
        "checkpoint_revision": 1,
        "decided_at": T1,
        "decided_by": "reviewer" if status in {"approved", "denied"} else None,
        "node_id": "node-1",
        "payload_hash": ZERO_HASH,
        "reason": "safe approval",
        "request_id": "request_1",
        "risk_level": "medium",
        "schema_hash": ONE_HASH,
        "status": status,
        "tool_name": "demo_tool",
        "workflow_run_id": "workflow_run_1",
    }
    data.update(overrides)
    return ApprovalDecisionRecord(**data)


def _claim_record(status: str, **overrides):
    data = {
        "claimed_at": T1,
        "checkpoint_id": "chk_1",
        "claim_revision": 1,
        "consumed_at": T2 if status == "completed" else None,
        "execution_id": "exec_1",
        "lease_expires_at": T3,
        "node_id": "node-1",
        "result_hash": ZERO_HASH if status == "completed" else None,
        "status": status,
    }
    data.update(overrides)
    return ExecutionClaim(**data)


def _cycle_record(
    cycle_index: int,
    *,
    request_id: str = "request_1",
    execution_id: str = "exec_1",
    approval_decision=None,
    decision_overrides=None,
    started_revision: int = 1,
    ended_revision: int = 2,
    cycle_status: str = "completed",
):
    pending = _pending_record(request_id=request_id)
    decision = approval_decision or _decision_record("approved", request_id=request_id, **(decision_overrides or {}))
    claim = _claim_record("completed", execution_id=execution_id, claim_revision=decision.checkpoint_revision)
    return WorkflowApprovalCycleRecord(
        cycle_version=1,
        cycle_index=cycle_index,
        pending_approval=pending,
        approval_decision=decision,
        execution_claim=claim,
        cycle_status=cycle_status,
        started_revision=started_revision,
        ended_revision=ended_revision,
        completed_at=T2,
        next_node_index_after=cycle_index + 1,
        error_code=None,
    )


if __name__ == "__main__":
    unittest.main()
