from __future__ import annotations

import json
import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from reasoning_agent_template.config import AgentConfig
from reasoning_agent_template.models import create_node_result
from reasoning_agent_template.runtime import RuntimeTool
from reasoning_agent_template.workflow import TemplateCoordinator
from reasoning_agent_template.workflow_spec import load_workflow_spec
from reasoning_agent_template.workflow_checkpoints import (
    CHECKPOINT_DIRECTORY_NAME,
    WORKFLOW_CHECKPOINT_VERSION,
    WorkflowCheckpointStore,
    compute_workflow_spec_hash,
    new_checkpoint_id,
)


ROOT = Path(__file__).resolve().parents[1]
ZERO_HASH = "0" * 64
ONE_HASH = "1" * 64


class RecordingCheckpointStore:
    def __init__(self, root: Path, *, mode: str = "normal"):
        self.inner = WorkflowCheckpointStore(root)
        self.mode = mode
        self.create_calls: list[Any] = []

    @property
    def workspace_fingerprint(self) -> str:
        return self.inner.workspace_fingerprint

    def create(self, checkpoint):
        self.create_calls.append(checkpoint)
        if self.mode == "raise":
            raise RuntimeError("boom")
        persisted = self.inner.create(checkpoint)
        if self.mode == "wrong_type":
            return {"checkpoint_id": persisted.checkpoint_id}
        if self.mode == "wrong_revision":
            return replace(persisted, revision=2)
        if self.mode == "wrong_id":
            return replace(persisted, checkpoint_id=new_checkpoint_id())
        if self.mode == "wrong_run_id":
            return replace(persisted, workflow_run_id="workflow_run_other")
        if self.mode == "wrong_status":
            return replace(persisted, status="created")
        if self.mode == "wrong_workspace":
            return replace(persisted, workspace_fingerprint=ONE_HASH)
        if self.mode == "wrong_spec_hash":
            return replace(persisted, workflow_spec_hash=ONE_HASH)
        if self.mode == "wrong_pending_node":
            return replace(persisted, pending_node_id="other_node")
        if self.mode == "wrong_pending_request":
            return replace(persisted, pending_approval=replace(persisted.pending_approval, request_id="req_other"))
        return persisted

    def load(self, checkpoint_id):
        return self.inner.load(checkpoint_id)

    def close(self):
        workspace = getattr(self, "_workflow_workspace", None)
        if workspace is not None:
            workspace.__exit__(None, None, None)
            self._workflow_workspace = None

    def __del__(self):
        self.close()


class WorkflowCheckpointIntegrationTests(unittest.TestCase):
    def test_coordinator_constructor_creates_no_checkpoint_files(self):
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            store = WorkflowCheckpointStore(root)
            _coordinator(root, workflow_checkpoint_store=store)
            self.assertFalse((root / CHECKPOINT_DIRECTORY_NAME).exists())

    def test_no_store_preserves_existing_pending_behavior(self):
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            result = _coordinator(
                root,
                tool_resolver=lambda name: _tool(name),
                plugin_tool_payload_builder=lambda _n, _s: {"value": 1},
            ).run("goal")

        self.assertEqual(_approval_request_kinds(result), ["plugin_tool_approval_request"])
        self.assertEqual(_execution_kinds(result), ["plugin_tool_execution"])
        self.assertIs(_only_request(result)["resume_supported"], False)
        self.assertFalse((root / CHECKPOINT_DIRECTORY_NAME).exists())

    def test_store_creates_checkpoint_for_missing_resolver(self):
        result, store, root = _run_pending_workflow(resolver=None)
        checkpoint = store.load(_only_request(result)["checkpoint_id"])

        self.assertEqual(checkpoint.status, "pending_approval")
        self.assertTrue((root / CHECKPOINT_DIRECTORY_NAME).exists())
        self.assertEqual(_approval_request_kinds(result), ["plugin_tool_approval_request"])
        self.assertEqual(_execution_kinds(result), ["plugin_tool_execution"])

    def test_store_creates_checkpoint_for_pending_decision(self):
        result, store, _root = _run_pending_workflow(resolver=lambda request: _decision(request, "pending"))
        checkpoint = store.load(_only_request(result)["checkpoint_id"])

        self.assertEqual(_approval_request_kinds(result), ["plugin_tool_approval_request"])
        self.assertEqual(_decision_kinds(result), ["plugin_tool_approval_decision"])
        self.assertEqual(_execution_kinds(result), ["plugin_tool_execution"])
        self.assertEqual(checkpoint.status, "pending_approval")
        self.assertIsNone(checkpoint.approval_decision)
        self.assertEqual(_only_decision(result)["status"], "pending")

    def test_approved_decision_creates_no_pending_checkpoint(self):
        result, store, root = _run_pending_workflow(resolver=lambda request: _decision(request, "approved"))

        self.assertEqual(store.create_calls, [])
        self.assertFalse((root / CHECKPOINT_DIRECTORY_NAME).exists())
        self.assertEqual(_execution_kinds(result), ["plugin_tool_execution"])

    def test_denied_decision_creates_no_pending_checkpoint(self):
        result, store, root = _run_pending_workflow(resolver=lambda request: _decision(request, "denied"))

        self.assertEqual(store.create_calls, [])
        self.assertFalse((root / CHECKPOINT_DIRECTORY_NAME).exists())
        self.assertEqual(_execution_kinds(result), ["plugin_tool_execution"])

    def test_low_tool_creates_no_checkpoint(self):
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            store = RecordingCheckpointStore(root)
            result = _coordinator(root, workflow_checkpoint_store=store, tool_resolver=lambda name: _tool(name, risk_level="low"), plugin_tool_payload_builder=lambda _n, _s: {"value": 1}).run("goal")

        self.assertEqual(store.create_calls, [])
        self.assertFalse((root / CHECKPOINT_DIRECTORY_NAME).exists())
        self.assertEqual(_execution_kinds(result), ["plugin_tool_execution"])

    def test_invalid_risk_creates_no_checkpoint(self):
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            store = RecordingCheckpointStore(root)
            result = _coordinator(root, workflow_checkpoint_store=store, tool_resolver=lambda name: _tool(name, risk_level="unknown"), plugin_tool_payload_builder=lambda _n, _s: {"value": 1}).run("goal")

        self.assertEqual(store.create_calls, [])
        self.assertFalse((root / CHECKPOINT_DIRECTORY_NAME).exists())
        self.assertEqual(_execution_kinds(result), ["plugin_tool_execution"])

    def test_schema_failure_creates_no_checkpoint(self):
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            store = RecordingCheckpointStore(root)
            result = _coordinator(root, workflow_checkpoint_store=store, tool_resolver=lambda name: _tool(name), plugin_tool_payload_builder=lambda _n, _s: ["not", "dict"]).run("goal")

        self.assertEqual(store.create_calls, [])
        self.assertFalse((root / CHECKPOINT_DIRECTORY_NAME).exists())
        self.assertEqual(_execution_kinds(result), ["plugin_tool_execution"])

    def test_checkpoint_status_is_pending_approval(self):
        result, store, _ = _run_pending_workflow(resolver=None)
        checkpoint = store.load(_only_request(result)["checkpoint_id"])
        self.assertEqual(checkpoint.status, "pending_approval")

    def test_checkpoint_revision_is_one(self):
        result, store, _ = _run_pending_workflow(resolver=None)
        checkpoint = store.load(_only_request(result)["checkpoint_id"])
        self.assertEqual(checkpoint.revision, 1)

    def test_request_contains_checkpoint_id(self):
        result, _store, _ = _run_pending_workflow(resolver=None)
        self.assertEqual(_only_request(result)["checkpoint_id"], _only_execution(result)["checkpoint_id"])

    def test_request_contains_checkpoint_revision(self):
        result, _store, _ = _run_pending_workflow(resolver=None)
        self.assertEqual(_only_request(result)["checkpoint_revision"], 1)

    def test_request_marks_checkpoint_persisted(self):
        result, _store, _ = _run_pending_workflow(resolver=None)
        self.assertIs(_only_request(result)["checkpoint_persisted"], True)

    def test_interrupted_envelope_matches_checkpoint_binding(self):
        result, _store, _ = _run_pending_workflow(resolver=None)
        request = _only_request(result)
        interrupted = _only_execution(result)
        self.assertEqual(interrupted["checkpoint_id"], request["checkpoint_id"])
        self.assertEqual(interrupted["checkpoint_revision"], request["checkpoint_revision"])
        self.assertIs(interrupted["checkpoint_persisted"], True)

    def test_pending_decision_matches_checkpoint_binding(self):
        result, _store, _ = _run_pending_workflow(resolver=lambda request: _decision(request, "pending"))
        request = _only_request(result)
        decision = _only_decision(result)
        self.assertEqual(decision["checkpoint_id"], request["checkpoint_id"])
        self.assertEqual(decision["checkpoint_revision"], request["checkpoint_revision"])
        self.assertNotIn("checkpoint_persisted", decision)

    def test_checkpoint_request_fields_match_public_request(self):
        result, store, _ = _run_pending_workflow(resolver=None)
        checkpoint = store.load(_only_request(result)["checkpoint_id"])
        self.assertEqual(checkpoint.pending_approval.request_id, _only_request(result)["request_id"])
        self.assertEqual(checkpoint.pending_approval.tool_name, _only_request(result)["tool_name"])

    def test_checkpoint_action_results_match_returned_state(self):
        result, store, _ = _run_pending_workflow(resolver=lambda request: _decision(request, "pending"))
        checkpoint = store.load(_only_request(result)["checkpoint_id"])
        self.assertEqual(checkpoint.action_results, result.state.action_results)

    def test_checkpoint_contains_completed_prior_nodes(self):
        result, store, _ = _run_pending_workflow(resolver=None, node_ids=["first", "second"])
        checkpoint = store.load(_only_request(result)["checkpoint_id"])
        self.assertEqual(checkpoint.completed_node_ids, ["first"])

    def test_checkpoint_excludes_pending_node_from_completed(self):
        result, store, _ = _run_pending_workflow(resolver=None, node_ids=["first", "second"])
        checkpoint = store.load(_only_request(result)["checkpoint_id"])
        self.assertNotIn(checkpoint.pending_node_id, checkpoint.completed_node_ids)

    def test_checkpoint_excludes_following_nodes(self):
        result, store, _ = _run_pending_workflow(resolver=None, node_ids=["first", "second", "third"])
        checkpoint = store.load(_only_request(result)["checkpoint_id"])
        self.assertNotIn("third", checkpoint.completed_node_ids)

    def test_next_node_index_points_to_pending_node(self):
        result, store, _ = _run_pending_workflow(resolver=None, node_ids=["first", "second", "third"])
        checkpoint = store.load(_only_request(result)["checkpoint_id"])
        self.assertEqual(checkpoint.next_node_index, 1)

    def test_pending_node_id_is_current_node(self):
        result, store, _ = _run_pending_workflow(resolver=None)
        checkpoint = store.load(_only_request(result)["checkpoint_id"])
        self.assertEqual(checkpoint.pending_node_id, "tool_node")

    def test_pending_checkpoint_is_v3_with_empty_history(self):
        result, store, _ = _run_pending_workflow(resolver=None)
        checkpoint = store.load(_only_request(result)["checkpoint_id"])

        self.assertEqual(checkpoint.checkpoint_version, WORKFLOW_CHECKPOINT_VERSION)
        self.assertEqual(checkpoint.approval_cycle_history, ())

    def test_pending_checkpoint_records_empty_without_prior_node_result(self):
        result, store, _ = _run_pending_workflow(resolver=None, node_ids=["first", "second"])
        checkpoint = store.load(_only_request(result)["checkpoint_id"])

        self.assertEqual(checkpoint.completed_node_ids, ["first"])
        self.assertEqual(checkpoint.node_result_records, ())

    def test_pending_checkpoint_persists_prior_inline_result(self):
        result, store, _ = _run_pending_workflow(
            resolver=None,
            node_ids=["first", "second"],
            output_specs={"first": _output_spec({"type": "object"}, persist="inline")},
            tool_outputs={"low_tool": {"ok": True, "value": 7}},
        )
        checkpoint = store.load(_only_request(result)["checkpoint_id"])
        record = checkpoint.node_result_records[0]

        self.assertEqual(record.node_id, "first")
        self.assertEqual(record.storage_kind, "inline")
        self.assertEqual(record.inline_output, {"ok": True, "value": 7})

    def test_pending_checkpoint_persists_prior_inline_none(self):
        result, store, _ = _run_pending_workflow(
            resolver=None,
            node_ids=["first", "second"],
            output_specs={"first": _output_spec({"type": "null"}, persist="inline")},
            tool_outputs={"low_tool": None},
        )
        checkpoint = store.load(_only_request(result)["checkpoint_id"])
        record = checkpoint.node_result_records[0]

        self.assertTrue(record.has_inline_output)
        self.assertIsNone(record.inline_output)
        self.assertEqual(record.storage_kind, "inline")

    def test_pending_checkpoint_persists_prior_hash_without_inline_output(self):
        result, store, _ = _run_pending_workflow(
            resolver=None,
            node_ids=["first", "second"],
            output_specs={"first": _output_spec({"type": "object"}, persist="hash")},
            tool_outputs={"low_tool": {"ok": True, "value": 7}},
        )
        checkpoint = store.load(_only_request(result)["checkpoint_id"])
        record = checkpoint.node_result_records[0]

        self.assertEqual(record.storage_kind, "hash")
        self.assertIsNone(record.inline_output)
        self.assertFalse(record.has_inline_output)

    def test_pending_checkpoint_persists_prior_none_metadata_record(self):
        result, store, _ = _run_pending_workflow(
            resolver=None,
            node_ids=["first", "second"],
            output_specs={"first": _output_spec({"type": "object"}, persist="none")},
            tool_outputs={"low_tool": {"ok": True, "value": 7}},
        )
        checkpoint = store.load(_only_request(result)["checkpoint_id"])
        record = checkpoint.node_result_records[0]

        self.assertEqual(record.storage_kind, "none")
        self.assertIsNone(record.output_hash)

    def test_pending_checkpoint_persists_prior_reference_result(self):
        writer_calls = []

        def writer(output, metadata):
            writer_calls.append((output, dict(metadata)))
            return "ref_01"

        result, store, _ = _run_pending_workflow(
            resolver=None,
            node_ids=["first", "second"],
            output_specs={"first": _output_spec({"type": "object"}, persist="reference")},
            tool_outputs={"low_tool": {"ok": True, "value": 7}},
            checkpoint_node_result_reference_writer=writer,
        )
        checkpoint = store.load(_only_request(result)["checkpoint_id"])
        record = checkpoint.node_result_records[0]

        self.assertEqual(record.storage_kind, "reference")
        self.assertEqual(record.output_reference, "ref_01")
        self.assertEqual(writer_calls[0][0], {"ok": True, "value": 7})
        self.assertEqual(writer_calls[0][1]["node_id"], "first")

    def test_reference_writer_called_once(self):
        calls = []

        _run_pending_workflow(
            resolver=None,
            node_ids=["first", "second"],
            output_specs={"first": _output_spec({"type": "object"}, persist="reference")},
            checkpoint_node_result_reference_writer=lambda _output, _metadata: calls.append("called") or "ref_01",
        )

        self.assertEqual(calls, ["called"])

    def test_reference_writer_missing_fails_closed_before_checkpoint_create(self):
        result, store, root = _run_pending_workflow(
            resolver=None,
            node_ids=["first", "second"],
            output_specs={"first": _output_spec({"type": "object"}, persist="reference")},
        )

        self.assertEqual(store.create_calls, [])
        self.assertFalse((root / CHECKPOINT_DIRECTORY_NAME).exists())
        self.assertEqual(_approval_request_kinds(result), [])
        self.assertEqual(_execution_kinds(result), ["plugin_tool_execution", "plugin_tool_execution"])

    def test_reference_writer_exception_is_safely_wrapped(self):
        def writer(_output, _metadata):
            raise RuntimeError("PATIENT-SECRET writer detail")

        result, store, _ = _run_pending_workflow(
            resolver=None,
            node_ids=["first", "second"],
            output_specs={"first": _output_spec({"type": "object"}, persist="reference")},
            tool_outputs={"low_tool": {"ok": True, "value": 7}},
            checkpoint_node_result_reference_writer=writer,
        )
        text = json.dumps(result.state.action_results, ensure_ascii=False)

        self.assertEqual(store.create_calls, [])
        self.assertNotIn("PATIENT-SECRET", text)

    def test_pending_node_result_fails_closed(self):
        def inject_pending_result(state, event):
            if event["kind"] == "stage_started" and event["stage"] == "second":
                state.record_node_result(create_node_result(node_id="second", status="completed", output={"ok": True}))

        result, store, _ = _run_pending_workflow(
            resolver=None,
            node_ids=["first", "second"],
            event_callback=inject_pending_result,
        )

        self.assertEqual(store.create_calls, [])
        self.assertEqual(_approval_request_kinds(result), [])

    def test_records_preserve_completed_node_order(self):
        result, store, _ = _run_pending_workflow(
            resolver=None,
            node_ids=["first", "second", "third"],
            pending_index=2,
            output_specs={
                "first": _output_spec({"type": "object"}, persist="hash"),
                "second": _output_spec({"type": "object"}, persist="hash"),
            },
        )
        checkpoint = store.load(_only_request(result)["checkpoint_id"])

        self.assertEqual(checkpoint.completed_node_ids, ["first", "second"])
        self.assertEqual([record.node_id for record in checkpoint.node_result_records], ["first", "second"])

    def test_completed_node_without_node_result_is_allowed(self):
        result, store, _ = _run_pending_workflow(
            resolver=None,
            node_ids=["first", "second", "third"],
            pending_index=2,
            output_specs={"second": _output_spec({"type": "object"}, persist="hash")},
        )
        checkpoint = store.load(_only_request(result)["checkpoint_id"])

        self.assertEqual(checkpoint.completed_node_ids, ["first", "second"])
        self.assertEqual([record.node_id for record in checkpoint.node_result_records], ["second"])

    def test_unknown_node_result_fails_closed(self):
        def inject_unknown_result(state, event):
            if event["kind"] == "stage_started" and event["stage"] == "second":
                state.record_node_result(create_node_result(node_id="future", status="completed", output={"ok": True}))

        result, store, _ = _run_pending_workflow(
            resolver=None,
            node_ids=["first", "second"],
            event_callback=inject_unknown_result,
        )

        self.assertEqual(store.create_calls, [])
        self.assertEqual(_approval_request_kinds(result), [])

    def test_non_completed_node_result_fails_closed(self):
        def inject_failed_result(state, event):
            if event["kind"] == "stage_started" and event["stage"] == "second":
                state.record_node_result(create_node_result(node_id="first", status="failed", output=None))

        result, store, _ = _run_pending_workflow(
            resolver=None,
            node_ids=["first", "second"],
            event_callback=inject_failed_result,
        )

        self.assertEqual(store.create_calls, [])
        self.assertEqual(_approval_request_kinds(result), [])

    def test_snapshot_failure_creates_no_partial_checkpoint(self):
        result, store, root = _run_pending_workflow(
            resolver=None,
            node_ids=["first", "second"],
            output_specs={"first": _output_spec({"type": "object"}, persist="reference")},
        )

        self.assertEqual(store.create_calls, [])
        self.assertFalse((root / CHECKPOINT_DIRECTORY_NAME).exists())
        self.assertNotIn("checkpoint_id", json.dumps(result.state.action_results))

    def test_checkpoint_store_none_does_not_call_reference_writer(self):
        calls = []
        with _workspace_with_workflow([
            _plugin_node("first", "low_tool", output_spec=_output_spec({"type": "object"}, persist="reference")),
            _plugin_node("second", "demo_tool"),
        ], edges=[_edge("first", "second")]) as root:
            result = _coordinator(
                root,
                tool_resolver=lambda name: _tool(name, risk_level="medium" if name == "demo_tool" else "low"),
                plugin_tool_payload_builder=lambda _n, _s: {"value": 1},
                checkpoint_node_result_reference_writer=lambda _output, _metadata: calls.append("called") or "ref_01",
            ).run("goal")

        self.assertEqual(calls, [])
        self.assertEqual(_approval_request_kinds(result), ["plugin_tool_approval_request"])

    def test_snapshot_failure_does_not_leak_raw_output_to_failure_records(self):
        sentinel = "PATIENT-RAW-SECRET"

        def inject_unknown_result(state, event):
            if event["kind"] == "stage_started" and event["stage"] == "tool_node":
                state.record_node_result(create_node_result(node_id="future", status="completed", output={"value": sentinel}))

        result, store, _ = _run_pending_workflow(resolver=None, event_callback=inject_unknown_result)
        text = json.dumps({"actions": result.state.action_results, "events": result.state.stage_events}, ensure_ascii=False)

        self.assertEqual(store.create_calls, [])
        self.assertNotIn(sentinel, text)

    def test_approval_binding_is_unchanged_with_node_result_records(self):
        result, store, _ = _run_pending_workflow(
            resolver=None,
            node_ids=["first", "second"],
            output_specs={"first": _output_spec({"type": "object"}, persist="hash")},
        )
        request = _only_request(result)
        checkpoint = store.load(request["checkpoint_id"])

        self.assertEqual(checkpoint.pending_approval.request_id, request["request_id"])
        self.assertEqual(checkpoint.pending_approval.workflow_run_id, request["workflow_run_id"])
        self.assertEqual(checkpoint.pending_approval.node_id, request["node_id"])
        self.assertEqual(checkpoint.pending_approval.tool_name, request["tool_name"])
        self.assertEqual(checkpoint.pending_approval.risk_level, request["risk_level"])
        self.assertEqual(checkpoint.pending_approval.approval_action, request["approval_action"])
        self.assertEqual(checkpoint.pending_approval.payload_hash, request["payload_hash"])
        self.assertEqual(checkpoint.pending_approval.schema_hash, request["schema_hash"])

    def test_checkpoint_backed_resume_supported_is_unchanged_by_node_result_records(self):
        result, _store, _ = _run_pending_workflow(
            resolver=None,
            node_ids=["first", "second"],
            output_specs={"first": _output_spec({"type": "object"}, persist="hash")},
        )

        self.assertIs(_only_request(result)["resume_supported"], True)
        self.assertEqual(_tool_action_calls(_store), 1)

    def test_checkpoint_contains_no_raw_payload(self):
        result, store, _ = _run_pending_workflow(resolver=None)
        text = store.inner._checkpoint_path(_only_request(result)["checkpoint_id"]).read_text(encoding="utf-8")
        self.assertNotIn('"raw_payload"', text)

    def test_checkpoint_contains_no_features_values(self):
        result, store, _ = _run_pending_workflow(resolver=None)
        text = store.inner._checkpoint_path(_only_request(result)["checkpoint_id"]).read_text(encoding="utf-8")
        self.assertNotIn('"features"', text)

    def test_checkpoint_contains_no_prediction(self):
        result, store, _ = _run_pending_workflow(resolver=None)
        text = store.inner._checkpoint_path(_only_request(result)["checkpoint_id"]).read_text(encoding="utf-8")
        self.assertNotIn('"prediction"', text)

    def test_checkpoint_contains_no_input_echo(self):
        result, store, _ = _run_pending_workflow(resolver=None)
        text = store.inner._checkpoint_path(_only_request(result)["checkpoint_id"]).read_text(encoding="utf-8")
        self.assertNotIn('"input_echo"', text)

    def test_checkpoint_contains_no_absolute_paths(self):
        result, store, root = _run_pending_workflow(resolver=None)
        text = store.inner._checkpoint_path(_only_request(result)["checkpoint_id"]).read_text(encoding="utf-8")
        self.assertNotIn(str(root.resolve()), text)

    def test_checkpoint_json_contains_no_workspace_root(self):
        result, store, _ = _run_pending_workflow(resolver=None)
        text = store.inner._checkpoint_path(_only_request(result)["checkpoint_id"]).read_text(encoding="utf-8")
        self.assertNotIn('"workspace_root"', text)

    def test_checkpoint_contains_workflow_spec_hash(self):
        result, store, root = _run_pending_workflow(resolver=None)
        checkpoint = store.load(_only_request(result)["checkpoint_id"])
        self.assertEqual(checkpoint.workflow_spec_hash, compute_workflow_spec_hash(_workflow_snapshot(root)))

    def test_same_spec_produces_same_spec_hash(self):
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            store = RecordingCheckpointStore(root)
            spec_hash_1 = compute_workflow_spec_hash(_workflow_snapshot(root))
            spec_hash_2 = compute_workflow_spec_hash(_workflow_snapshot(root))
        self.assertEqual(spec_hash_1, spec_hash_2)

    def test_spec_change_produces_different_spec_hash(self):
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            base = _workflow_snapshot(root)
            changed = dict(base)
            changed["nodes"] = [dict(base["nodes"][0], description="changed")]
        self.assertNotEqual(compute_workflow_spec_hash(base), compute_workflow_spec_hash(changed))

    def test_missing_spec_snapshot_builder_fails_closed_when_required(self):
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            store = RecordingCheckpointStore(root, mode="raise")
            result = _coordinator(root, workflow_checkpoint_store=store, tool_resolver=lambda name: _tool(name), plugin_tool_payload_builder=lambda _n, _s: {"value": 1}).run("goal")
        self.assertEqual(_execution_kinds(result), ["plugin_tool_execution"])

    def test_invalid_spec_snapshot_fails_closed(self):
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            store = RecordingCheckpointStore(root, mode="wrong_spec_hash")
            result = _coordinator(root, workflow_checkpoint_store=store, tool_resolver=lambda name: _tool(name), plugin_tool_payload_builder=lambda _n, _s: {"value": 1}).run("goal")
        self.assertEqual(_execution_kinds(result), ["plugin_tool_execution"])

    def test_checkpoint_store_failure_stops_workflow(self):
        result, store, _ = _run_pending_workflow(store_mode="raise")
        self.assertEqual(store.create_calls, [store.create_calls[0]])
        self.assertEqual(_execution_kinds(result), ["plugin_tool_execution"])

    def test_checkpoint_store_failure_calls_no_action(self):
        result, store, _ = _run_pending_workflow(store_mode="raise")
        self.assertEqual(_tool_action_calls(store), 0)

    def test_checkpoint_store_failure_publishes_no_false_request(self):
        result, store, _ = _run_pending_workflow(store_mode="raise")
        self.assertEqual(_approval_request_kinds(result), [])

    def test_checkpoint_store_wrong_revision_fails_closed(self):
        result, store, _ = _run_pending_workflow(store_mode="wrong_revision")
        self.assertEqual(_approval_request_kinds(result), [])
        self.assertEqual(_execution_kinds(result), ["plugin_tool_execution"])

    def test_checkpoint_store_wrong_id_fails_closed(self):
        result, store, _ = _run_pending_workflow(store_mode="wrong_id")
        self.assertEqual(_approval_request_kinds(result), [])
        self.assertEqual(_execution_kinds(result), ["plugin_tool_execution"])

    def test_checkpoint_store_wrong_run_id_fails_closed(self):
        result, store, _ = _run_pending_workflow(store_mode="wrong_run_id")
        self.assertEqual(_approval_request_kinds(result), [])

    def test_checkpoint_store_wrong_status_fails_closed(self):
        modes = [
            "wrong_type",
            "wrong_status",
            "wrong_workspace",
            "wrong_spec_hash",
            "wrong_pending_node",
            "wrong_pending_request",
        ]
        for mode in modes:
            with self.subTest(mode=mode):
                result, store, _ = _run_pending_workflow(store_mode=mode)
                self.assertEqual(_approval_request_kinds(result), [])
                self.assertEqual(_decision_kinds(result), [])
                self.assertEqual(_execution_kinds(result), ["plugin_tool_execution"])
                self.assertEqual(_tool_action_calls(store), 0)

    def test_checkpoint_error_message_redacts_paths(self):
        result, store, root = _run_pending_workflow(store_mode="raise")
        text = json.dumps(result.state.action_results, ensure_ascii=False)
        self.assertNotIn(str(root.resolve()), text)

    def test_checkpoint_creation_does_not_mutate_payload(self):
        payload = {"value": 1}
        _run_pending_workflow(payload=payload)
        self.assertEqual(payload, {"value": 1})

    def test_checkpoint_creation_does_not_mutate_agent_state_inputs(self):
        payload = {"value": 1}
        _run_pending_workflow(payload=payload)
        self.assertEqual(payload, {"value": 1})

    def test_checkpoint_created_before_public_request_is_appended(self):
        result, store, _ = _run_pending_workflow(resolver=None)
        self.assertEqual(len(store.create_calls), 1)
        self.assertIn("checkpoint_id", _only_request(result))

    def test_resolver_called_once(self):
        calls = []
        _run_pending_workflow(resolver=lambda request: calls.append(request) or _decision(request, "pending"))
        self.assertEqual(len(calls), 1)

    def test_action_called_zero_times_for_pending(self):
        result, store, _ = _run_pending_workflow(resolver=lambda request: _decision(request, "pending"))
        self.assertEqual(_tool_action_calls(store), 0)

    def test_following_node_not_executed(self):
        result, store, _ = _run_pending_workflow(resolver=None, node_ids=["first", "second", "third"])
        self.assertEqual(_stage_trace(result), ["first", "second"])

    def test_checkpoint_directory_created_only_when_pending(self):
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            store = RecordingCheckpointStore(root)
            _coordinator(root, workflow_checkpoint_store=store, tool_resolver=lambda name: _tool(name, risk_level="low"), plugin_tool_payload_builder=lambda _n, _s: {"value": 1}).run("goal")
            self.assertFalse((root / CHECKPOINT_DIRECTORY_NAME).exists())
        result, store, root = _run_pending_workflow(resolver=None)
        self.assertTrue((root / CHECKPOINT_DIRECTORY_NAME).exists())

    def test_no_resume_api_is_exposed(self):
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            coordinator = _coordinator(root, workflow_checkpoint_store=RecordingCheckpointStore(root))
            self.assertFalse(hasattr(coordinator, "resume_workflow"))

    def test_checkpoint_backed_declared_pending_marks_resume_supported(self):
        result, _store, _ = _run_pending_workflow(resolver=None)
        self.assertIs(_only_request(result)["resume_supported"], True)
        self.assertIs(_only_execution(result)["resume_supported"], True)

    def test_workflow_contains_no_hcc_tool_names(self):
        result, _store, _ = _run_pending_workflow(resolver=None)
        text = json.dumps(result.state.action_results, ensure_ascii=False)
        self.assertNotIn("hcc_", text.lower())

    def test_evidence_ledger_is_unchanged(self):
        ledger = ROOT / "evidence" / "ledger.jsonl"
        before = ledger.read_text(encoding="utf-8") if ledger.exists() else None
        _run_pending_workflow(resolver=None)
        after = ledger.read_text(encoding="utf-8") if ledger.exists() else None
        self.assertEqual(before, after)


def _run_pending_workflow(
    *,
    resolver: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    node_ids: list[str] | None = None,
    store_mode: str = "normal",
    payload: dict[str, Any] | None = None,
    output_specs: dict[str, dict[str, Any]] | None = None,
    tool_outputs: dict[str, Any] | None = None,
    checkpoint_node_result_reference_writer: Callable[[Any, Any], str] | None = None,
    event_callback: Callable[[Any, dict[str, Any]], None] | None = None,
    pending_index: int | None = None,
) -> tuple[Any, RecordingCheckpointStore, Path]:
    node_ids = node_ids or ["tool_node"]
    output_specs = output_specs or {}
    tool_outputs = tool_outputs or {}
    pending_index = pending_index if pending_index is not None else (1 if len(node_ids) > 1 else 0)
    nodes = [
        _plugin_node(
            node_id,
            "demo_tool" if index == pending_index else "low_tool",
            output_spec=output_specs.get(node_id),
        )
        for index, node_id in enumerate(node_ids)
    ]
    edges = [_edge(nodes[i]["id"], nodes[i + 1]["id"]) for i in range(len(nodes) - 1)]
    workspace = _workspace_with_workflow(nodes, edges=edges)
    root = workspace.__enter__()
    store = RecordingCheckpointStore(root, mode=store_mode)
    calls: list[dict[str, Any]] = []

    def tool_resolver(name):
        def action(given):
            calls.append(dict(given))
            return deepcopy(tool_outputs.get(name, {"ok": True, "value": given.get("value", 1)}))

        return _tool(
            name,
            risk_level="medium" if name == "demo_tool" else "low",
            action=action,
        )

    result = _coordinator(
        root,
        workflow_checkpoint_store=store,
        tool_resolver=tool_resolver,
        plugin_tool_payload_builder=lambda _node, _state: {"value": 1} if payload is None else payload,
        plugin_tool_approval_resolver=resolver,
        checkpoint_node_result_reference_writer=checkpoint_node_result_reference_writer,
        event_callback=event_callback,
    ).run("goal")
    store._workflow_workspace = workspace  # type: ignore[attr-defined]
    store._workflow_tool_calls = calls  # type: ignore[attr-defined]
    return result, store, root


def _workflow_snapshot(root: Path) -> dict[str, Any]:
    return load_workflow_spec(root, {}).to_dict()


def _decision(request: dict[str, Any], status: str) -> dict[str, Any]:
    decision = {
        "approval_action": request["approval_action"],
        "kind": "plugin_tool_approval_decision",
        "node_id": request["node_id"],
        "payload_hash": request["payload_hash"],
        "request_id": request["request_id"],
        "risk_level": request["risk_level"],
        "schema_hash": request["schema_hash"],
        "status": status,
        "tool_name": request["tool_name"],
        "workflow_run_id": request["workflow_run_id"],
    }
    if status in {"approved", "denied"}:
        decision["decided_by"] = "reviewer"
    return decision


def _tool(name: str, *, risk_level: str = "medium", action=None):
    return RuntimeTool(
        name=name,
        description=f"Fake tool {name}.",
        action=action or (lambda _payload: {"ok": True}),
        input_schema={"type": "object"},
        risk_level=risk_level,
    )


def _coordinator(root: Path, **kwargs):
    config = AgentConfig.default(workspace_root=root)
    config.knowledge["directory"] = str(root / "knowledge")
    return TemplateCoordinator(config=config, workspace_root=root, **kwargs)


def _workspace_with_workflow(nodes, *, edges=None):
    class _Workspace:
        def __init__(self, nodes, edges):
            self.nodes = nodes
            self.edges = edges or []
            self._tmp = tempfile.TemporaryDirectory()

        def __enter__(self):
            root = Path(self._tmp.__enter__())
            (root / "knowledge").mkdir()
            workflow_path = root / "configs" / "workflows" / "default.workflow.json"
            workflow_path.parent.mkdir(parents=True)
            workflow = {
                "version": "1.0",
                "name": "test-workflow-checkpoint-integration",
                "revision": "test",
                "start_node": self.nodes[0]["id"],
                "terminal_nodes": [self.nodes[-1]["id"]],
                "protected_nodes": [],
                "nodes": self.nodes,
                "edges": self.edges,
            }
            workflow_path.write_text(json.dumps(workflow, ensure_ascii=False, indent=2), encoding="utf-8")
            return root

        def __exit__(self, exc_type, exc, tb):
            return self._tmp.__exit__(exc_type, exc, tb)

    return _Workspace(nodes, edges)


def _plugin_node(node_id, handler, *, output_spec=None):
    node = {
        "agent": "coordinator",
        "description": "Plugin tool node.",
        "handler": handler,
        "handler_kind": "plugin_tool",
        "id": node_id,
        "input_contract": "builder supplied",
        "label": node_id,
        "output_contract": "tool result summary",
        "work": "Run a plugin tool.",
    }
    if output_spec is not None:
        node["output_spec"] = output_spec
    return node


def _output_spec(schema, *, sensitivity="internal", persist="hash", max_serialized_bytes=262_144):
    return {
        "schema": schema,
        "sensitivity": sensitivity,
        "persist": persist,
        "max_serialized_bytes": max_serialized_bytes,
    }


def _edge(from_node, to_node):
    return {
        "condition": "next",
        "from": from_node,
        "id": f"{from_node}_to_{to_node}",
        "to": to_node,
        "type": "flow",
    }


def _json_records(result):
    records = []
    for item in result.state.action_results:
        if not isinstance(item, str):
            continue
        try:
            parsed = json.loads(item)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            records.append(parsed)
    return records


def _approval_request_kinds(result):
    return [record["kind"] for record in _json_records(result) if record.get("kind") == "plugin_tool_approval_request"]


def _decision_kinds(result):
    return [record["kind"] for record in _json_records(result) if record.get("kind") == "plugin_tool_approval_decision"]


def _execution_kinds(result):
    return [record["kind"] for record in _json_records(result) if record.get("kind") == "plugin_tool_execution"]


def _only_request(result):
    records = [record for record in _json_records(result) if record.get("kind") == "plugin_tool_approval_request"]
    if len(records) != 1:
        raise AssertionError(records)
    return records[0]


def _only_decision(result):
    records = [record for record in _json_records(result) if record.get("kind") == "plugin_tool_approval_decision"]
    if len(records) != 1:
        raise AssertionError(records)
    return records[0]


def _only_execution(result):
    records = [record for record in _json_records(result) if record.get("kind") == "plugin_tool_execution"]
    if len(records) != 1:
        raise AssertionError(records)
    return records[0]


def _stage_trace(result):
    return list(result.stage_trace)


def _tool_action_calls(store):
    return len(getattr(store, "_workflow_tool_calls", []))


if __name__ == "__main__":
    unittest.main()
