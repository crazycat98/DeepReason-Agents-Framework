from __future__ import annotations

import json
import math
import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from reasoning_agent_template.config import AgentConfig
from reasoning_agent_template.models import create_node_result
from reasoning_agent_template.runtime import RuntimeTool
from reasoning_agent_template.workflow import TemplateCoordinator
from reasoning_agent_template.workflow_mappings import resolve_workflow_node_payload as real_resolve_workflow_node_payload


class WorkflowDeclaredMappingIntegrationTests(unittest.TestCase):
    def test_run_user_goal_still_works(self):
        with workspace_with_workflow([builtin_node("start", "passthrough")]) as root:
            result = coordinator(root).run("hello")

        self.assertEqual(result.stage_trace, ["start"])

    def test_routing_decision_positional_and_keyword_still_work(self):
        route = {"source": "test", "confidence": 0.9, "difficulty": "simple", "workflow": "routine"}
        with workspace_with_workflow([builtin_node("start", "passthrough")]) as root:
            positional = coordinator(root).run("hello", route)
        with workspace_with_workflow([builtin_node("start", "passthrough")]) as root:
            keyword = coordinator(root).run("hello", routing_decision=route)

        self.assertEqual(positional.state.routing_decision["source"], "test")
        self.assertEqual(keyword.state.routing_decision["source"], "test")

    def test_legacy_builder_path_is_unchanged(self):
        calls = []
        with workspace_with_workflow([plugin_node("legacy", "demo_tool")]) as root:
            result = coordinator(
                root,
                tool_resolver=lambda name: tool(name, action=lambda payload: calls.append(dict(payload)) or {"ok": True}),
                plugin_tool_payload_builder=lambda _node, _state: {"value": 1},
            ).run("hello", workflow_input={"value": 999})

        self.assertEqual(calls, [{"value": 1}])
        self.assertEqual(only_execution(result)["status"], "completed")

    def test_declared_node_does_not_call_builder(self):
        calls = []
        with workspace_with_workflow([plugin_node("declared", "demo_tool", input_bindings=[input_binding("value", "/value")])]) as root:
            result = coordinator(
                root,
                tool_resolver=lambda name: tool(name, action=lambda payload: calls.append(dict(payload)) or {"ok": True}),
                plugin_tool_payload_builder=lambda _node, _state: self.fail("builder must not be called"),
            ).run("hello", workflow_input={"value": 2})

        self.assertEqual(calls, [{"value": 2}])
        self.assertEqual(only_execution(result)["status"], "completed")

    def test_mixed_declared_and_legacy_nodes_dispatch_per_node(self):
        calls = []
        nodes = [
            plugin_node("declared", "declared_tool", input_bindings=[input_binding("value", "/value")]),
            plugin_node("legacy", "legacy_tool"),
        ]
        with workspace_with_workflow(nodes) as root:
            result = coordinator(
                root,
                tool_resolver=lambda name: tool(name, action=lambda payload, tool_name=name: calls.append((tool_name, dict(payload))) or {"ok": True}),
                plugin_tool_payload_builder=lambda node_spec, _state: {"legacy": node_spec.id},
            ).run("hello", workflow_input={"value": 3})

        self.assertEqual(calls, [("declared_tool", {"value": 3}), ("legacy_tool", {"legacy": "legacy"})])
        self.assertEqual([record["status"] for record in execution_records(result)], ["completed", "completed"])

    def test_declared_workflow_input_builds_payload(self):
        calls = []
        with workspace_with_workflow([plugin_node("declared", "demo_tool", input_bindings=[input_binding("features", "/case/features")])]) as root:
            coordinator(
                root,
                tool_resolver=lambda name: tool(name, action=lambda payload: calls.append(deepcopy(payload)) or {"ok": True}),
            ).run("hello", workflow_input={"case": {"features": {"size": 1}}})

        self.assertEqual(calls, [{"features": {"size": 1}}])

    def test_declared_literal_default_omit_and_null(self):
        calls = []
        bindings = [
            literal_binding("mode", "declared"),
            optional_input_binding("defaulted", "/missing", default=7),
            optional_input_binding("omitted", "/also_missing"),
            input_binding("explicit_null", "/value"),
        ]
        with workspace_with_workflow([plugin_node("declared", "demo_tool", input_bindings=bindings)]) as root:
            coordinator(
                root,
                tool_resolver=lambda name: tool(name, action=lambda payload: calls.append(deepcopy(payload)) or {"ok": True}),
            ).run("hello", workflow_input={"value": None})

        self.assertEqual(calls, [{"mode": "declared", "defaulted": 7, "explicit_null": None}])

    def test_prior_completed_node_result_builds_later_payload(self):
        calls = []
        nodes = [
            plugin_node("extract", "extract_tool", input_bindings=[], output_spec=output_spec({"type": "object"})),
            plugin_node("use", "use_tool", input_bindings=[node_output_binding("features", "extract", "/features")]),
        ]
        with workspace_with_workflow(nodes, input_spec=None) as root:
            result = coordinator(
                root,
                tool_resolver=lambda name: tool(
                    name,
                    action=(
                        (lambda _payload: {"features": {"size": 4}})
                        if name == "extract_tool"
                        else (lambda payload: calls.append(deepcopy(payload)) or {"ok": True})
                    ),
                ),
            ).run("hello")

        self.assertEqual(calls, [{"features": {"size": 4}}])
        self.assertIn("extract", result.state.node_results)

    def test_failed_source_result_is_not_used_as_node_output(self):
        nodes = [
            plugin_node("extract", "extract_tool", input_bindings=[], output_spec=output_spec({"type": "object"})),
            plugin_node("use", "use_tool", input_bindings=[node_output_binding("features", "extract", "/features")]),
        ]
        with workspace_with_workflow(nodes, input_spec=None) as root:
            result = coordinator(
                root,
                tool_resolver=lambda name: tool(name, action=(lambda _payload: (_raise(ValueError("boom")) if name == "extract_tool" else {"ok": True}))),
            ).run("hello")

        records = execution_records(result)
        self.assertEqual(records[0]["status"], "failed")
        self.assertEqual(len(records), 1)
        self.assertEqual(result.stage_trace, ["extract"])
        self.assertNotIn("extract", result.state.node_results)

    def test_resolver_error_fails_closed_without_builder_or_action(self):
        calls = []
        with workspace_with_workflow([plugin_node("declared", "demo_tool", input_bindings=[input_binding("value", "/missing")])]) as root:
            result = coordinator(
                root,
                tool_resolver=lambda name: tool(name, action=lambda payload: calls.append(payload) or {"ok": True}),
                plugin_tool_payload_builder=lambda _node, _state: self.fail("builder must not be called"),
            ).run("hello", workflow_input={})

        self.assertEqual(calls, [])
        record = only_execution(result)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["stage"], "plugin_tool_mapping")
        self.assertEqual(record["error_code"], "workflow_mapping_path_not_found")

    def test_declared_payload_hash_mismatch_fails_closed(self):
        def bad_resolver(*args, **kwargs):
            resolution = real_resolve_workflow_node_payload(*args, **kwargs)
            return replace(resolution, payload_hash="0" * 64)

        calls = []
        with workspace_with_workflow([plugin_node("declared", "demo_tool", input_bindings=[input_binding("value", "/value")])]) as root:
            with patch("reasoning_agent_template.workflow.resolve_workflow_node_payload", side_effect=bad_resolver):
                result = coordinator(
                    root,
                    tool_resolver=lambda name: tool(name, action=lambda payload: calls.append(payload) or {"ok": True}),
                ).run("hello", workflow_input={"value": 1})

        self.assertEqual(calls, [])
        self.assertEqual(only_execution(result)["error_code"], "workflow_mapping_payload_hash_mismatch")

    def test_raw_payload_and_workflow_input_do_not_enter_audit_or_repr(self):
        secret = "PATIENT-SECRET-XYZ"
        with workspace_with_workflow([plugin_node("declared", "demo_tool", input_bindings=[input_binding("features", "/features")])]) as root:
            result = coordinator(
                root,
                tool_resolver=lambda name: tool(name, action=lambda _payload: {"ok": True}),
            ).run("hello", workflow_input={"features": {"secret": secret}})

        audit = json.dumps(result.state.action_results, ensure_ascii=False)
        events = json.dumps(result.state.stage_events, ensure_ascii=False)
        self.assertNotIn(secret, audit)
        self.assertNotIn(secret, events)
        self.assertNotIn(secret, repr(result.state))

    def test_low_risk_declared_tool_executes(self):
        calls = []
        with workspace_with_workflow([plugin_node("declared", "demo_tool", input_bindings=[])], input_spec=None) as root:
            result = coordinator(
                root,
                tool_resolver=lambda name: tool(name, action=lambda payload: calls.append(payload) or {"ok": True}),
            ).run("hello")

        self.assertEqual(calls, [{}])
        self.assertEqual(only_execution(result)["status"], "completed")

    def test_medium_risk_pending_does_not_execute_or_record_node_result(self):
        calls = []
        with workspace_with_workflow([plugin_node("declared", "demo_tool", input_bindings=[], output_spec=output_spec({"type": "object"}))], input_spec=None) as root:
            result = coordinator(
                root,
                tool_resolver=lambda name: tool(name, risk_level="medium", action=lambda payload: calls.append(payload) or {"ok": True}),
                plugin_tool_approval_resolver=lambda request: decision(request, "pending"),
            ).run("hello")

        self.assertEqual(calls, [])
        self.assertEqual(result.state.node_results, {})
        self.assertEqual(only_execution(result)["status"], "interrupted")

    def test_medium_risk_approved_executes_and_records_node_result(self):
        with workspace_with_workflow([plugin_node("declared", "demo_tool", input_bindings=[], output_spec=output_spec({"type": "object"}))], input_spec=None) as root:
            result = coordinator(
                root,
                tool_resolver=lambda name: tool(name, risk_level="medium", action=lambda _payload: {"ok": True}),
                plugin_tool_approval_resolver=lambda request: decision(request, "approved"),
            ).run("hello")

        self.assertIn("declared", result.state.node_results)
        self.assertEqual(only_execution(result)["approval_decision"], "approved")
        self.assertNotIn("ok", json.dumps(result.state.action_results, ensure_ascii=False))

    def test_medium_risk_approved_action_results_are_safe_summary(self):
        sentinel = "PLUGIN_RAW_OUTPUT_SENTINEL_DO_NOT_PERSIST"
        with workspace_with_workflow([plugin_node("declared", "demo_tool", input_bindings=[], output_spec=output_spec({"type": "object"}, sensitivity="sensitive", persist="reference"))], input_spec=None) as root:
            result = coordinator(
                root,
                tool_resolver=lambda name: tool(name, risk_level="medium", action=lambda _payload: {"secret": sentinel}),
                plugin_tool_approval_resolver=lambda request: decision(request, "approved"),
            ).run("hello")

        record = only_execution(result)
        audit = json.dumps(result.state.action_results, ensure_ascii=False)
        events = json.dumps(result.state.stage_events, ensure_ascii=False)
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["sensitivity"], "sensitive")
        self.assertEqual(record["persist"], "reference")
        self.assertIn("output_hash", record)
        self.assertNotIn(sentinel, audit)
        self.assertNotIn(sentinel, events)

    def test_medium_risk_denied_does_not_execute_or_record_node_result(self):
        calls = []
        with workspace_with_workflow([plugin_node("declared", "demo_tool", input_bindings=[], output_spec=output_spec({"type": "object"}))], input_spec=None) as root:
            result = coordinator(
                root,
                tool_resolver=lambda name: tool(name, risk_level="medium", action=lambda payload: calls.append(payload) or {"ok": True}),
                plugin_tool_approval_resolver=lambda request: decision(request, "denied"),
            ).run("hello")

        self.assertEqual(calls, [])
        self.assertEqual(result.state.node_results, {})
        self.assertEqual(only_execution(result)["status"], "denied")

    def test_approval_binds_payload_and_schema_hash(self):
        with workspace_with_workflow([plugin_node("declared", "demo_tool", input_bindings=[input_binding("value", "/value")])]) as root:
            result = coordinator(
                root,
                tool_resolver=lambda name: tool(
                    name,
                    risk_level="medium",
                    input_schema={"type": "object", "properties": {"value": {"type": "integer"}}, "required": ["value"]},
                    action=lambda _payload: {"ok": True},
                ),
                plugin_tool_approval_resolver=lambda request: decision(request, "approved"),
            ).run("hello", workflow_input={"value": 5})

        request = only_approval_request(result)
        approval = only_approval_decision(result)
        self.assertEqual(request["payload_hash"], approval["payload_hash"])
        self.assertEqual(request["schema_hash"], approval["schema_hash"])

    def test_output_spec_records_completed_node_result(self):
        with workspace_with_workflow([plugin_node("declared", "demo_tool", input_bindings=[], output_spec=output_spec({"type": "object"}))], input_spec=None) as root:
            result = coordinator(root, tool_resolver=lambda name: tool(name, action=lambda _payload: {"ok": True})).run("hello")

        node_result = result.state.get_node_result("declared")
        self.assertIsNotNone(node_result)
        self.assertEqual(node_result.status, "completed")
        self.assertEqual(node_result.output, {"ok": True})
        self.assertEqual(only_execution(result)["status"], "completed")

    def test_output_spec_absent_does_not_record_node_result(self):
        with workspace_with_workflow([plugin_node("legacy", "demo_tool")]) as root:
            result = coordinator(root, tool_resolver=lambda name: tool(name), plugin_tool_payload_builder=lambda _n, _s: {}).run("hello")

        self.assertEqual(result.state.node_results, {})
        self.assertEqual(only_execution(result)["status"], "completed")
        self.assertIs(only_execution(result)["output_spec_present"], False)

    def test_output_spec_absent_does_not_persist_raw_return(self):
        sentinel = "PLUGIN_RAW_OUTPUT_SENTINEL_DO_NOT_PERSIST"
        with workspace_with_workflow([plugin_node("legacy", "demo_tool")]) as root:
            result = coordinator(
                root,
                tool_resolver=lambda name: tool(name, action=lambda _payload: {"raw": sentinel}),
                plugin_tool_payload_builder=lambda _n, _s: {},
            ).run("hello")

        record = only_execution(result)
        audit = json.dumps(result.state.action_results, ensure_ascii=False)
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["result"]["type"], "plugin_tool_output_summary")
        self.assertNotIn(sentinel, audit)

    def test_output_schema_mismatch_rejects_after_action(self):
        calls = []
        with workspace_with_workflow([plugin_node("declared", "demo_tool", input_bindings=[], output_spec=output_spec({"type": "object", "required": ["ok"]}))], input_spec=None) as root:
            result = coordinator(
                root,
                tool_resolver=lambda name: tool(name, action=lambda _payload: calls.append("ran") or {"missing": True}),
            ).run("hello")

        record = only_execution(result)
        self.assertEqual(calls, ["ran"])
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["error_code"], "plugin_tool_output_schema_invalid")
        self.assertIs(record["action_executed"], True)
        self.assertIs(record["output_accepted"], False)
        self.assertEqual(result.state.node_results, {})

    def test_output_non_json_rejects_after_action(self):
        with workspace_with_workflow([plugin_node("declared", "demo_tool", input_bindings=[], output_spec=output_spec({"type": "object"}))], input_spec=None) as root:
            result = coordinator(root, tool_resolver=lambda name: tool(name, action=lambda _payload: {"value": math.nan})).run("hello")

        record = only_execution(result)
        self.assertEqual(record["error_code"], "plugin_tool_output_not_json")
        self.assertIs(record["action_executed"], True)
        self.assertIs(record["output_accepted"], False)

    def test_output_too_large_rejects_after_action(self):
        with workspace_with_workflow([plugin_node("declared", "demo_tool", input_bindings=[], output_spec=output_spec({"type": "string"}, max_serialized_bytes=32))], input_spec=None) as root:
            result = coordinator(root, tool_resolver=lambda name: tool(name, action=lambda _payload: "x" * 100)).run("hello")

        record = only_execution(result)
        self.assertEqual(record["error_code"], "plugin_tool_output_record_failed")
        self.assertIs(record["action_executed"], True)
        self.assertIs(record["output_accepted"], False)

    def test_sensitive_inline_policy_rejects_after_action_when_runtime_spec_is_invalid(self):
        with workspace_with_workflow([plugin_node("declared", "demo_tool", input_bindings=[], output_spec=output_spec({"type": "object"}))], input_spec=None) as root:
            coord = coordinator(root, tool_resolver=lambda name: tool(name, action=lambda _payload: {"ok": True}))
            object.__setattr__(coord.workflow_spec.nodes[0].output_spec, "sensitivity", "sensitive")
            object.__setattr__(coord.workflow_spec.nodes[0].output_spec, "persist", "inline")
            result = coord.run("hello")

        self.assertEqual(only_execution(result)["error_code"], "plugin_tool_output_record_failed")
        self.assertEqual(result.state.node_results, {})

    def test_duplicate_node_result_blocks_action_before_execution(self):
        calls = []

        def on_event(state, event):
            if event["kind"] == "stage_started" and event["stage"] == "declared":
                state.record_node_result(create_node_result(node_id="declared", output={"old": True}))

        with workspace_with_workflow([plugin_node("declared", "demo_tool", input_bindings=[], output_spec=output_spec({"type": "object"}))], input_spec=None) as root:
            result = coordinator(
                root,
                event_callback=on_event,
                tool_resolver=lambda name: tool(name, action=lambda payload: calls.append(payload) or {"ok": True}),
            ).run("hello")

        self.assertEqual(calls, [])
        self.assertEqual(only_execution(result)["error_code"], "plugin_tool_node_result_duplicate")

    def test_action_exception_does_not_record_completed_node_result(self):
        with workspace_with_workflow([plugin_node("declared", "demo_tool", input_bindings=[], output_spec=output_spec({"type": "object"}))], input_spec=None) as root:
            result = coordinator(root, tool_resolver=lambda name: tool(name, action=lambda _payload: _raise(ValueError("boom")))).run("hello")

        self.assertEqual(only_execution(result)["stage"], "action")
        self.assertEqual(result.state.node_results, {})

    def test_action_exception_stops_following_nodes(self):
        calls = []
        nodes = [
            plugin_node("first", "first_tool", input_bindings=[], output_spec=output_spec({"type": "object"})),
            plugin_node("second", "second_tool", input_bindings=[]),
        ]
        with workspace_with_workflow(nodes, input_spec=None) as root:
            result = coordinator(
                root,
                tool_resolver=lambda name: tool(
                    name,
                    action=(lambda _payload: _raise(ValueError("boom"))) if name == "first_tool" else (lambda payload: calls.append(deepcopy(payload)) or {"ok": True}),
                ),
            ).run("hello")

        self.assertEqual(calls, [])
        self.assertEqual(result.stage_trace, ["first"])

    def test_later_nodes_read_only_completed_outputs_and_preserve_none(self):
        calls = []
        nodes = [
            plugin_node("first", "first_tool", input_bindings=[], output_spec=output_spec({"type": "null"})),
            plugin_node("second", "second_tool", input_bindings=[node_output_binding("value", "first", "")]),
        ]
        with workspace_with_workflow(nodes, input_spec=None) as root:
            coordinator(
                root,
                tool_resolver=lambda name: tool(
                    name,
                    action=(lambda _payload: None) if name == "first_tool" else (lambda payload: calls.append(deepcopy(payload)) or {"ok": True}),
                ),
            ).run("hello")

        self.assertEqual(calls, [{"value": None}])

    def test_raw_output_is_not_added_to_action_results_for_sensitive_keys(self):
        with workspace_with_workflow([plugin_node("declared", "demo_tool", input_bindings=[], output_spec=output_spec({"type": "object"}))], input_spec=None) as root:
            result = coordinator(
                root,
                tool_resolver=lambda name: tool(name, action=lambda _payload: {"prediction": 0.91, "features": {"secret": "value"}}),
            ).run("hello")

        audit = json.dumps(result.state.action_results, ensure_ascii=False)
        self.assertNotIn("0.91", audit)
        self.assertNotIn('"secret"', audit)
        self.assertNotIn('"prediction"', audit)
        self.assertNotIn('"features"', audit)
        self.assertEqual(result.state.get_node_result("declared").output["prediction"], 0.91)

    def test_expose_in_trace_true_does_not_persist_raw_output(self):
        sentinel = "PLUGIN_RAW_OUTPUT_SENTINEL_DO_NOT_PERSIST"
        with workspace_with_workflow([plugin_node("declared", "demo_tool", input_bindings=[], output_spec=output_spec({"type": "object"}, sensitivity="public", persist="inline", expose_in_trace=True))], input_spec=None) as root:
            result = coordinator(
                root,
                tool_resolver=lambda name: tool(name, action=lambda _payload: {"public": sentinel}),
            ).run("hello")

        record = only_execution(result)
        audit = json.dumps(result.state.action_results, ensure_ascii=False)
        events = json.dumps(result.state.stage_events, ensure_ascii=False)
        self.assertEqual(record["status"], "completed")
        self.assertIs(record["trace_output_redacted"], True)
        self.assertNotIn(sentinel, audit)
        self.assertNotIn(sentinel, events)

    def test_checkpoint_resume_semantics_remain_pending_only(self):
        with workspace_with_workflow([plugin_node("declared", "demo_tool", input_bindings=[], output_spec=output_spec({"type": "object"}))], input_spec=None) as root:
            result = coordinator(root, tool_resolver=lambda name: tool(name, risk_level="medium")).run("hello")

        request = only_approval_request(result)
        execution = only_execution(result)
        self.assertIs(request["resume_supported"], False)
        self.assertIs(execution["resume_supported"], False)
        self.assertEqual(result.state.node_results, {})

    def test_workflow_module_has_no_hcc_hardcoding(self):
        source = (ROOT / "src" / "reasoning_agent_template" / "workflow.py").read_text(encoding="utf-8").lower()
        self.assertNotIn("hcc_check_feature_completeness", source)
        self.assertNotIn("hcc_predict_pathological_grade", source)
        self.assertNotIn("hcc_explain_prediction_with_shap", source)


ROOT = Path(__file__).resolve().parents[1]


def coordinator(root, **kwargs):
    config = AgentConfig.default(workspace_root=root)
    config.knowledge["directory"] = str(root / "knowledge")
    return TemplateCoordinator(config=config, workspace_root=root, **kwargs)


def tool(name, *, risk_level="low", action=None, input_schema=None):
    return RuntimeTool(
        name=name,
        description=f"Fake tool {name}.",
        action=action or (lambda _payload: {"ok": True}),
        risk_level=risk_level,
        approval_action=None,
        input_schema=input_schema or {"type": "object"},
    )


def decision(request, status):
    payload = {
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
        payload["decided_by"] = "unit-test"
    return payload


def plugin_node(node_id, handler, *, input_bindings=None, output_spec=None):
    node = {
        "id": node_id,
        "label": node_id,
        "agent": "coordinator",
        "description": "Plugin tool node.",
        "work": "Run a plugin tool.",
        "input_contract": "declared input" if input_bindings is not None else "builder supplied",
        "output_contract": "tool result",
        "handler_kind": "plugin_tool",
        "handler": handler,
    }
    if input_bindings is not None:
        node["input_bindings"] = list(input_bindings)
    if output_spec is not None:
        node["output_spec"] = output_spec
    return node


def builtin_node(node_id, handler):
    node = plugin_node(node_id, handler)
    node["handler_kind"] = "builtin"
    return node


def input_binding(target, path):
    return {"target": target, "source": {"kind": "workflow_input", "path": path}}


_UNSET = object()


def optional_input_binding(target, path, *, default=_UNSET):
    binding = {"target": target, "source": {"kind": "workflow_input", "path": path}, "required": False}
    if default is not _UNSET:
        binding["default"] = default
    return binding


def literal_binding(target, value):
    return {"target": target, "source": {"kind": "literal", "value": value}}


def node_output_binding(target, node_id, path):
    return {"target": target, "source": {"kind": "node_output", "node_id": node_id, "path": path}}


def output_spec(schema, *, sensitivity="internal", persist="hash", expose_in_trace=False, max_serialized_bytes=262144):
    return {
        "schema": schema,
        "sensitivity": sensitivity,
        "persist": persist,
        "expose_in_trace": expose_in_trace,
        "max_serialized_bytes": max_serialized_bytes,
    }


def execution_records(result):
    return [record for record in json_records(result) if record.get("kind") == "plugin_tool_execution"]


def only_execution(result):
    records = execution_records(result)
    if len(records) != 1:
        raise AssertionError(f"expected one execution record, got {records!r}; action_results={result.state.action_results!r}")
    return records[0]


def only_approval_request(result):
    records = [record for record in json_records(result) if record.get("kind") == "plugin_tool_approval_request"]
    if len(records) != 1:
        raise AssertionError(f"expected one approval request, got {records!r}")
    return records[0]


def only_approval_decision(result):
    records = [record for record in json_records(result) if record.get("kind") == "plugin_tool_approval_decision"]
    if len(records) != 1:
        raise AssertionError(f"expected one approval decision, got {records!r}")
    return records[0]


def json_records(result):
    records = []
    for item in result.state.action_results:
        try:
            parsed = json.loads(item)
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(parsed, dict):
            records.append(parsed)
    return records


class workspace_with_workflow:
    def __init__(self, nodes, *, input_spec={"schema": {"type": "object"}}, edges=None):
        self.nodes = list(nodes)
        self.input_spec = input_spec
        self.edges = edges
        self._tmp = tempfile.TemporaryDirectory()

    def __enter__(self):
        root = Path(self._tmp.__enter__())
        (root / "knowledge").mkdir()
        workflow_path = root / "configs" / "workflows" / "default.workflow.json"
        workflow_path.parent.mkdir(parents=True)
        workflow = {
            "version": "1.0",
            "name": "declared-mapping-integration-test",
            "revision": "test",
            "start_node": self.nodes[0]["id"],
            "terminal_nodes": [self.nodes[-1]["id"]],
            "protected_nodes": [],
            "nodes": self.nodes,
            "edges": self.edges if self.edges is not None else edges_for(self.nodes),
        }
        if self.input_spec is not None:
            workflow["input_spec"] = self.input_spec
        workflow_path.write_text(json.dumps(workflow, ensure_ascii=False, indent=2), encoding="utf-8")
        return root

    def __exit__(self, exc_type, exc, tb):
        return self._tmp.__exit__(exc_type, exc, tb)


def edges_for(nodes):
    return [
        {
            "id": f"{left['id']}_to_{right['id']}",
            "from": left["id"],
            "to": right["id"],
            "type": "flow",
            "condition": "next",
        }
        for left, right in zip(nodes, nodes[1:])
    ]


def _raise(exc):
    raise exc


if __name__ == "__main__":
    unittest.main()
