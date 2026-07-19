import json
import re
import tempfile
import unittest
import uuid
from pathlib import Path

from reasoning_agent_template.config import AgentConfig
from reasoning_agent_template.runtime import RuntimeTool
from reasoning_agent_template.workflow import TemplateCoordinator


class WorkflowPluginApprovalTests(unittest.TestCase):
    def test_medium_tool_creates_pending_approval_request(self):
        result, calls = _run_approval_tool(risk_level="medium")

        request = _only_approval_request(result)
        execution = _only_execution_record(result)
        self.assertEqual(calls, [])
        self.assertEqual(request["status"], "pending")
        self.assertEqual(request["risk_level"], "medium")
        self.assertEqual(execution["status"], "interrupted")

    def test_high_tool_creates_pending_approval_request(self):
        result, _calls = _run_approval_tool(risk_level="high")

        self.assertEqual(_only_approval_request(result)["risk_level"], "high")
        self.assertEqual(_only_execution_record(result)["status"], "interrupted")

    def test_critical_tool_creates_pending_approval_request(self):
        result, _calls = _run_approval_tool(risk_level="critical")

        self.assertEqual(_only_approval_request(result)["risk_level"], "critical")
        self.assertEqual(_only_execution_record(result)["status"], "interrupted")

    def test_low_tool_with_approval_action_creates_request(self):
        result, calls = _run_approval_tool(risk_level="low", approval_action="review_low")

        self.assertEqual(calls, [])
        self.assertEqual(_only_approval_request(result)["approval_action"], "review_low")

    def test_none_tool_with_approval_action_creates_request(self):
        result, calls = _run_approval_tool(risk_level="none", approval_action="review_none")

        self.assertEqual(calls, [])
        self.assertEqual(_only_approval_request(result)["approval_action"], "review_none")

    def test_medium_tool_without_approval_action_uses_default_action(self):
        result, _calls = _run_approval_tool(risk_level="medium", approval_action=None)

        self.assertEqual(_only_approval_request(result)["approval_action"], "execute_runtime_tool")

    def test_explicit_approval_action_is_preserved(self):
        result, _calls = _run_approval_tool(risk_level="medium", approval_action="human_review")

        self.assertEqual(_only_approval_request(result)["approval_action"], "human_review")

    def test_pending_approval_does_not_call_action(self):
        _result, calls = _run_approval_tool(risk_level="medium")

        self.assertEqual(calls, [])

    def test_pending_approval_stops_following_nodes(self):
        calls = []
        nodes = [_plugin_node("first", "needs_approval"), _plugin_node("second", "low_tool")]
        edges = [_edge("first", "second")]

        def resolver(name):
            if name == "needs_approval":
                return _tool(name, risk_level="medium", action=lambda payload: calls.append(("first", payload)))
            return _tool(name, risk_level="low", action=lambda payload: calls.append(("second", payload)))

        with _workspace_with_workflow(nodes, edges=edges) as root:
            result = _coordinator(
                root,
                tool_resolver=resolver,
                plugin_tool_payload_builder=lambda _node, _state: {"value": 1},
            ).run("goal")

        self.assertEqual(calls, [])
        self.assertEqual(result.stage_trace, ["first"])
        self.assertEqual(_only_execution_record(result)["status"], "interrupted")

    def test_previous_nodes_are_not_reexecuted_within_same_run(self):
        calls = []
        nodes = [_plugin_node("first", "low_tool"), _plugin_node("second", "needs_approval")]
        edges = [_edge("first", "second")]

        def resolver(name):
            if name == "low_tool":
                return _tool(name, risk_level="low", action=lambda payload: calls.append(("first", payload)) or {"ok": True})
            return _tool(name, risk_level="medium", action=lambda payload: calls.append(("second", payload)))

        with _workspace_with_workflow(nodes, edges=edges) as root:
            result = _coordinator(
                root,
                tool_resolver=resolver,
                plugin_tool_payload_builder=lambda _node, _state: {"value": 1},
            ).run("goal")

        self.assertEqual(calls, [("first", {"value": 1})])
        self.assertEqual(result.stage_trace, ["first", "second"])

    def test_request_contains_workflow_run_id(self):
        result, _calls = _run_approval_tool()
        second, _calls = _run_approval_tool()

        workflow_run_id = _only_approval_request(result)["workflow_run_id"]
        self.assertIsInstance(workflow_run_id, str)
        self.assertTrue(workflow_run_id.startswith("workflow_run_"))
        uuid.UUID(workflow_run_id.removeprefix("workflow_run_"))
        self.assertNotEqual(
            workflow_run_id,
            _only_approval_request(second)["workflow_run_id"],
        )

    def test_request_contains_unique_request_id(self):
        first, _calls = _run_approval_tool()
        second, _calls = _run_approval_tool()

        first_id = _only_approval_request(first)["request_id"]
        second_id = _only_approval_request(second)["request_id"]
        self.assertNotEqual(first_id, second_id)
        self.assertTrue(first_id.startswith("plugin_tool_approval_"))
        uuid.UUID(first_id.removeprefix("plugin_tool_approval_"))

    def test_request_contains_payload_hash(self):
        result, _calls = _run_approval_tool(payload={"value": 1})

        self.assertRegex(_only_approval_request(result)["payload_hash"], _SHA256_RE)

    def test_request_contains_schema_hash(self):
        result, _calls = _run_approval_tool()

        self.assertRegex(_only_approval_request(result)["schema_hash"], _SHA256_RE)

    def test_same_payload_produces_same_payload_hash(self):
        first, _calls = _run_approval_tool(payload={"value": 1})
        second, _calls = _run_approval_tool(payload={"value": 1})

        self.assertEqual(_only_approval_request(first)["payload_hash"], _only_approval_request(second)["payload_hash"])

    def test_payload_key_order_does_not_change_hash(self):
        schema = _object_schema({"a": {"type": "integer"}, "b": {"type": "integer"}})
        first, _calls = _run_approval_tool(payload={"a": 1, "b": 2}, schema=schema)
        second, _calls = _run_approval_tool(payload={"b": 2, "a": 1}, schema=schema)

        self.assertEqual(_only_approval_request(first)["payload_hash"], _only_approval_request(second)["payload_hash"])

    def test_payload_change_changes_hash(self):
        first, _calls = _run_approval_tool(payload={"value": 1})
        second, _calls = _run_approval_tool(payload={"value": 2})

        self.assertNotEqual(_only_approval_request(first)["payload_hash"], _only_approval_request(second)["payload_hash"])

    def test_schema_change_changes_schema_hash(self):
        first, _calls = _run_approval_tool(schema=_object_schema({"value": {"type": "integer"}}))
        second, _calls = _run_approval_tool(schema=_object_schema({"value": {"type": "number"}}))

        self.assertNotEqual(_only_approval_request(first)["schema_hash"], _only_approval_request(second)["schema_hash"])

    def test_payload_summary_contains_keys_not_values(self):
        payload = {"safe_key": "secret-value", "other": {"nested": "hidden"}}
        schema = _object_schema({"safe_key": {"type": "string"}, "other": {"type": "object"}})
        result, _calls = _run_approval_tool(payload=payload, schema=schema)

        summary_text = json.dumps(_only_approval_request(result)["payload_summary"], ensure_ascii=False)
        self.assertIn("safe_key", summary_text)
        self.assertIn("other", summary_text)
        self.assertNotIn("secret-value", summary_text)
        self.assertNotIn("hidden", summary_text)

    def test_request_contains_no_full_features(self):
        payload = {"features": {"tumor_size_cm": 3.5, "secret_marker": "patient-secret-value"}}
        schema = _object_schema({"features": {"type": "object"}}, required=["features"])
        result, _calls = _run_approval_tool(payload=payload, schema=schema)

        request_text = json.dumps(_only_approval_request(result), ensure_ascii=False)
        self.assertIn("features", request_text)
        self.assertNotIn("tumor_size_cm", request_text)
        self.assertNotIn("patient-secret-value", request_text)

    def test_request_contains_no_prediction_input_echo(self):
        payload = {"prediction": {"input_echo": "echo-secret", "probability": 0.9}}
        schema = _object_schema({"prediction": {"type": "object"}}, required=["prediction"])
        result, _calls = _run_approval_tool(payload=payload, schema=schema)

        request_text = json.dumps(_only_approval_request(result), ensure_ascii=False)
        self.assertIn("prediction", request_text)
        self.assertNotIn("input_echo", request_text)
        self.assertNotIn("echo-secret", request_text)
        self.assertNotIn("0.9", request_text)

    def test_request_contains_no_absolute_paths(self):
        payload = {"value": r"C:\Users\name\model.joblib"}
        schema = _object_schema({"value": {"type": "string"}})
        result, _calls = _run_approval_tool(payload=payload, schema=schema)

        request_text = json.dumps(_only_approval_request(result), ensure_ascii=False)
        self.assertNotIn(r"C:\Users\name\model.joblib", request_text)
        self.assertNotIn("[REDACTED_PATH]", request_text)

    def test_request_is_valid_json(self):
        result, _calls = _run_approval_tool()

        request_item = _approval_request_items(result)[0]
        self.assertEqual(json.loads(request_item)["kind"], "plugin_tool_approval_request")

    def test_interrupted_execution_envelope_is_valid_json(self):
        result, _calls = _run_approval_tool()

        execution_item = _execution_items(result)[0]
        self.assertEqual(json.loads(execution_item)["kind"], "plugin_tool_execution")

    def test_execution_envelope_references_request_id(self):
        result, _calls = _run_approval_tool()

        self.assertEqual(
            _only_execution_record(result)["approval_request_id"],
            _only_approval_request(result)["request_id"],
        )

    def test_request_resume_supported_is_false(self):
        result, _calls = _run_approval_tool()

        self.assertIs(_only_approval_request(result)["resume_supported"], False)

    def test_execution_resume_supported_is_false(self):
        result, _calls = _run_approval_tool()

        self.assertIs(_only_execution_record(result)["resume_supported"], False)

    def test_pending_is_not_recorded_as_failed(self):
        result, _calls = _run_approval_tool()

        self.assertNotEqual(_only_execution_record(result)["status"], "failed")

    def test_pending_is_not_recorded_as_completed(self):
        result, _calls = _run_approval_tool()

        self.assertNotEqual(_only_execution_record(result)["status"], "completed")

    def test_invalid_risk_creates_no_request(self):
        result, calls = _run_approval_tool(risk_level="critical-plus")

        self.assertEqual(calls, [])
        self.assertEqual(_approval_requests(result), [])
        self.assertEqual(_only_execution_record(result)["error_code"], "tool_risk_configuration_invalid")

    def test_invalid_schema_creates_no_request(self):
        result, calls = _run_approval_tool(schema={"type": "object", "patternProperties": {}}, payload={})

        self.assertEqual(calls, [])
        self.assertEqual(_approval_requests(result), [])
        self.assertEqual(_only_execution_record(result)["error_code"], "tool_schema_unsupported")

    def test_payload_schema_mismatch_creates_no_request(self):
        schema = _object_schema({"value": {"type": "integer"}}, required=["value"])
        result, calls = _run_approval_tool(payload={"value": "1"}, schema=schema)

        self.assertEqual(calls, [])
        self.assertEqual(_approval_requests(result), [])
        self.assertEqual(_only_execution_record(result)["error_code"], "tool_payload_schema_invalid")

    def test_missing_builder_creates_no_request(self):
        calls = []
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            result = _coordinator(
                root,
                tool_resolver=lambda name: _tool(name, risk_level="medium", action=lambda payload: calls.append(payload)),
            ).run("goal")

        self.assertEqual(calls, [])
        self.assertEqual(_approval_requests(result), [])
        self.assertEqual(_only_execution_record(result)["error_code"], "missing_payload_builder")

    def test_resolver_failure_creates_no_request(self):
        with _workspace_with_workflow([_plugin_node("tool_node", "missing_tool")]) as root:
            result = _coordinator(
                root,
                tool_resolver=lambda name: _raise(KeyError(name)),
                plugin_tool_payload_builder=lambda _node, _state: {},
            ).run("goal")

        self.assertEqual(_approval_requests(result), [])
        self.assertEqual(_only_execution_record(result)["stage"], "resolve")

    def test_legacy_no_resolver_behavior_is_unchanged(self):
        nodes = [_plugin_node("tool_node", "demo_tool"), _plugin_node("second", "demo_tool")]
        with _workspace_with_workflow(nodes, edges=[_edge("tool_node", "second")]) as root:
            result = _coordinator(root, plugin_tool_payload_builder=lambda _node, _state: {}).run("goal")

        self.assertEqual(_approval_requests(result), [])
        self.assertEqual(_execution_records(result), [])
        self.assertEqual(result.stage_trace, ["tool_node", "second"])
        self.assertIn("plugin_tool node tool_node requested handler demo_tool", result.state.action_results)

    def test_low_without_approval_action_still_executes(self):
        result, calls = _run_approval_tool(risk_level="low", approval_action=None)

        self.assertEqual(calls, [{"value": 1}])
        self.assertEqual(_approval_requests(result), [])
        self.assertEqual(_only_execution_record(result)["status"], "completed")

    def test_none_without_approval_action_executes(self):
        result, calls = _run_approval_tool(risk_level="none", approval_action=None)

        self.assertEqual(calls, [{"value": 1}])
        self.assertEqual(_approval_requests(result), [])
        self.assertEqual(_only_execution_record(result)["status"], "completed")

    def test_tool_approved_by_does_not_bypass_workflow_request(self):
        result, calls = _run_approval_tool(risk_level="medium", approved_by="tester")

        self.assertEqual(calls, [])
        self.assertEqual(_only_approval_request(result)["status"], "pending")

    def test_approval_request_does_not_modify_payload(self):
        payload = {"nested": {"value": 1}}
        schema = _object_schema({"nested": {"type": "object"}})

        _run_approval_tool(payload=payload, schema=schema)

        self.assertEqual(payload, {"nested": {"value": 1}})

    def test_approval_request_does_not_modify_agent_state(self):
        result, _calls = _run_approval_tool()

        self.assertEqual(result.state.user_goal, "goal")
        self.assertEqual(result.state.evidence, [])
        self.assertEqual(result.state.gate_decisions, [])

    def test_workflow_module_contains_no_hcc_tool_names(self):
        workflow_source = (ROOT / "src" / "reasoning_agent_template" / "workflow.py").read_text(encoding="utf-8")

        self.assertNotIn("hcc_check_feature_completeness", workflow_source)
        self.assertNotIn("hcc_predict_pathological_grade", workflow_source)
        self.assertNotIn("hcc_explain_prediction_with_shap", workflow_source)

    def test_no_checkpoint_or_resume_is_claimed(self):
        result, _calls = _run_approval_tool()

        public_trace = json.dumps(_json_records(result), ensure_ascii=False)
        self.assertNotIn("checkpoint", public_trace)
        self.assertNotIn("resume_token", public_trace)
        self.assertIs(_only_approval_request(result)["resume_supported"], False)
        self.assertIs(_only_execution_record(result)["resume_supported"], False)


ROOT = Path(__file__).resolve().parents[1]
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _run_approval_tool(
    *,
    risk_level="medium",
    approval_action=None,
    approved_by=None,
    payload=None,
    schema=None,
):
    calls = []
    payload = {"value": 1} if payload is None else payload
    schema = _object_schema({"value": {"type": "integer"}}, required=["value"]) if schema is None else schema

    with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
        result = _coordinator(
            root,
            tool_resolver=lambda name: _tool(
                name,
                risk_level=risk_level,
                approval_action=approval_action,
                approved_by=approved_by,
                action=lambda given: calls.append(given) or {"ok": True},
                input_schema=schema,
            ),
            plugin_tool_payload_builder=lambda _node, _state: payload,
        ).run("goal")

    return result, calls


def _coordinator(root, **kwargs):
    config = AgentConfig.default(workspace_root=root)
    config.knowledge["directory"] = str(root / "knowledge")
    return TemplateCoordinator(config=config, workspace_root=root, **kwargs)


def _tool(
    name,
    *,
    risk_level="low",
    approval_action=None,
    approved_by=None,
    action=None,
    input_schema=None,
):
    return RuntimeTool(
        name=name,
        description=f"Fake tool {name}.",
        action=action or (lambda _payload: {"ok": True}),
        approval_action=approval_action,
        approved_by=approved_by,
        input_schema=input_schema or {"type": "object"},
        risk_level=risk_level,
    )


def _object_schema(properties, *, required=None, additional=True):
    schema = {
        "additionalProperties": additional,
        "properties": properties,
        "type": "object",
    }
    if required is not None:
        schema["required"] = list(required)
    return schema


def _json_records(result):
    records = []
    for item in result.state.action_results:
        try:
            parsed = json.loads(item)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            records.append(parsed)
    return records


def _approval_request_items(result):
    items = []
    for item in result.state.action_results:
        try:
            parsed = json.loads(item)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and parsed.get("kind") == "plugin_tool_approval_request":
            items.append(item)
    return items


def _execution_items(result):
    items = []
    for item in result.state.action_results:
        try:
            parsed = json.loads(item)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and parsed.get("kind") == "plugin_tool_execution":
            items.append(item)
    return items


def _approval_requests(result):
    return [record for record in _json_records(result) if record.get("kind") == "plugin_tool_approval_request"]


def _execution_records(result):
    return [record for record in _json_records(result) if record.get("kind") == "plugin_tool_execution"]


def _only_approval_request(result):
    records = _approval_requests(result)
    if len(records) != 1:
        raise AssertionError(f"expected one approval request, got {records!r}; action_results={result.state.action_results!r}")
    return records[0]


def _only_execution_record(result):
    records = _execution_records(result)
    if len(records) != 1:
        raise AssertionError(f"expected one execution record, got {records!r}; action_results={result.state.action_results!r}")
    return records[0]


def _plugin_node(node_id, handler):
    return {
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


def _edge(from_node, to_node):
    return {
        "condition": "next",
        "from": from_node,
        "id": f"{from_node}_to_{to_node}",
        "to": to_node,
        "type": "flow",
    }


class _workspace_with_workflow:
    def __init__(self, nodes, *, edges=None):
        self.nodes = list(nodes)
        self.edges = list(edges or [])
        self._tmp = tempfile.TemporaryDirectory()

    def __enter__(self):
        root = Path(self._tmp.__enter__())
        (root / "knowledge").mkdir()
        workflow_path = root / "configs" / "workflows" / "default.workflow.json"
        workflow_path.parent.mkdir(parents=True)
        workflow = {
            "edges": self.edges,
            "name": "test-plugin-approval-workflow",
            "nodes": self.nodes,
            "protected_nodes": [],
            "revision": "test",
            "start_node": self.nodes[0]["id"],
            "terminal_nodes": [self.nodes[-1]["id"]],
            "version": "1.0",
        }
        workflow_path.write_text(json.dumps(workflow, ensure_ascii=False, indent=2), encoding="utf-8")
        return root

    def __exit__(self, exc_type, exc, tb):
        return self._tmp.__exit__(exc_type, exc, tb)


def _raise(exc):
    raise exc


if __name__ == "__main__":
    unittest.main()
