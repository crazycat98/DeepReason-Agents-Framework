import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from reasoning_agent_template.config import AgentConfig
from reasoning_agent_template.runtime import RuntimeTool
from reasoning_agent_template.workflow import TemplateCoordinator


class WorkflowPluginApprovalDecisionTests(unittest.TestCase):
    def test_default_without_resolver_remains_pending(self):
        result, calls, resolver_calls = _run_tool_without_resolver()

        self.assertEqual(calls, [])
        self.assertEqual(resolver_calls, [])
        self.assertEqual(_kinds(result), ["plugin_tool_approval_request", "plugin_tool_execution"])
        self.assertEqual(_only_execution(result)["status"], "interrupted")
        self.assertEqual(_decisions(result), [])

    def test_approval_resolver_is_lazy(self):
        calls = []
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            _coordinator(
                root,
                tool_resolver=lambda name: _tool(name),
                plugin_tool_payload_builder=lambda _node, _state: {"value": 1},
                plugin_tool_approval_resolver=lambda request: calls.append(request) or _decision(request, "approved"),
            )

        self.assertEqual(calls, [])

    def test_low_tool_without_gate_does_not_call_resolver(self):
        result, calls, resolver_calls = _run_tool(risk_level="low", decision_status="approved")

        self.assertEqual(calls, [{"value": 1}])
        self.assertEqual(resolver_calls, [])
        self.assertEqual(_approval_requests(result), [])

    def test_resolver_receives_safe_request_copy(self):
        seen = []
        payload = {"features": {"secret": "patient-value"}, "prediction": {"input_echo": "hidden"}}
        schema = _object_schema({"features": {"type": "object"}, "prediction": {"type": "object"}})

        result, _calls, _resolver_calls = _run_tool(
            payload=payload,
            schema=schema,
            resolver=lambda request: seen.append(request) or _decision(request, "pending"),
        )

        request = seen[0]
        text = json.dumps(request, ensure_ascii=False)
        self.assertEqual(request, _only_request(result))
        self.assertNotIn("patient-value", text)
        self.assertNotIn("input_echo", text)
        self.assertNotIn("hidden", text)
        self.assertNotIn("schema", request)
        self.assertNotIn("action", request)
        self.assertNotIn("state", request)

    def test_resolver_cannot_mutate_recorded_request(self):
        def resolver(request):
            request["tool_name"] = "changed"
            request["payload_summary"]["top_level_keys"].append("mutated")
            return _decision(_only_request_snapshot, "pending")

        global _only_request_snapshot
        _only_request_snapshot = None

        def capturing_resolver(request):
            global _only_request_snapshot
            _only_request_snapshot = dict(request)
            _only_request_snapshot["payload_summary"] = dict(request["payload_summary"])
            _only_request_snapshot["payload_summary"]["top_level_keys"] = list(
                request["payload_summary"]["top_level_keys"]
            )
            return resolver(request)

        result, _calls, _resolver_calls = _run_tool(resolver=capturing_resolver)

        recorded = _only_request(result)
        self.assertEqual(recorded["tool_name"], "demo_tool")
        self.assertNotIn("mutated", recorded["payload_summary"]["top_level_keys"])

    def test_approved_decision_executes_action_once(self):
        result, calls, _resolver_calls = _run_tool(decision_status="approved")

        self.assertEqual(calls, [{"value": 1}])
        record = _only_execution(result)
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["approval_decision"], "approved")
        self.assertEqual(record["decided_by"], "reviewer")

    def test_approved_decision_continues_following_nodes(self):
        calls = []
        nodes = [_plugin_node("first", "needs_approval"), _plugin_node("second", "low_tool")]

        def resolver(name):
            if name == "needs_approval":
                return _tool(name, risk_level="medium", action=lambda payload: calls.append(("first", payload)) or {"ok": True})
            return _tool(name, risk_level="low", action=lambda payload: calls.append(("second", payload)) or {"ok": True})

        with _workspace_with_workflow(nodes, edges=[_edge("first", "second")]) as root:
            result = _coordinator(
                root,
                tool_resolver=resolver,
                plugin_tool_payload_builder=lambda _node, _state: {"value": 1},
                plugin_tool_approval_resolver=lambda request: _decision(request, "approved"),
            ).run("goal")

        self.assertEqual([item[0] for item in calls], ["first", "second"])
        self.assertEqual(result.stage_trace, ["first", "second"])

    def test_pending_decision_does_not_execute_action(self):
        result, calls, _resolver_calls = _run_tool(decision_status="pending")

        self.assertEqual(calls, [])
        self.assertEqual(_only_execution(result)["status"], "interrupted")

    def test_pending_decision_stops_following_nodes(self):
        result, calls = _run_two_node_first_decision("pending")

        self.assertEqual(calls, [])
        self.assertEqual(result.stage_trace, ["first"])

    def test_denied_decision_does_not_execute_action(self):
        result, calls, _resolver_calls = _run_tool(decision_status="denied")

        self.assertEqual(calls, [])
        self.assertEqual(_only_execution(result)["status"], "denied")

    def test_denied_decision_stops_following_nodes(self):
        result, calls = _run_two_node_first_decision("denied")

        self.assertEqual(calls, [])
        self.assertEqual(result.stage_trace, ["first"])

    def test_denied_is_not_failed(self):
        result, _calls, _resolver_calls = _run_tool(decision_status="denied")

        self.assertNotEqual(_only_execution(result)["status"], "failed")

    def test_denied_is_not_completed(self):
        result, _calls, _resolver_calls = _run_tool(decision_status="denied")

        self.assertNotEqual(_only_execution(result)["status"], "completed")

    def test_approved_requires_decided_by(self):
        self._assert_invalid_decision(lambda request: _decision(request, "approved", decided_by=None), "approval_decision_approver_missing")

    def test_denied_requires_decided_by(self):
        self._assert_invalid_decision(lambda request: _decision(request, "denied", decided_by=None), "approval_decision_approver_missing")

    def test_pending_rejects_nonempty_decided_by(self):
        self._assert_invalid_decision(lambda request: _decision(request, "pending", decided_by="reviewer"), "approval_decision_invalid")

    def test_invalid_decision_status_fails_closed(self):
        self._assert_invalid_decision(lambda request: _decision(request, "Approved"), "approval_decision_invalid")

    def test_decision_kind_must_match(self):
        self._assert_invalid_decision(lambda request: {**_decision(request, "approved"), "kind": "wrong"}, "approval_decision_invalid")

    def test_decision_rejects_unknown_fields(self):
        self._assert_invalid_decision(lambda request: {**_decision(request, "approved"), "extra": "nope"}, "approval_decision_invalid")

    def test_resolver_returning_none_fails_closed(self):
        self._assert_invalid_decision(lambda _request: None, "approval_decision_invalid")

    def test_resolver_returning_non_dict_fails_closed(self):
        self._assert_invalid_decision(lambda _request: ["not", "dict"], "approval_decision_invalid")

    def test_resolver_exception_fails_closed(self):
        result, calls, _resolver_calls = _run_tool(resolver=lambda _request: _raise(RuntimeError("resolver secret")))

        self.assertEqual(calls, [])
        record = _only_execution(result)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["error_code"], "approval_resolver_failed")
        self.assertEqual(record["stage"], "approval")

    def test_request_id_mismatch_prevents_action(self):
        self._assert_binding_mismatch("request_id", "other_request")

    def test_workflow_run_id_mismatch_prevents_action(self):
        self._assert_binding_mismatch("workflow_run_id", "workflow_run_other")

    def test_node_id_mismatch_prevents_action(self):
        self._assert_binding_mismatch("node_id", "other_node")

    def test_tool_name_mismatch_prevents_action(self):
        self._assert_binding_mismatch("tool_name", "other_tool")

    def test_risk_level_mismatch_prevents_action(self):
        self._assert_binding_mismatch("risk_level", "high")

    def test_approval_action_mismatch_prevents_action(self):
        self._assert_binding_mismatch("approval_action", "other_action")

    def test_payload_hash_mismatch_prevents_action(self):
        self._assert_binding_mismatch("payload_hash", "0" * 64)

    def test_schema_hash_mismatch_prevents_action(self):
        self._assert_binding_mismatch("schema_hash", "1" * 64)

    def test_previous_run_decision_cannot_be_reused(self):
        captured = {}
        first, _calls, _resolver_calls = _run_tool(resolver=lambda request: captured.setdefault("decision", _decision(request, "approved")))
        self.assertEqual(_only_execution(first)["status"], "completed")

        second, calls, _resolver_calls = _run_tool(resolver=lambda _request: dict(captured["decision"]))

        self.assertEqual(calls, [])
        self.assertEqual(_only_execution(second)["error_code"], "approval_decision_binding_mismatch")

    def test_tool_name_change_after_decision_prevents_action(self):
        tool = _MutableTool("demo_tool")

        def resolver(request):
            decision = _decision(request, "approved")
            tool.name = "changed"
            return decision

        result, calls, _resolver_calls = _run_tool(tool=tool, resolver=resolver)

        self.assertEqual(calls, [])
        self.assertEqual(_only_execution(result)["error_code"], "approval_context_changed")

    def test_tool_risk_change_after_decision_prevents_action(self):
        tool = _MutableTool("demo_tool")

        def resolver(request):
            decision = _decision(request, "approved")
            tool.risk_level = "high"
            return decision

        result, calls, _resolver_calls = _run_tool(tool=tool, resolver=resolver)

        self.assertEqual(calls, [])
        self.assertEqual(_only_execution(result)["error_code"], "approval_context_changed")

    def test_tool_schema_change_after_decision_prevents_action(self):
        tool = _MutableTool("demo_tool")

        def resolver(request):
            decision = _decision(request, "approved")
            tool.input_schema = _object_schema({"value": {"type": "number"}})
            return decision

        result, calls, _resolver_calls = _run_tool(tool=tool, resolver=resolver)

        self.assertEqual(calls, [])
        self.assertEqual(_only_execution(result)["error_code"], "approval_context_changed")

    def test_payload_hash_is_rechecked_before_action(self):
        payload = _SharedDeepcopyDict({"value": 1})

        def resolver(request):
            decision = _decision(request, "approved")
            payload["value"] = 2
            return decision

        result, calls, _resolver_calls = _run_tool(payload=payload, resolver=resolver)

        self.assertEqual(calls, [])
        self.assertEqual(_only_execution(result)["error_code"], "approval_context_changed")

    def test_approved_action_receives_deepcopy(self):
        payload = {"nested": {"value": 1}}
        seen = []

        def action(given):
            given["nested"]["value"] = 2
            seen.append(given)
            return {"ok": True}

        result, calls, _resolver_calls = _run_tool(
            payload=payload,
            schema=_object_schema({"nested": {"type": "object"}}),
            action=action,
        )

        self.assertEqual(_only_execution(result)["status"], "completed")
        self.assertEqual(calls, [])
        self.assertEqual(seen, [{"nested": {"value": 2}}])
        self.assertEqual(payload, {"nested": {"value": 1}})

    def test_approved_action_cannot_mutate_builder_payload(self):
        payload = {"nested": {"value": 1}}

        def action(given):
            given["nested"]["value"] = 2
            return {"ok": True}

        _run_tool(payload=payload, schema=_object_schema({"nested": {"type": "object"}}), action=action)

        self.assertEqual(payload, {"nested": {"value": 1}})

    def test_approved_action_result_uses_safe_envelope(self):
        result, _calls, _resolver_calls = _run_tool(action=lambda _payload: {"input_echo": {"secret": "value"}, "ok": True})

        record = _only_execution(result)
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["result"]["type"], "plugin_tool_output_summary")
        self.assertIs(record["result"]["trace_output_redacted"], True)
        audit = json.dumps(result.state.action_results, ensure_ascii=False)
        self.assertNotIn("input_echo", audit)
        self.assertNotIn("secret", audit)
        self.assertNotIn('"ok"', audit)
        self.assertEqual(record["approval_decision"], "approved")

    def test_approved_action_failure_uses_existing_failure_semantics(self):
        result, calls, _resolver_calls = _run_tool(action=lambda _payload: _raise(ValueError("bad input")))

        self.assertEqual(calls, [])
        record = _only_execution(result)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["stage"], "action")
        self.assertEqual(record["error_code"], "ValueError")
        self.assertEqual(record["approval_decision"], "approved")

    def test_decision_envelope_is_valid_json(self):
        result, _calls, _resolver_calls = _run_tool(decision_status="approved")

        item = _decision_items(result)[0]
        self.assertEqual(json.loads(item)["kind"], "plugin_tool_approval_decision")

    def test_decision_reason_is_sanitized(self):
        result, _calls, _resolver_calls = _run_tool(
            resolver=lambda request: _decision(
                request,
                "approved",
                reason="ok\n" + r"C:\Users\name\secret.txt",
            )
        )

        decision = _only_decision(result)
        self.assertNotIn("\n", decision["reason"])
        self.assertIn("[REDACTED_PATH]", decision["reason"])
        self.assertNotIn(r"C:\Users\name\secret.txt", decision["reason"])

    def test_decided_by_is_sanitized(self):
        result, _calls, _resolver_calls = _run_tool(
            resolver=lambda request: _decision(request, "approved", decided_by="reviewer\n" + r"C:\Users\name")
        )

        decided_by = _only_decision(result)["decided_by"]
        self.assertNotIn("\n", decided_by)
        self.assertNotIn(r"C:\Users\name", decided_by)

    def test_decision_envelope_contains_no_payload(self):
        payload = {"features": {"secret": "patient-value"}}
        schema = _object_schema({"features": {"type": "object"}})
        result, _calls, _resolver_calls = _run_tool(payload=payload, schema=schema)

        text = json.dumps(_only_decision(result), ensure_ascii=False)
        self.assertNotIn("patient-value", text)
        self.assertNotIn("features", text)

    def test_decision_envelope_contains_no_schema(self):
        result, _calls, _resolver_calls = _run_tool()

        decision = _only_decision(result)
        self.assertNotIn("schema_validation_status", decision)
        self.assertNotIn("payload_summary", decision)
        self.assertNotIn("properties", json.dumps(decision))

    def test_record_order_for_pending(self):
        result, _calls, _resolver_calls = _run_tool(decision_status="pending")

        self.assertEqual(_kinds(result), ["plugin_tool_approval_request", "plugin_tool_approval_decision", "plugin_tool_execution"])
        self.assertEqual(_json_records(result)[2]["status"], "interrupted")

    def test_record_order_for_denied(self):
        result, _calls, _resolver_calls = _run_tool(decision_status="denied")

        self.assertEqual(_kinds(result), ["plugin_tool_approval_request", "plugin_tool_approval_decision", "plugin_tool_execution"])
        self.assertEqual(_json_records(result)[2]["status"], "denied")

    def test_record_order_for_approved(self):
        result, _calls, _resolver_calls = _run_tool(decision_status="approved")

        self.assertEqual(_kinds(result), ["plugin_tool_approval_request", "plugin_tool_approval_decision", "plugin_tool_execution"])
        self.assertEqual(_json_records(result)[2]["status"], "completed")

    def test_tool_approved_by_does_not_replace_decision(self):
        no_resolver, no_resolver_calls, _ = _run_tool_without_resolver(approved_by="metadata_user")
        pending, pending_calls, _ = _run_tool(decision_status="pending", approved_by="metadata_user")
        approved, approved_calls, _ = _run_tool(decision_status="approved", approved_by="metadata_user")

        self.assertEqual(no_resolver_calls, [])
        self.assertEqual(_only_execution(no_resolver)["status"], "interrupted")
        self.assertEqual(pending_calls, [])
        self.assertEqual(_only_execution(pending)["status"], "interrupted")
        self.assertEqual(approved_calls, [{"value": 1}])
        self.assertEqual(_only_decision(approved)["decided_by"], "reviewer")

    def test_approved_target_path_tool_fails_closed(self):
        result, calls, _resolver_calls = _run_tool(
            target_path_argument="target",
            payload={"value": 1, "target": "file.txt"},
            schema=_object_schema({"value": {"type": "integer"}, "target": {"type": "string"}}),
        )

        self.assertEqual(calls, [])
        record = _only_execution(result)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["stage"], "approval_validation")
        self.assertEqual(record["error_code"], "workflow_target_path_gate_not_implemented")

    def test_resolver_called_at_most_once(self):
        result, _calls, resolver_calls = _run_tool(decision_status="approved")

        self.assertEqual(len(resolver_calls), 1)
        self.assertEqual(_only_execution(result)["status"], "completed")

    def test_action_called_at_most_once(self):
        _result, calls, _resolver_calls = _run_tool(decision_status="approved")

        self.assertEqual(calls, [{"value": 1}])

    def test_no_checkpoint_or_resume_is_claimed(self):
        result, _calls, _resolver_calls = _run_tool(decision_status="approved")

        text = json.dumps(_json_records(result), ensure_ascii=False)
        self.assertNotIn("checkpoint", text)
        self.assertNotIn("resume_token", text)
        self.assertFalse(_only_request(result)["resume_supported"])
        self.assertFalse(_only_decision(result)["resume_supported"])

    def test_workflow_contains_no_hcc_tool_names(self):
        workflow_source = (ROOT / "src" / "reasoning_agent_template" / "workflow.py").read_text(encoding="utf-8")

        self.assertNotIn("hcc_check_feature_completeness", workflow_source)
        self.assertNotIn("hcc_predict_pathological_grade", workflow_source)
        self.assertNotIn("hcc_explain_prediction_with_shap", workflow_source)

    def _assert_invalid_decision(self, resolver, code):
        result, calls, _resolver_calls = _run_tool(resolver=resolver)

        self.assertEqual(calls, [])
        self.assertEqual(_decisions(result), [])
        record = _only_execution(result)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["stage"], "approval_validation" if code != "approval_resolver_failed" else "approval")
        self.assertEqual(record["error_code"], code)

    def _assert_binding_mismatch(self, field, value):
        def resolver(request):
            decision = _decision(request, "approved")
            decision[field] = value
            return decision

        result, calls, _resolver_calls = _run_tool(resolver=resolver)

        self.assertEqual(calls, [])
        record = _only_execution(result)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["stage"], "approval_validation")
        self.assertEqual(record["error_code"], "approval_decision_binding_mismatch")


ROOT = Path(__file__).resolve().parents[1]


def _run_tool(
    *,
    risk_level="medium",
    approval_action=None,
    approved_by=None,
    decision_status="approved",
    resolver=None,
    payload=None,
    schema=None,
    action=None,
    tool=None,
    target_path_argument=None,
):
    calls = []
    resolver_calls = []
    payload = {"value": 1} if payload is None else payload
    schema = _object_schema({"value": {"type": "integer"}}, required=["value"]) if schema is None else schema
    tool = tool or _tool(
        "demo_tool",
        risk_level=risk_level,
        approval_action=approval_action,
        approved_by=approved_by,
        action=action or (lambda given: calls.append(dict(given)) or {"ok": True}),
        input_schema=schema,
        target_path_argument=target_path_argument,
    )

    def approval_resolver(request):
        resolver_calls.append(request)
        if resolver is not None:
            return resolver(request)
        return _decision(request, decision_status)

    with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
        result = _coordinator(
            root,
            tool_resolver=lambda _name: tool,
            plugin_tool_payload_builder=lambda _node, _state: payload,
            plugin_tool_approval_resolver=approval_resolver,
        ).run("goal")

    return result, calls, resolver_calls


def _run_tool_without_resolver(*, approved_by=None):
    calls = []
    with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
        result = _coordinator(
            root,
            tool_resolver=lambda name: _tool(name, risk_level="medium", approved_by=approved_by, action=lambda payload: calls.append(payload)),
            plugin_tool_payload_builder=lambda _node, _state: {"value": 1},
        ).run("goal")

    return result, calls, []


def _run_two_node_first_decision(decision_status):
    calls = []
    nodes = [_plugin_node("first", "needs_approval"), _plugin_node("second", "low_tool")]

    def resolver(name):
        if name == "needs_approval":
            return _tool(name, risk_level="medium", action=lambda payload: calls.append(("first", payload)))
        return _tool(name, risk_level="low", action=lambda payload: calls.append(("second", payload)) or {"ok": True})

    with _workspace_with_workflow(nodes, edges=[_edge("first", "second")]) as root:
        result = _coordinator(
            root,
            tool_resolver=resolver,
            plugin_tool_payload_builder=lambda _node, _state: {"value": 1},
            plugin_tool_approval_resolver=lambda request: _decision(request, decision_status),
        ).run("goal")

    return result, calls


_DEFAULT_DECIDED_BY = object()


def _decision(request, status, *, decided_by=_DEFAULT_DECIDED_BY, reason="safe approval"):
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
    if decided_by is _DEFAULT_DECIDED_BY:
        if status in {"approved", "denied"}:
            decision["decided_by"] = "reviewer"
    elif decided_by is not None:
        decision["decided_by"] = decided_by
    elif status in {"approved", "denied"}:
        pass
    if reason is not None:
        decision["reason"] = reason
    return decision


def _coordinator(root, **kwargs):
    config = AgentConfig.default(workspace_root=root)
    config.knowledge["directory"] = str(root / "knowledge")
    return TemplateCoordinator(config=config, workspace_root=root, **kwargs)


def _tool(
    name,
    *,
    risk_level="medium",
    approval_action=None,
    approved_by=None,
    action=None,
    input_schema=None,
    target_path_argument=None,
):
    return RuntimeTool(
        name=name,
        description=f"Fake tool {name}.",
        action=action or (lambda _payload: {"ok": True}),
        approval_action=approval_action,
        approved_by=approved_by,
        input_schema=input_schema or {"type": "object"},
        risk_level=risk_level,
        target_path_argument=target_path_argument,
    )


class _MutableTool:
    def __init__(self, name):
        self.name = name
        self.description = f"Mutable tool {name}."
        self.action = lambda payload: {"ok": True, "value": payload["value"]}
        self.approval_action = None
        self.input_schema = _object_schema({"value": {"type": "integer"}}, required=["value"])
        self.risk_level = "medium"
        self.target_path_argument = None


class _SharedDeepcopyDict(dict):
    def __deepcopy__(self, memo):
        return self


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


def _approval_requests(result):
    return [record for record in _json_records(result) if record.get("kind") == "plugin_tool_approval_request"]


def _decisions(result):
    return [record for record in _json_records(result) if record.get("kind") == "plugin_tool_approval_decision"]


def _executions(result):
    return [record for record in _json_records(result) if record.get("kind") == "plugin_tool_execution"]


def _decision_items(result):
    return [
        item
        for item in result.state.action_results
        if _loads_kind(item) == "plugin_tool_approval_decision"
    ]


def _loads_kind(item):
    try:
        parsed = json.loads(item)
    except json.JSONDecodeError:
        return None
    return parsed.get("kind") if isinstance(parsed, dict) else None


def _kinds(result):
    return [record["kind"] for record in _json_records(result)]


def _only_request(result):
    records = _approval_requests(result)
    if len(records) != 1:
        raise AssertionError(f"expected one approval request, got {records!r}")
    return records[0]


def _only_decision(result):
    records = _decisions(result)
    if len(records) != 1:
        raise AssertionError(f"expected one approval decision, got {records!r}")
    return records[0]


def _only_execution(result):
    records = _executions(result)
    if len(records) != 1:
        raise AssertionError(f"expected one execution record, got {records!r}; all={_json_records(result)!r}")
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
            "name": "test-plugin-approval-decision-workflow",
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
