import json
import math
import tempfile
from collections import UserDict
import unittest
from pathlib import Path

from reasoning_agent_template.config import AgentConfig
from reasoning_agent_template.hcc_tools import create_hcc_feature_completeness_tool
from reasoning_agent_template.runtime import RuntimeTool
from reasoning_agent_template.workflow import TemplateCoordinator


class WorkflowPluginToolTests(unittest.TestCase):
    def test_plugin_tool_preserves_legacy_no_executor_behavior(self):
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            result = _coordinator(root).run("hello")

        self.assertIn("plugin_tool node tool_node requested handler demo_tool", result.state.action_results)
        self.assertTrue(
            any("plugin_tool node tool_node has no local executor" in note for note in result.state.verification_notes)
        )
        self.assertEqual(_plugin_records(result), [])

    def test_plugin_tool_resolver_is_lazy(self):
        calls = []

        def resolver(name):
            calls.append(name)
            return _tool(name)

        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            coordinator = _coordinator(root, tool_resolver=resolver, plugin_tool_payload_builder=lambda _n, _s: {})
            self.assertEqual(calls, [])
            coordinator.run("hello")

        self.assertEqual(calls, ["demo_tool"])

    def test_valid_payload_passes_tool_schema(self):
        calls = []
        schema = _object_schema({"value": {"type": "integer"}}, required=["value"], additional=False)

        def action(payload):
            calls.append(payload)
            return {"ok": True}

        result = _run_tool(schema=schema, payload={"value": 1}, action=action)

        self.assertEqual(calls, [{"value": 1}])
        self.assertEqual(_only_record(result)["status"], "completed")

    def test_required_field_missing_prevents_action(self):
        calls = []
        schema = _object_schema({"value": {"type": "integer"}}, required=["value"], additional=False)

        result = _run_tool(schema=schema, payload={}, action=lambda payload: calls.append(payload))

        self.assertEqual(calls, [])
        record = _only_record(result)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["error_code"], "tool_payload_schema_invalid")
        self.assertEqual(record["stage"], "schema_validation")

    def test_additional_property_prevents_action(self):
        calls = []
        schema = _object_schema({"value": {"type": "integer"}}, required=["value"], additional=False)

        result = _run_tool(schema=schema, payload={"value": 1, "extra": 2}, action=lambda payload: calls.append(payload))

        self.assertEqual(calls, [])
        self.assertEqual(_only_record(result)["error_code"], "tool_payload_schema_invalid")

    def test_nested_object_schema_is_validated(self):
        calls = []
        schema = _object_schema(
            {
                "nested": _object_schema(
                    {"name": {"type": "string", "minLength": 2}},
                    required=["name"],
                    additional=False,
                )
            },
            required=["nested"],
            additional=False,
        )

        result = _run_tool(schema=schema, payload={"nested": {"name": "x"}}, action=lambda payload: calls.append(payload))
        mapping_result = _run_tool(
            schema=schema,
            payload={"nested": UserDict({"name": "ok"})},
            action=lambda payload: calls.append(payload),
        )

        self.assertEqual(calls, [])
        self.assertIn("$.nested.name", _only_record(result)["error_message"])
        self.assertEqual(_only_record(mapping_result)["error_code"], "tool_payload_schema_invalid")

    def test_array_items_are_validated(self):
        calls = []
        schema = _object_schema(
            {"items": {"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 3}},
            required=["items"],
            additional=False,
        )

        result = _run_tool(schema=schema, payload={"items": [1, "two"]}, action=lambda payload: calls.append(payload))
        tuple_result = _run_tool(schema=schema, payload={"items": (1, 2)}, action=lambda payload: calls.append(payload))

        self.assertEqual(calls, [])
        self.assertIn("$.items[1]", _only_record(result)["error_message"])
        self.assertEqual(_only_record(tuple_result)["error_code"], "tool_payload_schema_invalid")

    def test_bool_does_not_satisfy_integer_schema(self):
        calls = []
        schema = _object_schema({"value": {"type": "integer"}}, required=["value"], additional=False)

        result = _run_tool(schema=schema, payload={"value": True}, action=lambda payload: calls.append(payload))

        self.assertEqual(calls, [])
        self.assertEqual(_only_record(result)["error_code"], "tool_payload_schema_invalid")

    def test_bool_does_not_satisfy_number_schema(self):
        calls = []
        schema = _object_schema({"value": {"type": "number"}}, required=["value"], additional=False)

        bool_result = _run_tool(schema=schema, payload={"value": False}, action=lambda payload: calls.append(payload))
        string_result = _run_tool(schema=schema, payload={"value": "1.0"}, action=lambda payload: calls.append(payload))

        self.assertEqual(calls, [])
        self.assertEqual(_only_record(bool_result)["error_code"], "tool_payload_schema_invalid")
        self.assertEqual(_only_record(string_result)["error_code"], "tool_payload_schema_invalid")

    def test_non_finite_number_is_rejected(self):
        for value in [math.nan, math.inf, -math.inf]:
            with self.subTest(value=value):
                calls = []
                schema = _object_schema({"value": {"type": "number"}}, required=["value"], additional=False)

                result = _run_tool(schema=schema, payload={"value": value}, action=lambda payload: calls.append(payload))

                self.assertEqual(calls, [])
                self.assertEqual(_only_record(result)["error_code"], "tool_payload_schema_invalid")

    def test_enum_comparison_is_type_sensitive(self):
        calls = []
        schema = _object_schema({"value": {"type": "boolean", "enum": [1]}}, required=["value"], additional=False)

        result = _run_tool(schema=schema, payload={"value": True}, action=lambda payload: calls.append(payload))

        self.assertEqual(calls, [])
        self.assertEqual(_only_record(result)["error_code"], "tool_payload_schema_invalid")

    def test_const_comparison_is_type_sensitive(self):
        calls = []
        schema = _object_schema({"value": {"const": 1}}, required=["value"], additional=False)

        result = _run_tool(schema=schema, payload={"value": True}, action=lambda payload: calls.append(payload))

        self.assertEqual(calls, [])
        self.assertEqual(_only_record(result)["error_code"], "tool_payload_schema_invalid")

    def test_any_of_requires_one_matching_branch(self):
        calls = []
        schema = _object_schema(
            {"value": {"anyOf": [{"type": "integer"}, {"type": "string", "minLength": 2}]}},
            required=["value"],
            additional=False,
        )

        valid = _run_tool(schema=schema, payload={"value": "ok"}, action=lambda payload: calls.append(payload) or {"ok": True})
        invalid = _run_tool(schema=schema, payload={"value": False}, action=lambda payload: calls.append(payload))

        self.assertEqual(_only_record(valid)["status"], "completed")
        self.assertEqual(_only_record(invalid)["status"], "failed")
        self.assertEqual(calls, [{"value": "ok"}])

    def test_one_of_requires_exactly_one_matching_branch(self):
        calls = []
        schema = _object_schema(
            {"value": {"oneOf": [{"type": "integer"}, {"type": "number"}]}},
            required=["value"],
            additional=False,
        )

        result = _run_tool(schema=schema, payload={"value": 1}, action=lambda payload: calls.append(payload))

        self.assertEqual(calls, [])
        self.assertEqual(_only_record(result)["error_code"], "tool_payload_schema_invalid")

    def test_invalid_tool_schema_prevents_action(self):
        calls = []
        invalid_schemas = [
            {"type": "object", "required": "value"},
            {"type": "object", "required": ["value", "value"]},
            {"type": "object", "properties": {"value": "integer"}},
            {"type": "object", "properties": {"value": {"enum": []}}},
            {"type": "object", "properties": {"value": {"type": "number", "minimum": 10, "maximum": 1}}},
            {"type": "object", "properties": {"value": {"type": "string", "minLength": 3, "maxLength": 2}}},
            {"type": "object", "properties": {"items": {"type": "array", "minItems": 3, "maxItems": 2}}},
        ]

        for schema in invalid_schemas:
            with self.subTest(schema=schema):
                result = _run_tool(schema=schema, payload={"value": 1, "items": [1, 2, 3]}, action=lambda payload: calls.append(payload))
                self.assertEqual(_only_record(result)["error_code"], "tool_schema_invalid")

        self.assertEqual(calls, [])

    def test_unsupported_schema_keyword_fails_closed(self):
        calls = []
        result = _run_tool(schema={"type": "object", "patternProperties": {}}, payload={}, action=lambda payload: calls.append(payload))
        nested_schema = _object_schema({"nested": {"type": "object", "patternProperties": {}}})
        nested = _run_tool(schema=nested_schema, payload={"nested": {}}, action=lambda payload: calls.append(payload))

        self.assertEqual(calls, [])
        self.assertEqual(_only_record(result)["error_code"], "tool_schema_unsupported")
        self.assertEqual(_only_record(nested)["error_code"], "tool_schema_unsupported")
        self.assertEqual(_only_record(nested)["stage"], "schema_validation")

    def test_schema_error_does_not_contain_field_value(self):
        schema = _object_schema({"secret": {"type": "integer"}}, required=["secret"], additional=False)

        result = _run_tool(schema=schema, payload={"secret": "patient-secret-value"})

        trace = json.dumps(_only_record(result), ensure_ascii=False)
        self.assertIn("$.secret", trace)
        self.assertNotIn("patient-secret-value", trace)

    def test_schema_validation_does_not_mutate_payload(self):
        payload = {"nested": {"value": 1}}
        schema = _object_schema({"nested": _object_schema({"value": {"type": "integer"}})}, required=["nested"])

        _run_tool(schema=schema, payload=payload, action=lambda given: given["nested"].update(value=2) or {"ok": True})

        self.assertEqual(payload, {"nested": {"value": 1}})

    def test_completed_record_is_valid_json_envelope(self):
        result = _run_tool(action=lambda _payload: {"ok": True})

        record = _only_record(result)
        self.assertEqual(record["kind"], "plugin_tool_execution")
        self.assertEqual(record["node_id"], "tool_node")
        self.assertEqual(record["tool_name"], "demo_tool")
        self.assertEqual(record["risk_level"], "low")
        self.assertEqual(record["status"], "completed")
        self.assertIs(record["action_executed"], True)
        self.assertIs(record["output_present"], True)
        self.assertIs(record["output_accepted"], True)
        self.assertIs(record["node_result_recorded"], False)
        self.assertIs(record["trace_output_redacted"], True)
        self.assertEqual(record["result"]["type"], "plugin_tool_output_summary")
        self.assertIs(record["result"]["trace_output_redacted"], True)

    def test_failed_record_is_valid_json_envelope(self):
        result = _run_tool(action=lambda _payload: _raise(ValueError("bad input")))

        record = _only_record(result)
        self.assertEqual(record["kind"], "plugin_tool_execution")
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["stage"], "action")
        self.assertEqual(record["error_code"], "ValueError")

    def test_not_executed_record_is_valid_json_envelope(self):
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            result = _coordinator(root, tool_resolver=lambda name: _tool(name)).run("hello")

        record = _only_record(result)
        self.assertEqual(record["kind"], "plugin_tool_execution")
        self.assertEqual(record["status"], "not_executed")
        self.assertEqual(record["stage"], "payload_build")
        self.assertEqual(record["error_code"], "missing_payload_builder")

    def test_result_nan_is_not_serializable_success(self):
        result = _run_tool(action=lambda _payload: {"value": math.nan})

        record = _only_record(result)
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["error_code"], "tool_result_not_json_serializable")
        self.assertNotIn("result", record)

    def test_result_infinity_is_not_serializable_success(self):
        result = _run_tool(action=lambda _payload: {"value": math.inf})

        self.assertEqual(_only_record(result)["error_code"], "tool_result_not_json_serializable")

    def test_result_bytes_is_not_serializable_success(self):
        result = _run_tool(action=lambda _payload: {"value": b"secret"})

        self.assertEqual(_only_record(result)["error_code"], "tool_result_not_json_serializable")

    def test_result_custom_object_is_not_serializable_success(self):
        for value in [object(), {1, 2}, lambda: None]:
            with self.subTest(value_type=type(value).__name__):
                result = _run_tool(action=lambda _payload, item=value: {"value": item})
                self.assertEqual(_only_record(result)["error_code"], "tool_result_not_json_serializable")

    def test_serialization_failure_does_not_store_repr(self):
        class SecretObject:
            def __repr__(self):
                return "SECRET_REPR"

        result = _run_tool(action=lambda _payload: {"value": SecretObject()})

        trace = json.dumps(_only_record(result), ensure_ascii=False)
        self.assertNotIn("SECRET_REPR", trace)
        self.assertNotIn("SecretObject", trace)

    def test_input_echo_is_redacted_from_public_result(self):
        raw = {"input_echo": {"secret": "value"}, "items": ["ok"]}

        result = _run_tool(action=lambda _payload: raw)

        self.assertEqual(raw, {"input_echo": {"secret": "value"}, "items": ["ok"]})
        trace = json.dumps(_only_record(result), ensure_ascii=False)
        self.assertNotIn("input_echo", trace)
        self.assertNotIn("secret", trace)
        self.assertNotIn("value", trace)

    def test_missing_features_names_are_not_persisted_in_audit(self):
        result = _run_tool(action=lambda _payload: {"missing_features": ["tumor_size_cm", "afp_ng_ml"]})

        trace = json.dumps(_only_record(result), ensure_ascii=False)
        self.assertNotIn("missing_features", trace)
        self.assertNotIn("tumor_size_cm", trace)

    def test_features_used_names_are_not_persisted_in_audit(self):
        result = _run_tool(action=lambda _payload: {"features_used": ["tumor_size_cm", "afp_ng_ml"]})

        trace = json.dumps(_only_record(result), ensure_ascii=False)
        self.assertNotIn("features_used", trace)
        self.assertNotIn("tumor_size_cm", trace)

    def test_absolute_windows_path_is_redacted(self):
        result = _run_tool(action=lambda _payload: {"artifact_id": "model-v1", "message": r"C:\Users\name\model.joblib"})

        trace = json.dumps(_only_record(result), ensure_ascii=False)
        self.assertNotIn(r"C:\Users\name\model.joblib", trace)
        self.assertNotIn("model-v1", trace)

    def test_absolute_posix_path_is_redacted(self):
        result = _run_tool(action=lambda _payload: {"message": "/home/name/project/model.joblib"})

        trace = json.dumps(_only_record(result), ensure_ascii=False)
        self.assertNotIn("/home/name/project/model.joblib", trace)

    def test_error_message_control_characters_are_removed(self):
        result = _run_tool(action=lambda _payload: _raise(ValueError("bad\npath\tvalue\x00")))

        message = _only_record(result)["error_message"]
        self.assertNotIn("\n", message)
        self.assertNotIn("\t", message)
        self.assertNotIn("\x00", message)

    def test_error_message_is_truncated(self):
        result = _run_tool(action=lambda _payload: _raise(ValueError("x" * 400)))

        self.assertLessEqual(len(_only_record(result)["error_message"]), 240)

    def test_deep_result_is_depth_limited(self):
        value = {"a": {"b": {"c": {"d": {"e": {"f": {"g": "secret"}}}}}}}

        result = _run_tool(action=lambda _payload: value)

        trace = json.dumps(_only_record(result), ensure_ascii=False)
        self.assertNotIn("[TRUNCATED_DEPTH]", trace)
        self.assertNotIn("secret", trace)

    def test_large_list_is_item_limited(self):
        result = _run_tool(action=lambda _payload: {"items": list(range(60))})

        record = _only_record(result)
        self.assertEqual(record["result"]["type"], "plugin_tool_output_summary")
        self.assertIs(record["output_present"], True)

    def test_large_dict_is_item_limited(self):
        result = _run_tool(action=lambda _payload: {"outer": {f"k{i}": i for i in range(60)}})

        record = _only_record(result)
        self.assertEqual(record["result"]["type"], "plugin_tool_output_summary")
        self.assertIs(record["output_present"], True)

    def test_trace_does_not_store_payload(self):
        payload = {"payload": {"secret": "patient-value"}, "safe": 1}

        result = _run_tool(payload=payload, action=lambda given: {"input_echo": given, "ok": True})

        trace = json.dumps(_only_record(result), ensure_ascii=False)
        self.assertNotIn("patient-value", trace)
        self.assertNotIn("safe\": 1", trace)
        self.assertNotIn("input_echo", trace)

    def test_domain_error_code_remains_available(self):
        class DomainLikeError(Exception):
            code = "domain_like_code"

        result = _run_tool(action=lambda _payload: _raise(DomainLikeError("domain failed")))

        self.assertEqual(_only_record(result)["error_code"], "domain_like_code")

    def test_medium_risk_still_not_executed(self):
        self._assert_risk_not_executed("medium")

    def test_high_risk_tool_is_not_executed(self):
        self._assert_risk_not_executed("high")

    def test_unknown_risk_level_is_not_executed(self):
        self._assert_risk_not_executed("critical-plus")

    def test_empty_risk_still_not_executed(self):
        self._assert_risk_not_executed("")

    def test_none_risk_without_approval_action_executes(self):
        calls = []
        result = _run_tool(risk_level="none", action=lambda payload: calls.append(dict(payload)) or {"ok": True}, payload={"value": 1})

        self.assertEqual(calls, [{"value": 1}])
        self.assertEqual(_only_record(result)["status"], "completed")

    def test_low_risk_action_is_called_once(self):
        calls = []
        result = _run_tool(action=lambda payload: calls.append(dict(payload)) or {"ok": True}, payload={"value": 1})

        self.assertEqual(calls, [{"value": 1}])
        self.assertEqual(_only_record(result)["status"], "completed")

    def test_payload_builder_called_only_for_plugin_node(self):
        calls = []
        nodes = [_builtin_node("start", "passthrough"), _plugin_node("tool_node", "demo_tool")]
        edges = [_edge("start", "tool_node")]

        def builder(node, state):
            calls.append(node.id)
            return {"value": state.user_goal}

        with _workspace_with_workflow(nodes, edges=edges) as root:
            _coordinator(root, tool_resolver=lambda name: _tool(name), plugin_tool_payload_builder=builder).run("hello")

        self.assertEqual(calls, ["tool_node"])

    def test_payload_builder_receives_node_and_state(self):
        seen = {}

        def builder(node, state):
            seen["node_id"] = node.id
            seen["state_goal"] = state.user_goal
            return {"value": 1}

        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            _coordinator(root, tool_resolver=lambda name: _tool(name), plugin_tool_payload_builder=builder).run("goal")

        self.assertEqual(seen, {"node_id": "tool_node", "state_goal": "goal"})

    def test_payload_is_deep_copied_before_action(self):
        original = {"nested": {"items": [1]}}

        def action(payload):
            payload["nested"]["items"].append(2)
            return {"ok": True}

        _run_tool(payload=original, action=action)

        self.assertEqual(original, {"nested": {"items": [1]}})

    def test_tool_cannot_mutate_original_state_payload(self):
        payload = {"value": {"text": "before"}}

        def action(copied):
            copied["value"]["text"] = "after"
            return copied

        _run_tool(payload=payload, action=action)

        self.assertEqual(payload["value"]["text"], "before")

    def test_missing_payload_builder_prevents_execution(self):
        calls = []
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            result = _coordinator(
                root,
                tool_resolver=lambda name: _tool(name, action=lambda payload: calls.append(payload)),
            ).run("hello")

        self.assertEqual(calls, [])
        record = _only_record(result)
        self.assertEqual(record["status"], "not_executed")
        self.assertEqual(record["error_code"], "missing_payload_builder")

    def test_non_dict_payload_prevents_execution(self):
        calls = []
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            result = _coordinator(
                root,
                tool_resolver=lambda name: _tool(name, action=lambda payload: calls.append(payload)),
                plugin_tool_payload_builder=lambda _n, _s: ["not", "dict"],
            ).run("hello")

        self.assertEqual(calls, [])
        self.assertEqual(_only_record(result)["error_code"], "invalid_payload")

    def test_unknown_tool_resolution_fails_safely(self):
        with _workspace_with_workflow([_plugin_node("tool_node", "missing_tool")]) as root:
            result = _coordinator(
                root,
                tool_resolver=lambda name: (_raise(KeyError(name))),
                plugin_tool_payload_builder=lambda _n, _s: {},
            ).run("hello")

        self.assertEqual(_only_record(result)["error_code"], "KeyError")

    def test_resolver_exception_is_recorded(self):
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            result = _coordinator(
                root,
                tool_resolver=lambda _name: (_raise(RuntimeError("resolver broke"))),
                plugin_tool_payload_builder=lambda _n, _s: {},
            ).run("hello")

        record = _only_record(result)
        self.assertEqual(record["stage"], "resolve")
        self.assertEqual(record["error_code"], "RuntimeError")

    def test_resolved_tool_name_must_match_handler(self):
        calls = []
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            result = _coordinator(
                root,
                tool_resolver=lambda _name: _tool("other_tool", action=lambda payload: calls.append(payload)),
                plugin_tool_payload_builder=lambda _n, _s: {},
            ).run("hello")

        self.assertEqual(calls, [])
        self.assertEqual(_only_record(result)["error_code"], "tool_name_mismatch")

    def test_action_result_contains_node_id_and_tool_name(self):
        with _workspace_with_workflow([_plugin_node("node_x", "demo_tool")]) as root:
            result = _coordinator(
                root,
                tool_resolver=lambda name: _tool(name),
                plugin_tool_payload_builder=lambda _n, _s: {},
            ).run("hello")

        record = _only_record(result)
        self.assertEqual(record["node_id"], "node_x")
        self.assertEqual(record["tool_name"], "demo_tool")

    def test_hcc_feature_completeness_result_remains_useful(self):
        features = {
            "tumor_size_cm": 3.1,
            "afp_ng_ml": 25.0,
            "portal_vein_invasion": False,
        }
        tool = create_hcc_feature_completeness_tool()

        with _workspace_with_workflow([_plugin_node("hcc_features", tool.name)]) as root:
            result = _coordinator(
                root,
                tool_resolver=lambda name: tool if name == tool.name else _raise(KeyError(name)),
                plugin_tool_payload_builder=lambda _n, _s: {"features": features},
            ).run("check HCC features")

        record = _only_record(result)
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["node_id"], "hcc_features")
        self.assertIs(record["action_executed"], True)
        self.assertIs(record["output_present"], True)
        trace = json.dumps(record, ensure_ascii=False)
        self.assertNotIn("missing_features", trace)
        self.assertNotIn("radiomics_entropy", trace)

    def test_workflow_module_contains_no_hcc_tool_name(self):
        workflow_source = (ROOT / "src" / "reasoning_agent_template" / "workflow.py").read_text(encoding="utf-8")

        self.assertNotIn("hcc_check_feature_completeness", workflow_source)
        self.assertNotIn("hcc_predict_pathological_grade", workflow_source)
        self.assertNotIn("hcc_explain_prediction_with_shap", workflow_source)

    def test_workflow_creation_does_not_resolve_tools(self):
        calls = []
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            _coordinator(
                root,
                tool_resolver=lambda name: calls.append(name) or _tool(name),
                plugin_tool_payload_builder=lambda _n, _s: {},
            )

        self.assertEqual(calls, [])

    def test_builtin_nodes_do_not_call_tool_resolver(self):
        calls = []
        with _workspace_with_workflow([_builtin_node("start", "passthrough")]) as root:
            _coordinator(
                root,
                tool_resolver=lambda name: calls.append(name) or _tool(name),
                plugin_tool_payload_builder=lambda _n, _s: {},
            ).run("hello")

        self.assertEqual(calls, [])

    def test_existing_no_plugin_workflow_behavior_is_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "knowledge").mkdir()
            config = AgentConfig.default(workspace_root=root)
            config.knowledge["directory"] = str(root / "knowledge")

            result = TemplateCoordinator(config=config, workspace_root=root).run("hello")

        self.assertEqual(result.state.current_stage, "respond")
        self.assertEqual(result.stage_trace[-1], "respond")

    def _assert_risk_not_executed(self, risk_level):
        calls = []
        result = _run_tool(risk_level=risk_level, action=lambda payload: calls.append(payload), payload={"value": 1})

        self.assertEqual(calls, [])
        record = _only_record(result)
        if risk_level in {"medium", "high"}:
            self.assertEqual(record["status"], "interrupted")
            self.assertEqual(record["stage"], "approval")
            self.assertEqual(record["error_code"], "approval_required")
        else:
            self.assertEqual(record["status"], "failed")
            self.assertEqual(record["stage"], "risk_gate")
            self.assertEqual(record["error_code"], "tool_risk_configuration_invalid")


ROOT = Path(__file__).resolve().parents[1]


def _coordinator(root, **kwargs):
    config = AgentConfig.default(workspace_root=root)
    config.knowledge["directory"] = str(root / "knowledge")
    return TemplateCoordinator(config=config, workspace_root=root, **kwargs)


def _tool(name, *, risk_level="low", action=None, input_schema=None):
    return RuntimeTool(
        name=name,
        description=f"Fake tool {name}.",
        action=action or (lambda _payload: {"ok": True}),
        risk_level=risk_level,
        approval_action=None,
        input_schema=input_schema or {"type": "object"},
    )


def _run_tool(*, schema=None, payload=None, action=None, risk_level="low"):
    with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
        return _coordinator(
            root,
            tool_resolver=lambda name: _tool(name, risk_level=risk_level, action=action, input_schema=schema),
            plugin_tool_payload_builder=lambda _n, _s: {} if payload is None else payload,
        ).run("hello")


def _object_schema(properties, *, required=None, additional=True):
    schema = {
        "type": "object",
        "properties": properties,
        "additionalProperties": additional,
    }
    if required is not None:
        schema["required"] = list(required)
    return schema


def _plugin_records(result):
    records = []
    for item in result.state.action_results:
        try:
            parsed = json.loads(item)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and parsed.get("kind") == "plugin_tool_execution":
            records.append(parsed)
    return records


def _only_record(result):
    records = _plugin_records(result)
    if len(records) != 1:
        raise AssertionError(f"expected one plugin record, got {records!r}; action_results={result.state.action_results!r}")
    return records[0]


def _plugin_node(node_id, handler):
    return {
        "id": node_id,
        "label": node_id,
        "agent": "coordinator",
        "description": "Plugin tool node.",
        "work": "Run a plugin tool.",
        "input_contract": "builder supplied",
        "output_contract": "tool result summary",
        "handler_kind": "plugin_tool",
        "handler": handler,
    }


def _builtin_node(node_id, handler):
    node = _plugin_node(node_id, handler)
    node["handler_kind"] = "builtin"
    return node


def _edge(from_node, to_node):
    return {
        "id": f"{from_node}_to_{to_node}",
        "from": from_node,
        "to": to_node,
        "type": "flow",
        "condition": "next",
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
            "version": "1.0",
            "name": "test-plugin-workflow",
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


def _raise(exc):
    raise exc


if __name__ == "__main__":
    unittest.main()
