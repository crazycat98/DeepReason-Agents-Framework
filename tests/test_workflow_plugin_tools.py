import json
import tempfile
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

    def test_low_risk_plugin_tool_executes(self):
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            result = _coordinator(
                root,
                tool_resolver=lambda name: _tool(name, action=lambda payload: {"ok": True}),
                plugin_tool_payload_builder=lambda _n, _s: {"value": 1},
            ).run("hello")

        self.assertTrue(any("completed" in item and "demo_tool" in item for item in result.state.action_results))

    def test_low_risk_tool_action_called_once(self):
        calls = []

        def action(payload):
            calls.append(dict(payload))
            return {"ok": True}

        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            _coordinator(
                root,
                tool_resolver=lambda name: _tool(name, action=action),
                plugin_tool_payload_builder=lambda _n, _s: {"value": 1},
            ).run("hello")

        self.assertEqual(calls, [{"value": 1}])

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

        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            _coordinator(
                root,
                tool_resolver=lambda name: _tool(name, action=action),
                plugin_tool_payload_builder=lambda _n, _s: original,
            ).run("hello")

        self.assertEqual(original, {"nested": {"items": [1]}})

    def test_tool_cannot_mutate_original_state_payload(self):
        payload = {"value": {"text": "before"}}

        def action(copied):
            copied["value"]["text"] = "after"
            return copied

        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            _coordinator(
                root,
                tool_resolver=lambda name: _tool(name, action=action),
                plugin_tool_payload_builder=lambda _n, _s: payload,
            ).run("hello")

        self.assertEqual(payload["value"]["text"], "before")

    def test_missing_payload_builder_prevents_execution(self):
        calls = []
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            result = _coordinator(
                root,
                tool_resolver=lambda name: _tool(name, action=lambda payload: calls.append(payload)),
            ).run("hello")

        self.assertEqual(calls, [])
        self.assertTrue(any("not_executed" in item and "missing_payload_builder" in item for item in result.state.action_results))

    def test_non_dict_payload_prevents_execution(self):
        calls = []
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            result = _coordinator(
                root,
                tool_resolver=lambda name: _tool(name, action=lambda payload: calls.append(payload)),
                plugin_tool_payload_builder=lambda _n, _s: ["not", "dict"],
            ).run("hello")

        self.assertEqual(calls, [])
        self.assertTrue(any("failed" in item and "invalid_payload" in item for item in result.state.action_results))

    def test_unknown_tool_resolution_fails_safely(self):
        with _workspace_with_workflow([_plugin_node("tool_node", "missing_tool")]) as root:
            result = _coordinator(
                root,
                tool_resolver=lambda name: (_raise(KeyError(name))),
                plugin_tool_payload_builder=lambda _n, _s: {},
            ).run("hello")

        self.assertTrue(any("failed" in item and "KeyError" in item for item in result.state.action_results))

    def test_resolver_exception_is_recorded(self):
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            result = _coordinator(
                root,
                tool_resolver=lambda _name: (_raise(RuntimeError("resolver broke"))),
                plugin_tool_payload_builder=lambda _n, _s: {},
            ).run("hello")

        self.assertTrue(any("resolver failed" in item and "RuntimeError" in item for item in result.state.action_results))

    def test_resolved_tool_name_must_match_handler(self):
        calls = []
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            result = _coordinator(
                root,
                tool_resolver=lambda _name: _tool("other_tool", action=lambda payload: calls.append(payload)),
                plugin_tool_payload_builder=lambda _n, _s: {},
            ).run("hello")

        self.assertEqual(calls, [])
        self.assertTrue(any("tool_name_mismatch" in item for item in result.state.action_results))

    def test_medium_risk_tool_is_not_executed(self):
        self._assert_risk_not_executed("medium")

    def test_high_risk_tool_is_not_executed(self):
        self._assert_risk_not_executed("high")

    def test_unknown_risk_level_is_not_executed(self):
        self._assert_risk_not_executed("critical-plus")
        self._assert_risk_not_executed("")

    def test_tool_exception_is_recorded(self):
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            result = _coordinator(
                root,
                tool_resolver=lambda name: _tool(name, action=lambda _payload: (_raise(ValueError("bad input")))),
                plugin_tool_payload_builder=lambda _n, _s: {},
            ).run("hello")

        self.assertTrue(any("ValueError" in item and "tool action failed" in item for item in result.state.action_results))

    def test_domain_error_code_is_preserved_generically(self):
        class DomainLikeError(Exception):
            code = "domain_like_code"

        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            result = _coordinator(
                root,
                tool_resolver=lambda name: _tool(name, action=lambda _payload: (_raise(DomainLikeError("domain failed")))),
                plugin_tool_payload_builder=lambda _n, _s: {},
            ).run("hello")

        self.assertTrue(any("domain_like_code" in item for item in result.state.action_results))

    def test_json_serializable_result_is_recorded(self):
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            result = _coordinator(
                root,
                tool_resolver=lambda name: _tool(name, action=lambda _payload: {"items": [2, 1], "ok": True}),
                plugin_tool_payload_builder=lambda _n, _s: {},
            ).run("hello")

        joined = "\n".join(result.state.action_results)
        self.assertIn('"items": [2, 1]', joined)
        self.assertIn('"ok": true', joined)

    def test_unserializable_result_is_failed(self):
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            result = _coordinator(
                root,
                tool_resolver=lambda name: _tool(name, action=lambda _payload: {"bad": object()}),
                plugin_tool_payload_builder=lambda _n, _s: {},
            ).run("hello")

        self.assertTrue(any("failed" in item and "unserializable_tool_result" in item for item in result.state.action_results))

    def test_action_result_contains_node_id_and_tool_name(self):
        with _workspace_with_workflow([_plugin_node("node_x", "demo_tool")]) as root:
            result = _coordinator(
                root,
                tool_resolver=lambda name: _tool(name),
                plugin_tool_payload_builder=lambda _n, _s: {},
            ).run("hello")

        self.assertTrue(any("node_x" in item and "demo_tool" in item for item in result.state.action_results))

    def test_trace_does_not_contain_full_payload(self):
        payload = {"features": {"tumor_size_cm": 4.2, "afp_ng_ml": 100.0}}

        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            result = _coordinator(
                root,
                tool_resolver=lambda name: _tool(name, action=lambda given: {"complete": True, "features": given["features"]}),
                plugin_tool_payload_builder=lambda _n, _s: payload,
            ).run("hello")

        trace = "\n".join(result.state.action_results + result.state.verification_notes)
        self.assertIn("<redacted>", trace)
        self.assertNotIn("tumor_size_cm", trace)
        self.assertNotIn("afp_ng_ml", trace)
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            result = _coordinator(
                root,
                tool_resolver=lambda name: _tool(
                    name,
                    action=lambda _payload: (_raise(ValueError(r"C:\secret\models\manifest.json failed"))),
                ),
                plugin_tool_payload_builder=lambda _n, _s: {},
            ).run("hello")

        trace = "\n".join(result.state.action_results + result.state.verification_notes)
        self.assertIn("<redacted>", trace)
        self.assertNotIn(r"C:\secret\models\manifest.json", trace)

    def test_workflow_does_not_hardcode_hcc_tool_names(self):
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

    def test_hcc_feature_completeness_tool_executes_through_workflow(self):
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

        trace = "\n".join(result.state.action_results)
        self.assertIn("hcc_features", trace)
        self.assertIn(tool.name, trace)
        self.assertIn('"complete": false', trace)
        self.assertIn("missing_features", trace)

    def _assert_risk_not_executed(self, risk_level):
        calls = []
        with _workspace_with_workflow([_plugin_node("tool_node", "demo_tool")]) as root:
            result = _coordinator(
                root,
                tool_resolver=lambda name: _tool(name, risk_level=risk_level, action=lambda payload: calls.append(payload)),
                plugin_tool_payload_builder=lambda _n, _s: {"value": 1},
            ).run("hello")

        self.assertEqual(calls, [])
        self.assertTrue(any("not_executed" in item and "approval_not_implemented" in item for item in result.state.action_results))


ROOT = Path(__file__).resolve().parents[1]


def _coordinator(root, **kwargs):
    config = AgentConfig.default(workspace_root=root)
    config.knowledge["directory"] = str(root / "knowledge")
    return TemplateCoordinator(config=config, workspace_root=root, **kwargs)


def _tool(name, *, risk_level="low", action=None):
    return RuntimeTool(
        name=name,
        description=f"Fake tool {name}.",
        action=action or (lambda _payload: {"ok": True}),
        risk_level=risk_level,
        approval_action=None,
        input_schema={"type": "object"},
    )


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
