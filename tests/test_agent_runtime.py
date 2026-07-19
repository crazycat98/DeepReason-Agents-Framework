import tempfile
import unittest
from pathlib import Path

from reasoning_agent_template.config import AgentConfig
from reasoning_agent_template.gates import (
    DEFAULT_RUNTIME_TOOL_APPROVAL_ACTION,
    GatePolicy,
    ToolRiskConfigurationError,
    normalize_tool_risk,
    runtime_tool_gate_action,
    runtime_tool_requires_gate,
)
from reasoning_agent_template.models import GateDecision
from reasoning_agent_template.runtime import (
    AgentRuntime,
    RuntimeTool,
    ToolCall,
    ToolModelResponse,
)
from reasoning_agent_template.sessions import SessionStore


class FakeToolModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def complete(self, messages, tools):
        self.calls.append({"messages": list(messages), "tools": list(tools)})
        if not self.responses:
            raise AssertionError("FakeToolModel received more calls than expected")
        return self.responses.pop(0)


class AgentRuntimeTests(unittest.TestCase):
    def test_runtime_executes_tool_and_feeds_result_back_to_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = AgentConfig.default(workspace_root=Path(tmp))
            model = FakeToolModel(
                [
                    ToolModelResponse(
                        content="I need a tool.",
                        tool_calls=[
                            ToolCall(
                                call_id="call_1",
                                name="echo",
                                arguments={"text": "hello"},
                            )
                        ],
                    ),
                    ToolModelResponse(content="final: HELLO"),
                ]
            )
            runtime = AgentRuntime(
                config=config,
                model=model,
                tools=[
                    RuntimeTool(
                        name="echo",
                        description="Uppercase text.",
                        action=lambda args: args["text"].upper(),
                    )
                ],
            )

            result = runtime.run("say hello")

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.answer, "final: HELLO")
        self.assertEqual(len(model.calls), 2)
        self.assertEqual(model.calls[1]["messages"][-1]["role"], "tool")
        self.assertEqual(model.calls[1]["messages"][-1]["content"], "HELLO")
        self.assertTrue(any(event["kind"] == "tool_completed" for event in result.events))

    def test_runtime_interrupts_tool_when_gate_requires_approval(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = AgentConfig.default(workspace_root=Path(tmp))
            model = FakeToolModel(
                [
                    ToolModelResponse(
                        content="I need shell access.",
                        tool_calls=[
                            ToolCall(
                                call_id="call_1",
                                name="shell",
                                arguments={"command": "echo hello"},
                            )
                        ],
                    )
                ]
            )
            executed = []
            runtime = AgentRuntime(
                config=config,
                model=model,
                tools=[
                    RuntimeTool(
                        name="shell",
                        description="Run a shell command.",
                        action=lambda args: executed.append(args["command"]),
                        approval_action="execute_command",
                    )
                ],
            )

            result = runtime.run("run a command")

        self.assertEqual(result.status, "interrupted")
        self.assertEqual(executed, [])
        self.assertEqual(result.gate_decisions[-1].status, "interrupt")
        self.assertTrue(any(event["kind"] == "permission_interrupted" for event in result.events))
        self.assertEqual(len(model.calls), 1)

    def test_runtime_enforces_tool_step_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = AgentConfig.default(workspace_root=Path(tmp))
            model = FakeToolModel(
                [
                    ToolModelResponse(
                        content="first tool",
                        tool_calls=[
                            ToolCall(
                                call_id="call_1",
                                name="echo",
                                arguments={"text": "one"},
                            )
                        ],
                    ),
                    ToolModelResponse(
                        content="second tool",
                        tool_calls=[
                            ToolCall(
                                call_id="call_2",
                                name="echo",
                                arguments={"text": "two"},
                            )
                        ],
                    ),
                ]
            )
            runtime = AgentRuntime(
                config=config,
                model=model,
                tools=[
                    RuntimeTool(
                        name="echo",
                        description="Echo text.",
                        action=lambda args: args["text"],
                    )
                ],
                max_tool_steps=1,
            )

            result = runtime.run("loop")

        self.assertEqual(result.status, "step_limit")
        self.assertEqual(result.tool_steps, 1)
        self.assertEqual(len(model.calls), 2)
        self.assertTrue(any(event["kind"] == "tool_step_limit" for event in result.events))

    def test_runtime_can_persist_session_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = AgentConfig.default(workspace_root=root)
            store = SessionStore(root / "sessions")
            model = FakeToolModel([ToolModelResponse(content="final answer")])
            runtime = AgentRuntime(
                config=config,
                model=model,
                tools=[],
                session_store=store,
                session_id="runtime-session",
            )

            result = runtime.run("persist this")
            loaded = store.load("runtime-session")

        self.assertEqual(loaded.status, "completed")
        self.assertEqual(loaded.messages, result.messages)
        self.assertEqual(loaded.events, result.events)

    def test_low_risk_without_approval_action_still_executes(self):
        result, executed, gate_policy = _run_single_tool(risk_level="low")

        self.assertEqual(result.status, "completed")
        self.assertEqual(executed, [{"text": "hello"}])
        self.assertEqual(gate_policy.calls, [])

    def test_none_risk_without_approval_action_still_executes(self):
        result, executed, gate_policy = _run_single_tool(risk_level="none")

        self.assertEqual(result.status, "completed")
        self.assertEqual(executed, [{"text": "hello"}])
        self.assertEqual(gate_policy.calls, [])

    def test_low_risk_with_approval_action_uses_gate_policy(self):
        result, executed, gate_policy = _run_single_tool(
            risk_level="low",
            approval_action="execute_command",
            gate_policy_options={"approval_required_actions": {"execute_command"}},
        )

        self.assertEqual(result.status, "interrupted")
        self.assertEqual(executed, [])
        self.assertEqual(gate_policy.calls[-1]["action"], "execute_command")

    def test_medium_risk_without_approval_action_does_not_execute(self):
        result, executed, gate_policy = _run_single_tool(risk_level="medium")

        self.assertEqual(result.status, "interrupted")
        self.assertEqual(executed, [])
        self.assertEqual(gate_policy.calls[-1]["action"], DEFAULT_RUNTIME_TOOL_APPROVAL_ACTION)

    def test_high_risk_without_approval_action_does_not_execute(self):
        result, executed, gate_policy = _run_single_tool(risk_level="high")

        self.assertEqual(result.status, "interrupted")
        self.assertEqual(executed, [])
        self.assertEqual(gate_policy.calls[-1]["risk_level"], "high")

    def test_critical_risk_without_approval_action_does_not_execute(self):
        result, executed, gate_policy = _run_single_tool(risk_level="critical")

        self.assertEqual(result.status, "interrupted")
        self.assertEqual(executed, [])
        self.assertEqual(gate_policy.calls[-1]["risk_level"], "critical")

    def test_medium_risk_with_empty_approval_action_does_not_execute(self):
        result, executed, gate_policy = _run_single_tool(risk_level="medium", approval_action="")

        self.assertEqual(result.status, "interrupted")
        self.assertEqual(executed, [])
        self.assertEqual(gate_policy.calls[-1]["action"], DEFAULT_RUNTIME_TOOL_APPROVAL_ACTION)

    def test_high_risk_with_empty_approval_action_does_not_execute(self):
        result, executed, gate_policy = _run_single_tool(risk_level="high", approval_action="  ")

        self.assertEqual(result.status, "interrupted")
        self.assertEqual(executed, [])
        self.assertEqual(gate_policy.calls[-1]["action"], DEFAULT_RUNTIME_TOOL_APPROVAL_ACTION)

    def test_medium_risk_without_approved_by_is_interrupted(self):
        result, executed, _gate_policy = _run_single_tool(
            risk_level="medium",
            gate_policy_options={"min_evidence_by_risk": {"medium": 0}},
        )

        self.assertEqual(result.status, "interrupted")
        self.assertEqual(executed, [])
        self.assertEqual(result.gate_decisions[-1].status, "interrupt")
        self.assertIn("requires approved_by", " ".join(result.gate_decisions[-1].reasons))

    def test_high_risk_without_approved_by_is_interrupted(self):
        result, executed, _gate_policy = _run_single_tool(
            risk_level="high",
            gate_policy_options={"min_evidence_by_risk": {"high": 0}},
        )

        self.assertEqual(result.status, "interrupted")
        self.assertEqual(executed, [])
        self.assertEqual(result.gate_decisions[-1].status, "interrupt")
        self.assertIn("requires approved_by", " ".join(result.gate_decisions[-1].reasons))

    def test_medium_risk_with_approved_by_still_uses_gate_policy(self):
        result, executed, gate_policy = _run_single_tool(
            risk_level="medium",
            runtime_approved_by="human",
            gate_policy_options={"min_evidence_by_risk": {"medium": 0}},
        )

        self.assertEqual(result.status, "completed")
        self.assertEqual(executed, [{"text": "hello"}])
        self.assertEqual(gate_policy.calls[-1]["approved_by"], "human")

    def test_high_risk_with_approved_by_still_uses_gate_policy(self):
        result, executed, gate_policy = _run_single_tool(
            risk_level="high",
            runtime_approved_by="human",
            gate_policy_options={"min_evidence_by_risk": {"high": 0}},
        )

        self.assertEqual(result.status, "completed")
        self.assertEqual(executed, [{"text": "hello"}])
        self.assertEqual(gate_policy.calls[-1]["approved_by"], "human")

    def test_medium_risk_with_approved_by_still_requires_evidence(self):
        result, executed, _gate_policy = _run_single_tool(
            risk_level="medium",
            runtime_approved_by="human",
        )

        self.assertEqual(result.status, "interrupted")
        self.assertEqual(executed, [])
        self.assertIn("requires at least 1 evidence item", " ".join(result.gate_decisions[-1].reasons))

    def test_unknown_risk_level_does_not_execute(self):
        result, executed, gate_policy = _run_single_tool(risk_level="mystery")

        self.assertEqual(result.status, "interrupted")
        self.assertEqual(executed, [])
        self.assertEqual(gate_policy.calls, [])
        self.assertEqual(result.gate_decisions[-1].status, "deny")

    def test_empty_risk_level_does_not_execute(self):
        result, executed, gate_policy = _run_single_tool(risk_level="")

        self.assertEqual(result.status, "interrupted")
        self.assertEqual(executed, [])
        self.assertEqual(gate_policy.calls, [])

    def test_none_risk_value_does_not_execute(self):
        result, executed, gate_policy = _run_single_tool(risk_level=None)

        self.assertEqual(result.status, "interrupted")
        self.assertEqual(executed, [])
        self.assertEqual(gate_policy.calls, [])

    def test_non_string_risk_level_does_not_execute(self):
        result, executed, gate_policy = _run_single_tool(risk_level=1)

        self.assertEqual(result.status, "interrupted")
        self.assertEqual(executed, [])
        self.assertEqual(gate_policy.calls, [])

    def test_risk_level_normalization_accepts_known_case_variants(self):
        result, executed, gate_policy = _run_single_tool(
            risk_level=" Medium ",
            runtime_approved_by="human",
            gate_policy_options={"min_evidence_by_risk": {"medium": 0}},
        )

        self.assertEqual(result.status, "completed")
        self.assertEqual(executed, [{"text": "hello"}])
        self.assertEqual(gate_policy.calls[-1]["risk_level"], "medium")

    def test_gate_action_falls_back_to_execute_runtime_tool(self):
        result, _executed, gate_policy = _run_single_tool(
            risk_level="medium",
            runtime_approved_by="human",
            gate_policy_options={"min_evidence_by_risk": {"medium": 0}},
        )

        self.assertEqual(result.status, "completed")
        self.assertEqual(gate_policy.calls[-1]["action"], DEFAULT_RUNTIME_TOOL_APPROVAL_ACTION)

    def test_explicit_approval_action_is_preserved(self):
        result, _executed, gate_policy = _run_single_tool(
            risk_level="medium",
            approval_action="execute_custom_tool",
            runtime_approved_by="human",
            gate_policy_options={"min_evidence_by_risk": {"medium": 0}},
        )

        self.assertEqual(result.status, "completed")
        self.assertEqual(gate_policy.calls[-1]["action"], "execute_custom_tool")

    def test_gate_interrupt_prevents_action_call(self):
        result, executed, _gate_policy = _run_single_tool(
            risk_level="low",
            approval_action="execute_command",
            forced_gate_status="interrupt",
        )

        self.assertEqual(result.status, "interrupted")
        self.assertEqual(executed, [])

    def test_gate_deny_prevents_action_call(self):
        result, executed, _gate_policy = _run_single_tool(
            risk_level="low",
            approval_action="write_file",
            arguments={"path": "../outside.txt"},
            target_path_argument="path",
        )

        self.assertEqual(result.status, "interrupted")
        self.assertEqual(executed, [])
        self.assertEqual(result.gate_decisions[-1].status, "deny")

    def test_gate_allow_executes_action_once(self):
        result, executed, _gate_policy = _run_single_tool(
            risk_level="low",
            approval_action="read_workspace",
        )

        self.assertEqual(result.status, "completed")
        self.assertEqual(executed, [{"text": "hello"}])
        self.assertEqual(result.tool_steps, 1)

    def test_invalid_risk_does_not_call_action(self):
        result, executed, _gate_policy = _run_single_tool(risk_level={"level": "medium"})

        self.assertEqual(result.status, "interrupted")
        self.assertEqual(executed, [])
        self.assertIn("tool_risk_configuration_invalid", " ".join(result.gate_decisions[-1].reasons))

    def test_runtime_tool_requires_gate_helper_rules(self):
        self.assertFalse(runtime_tool_requires_gate(risk_level="none", approval_action=None))
        self.assertFalse(runtime_tool_requires_gate(risk_level="low", approval_action=""))
        self.assertTrue(runtime_tool_requires_gate(risk_level="low", approval_action="approve"))
        self.assertTrue(runtime_tool_requires_gate(risk_level="medium", approval_action=None))
        self.assertTrue(runtime_tool_requires_gate(risk_level="high", approval_action=None))
        self.assertTrue(runtime_tool_requires_gate(risk_level="critical", approval_action=None))

    def test_runtime_tool_gate_action_helper_rules(self):
        self.assertIsNone(
            runtime_tool_gate_action(risk_level="low", tool_name="tool", approval_action=None)
        )
        self.assertEqual(
            runtime_tool_gate_action(risk_level="medium", tool_name="tool", approval_action=None),
            DEFAULT_RUNTIME_TOOL_APPROVAL_ACTION,
        )
        self.assertEqual(
            runtime_tool_gate_action(risk_level="high", tool_name="tool", approval_action=" custom "),
            "custom",
        )

    def test_normalize_tool_risk_rejects_invalid_values(self):
        self.assertEqual(normalize_tool_risk(" Critical "), "critical")
        for value in ("", None, 1, "unknown"):
            with self.subTest(value=value):
                with self.assertRaises(ToolRiskConfigurationError):
                    normalize_tool_risk(value)

    def test_no_hcc_tool_name_is_hardcoded(self):
        root = Path(__file__).resolve().parents[1]
        runtime_source = (root / "src" / "reasoning_agent_template" / "runtime.py").read_text(encoding="utf-8")
        gates_source = (root / "src" / "reasoning_agent_template" / "gates.py").read_text(encoding="utf-8")

        combined = runtime_source + gates_source
        self.assertNotIn("hcc_check_feature_completeness", combined)
        self.assertNotIn("hcc_predict_pathological_grade", combined)
        self.assertNotIn("hcc_explain_prediction_with_shap", combined)


class RecordingGatePolicy(GatePolicy):
    def __init__(
        self,
        *,
        workspace_root: Path,
        forced_status: str | None = None,
        min_evidence_by_risk: dict[str, int] | None = None,
        approval_required_actions: set[str] | list[str] | None = None,
    ):
        super().__init__(
            workspace_root=workspace_root,
            min_evidence_by_risk=min_evidence_by_risk,
            approval_required_actions=approval_required_actions,
        )
        self.calls = []
        self.forced_status = forced_status

    def evaluate(
        self,
        *,
        action,
        risk_level,
        evidence,
        target_path=None,
        approved_by=None,
        state_snapshot_id=None,
    ):
        self.calls.append(
            {
                "action": action,
                "risk_level": risk_level,
                "evidence": list(evidence),
                "target_path": target_path,
                "approved_by": approved_by,
                "state_snapshot_id": state_snapshot_id,
            }
        )
        if self.forced_status is not None:
            return GateDecision(
                gate_id=f"gate_forced_{self.forced_status}",
                risk_level=risk_level,
                status=self.forced_status,
                reasons=[f"forced {self.forced_status}"],
                required_evidence=[item.id for item in evidence],
                approved_by=approved_by,
                state_snapshot_id=state_snapshot_id,
            )
        return super().evaluate(
            action=action,
            risk_level=risk_level,
            evidence=evidence,
            target_path=target_path,
            approved_by=approved_by,
            state_snapshot_id=state_snapshot_id,
        )


def _run_single_tool(
    *,
    risk_level="low",
    approval_action=None,
    tool_approved_by=None,
    runtime_approved_by=None,
    arguments=None,
    target_path_argument=None,
    forced_gate_status=None,
    gate_policy_options=None,
):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        config = AgentConfig.default(workspace_root=root)
        gate_policy = RecordingGatePolicy(
            workspace_root=root,
            forced_status=forced_gate_status,
            **(gate_policy_options or {}),
        )
        tool_arguments = {"text": "hello"} if arguments is None else dict(arguments)
        if target_path_argument and target_path_argument not in tool_arguments:
            tool_arguments[target_path_argument] = "inside.txt"
        model = FakeToolModel(
            [
                ToolModelResponse(
                    content="tool requested",
                    tool_calls=[
                        ToolCall(
                            call_id="call_1",
                            name="demo_tool",
                            arguments=tool_arguments,
                        )
                    ],
                ),
                ToolModelResponse(content="done"),
            ]
        )
        executed = []

        def action(payload):
            executed.append(dict(payload))
            return {"ok": True}

        runtime = AgentRuntime(
            config=config,
            model=model,
            tools=[
                RuntimeTool(
                    name="demo_tool",
                    description="Demo tool.",
                    action=action,
                    approval_action=approval_action,
                    risk_level=risk_level,
                    target_path_argument=target_path_argument,
                    approved_by=tool_approved_by,
                )
            ],
            gate_policy=gate_policy,
            approved_by=runtime_approved_by,
        )

        result = runtime.run("use the tool")
        return result, executed, gate_policy


if __name__ == "__main__":
    unittest.main()
