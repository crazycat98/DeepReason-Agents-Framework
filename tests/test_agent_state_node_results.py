import inspect
import json
import unittest
from pathlib import Path

from reasoning_agent_template.models import (
    AGENT_STATE_NODE_ID_INVALID,
    AGENT_STATE_NODE_RESULT_DUPLICATE,
    AGENT_STATE_NODE_RESULT_INVALID,
    AgentState,
    AgentStateNodeResultError,
    NodeResult,
    create_node_result,
)


FIXED_TIME = "2026-07-21T01:02:03Z"


def node_result(
    node_id: str,
    *,
    status: str = "completed",
    output=None,
    sensitivity: str = "internal",
    persist: str = "hash",
) -> NodeResult:
    return create_node_result(
        node_id=node_id,
        status=status,
        output=output,
        sensitivity=sensitivity,
        persist=persist,
        created_at=FIXED_TIME,
    )


class AgentStateNodeResultTests(unittest.TestCase):
    def test_new_agent_state_defaults_to_empty_node_results(self):
        state = AgentState()

        self.assertEqual(dict(state.node_results), {})

    def test_agent_states_do_not_share_node_result_container(self):
        first = AgentState()
        second = AgentState()

        first.record_node_result(node_result("node_a", output={"value": 1}))

        self.assertIn("node_a", first.node_results)
        self.assertNotIn("node_a", second.node_results)

    def test_old_keyword_constructor_still_works(self):
        state = AgentState(user_goal="hello", answer="done")

        self.assertEqual(state.user_goal, "hello")
        self.assertEqual(state.answer, "done")

    def test_old_positional_constructor_still_works(self):
        state = AgentState("hello")

        self.assertEqual(state.user_goal, "hello")
        self.assertEqual(state.current_stage, "intake")

    def test_node_results_not_in_constructor_signature(self):
        signature = inspect.signature(AgentState)

        self.assertNotIn("_node_results", signature.parameters)
        self.assertNotIn("node_results", signature.parameters)

    def test_agent_state_repr_excludes_node_result_output(self):
        state = AgentState()
        state.record_node_result(node_result("node_a", output={"secret": "PATIENT-123"}))

        self.assertNotIn("PATIENT-123", repr(state))
        self.assertNotIn("secret", repr(state))

    def test_node_results_do_not_change_old_equality(self):
        first = AgentState(user_goal="same")
        second = AgentState(user_goal="same")
        first.record_node_result(node_result("node_a", output={"value": 1}))

        self.assertEqual(first, second)

    def test_record_completed_result(self):
        state = AgentState()
        result = node_result("node_a", output={"value": 1})

        self.assertIsNone(state.record_node_result(result))

        self.assertIs(state.node_results["node_a"], result)

    def test_record_failed_result(self):
        state = AgentState()
        result = node_result("node_a", status="failed", output=None)

        state.record_node_result(result)

        self.assertEqual(state.node_results["node_a"].status, "failed")

    def test_record_skipped_result(self):
        state = AgentState()
        result = node_result("node_a", status="skipped", output=None)

        state.record_node_result(result)

        self.assertEqual(state.node_results["node_a"].status, "skipped")

    def test_record_rejects_non_node_result(self):
        state = AgentState()

        with self.assertRaisesRegex(AgentStateNodeResultError, AGENT_STATE_NODE_RESULT_INVALID):
            state.record_node_result("not a result")  # type: ignore[arg-type]

    def test_record_rejects_dict_result(self):
        state = AgentState()
        result = node_result("node_a", output=1)

        with self.assertRaisesRegex(AgentStateNodeResultError, AGENT_STATE_NODE_RESULT_INVALID):
            state.record_node_result(result.to_dict())  # type: ignore[arg-type]

    def test_duplicate_completed_result_is_rejected(self):
        state = AgentState()
        state.record_node_result(node_result("node_a", output=1))

        with self.assertRaisesRegex(AgentStateNodeResultError, AGENT_STATE_NODE_RESULT_DUPLICATE):
            state.record_node_result(node_result("node_a", output=2))

    def test_completed_cannot_cover_failed(self):
        state = AgentState()
        state.record_node_result(node_result("node_a", status="failed", output=None))

        with self.assertRaisesRegex(AgentStateNodeResultError, AGENT_STATE_NODE_RESULT_DUPLICATE):
            state.record_node_result(node_result("node_a", output=1))

    def test_failed_cannot_cover_completed(self):
        state = AgentState()
        state.record_node_result(node_result("node_a", output=1))

        with self.assertRaisesRegex(AgentStateNodeResultError, AGENT_STATE_NODE_RESULT_DUPLICATE):
            state.record_node_result(node_result("node_a", status="failed", output=None))

    def test_skipped_cannot_cover_existing_result(self):
        state = AgentState()
        state.record_node_result(node_result("node_a", output=1))

        with self.assertRaisesRegex(AgentStateNodeResultError, AGENT_STATE_NODE_RESULT_DUPLICATE):
            state.record_node_result(node_result("node_a", status="skipped", output=None))

    def test_failure_error_does_not_leak_output(self):
        state = AgentState()
        state.record_node_result(node_result("node_a", output={"secret": "PATIENT-123"}))

        try:
            state.record_node_result(node_result("node_a", output={"secret": "OTHER"}))
        except AgentStateNodeResultError as exc:
            message = str(exc)
        else:
            self.fail("expected AgentStateNodeResultError")

        self.assertNotIn("PATIENT-123", message)
        self.assertNotIn("OTHER", message)
        self.assertNotIn("secret", message)

    def test_node_results_property_is_readable(self):
        state = AgentState()
        result = node_result("node_a", output=1)

        state.record_node_result(result)

        self.assertEqual(list(state.node_results), ["node_a"])
        self.assertIs(state.node_results["node_a"], result)

    def test_node_results_property_cannot_add(self):
        state = AgentState()

        with self.assertRaises(TypeError):
            state.node_results["node_a"] = node_result("node_a", output=1)  # type: ignore[index]

    def test_node_results_property_cannot_delete(self):
        state = AgentState()
        state.record_node_result(node_result("node_a", output=1))

        with self.assertRaises(TypeError):
            del state.node_results["node_a"]  # type: ignore[index]

    def test_node_results_property_has_no_setter(self):
        state = AgentState()

        with self.assertRaises(AttributeError):
            state.node_results = {}  # type: ignore[misc]

    def test_get_existing_result(self):
        state = AgentState()
        result = node_result("node_a", output=1)
        state.record_node_result(result)

        self.assertIs(state.get_node_result("node_a"), result)

    def test_get_missing_result(self):
        state = AgentState()

        self.assertIsNone(state.get_node_result("node_a"))

    def test_get_invalid_node_id(self):
        state = AgentState()

        with self.assertRaisesRegex(AgentStateNodeResultError, AGENT_STATE_NODE_ID_INVALID):
            state.get_node_result("../node")

    def test_get_non_string_node_id(self):
        state = AgentState()

        with self.assertRaisesRegex(AgentStateNodeResultError, AGENT_STATE_NODE_ID_INVALID):
            state.get_node_result(1)  # type: ignore[arg-type]

    def test_get_does_not_read_action_results(self):
        state = AgentState()
        state.action_results.append(json.dumps({"node_id": "node_a", "output": {"value": 1}}))

        self.assertIsNone(state.get_node_result("node_a"))

    def test_completed_node_outputs_only_contains_completed(self):
        state = AgentState()
        state.record_node_result(node_result("completed_a", output={"value": 1}))
        state.record_node_result(node_result("failed_a", status="failed", output=None))
        state.record_node_result(node_result("skipped_a", status="skipped", output=None))

        self.assertEqual(state.completed_node_outputs(), {"completed_a": {"value": 1}})

    def test_completed_node_outputs_preserves_none_output(self):
        state = AgentState()
        state.record_node_result(node_result("node_a", output=None))

        outputs = state.completed_node_outputs()

        self.assertIn("node_a", outputs)
        self.assertIsNone(outputs["node_a"])

    def test_completed_node_outputs_preserves_insertion_order(self):
        state = AgentState()
        state.record_node_result(node_result("node_a", output=1))
        state.record_node_result(node_result("node_b", output=2))

        self.assertEqual(list(state.completed_node_outputs().keys()), ["node_a", "node_b"])

    def test_completed_node_outputs_returns_new_dict(self):
        state = AgentState()
        state.record_node_result(node_result("node_a", output=1))

        first = state.completed_node_outputs()
        second = state.completed_node_outputs()

        self.assertIsNot(first, second)

    def test_completed_node_outputs_returns_nested_copies(self):
        state = AgentState()
        state.record_node_result(node_result("node_a", output={"items": [1]}))
        outputs = state.completed_node_outputs()
        outputs["node_a"]["items"].append(2)

        self.assertEqual(state.get_node_result("node_a").output, {"items": [1]})  # type: ignore[union-attr]

    def test_completed_node_outputs_does_not_parse_action_results(self):
        state = AgentState()
        state.action_results.append(json.dumps({"node_a": {"value": 1}}))

        self.assertEqual(state.completed_node_outputs(), {})

    def test_node_result_summaries_preserve_order(self):
        state = AgentState()
        state.record_node_result(node_result("node_a", output=1))
        state.record_node_result(node_result("node_b", output=2))

        self.assertEqual([item["node_id"] for item in state.node_result_summaries()], ["node_a", "node_b"])

    def test_node_result_summaries_exclude_raw_output(self):
        state = AgentState()
        state.record_node_result(node_result("node_a", output={"value": 1}))

        summary = state.node_result_summaries()[0]

        self.assertNotIn("output", summary)
        self.assertNotIn("value", json.dumps(summary))

    def test_node_result_summaries_do_not_leak_sensitive_output(self):
        state = AgentState()
        state.record_node_result(node_result("node_a", output={"prediction": 0.91}, sensitivity="sensitive", persist="hash"))

        self.assertNotIn("prediction", json.dumps(state.node_result_summaries()))
        self.assertNotIn("0.91", json.dumps(state.node_result_summaries()))

    def test_mutating_summaries_does_not_change_state(self):
        state = AgentState()
        state.record_node_result(node_result("node_a", output=1))

        summary = state.node_result_summaries()
        summary[0]["node_id"] = "changed"

        self.assertEqual(state.node_result_summaries()[0]["node_id"], "node_a")

    def test_record_does_not_modify_action_results(self):
        state = AgentState()
        state.action_results.append("existing audit")

        state.record_node_result(node_result("node_a", output=1))

        self.assertEqual(state.action_results, ["existing audit"])

    def test_record_does_not_modify_stage_events(self):
        state = AgentState()
        state.stage_events.append({"kind": "existing"})

        state.record_node_result(node_result("node_a", output=1))

        self.assertEqual(state.stage_events, [{"kind": "existing"}])

    def test_record_does_not_execute_tool_like_object(self):
        state = AgentState()
        called = False

        def tool_like():
            nonlocal called
            called = True

        with self.assertRaises(AgentStateNodeResultError):
            state.record_node_result(tool_like)  # type: ignore[arg-type]

        self.assertFalse(called)

    def test_contract_contains_no_hcc_hardcoding(self):
        state = AgentState()
        state.record_node_result(node_result("general_node", output={"domain": "general"}))

        self.assertNotIn("hcc", json.dumps(state.node_result_summaries()).lower())

    def test_ledger_is_not_modified(self):
        ledger = Path("evidence/ledger.jsonl")
        before = ledger.read_text(encoding="utf-8") if ledger.exists() else None
        state = AgentState()

        state.record_node_result(node_result("node_a", output={"value": 1}))
        state.completed_node_outputs()
        state.node_result_summaries()

        after = ledger.read_text(encoding="utf-8") if ledger.exists() else None
        self.assertEqual(after, before)


if __name__ == "__main__":
    unittest.main()
