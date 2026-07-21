import dataclasses
import json
import unittest
from pathlib import Path

from reasoning_agent_template.models import (
    DEFAULT_NODE_RESULT_MAX_SERIALIZED_BYTES,
    NODE_RESULT_LIMIT_INVALID,
    NODE_RESULT_OUTPUT_HASH_MISMATCH,
    NODE_RESULT_OUTPUT_INVALID,
    NODE_RESULT_OUTPUT_TOO_LARGE,
    NODE_RESULT_PERSISTENCE_POLICY_VIOLATION,
    NODE_RESULT_SCHEMA_HASH_INVALID,
    NODE_RESULT_TIMESTAMP_INVALID,
    NodeResult,
    NodeResultError,
    create_node_result,
    stable_hash,
)


FIXED_TIME = "2026-07-21T01:02:03Z"


class CustomValue:
    pass


class NodeResultTests(unittest.TestCase):
    def test_completed_result_creation(self):
        result = create_node_result(node_id="extract_features", output={"ok": True}, created_at=FIXED_TIME)

        self.assertIsInstance(result, NodeResult)
        self.assertEqual(result.node_id, "extract_features")
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.sensitivity, "internal")
        self.assertEqual(result.persist, "hash")
        self.assertEqual(result.output, {"ok": True})

    def test_output_none_is_valid_for_completed(self):
        result = create_node_result(node_id="empty", output=None, created_at=FIXED_TIME)

        self.assertIsNone(result.output)
        self.assertEqual(result.output_hash, stable_hash("null"))
        self.assertFalse(result.safe_to_dict()["has_output"])

    def test_failed_result_allows_none_output(self):
        result = create_node_result(node_id="failed_node", status="failed", output=None, created_at=FIXED_TIME)

        self.assertEqual(result.status, "failed")
        self.assertIsNone(result.output)

    def test_skipped_result_allows_none_output(self):
        result = create_node_result(node_id="skipped_node", status="skipped", output=None, created_at=FIXED_TIME)

        self.assertEqual(result.status, "skipped")
        self.assertIsNone(result.output)

    def test_failed_result_rejects_non_none_output(self):
        with self.assertRaisesRegex(NodeResultError, NODE_RESULT_OUTPUT_INVALID):
            create_node_result(node_id="failed_node", status="failed", output={"error": "hidden"}, created_at=FIXED_TIME)

    def test_skipped_result_rejects_non_none_output(self):
        with self.assertRaisesRegex(NodeResultError, NODE_RESULT_OUTPUT_INVALID):
            create_node_result(node_id="skipped_node", status="skipped", output=[], created_at=FIXED_TIME)

    def test_from_dict_rejects_unknown_fields(self):
        data = create_node_result(node_id="node1", output=1, created_at=FIXED_TIME).to_dict()
        data["extra"] = True

        with self.assertRaises(NodeResultError):
            NodeResult.from_dict(data)

    def test_from_dict_rejects_missing_fields(self):
        data = create_node_result(node_id="node1", output=1, created_at=FIXED_TIME).to_dict()
        del data["output"]

        with self.assertRaises(NodeResultError):
            NodeResult.from_dict(data)

    def test_invalid_node_id_is_rejected(self):
        for node_id in ["", "1node", "bad node", "../node", "node.name"]:
            with self.subTest(node_id=node_id):
                with self.assertRaises(NodeResultError):
                    create_node_result(node_id=node_id, output=None, created_at=FIXED_TIME)

    def test_invalid_status_is_rejected(self):
        with self.assertRaises(NodeResultError):
            create_node_result(node_id="node1", status="running", output=None, created_at=FIXED_TIME)

    def test_nested_json_output_round_trips(self):
        output = {"items": [{"name": "alpha", "scores": [1, 2.5, None, False]}]}
        result = create_node_result(node_id="node1", output=output, created_at=FIXED_TIME)
        restored = NodeResult.from_dict(json.loads(json.dumps(result.to_dict())))

        self.assertIsInstance(restored, NodeResult)
        self.assertEqual(restored.to_dict(), result.to_dict())

    def test_nan_is_rejected(self):
        with self.assertRaisesRegex(NodeResultError, NODE_RESULT_OUTPUT_INVALID):
            create_node_result(node_id="node1", output={"value": float("nan")}, created_at=FIXED_TIME)

    def test_infinity_is_rejected(self):
        for value in [float("inf"), float("-inf")]:
            with self.subTest(value=value):
                with self.assertRaisesRegex(NodeResultError, NODE_RESULT_OUTPUT_INVALID):
                    create_node_result(node_id="node1", output={"value": value}, created_at=FIXED_TIME)

    def test_non_json_values_are_rejected(self):
        values = [b"bytes", {1, 2}, Path("artifact"), lambda: None, CustomValue()]
        for value in values:
            with self.subTest(value_type=type(value).__name__):
                with self.assertRaisesRegex(NodeResultError, NODE_RESULT_OUTPUT_INVALID):
                    create_node_result(node_id="node1", output={"value": value}, created_at=FIXED_TIME)

    def test_tuple_output_is_rejected(self):
        with self.assertRaisesRegex(NodeResultError, NODE_RESULT_OUTPUT_INVALID):
            create_node_result(node_id="node1", output=(1, 2), created_at=FIXED_TIME)

    def test_non_string_dict_key_is_rejected(self):
        with self.assertRaisesRegex(NodeResultError, NODE_RESULT_OUTPUT_INVALID):
            create_node_result(node_id="node1", output={1: "bad"}, created_at=FIXED_TIME)

    def test_oversized_output_is_rejected(self):
        with self.assertRaisesRegex(NodeResultError, NODE_RESULT_OUTPUT_TOO_LARGE):
            create_node_result(node_id="node1", output="x" * 20, max_serialized_bytes=8, created_at=FIXED_TIME)

    def test_bool_max_serialized_bytes_is_rejected(self):
        with self.assertRaisesRegex(NodeResultError, NODE_RESULT_LIMIT_INVALID):
            create_node_result(node_id="node1", output=None, max_serialized_bytes=True, created_at=FIXED_TIME)

    def test_output_hash_is_stable(self):
        first = create_node_result(node_id="node1", output={"a": 1, "b": [2]}, created_at=FIXED_TIME)
        second = create_node_result(node_id="node1", output={"a": 1, "b": [2]}, created_at=FIXED_TIME)

        self.assertEqual(first.output_hash, second.output_hash)

    def test_dict_key_order_does_not_affect_output_hash(self):
        first = create_node_result(node_id="node1", output={"a": 1, "b": 2}, created_at=FIXED_TIME)
        second = create_node_result(node_id="node1", output={"b": 2, "a": 1}, created_at=FIXED_TIME)

        self.assertEqual(first.output_hash, second.output_hash)

    def test_output_change_changes_hash(self):
        first = create_node_result(node_id="node1", output={"value": 1}, created_at=FIXED_TIME)
        second = create_node_result(node_id="node1", output={"value": 2}, created_at=FIXED_TIME)

        self.assertNotEqual(first.output_hash, second.output_hash)

    def test_from_dict_rejects_output_hash_mismatch(self):
        data = create_node_result(node_id="node1", output={"value": 1}, created_at=FIXED_TIME).to_dict()
        data["output_hash"] = "0" * 64

        with self.assertRaisesRegex(NodeResultError, NODE_RESULT_OUTPUT_HASH_MISMATCH):
            NodeResult.from_dict(data)

    def test_output_schema_hash_is_generated(self):
        result = create_node_result(
            node_id="node1",
            output={"value": 1},
            output_schema={"type": "object", "properties": {"value": {"type": "integer"}}},
            created_at=FIXED_TIME,
        )

        self.assertRegex(result.output_schema_hash or "", r"^[0-9a-f]{64}$")

    def test_output_schema_none_keeps_hash_none(self):
        result = create_node_result(node_id="node1", output={"value": 1}, created_at=FIXED_TIME)

        self.assertIsNone(result.output_schema_hash)

    def test_invalid_schema_hash_format_is_rejected(self):
        data = create_node_result(node_id="node1", output={"value": 1}, created_at=FIXED_TIME).to_dict()
        data["output_schema_hash"] = "not-a-hash"

        with self.assertRaisesRegex(NodeResultError, NODE_RESULT_SCHEMA_HASH_INVALID):
            NodeResult.from_dict(data)

    def test_schema_key_order_does_not_affect_hash(self):
        first = create_node_result(node_id="node1", output=1, output_schema={"b": 2, "a": 1}, created_at=FIXED_TIME)
        second = create_node_result(node_id="node1", output=1, output_schema={"a": 1, "b": 2}, created_at=FIXED_TIME)

        self.assertEqual(first.output_schema_hash, second.output_schema_hash)

    def test_non_dict_output_schema_is_rejected(self):
        with self.assertRaisesRegex(NodeResultError, "node_result_invalid"):
            create_node_result(node_id="node1", output=1, output_schema=[], created_at=FIXED_TIME)  # type: ignore[arg-type]

    def test_invalid_sensitivity_is_rejected(self):
        with self.assertRaises(NodeResultError):
            create_node_result(node_id="node1", output=1, sensitivity="secret", created_at=FIXED_TIME)

    def test_invalid_persist_is_rejected(self):
        with self.assertRaises(NodeResultError):
            create_node_result(node_id="node1", output=1, persist="database", created_at=FIXED_TIME)

    def test_sensitive_inline_is_rejected(self):
        with self.assertRaisesRegex(NodeResultError, NODE_RESULT_PERSISTENCE_POLICY_VIOLATION):
            create_node_result(node_id="node1", output=1, sensitivity="sensitive", persist="inline", created_at=FIXED_TIME)

    def test_internal_hash_is_valid(self):
        result = create_node_result(node_id="node1", output=1, sensitivity="internal", persist="hash", created_at=FIXED_TIME)

        self.assertEqual(result.sensitivity, "internal")
        self.assertEqual(result.persist, "hash")

    def test_public_inline_is_valid(self):
        result = create_node_result(node_id="node1", output=1, sensitivity="public", persist="inline", created_at=FIXED_TIME)

        self.assertEqual(result.sensitivity, "public")
        self.assertEqual(result.persist, "inline")

    def test_automatic_timestamp_is_utc(self):
        result = create_node_result(node_id="node1", output=1)

        self.assertRegex(result.created_at, r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

    def test_explicit_utc_timestamp_is_accepted_and_normalized(self):
        result = create_node_result(node_id="node1", output=1, created_at="2026-07-21T01:02:03+00:00")

        self.assertEqual(result.created_at, FIXED_TIME)

    def test_naive_timestamp_is_rejected(self):
        with self.assertRaisesRegex(NodeResultError, NODE_RESULT_TIMESTAMP_INVALID):
            create_node_result(node_id="node1", output=1, created_at="2026-07-21T01:02:03")

    def test_non_utc_timestamp_is_rejected(self):
        with self.assertRaisesRegex(NodeResultError, NODE_RESULT_TIMESTAMP_INVALID):
            create_node_result(node_id="node1", output=1, created_at="2026-07-21T09:02:03+08:00")

    def test_invalid_timestamp_is_rejected(self):
        with self.assertRaisesRegex(NodeResultError, NODE_RESULT_TIMESTAMP_INVALID):
            create_node_result(node_id="node1", output=1, created_at="not-a-time")

    def test_mutating_original_output_does_not_change_result(self):
        output = {"items": [1]}
        result = create_node_result(node_id="node1", output=output, created_at=FIXED_TIME)
        output["items"].append(2)

        self.assertEqual(result.output, {"items": [1]})

    def test_mutating_output_property_does_not_change_result(self):
        result = create_node_result(node_id="node1", output={"items": [1]}, created_at=FIXED_TIME)
        exposed = result.output
        exposed["items"].append(2)

        self.assertEqual(result.output, {"items": [1]})

    def test_mutating_to_dict_output_does_not_change_result(self):
        result = create_node_result(node_id="node1", output={"items": [1]}, created_at=FIXED_TIME)
        data = result.to_dict()
        data["output"]["items"].append(2)

        self.assertEqual(result.output, {"items": [1]})

    def test_round_trip_restores_node_result(self):
        result = create_node_result(node_id="node1", output={"items": [1]}, created_at=FIXED_TIME)
        restored = NodeResult.from_dict(json.loads(json.dumps(result.to_dict())))

        self.assertIsInstance(restored, NodeResult)
        self.assertEqual(restored.to_dict(), result.to_dict())

    def test_frozen_fields_cannot_be_reassigned(self):
        result = create_node_result(node_id="node1", output=1, created_at=FIXED_TIME)

        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.node_id = "other"  # type: ignore[misc]

    def test_repr_does_not_include_raw_output(self):
        result = create_node_result(node_id="node1", output={"secret": "PATIENT-123"}, created_at=FIXED_TIME)

        self.assertNotIn("PATIENT-123", repr(result))
        self.assertNotIn("secret", repr(result))

    def test_safe_to_dict_excludes_raw_output(self):
        result = create_node_result(node_id="node1", output={"prediction": 0.91}, created_at=FIXED_TIME)
        safe = result.safe_to_dict()

        self.assertNotIn("output", safe)
        self.assertNotIn("prediction", json.dumps(safe))
        self.assertEqual(safe["output_size_bytes"], result.output_size_bytes)

    def test_error_message_does_not_include_sensitive_output(self):
        result = create_node_result(node_id="node1", output={"secret": "PATIENT-123"}, created_at=FIXED_TIME)
        data = result.to_dict()
        data["output_hash"] = "0" * 64

        try:
            NodeResult.from_dict(data)
        except NodeResultError as exc:
            message = str(exc)
        else:
            self.fail("expected NodeResultError")

        self.assertNotIn("PATIENT-123", message)
        self.assertNotIn("secret", message)

    def test_create_node_result_does_not_execute_tool_like_output(self):
        called = False

        def tool_like():
            nonlocal called
            called = True

        with self.assertRaises(NodeResultError):
            create_node_result(node_id="node1", output=tool_like, created_at=FIXED_TIME)

        self.assertFalse(called)

    def test_contract_contains_no_hcc_hardcoding(self):
        result = create_node_result(node_id="general_node", output={"domain": "general"}, created_at=FIXED_TIME)

        self.assertNotIn("hcc", json.dumps(result.to_dict()).lower())

    def test_ledger_is_not_modified_by_node_result_creation(self):
        ledger = Path("evidence/ledger.jsonl")
        before = ledger.read_text(encoding="utf-8") if ledger.exists() else None

        create_node_result(node_id="node1", output={"value": 1}, created_at=FIXED_TIME)

        after = ledger.read_text(encoding="utf-8") if ledger.exists() else None
        self.assertEqual(after, before)

    def test_default_size_limit_constant(self):
        self.assertEqual(DEFAULT_NODE_RESULT_MAX_SERIALIZED_BYTES, 262144)


if __name__ == "__main__":
    unittest.main()
