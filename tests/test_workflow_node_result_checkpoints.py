import json
import sys
import unittest

from reasoning_agent_template.models import NodeResult, create_node_result, stable_hash
from reasoning_agent_template.workflow_node_result_checkpoints import (
    CHECKPOINT_NODE_RESULT_HASH_INVALID,
    CHECKPOINT_NODE_RESULT_HASH_MISMATCH,
    CHECKPOINT_NODE_RESULT_INVALID,
    CHECKPOINT_NODE_RESULT_LIMIT_INVALID,
    CHECKPOINT_NODE_RESULT_MODE_INVALID,
    CHECKPOINT_NODE_RESULT_NODE_ID_INVALID,
    CHECKPOINT_NODE_RESULT_NOT_RESTORABLE,
    CHECKPOINT_NODE_RESULT_OUTPUT_INVALID,
    CHECKPOINT_NODE_RESULT_OUTPUT_TOO_LARGE,
    CHECKPOINT_NODE_RESULT_POLICY_VIOLATION,
    CHECKPOINT_NODE_RESULT_RECORD_VERSION,
    CHECKPOINT_NODE_RESULT_REFERENCE_INVALID,
    CHECKPOINT_NODE_RESULT_REFERENCE_READER_FAILED,
    CHECKPOINT_NODE_RESULT_REFERENCE_READER_REQUIRED,
    CHECKPOINT_NODE_RESULT_REFERENCE_WRITER_FAILED,
    CHECKPOINT_NODE_RESULT_REFERENCE_WRITER_REQUIRED,
    CHECKPOINT_NODE_RESULT_SCHEMA_HASH_INVALID,
    CHECKPOINT_NODE_RESULT_SENSITIVITY_INVALID,
    CHECKPOINT_NODE_RESULT_STATUS_INVALID,
    CHECKPOINT_NODE_RESULT_TIMESTAMP_INVALID,
    CHECKPOINT_NODE_RESULT_VERSION_UNSUPPORTED,
    CheckpointNodeResultError,
    CheckpointNodeResultRecord,
    restore_node_result,
    snapshot_node_result,
)


FIXED_TIME = "2026-07-21T01:02:03Z"
ZERO_HASH = "0" * 64


class CustomValue:
    pass


def node_result(
    *,
    node_id="node_a",
    status="completed",
    output=None,
    sensitivity="internal",
    persist="hash",
    output_schema=None,
) -> NodeResult:
    return create_node_result(
        node_id=node_id,
        status=status,
        output=output,
        sensitivity=sensitivity,
        persist=persist,
        output_schema=output_schema,
        created_at=FIXED_TIME,
    )


def record(
    *,
    storage_kind="hash",
    node_id="node_a",
    status="completed",
    sensitivity="internal",
    output_hash=None,
    output_schema_hash=None,
    has_inline_output=False,
    inline_output=None,
    output_reference=None,
    created_at=FIXED_TIME,
) -> CheckpointNodeResultRecord:
    if output_hash is None and storage_kind != "none":
        output_hash = stable_hash("null")
    return CheckpointNodeResultRecord(
        record_version=CHECKPOINT_NODE_RESULT_RECORD_VERSION,
        node_id=node_id,
        status=status,
        sensitivity=sensitivity,
        storage_kind=storage_kind,
        created_at=created_at,
        output_hash=output_hash,
        output_schema_hash=output_schema_hash,
        has_inline_output=has_inline_output,
        inline_output=inline_output,
        output_reference=output_reference,
    )


class CheckpointNodeResultRecordTests(unittest.TestCase):
    def test_record_version_is_one(self):
        self.assertEqual(CHECKPOINT_NODE_RESULT_RECORD_VERSION, 1)
        self.assertEqual(record().record_version, 1)

    def test_from_dict_rejects_unknown_field(self):
        data = record().to_dict()
        data["extra"] = True

        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_INVALID):
            CheckpointNodeResultRecord.from_dict(data)

    def test_from_dict_rejects_missing_field(self):
        data = record().to_dict()
        del data["node_id"]

        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_INVALID):
            CheckpointNodeResultRecord.from_dict(data)

    def test_bool_version_rejected(self):
        data = record().to_dict()
        data["record_version"] = True

        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_VERSION_UNSUPPORTED):
            CheckpointNodeResultRecord.from_dict(data)

    def test_invalid_version_rejected(self):
        data = record().to_dict()
        data["record_version"] = 2

        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_VERSION_UNSUPPORTED):
            CheckpointNodeResultRecord.from_dict(data)

    def test_invalid_node_id_rejected(self):
        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_NODE_ID_INVALID):
            record(node_id="../node")

    def test_invalid_status_rejected(self):
        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_STATUS_INVALID):
            record(status="running")

    def test_invalid_sensitivity_rejected(self):
        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_SENSITIVITY_INVALID):
            record(sensitivity="secret")

    def test_invalid_storage_kind_rejected(self):
        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_MODE_INVALID):
            record(storage_kind="database")

    def test_invalid_created_at_rejected(self):
        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_TIMESTAMP_INVALID):
            record(created_at="2026-07-21T01:02:03")

    def test_created_at_is_normalized_to_z(self):
        item = record(created_at="2026-07-21T01:02:03+00:00")

        self.assertEqual(item.created_at, FIXED_TIME)

    def test_invalid_output_hash_rejected(self):
        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_HASH_INVALID):
            record(output_hash="not-a-hash")

    def test_invalid_schema_hash_rejected(self):
        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_SCHEMA_HASH_INVALID):
            record(output_schema_hash="not-a-hash")

    def test_has_inline_output_must_be_bool(self):
        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_INVALID):
            record(storage_kind="inline", has_inline_output=1, inline_output=None)  # type: ignore[arg-type]

    def test_repr_does_not_leak_inline_output_or_reference(self):
        item = record(
            storage_kind="inline",
            output_hash=stable_hash(json.dumps({"secret": "PATIENT-123"}, sort_keys=True, separators=(",", ":"))),
            has_inline_output=True,
            inline_output={"secret": "PATIENT-123"},
        )
        text = repr(item)

        self.assertNotIn("PATIENT-123", text)
        self.assertNotIn("secret", text)
        self.assertNotIn("ref_secret", repr(record(storage_kind="reference", output_reference="ref_secret")))

    def test_safe_to_dict_does_not_leak(self):
        item = record(storage_kind="reference", output_reference="ref_secret")
        safe = item.safe_to_dict()

        self.assertNotIn("inline_output", safe)
        self.assertNotIn("output_reference", safe)
        self.assertNotIn("ref_secret", json.dumps(safe))
        self.assertTrue(safe["has_output_reference"])
        self.assertTrue(safe["potentially_restorable"])

    def test_deterministic_round_trip(self):
        item = record(storage_kind="inline", output_hash=stable_hash("null"), has_inline_output=True, inline_output=None)
        restored = CheckpointNodeResultRecord.from_dict(json.loads(json.dumps(item.to_dict(), sort_keys=True)))

        self.assertEqual(restored.to_dict(), item.to_dict())

    def test_legal_none_record(self):
        item = record(storage_kind="none", output_hash=None)

        self.assertEqual(item.storage_kind, "none")
        self.assertIsNone(item.output_hash)
        self.assertFalse(item.safe_to_dict()["potentially_restorable"])

    def test_none_with_output_hash_rejected(self):
        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_MODE_INVALID):
            record(storage_kind="none", output_hash=ZERO_HASH)

    def test_none_with_inline_rejected(self):
        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_MODE_INVALID):
            record(storage_kind="none", output_hash=None, has_inline_output=True, inline_output=None)

    def test_none_with_reference_rejected(self):
        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_MODE_INVALID):
            record(storage_kind="none", output_hash=None, output_reference="ref_01")

    def test_snapshot_none(self):
        result = node_result(persist="none", output={"hidden": True}, output_schema={"type": "object"})
        item = snapshot_node_result(result)

        self.assertEqual(item.storage_kind, "none")
        self.assertIsNone(item.output_hash)
        self.assertEqual(item.output_schema_hash, result.output_schema_hash)

    def test_restore_none_is_not_restorable(self):
        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_NOT_RESTORABLE):
            restore_node_result(record(storage_kind="none", output_hash=None))

    def test_legal_hash_record(self):
        item = record(storage_kind="hash")

        self.assertEqual(item.storage_kind, "hash")
        self.assertEqual(item.output_hash, stable_hash("null"))
        self.assertFalse(item.safe_to_dict()["potentially_restorable"])

    def test_hash_missing_output_hash_rejected(self):
        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_HASH_INVALID):
            CheckpointNodeResultRecord(
                record_version=1,
                node_id="node_a",
                status="completed",
                sensitivity="internal",
                storage_kind="hash",
                created_at=FIXED_TIME,
                output_hash=None,
                output_schema_hash=None,
                has_inline_output=False,
                inline_output=None,
                output_reference=None,
            )

    def test_hash_with_inline_rejected(self):
        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_MODE_INVALID):
            record(storage_kind="hash", has_inline_output=True, inline_output=None)

    def test_hash_with_reference_rejected(self):
        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_MODE_INVALID):
            record(storage_kind="hash", output_reference="ref_01")

    def test_snapshot_hash(self):
        result = node_result(persist="hash", output={"value": 1})
        item = snapshot_node_result(result)

        self.assertEqual(item.storage_kind, "hash")
        self.assertEqual(item.output_hash, result.output_hash)
        self.assertIsNone(item.inline_output)

    def test_restore_hash_is_not_restorable(self):
        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_NOT_RESTORABLE):
            restore_node_result(record(storage_kind="hash"))

    def test_public_inline_record(self):
        item = record(
            storage_kind="inline",
            sensitivity="public",
            output_hash=stable_hash("1"),
            has_inline_output=True,
            inline_output=1,
        )

        self.assertEqual(item.inline_output, 1)

    def test_internal_inline_record(self):
        item = record(storage_kind="inline", output_hash=stable_hash("null"), has_inline_output=True, inline_output=None)

        self.assertTrue(item.has_inline_output)
        self.assertIsNone(item.inline_output)

    def test_sensitive_inline_rejected(self):
        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_POLICY_VIOLATION):
            record(
                storage_kind="inline",
                sensitivity="sensitive",
                output_hash=stable_hash("null"),
                has_inline_output=True,
                inline_output=None,
            )

    def test_inline_requires_has_inline_output_true(self):
        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_MODE_INVALID):
            record(storage_kind="inline", output_hash=stable_hash("null"), has_inline_output=False, inline_output=None)

    def test_inline_hash_mismatch_rejected(self):
        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_HASH_MISMATCH):
            record(storage_kind="inline", output_hash=ZERO_HASH, has_inline_output=True, inline_output={"value": 1})

    def test_inline_non_json_output_rejected(self):
        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_OUTPUT_INVALID):
            record(storage_kind="inline", output_hash=ZERO_HASH, has_inline_output=True, inline_output=CustomValue())

    def test_snapshot_inline_oversized_rejected(self):
        result = node_result(persist="inline", output="x" * 20)

        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_OUTPUT_TOO_LARGE):
            snapshot_node_result(result, max_inline_output_bytes=8)

    def test_snapshot_bool_size_limit_rejected(self):
        result = node_result(persist="inline", output=None)

        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_LIMIT_INVALID):
            snapshot_node_result(result, max_inline_output_bytes=True)  # type: ignore[arg-type]

    def test_snapshot_inline_does_not_modify_node_result(self):
        result = node_result(persist="inline", output={"items": [1]})
        before = result.to_dict()

        snapshot_node_result(result)

        self.assertEqual(result.to_dict(), before)

    def test_snapshot_inline_copies_original_output(self):
        output = {"items": [1]}
        result = node_result(persist="inline", output=output)
        item = snapshot_node_result(result)
        output["items"].append(2)

        self.assertEqual(item.inline_output, {"items": [1]})

    def test_modifying_record_inline_output_does_not_change_record(self):
        item = snapshot_node_result(node_result(persist="inline", output={"items": [1]}))
        exposed = item.inline_output
        exposed["items"].append(2)

        self.assertEqual(item.inline_output, {"items": [1]})

    def test_modifying_to_dict_inline_output_does_not_change_record(self):
        item = snapshot_node_result(node_result(persist="inline", output={"items": [1]}))
        data = item.to_dict()
        data["inline_output"]["items"].append(2)

        self.assertEqual(item.inline_output, {"items": [1]})

    def test_inline_restore_success(self):
        result = node_result(persist="inline", output={"value": 1}, output_schema={"type": "object"})
        item = snapshot_node_result(result)
        restored = restore_node_result(item)

        self.assertEqual(restored.to_dict(), result.to_dict())

    def test_inline_output_none_restore_success(self):
        result = node_result(persist="inline", output=None)
        item = snapshot_node_result(result)
        restored = restore_node_result(item)

        self.assertIsNone(restored.output)
        self.assertEqual(restored.output_hash, stable_hash("null"))
        self.assertEqual(restored.persist, "inline")

    def test_restored_node_result_fields_are_bound(self):
        result = node_result(persist="inline", output={"value": 1}, sensitivity="public")
        item = snapshot_node_result(result)
        restored = restore_node_result(item)

        self.assertEqual(restored.node_id, item.node_id)
        self.assertEqual(restored.status, item.status)
        self.assertEqual(restored.sensitivity, item.sensitivity)
        self.assertEqual(restored.persist, item.storage_kind)
        self.assertEqual(restored.output_hash, item.output_hash)
        self.assertEqual(restored.output_schema_hash, item.output_schema_hash)
        self.assertEqual(restored.created_at, item.created_at)

    def test_inline_does_not_call_reference_callback(self):
        called = False

        def writer(_output, _metadata):
            nonlocal called
            called = True
            return "ref_01"

        snapshot_node_result(node_result(persist="inline", output=1), reference_writer=writer)

        self.assertFalse(called)

    def test_legal_reference_record(self):
        item = record(storage_kind="reference", output_reference="ref_01HXYZ123")

        self.assertEqual(item.output_reference, "ref_01HXYZ123")
        self.assertTrue(item.safe_to_dict()["potentially_restorable"])

    def test_invalid_reference_id_rejected(self):
        for value in ["", "bad.ref", "bad ref", "bad:ref", "_bad", "-bad", "bad/ref", "bad\\ref"]:
            with self.subTest(value=value):
                with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_REFERENCE_INVALID):
                    record(storage_kind="reference", output_reference=value)

    def test_path_reference_rejected(self):
        for value in [r"C:\data\result.json", "/tmp/result", "../result", "patient_001/result"]:
            with self.subTest(value=value):
                with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_REFERENCE_INVALID):
                    record(storage_kind="reference", output_reference=value)

    def test_url_reference_rejected(self):
        for value in ["https://example.com/x", "http://example.com/x?token=1", "ftp://example.com/x"]:
            with self.subTest(value=value):
                with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_REFERENCE_INVALID):
                    record(storage_kind="reference", output_reference=value)

    def test_reference_missing_output_hash_rejected(self):
        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_HASH_INVALID):
            CheckpointNodeResultRecord(
                record_version=1,
                node_id="node_a",
                status="completed",
                sensitivity="internal",
                storage_kind="reference",
                created_at=FIXED_TIME,
                output_hash=None,
                output_schema_hash=None,
                has_inline_output=False,
                inline_output=None,
                output_reference="ref_01",
            )

    def test_snapshot_reference_requires_writer(self):
        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_REFERENCE_WRITER_REQUIRED):
            snapshot_node_result(node_result(persist="reference", output={"value": 1}))

    def test_snapshot_reference_writer_success(self):
        seen = []

        def writer(output, metadata):
            seen.append((output, dict(metadata)))
            return "ref_01"

        result = node_result(persist="reference", output={"value": 1})
        item = snapshot_node_result(result, reference_writer=writer)

        self.assertEqual(item.output_reference, "ref_01")
        self.assertEqual(item.output_hash, result.output_hash)
        self.assertEqual(seen[0][0], {"value": 1})
        self.assertEqual(seen[0][1]["output_hash"], result.output_hash)

    def test_writer_exception_is_safely_wrapped(self):
        def writer(_output, _metadata):
            raise RuntimeError("PATIENT-SECRET writer detail")

        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_REFERENCE_WRITER_FAILED) as ctx:
            snapshot_node_result(node_result(persist="reference", output={"secret": "PATIENT-123"}), reference_writer=writer)

        self.assertNotIn("PATIENT-SECRET", str(ctx.exception))
        self.assertNotIn("PATIENT-123", str(ctx.exception))

    def test_writer_invalid_reference_rejected(self):
        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_REFERENCE_INVALID):
            snapshot_node_result(node_result(persist="reference", output=1), reference_writer=lambda _output, _metadata: "../bad")

    def test_writer_called_once(self):
        calls = []

        def writer(_output, _metadata):
            calls.append("called")
            return "ref_01"

        snapshot_node_result(node_result(persist="reference", output=1), reference_writer=writer)

        self.assertEqual(calls, ["called"])

    def test_writer_receives_output_copy_and_readonly_metadata(self):
        result = node_result(persist="reference", output={"items": [1]})

        def writer(output, metadata):
            output["items"].append(2)
            with self.assertRaises(TypeError):
                metadata["node_id"] = "changed"  # type: ignore[index]
            return "ref_01"

        snapshot_node_result(result, reference_writer=writer)

        self.assertEqual(result.output, {"items": [1]})

    def test_restore_reference_requires_reader(self):
        item = record(storage_kind="reference", output_reference="ref_01")

        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_REFERENCE_READER_REQUIRED):
            restore_node_result(item)

    def test_restore_reference_success(self):
        result = node_result(persist="reference", output={"value": 1})
        item = snapshot_node_result(result, reference_writer=lambda _output, _metadata: "ref_01")
        restored = restore_node_result(item, reference_reader=lambda _ref, _metadata: {"value": 1})

        self.assertEqual(restored.to_dict(), result.to_dict())
        self.assertEqual(restored.persist, "reference")

    def test_reader_exception_is_safely_wrapped(self):
        item = record(storage_kind="reference", output_reference="ref_secret")

        def reader(_reference, _metadata):
            raise RuntimeError("PATIENT-SECRET reader detail")

        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_REFERENCE_READER_FAILED) as ctx:
            restore_node_result(item, reference_reader=reader)

        self.assertNotIn("PATIENT-SECRET", str(ctx.exception))
        self.assertNotIn("ref_secret", str(ctx.exception))

    def test_reader_hash_mismatch_rejected(self):
        item = record(storage_kind="reference", output_hash=stable_hash("1"), output_reference="ref_01")

        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_HASH_MISMATCH):
            restore_node_result(item, reference_reader=lambda _ref, _metadata: 2)

    def test_reader_non_json_result_rejected(self):
        item = record(storage_kind="reference", output_reference="ref_01")

        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_OUTPUT_INVALID):
            restore_node_result(item, reference_reader=lambda _ref, _metadata: CustomValue())

    def test_reader_called_once(self):
        calls = []
        item = record(storage_kind="reference", output_hash=stable_hash("1"), output_reference="ref_01")

        def reader(reference, metadata):
            calls.append((reference, dict(metadata)))
            return 1

        restore_node_result(item, reference_reader=reader)

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], "ref_01")
        self.assertEqual(calls[0][1]["output_hash"], stable_hash("1"))

    def test_reference_id_does_not_appear_in_error_or_repr(self):
        item = record(storage_kind="reference", output_reference="ref_secret")

        self.assertNotIn("ref_secret", repr(item))
        try:
            restore_node_result(item, reference_reader=lambda _ref, _metadata: 2)
        except CheckpointNodeResultError as exc:
            message = str(exc)
        else:
            self.fail("expected CheckpointNodeResultError")

        self.assertNotIn("ref_secret", message)

    def test_restore_rejects_non_record(self):
        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_INVALID):
            restore_node_result({"storage_kind": "inline"})  # type: ignore[arg-type]

    def test_snapshot_rejects_non_node_result(self):
        with self.assertRaisesRegex(CheckpointNodeResultError, CHECKPOINT_NODE_RESULT_INVALID):
            snapshot_node_result({"node_id": "node_a"})  # type: ignore[arg-type]

    def test_safe_summary_and_errors_do_not_leak_sensitive_sentinel(self):
        sentinel = "PATIENT-123-SHAP-0.91"
        result = node_result(persist="reference", output={"prediction": sentinel})
        item = snapshot_node_result(result, reference_writer=lambda _output, _metadata: "ref_01")

        self.assertNotIn(sentinel, json.dumps(item.safe_to_dict()))
        with self.assertRaises(CheckpointNodeResultError) as ctx:
            restore_node_result(item, reference_reader=lambda _ref, _metadata: {"prediction": "other"})
        self.assertNotIn(sentinel, str(ctx.exception))
        self.assertNotIn("prediction", str(ctx.exception))

    def test_module_contains_no_hcc_hardcoding(self):
        import reasoning_agent_template.workflow_node_result_checkpoints as module

        values = []
        for name, value in vars(module).items():
            if name.startswith("__"):
                continue
            if isinstance(value, str):
                values.append(value)
            elif isinstance(value, (frozenset, set, tuple, list)):
                values.extend(item for item in value if isinstance(item, str))

        self.assertNotIn("hcc", "\n".join(values).lower())

    def test_snapshot_restore_do_not_load_evidence_ledger_modules(self):
        before = set(sys.modules)
        result = node_result(persist="inline", output={"value": 1})
        item = snapshot_node_result(result)
        restore_node_result(item)

        loaded = {
            name
            for name in set(sys.modules) - before
            if "evidence" in name.lower() or "ledger" in name.lower()
        }
        self.assertEqual(loaded, set())


if __name__ == "__main__":
    unittest.main()
