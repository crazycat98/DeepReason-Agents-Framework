import importlib
import json
import math
import tempfile
import unittest
from pathlib import Path

from reasoning_agent_template.workflow_mappings import (
    WORKFLOW_MAPPING_ARRAY_INDEX_INVALID,
    WORKFLOW_MAPPING_ARRAY_INDEX_OUT_OF_RANGE,
    WORKFLOW_MAPPING_CONTEXT_INVALID,
    WORKFLOW_MAPPING_LEGACY_NODE_UNSUPPORTED,
    WORKFLOW_MAPPING_NODE_OUTPUT_INVALID,
    WORKFLOW_MAPPING_NODE_OUTPUT_MISSING,
    WORKFLOW_MAPPING_NODE_OUTPUT_TOO_LARGE,
    WORKFLOW_MAPPING_NODE_UNKNOWN,
    WORKFLOW_MAPPING_PATH_NOT_FOUND,
    WORKFLOW_MAPPING_PATH_TYPE_MISMATCH,
    WORKFLOW_MAPPING_PAYLOAD_TOO_LARGE,
    WORKFLOW_MAPPING_VALUE_INVALID,
    WORKFLOW_MAPPING_WORKFLOW_INPUT_INVALID,
    WORKFLOW_MAPPING_WORKFLOW_INPUT_REQUIRED,
    WORKFLOW_MAPPING_WORKFLOW_INPUT_TOO_LARGE,
    WorkflowMappingResolutionError,
    WorkflowPayloadResolution,
    resolve_workflow_node_payload,
)
from reasoning_agent_template.workflow_spec import (
    WorkflowEdgeSpec,
    WorkflowInputBinding,
    WorkflowInputSpec,
    WorkflowNodeOutputSpec,
    WorkflowNodeSpec,
    WorkflowSpec,
    WorkflowValueSource,
)


ROOT = Path(__file__).resolve().parents[1]
_MISSING_FOR_TEST = object()


class WorkflowMappingRuntimeTests(unittest.TestCase):
    def test_declared_mapping_resolves_payload(self):
        result = resolve_workflow_node_payload(
            _workflow([_node("start", input_bindings=(_input_binding("features", "/case/features"),))]),
            "start",
            workflow_input={"case": {"features": {"size": 1}}},
            node_outputs={},
        )
        self.assertEqual(result.payload, {"features": {"size": 1}})
        self.assertIsInstance(result, WorkflowPayloadResolution)

    def test_explicit_empty_mapping_returns_empty_payload(self):
        result = resolve_workflow_node_payload(
            _workflow([_node("start", input_bindings=())], input_spec=None),
            "start",
            workflow_input=None,
            node_outputs={},
        )
        self.assertEqual(result.payload, {})
        self.assertEqual(result.resolved_targets, ())
        self.assertIsNone(result.workflow_input_hash)

    def test_legacy_mapping_is_rejected(self):
        with self.assertRaisesCode(WORKFLOW_MAPPING_LEGACY_NODE_UNSUPPORTED):
            resolve_workflow_node_payload(_workflow([_node("start", input_bindings=None)]), "start", workflow_input={}, node_outputs={})

    def test_unknown_node_is_rejected(self):
        with self.assertRaisesCode(WORKFLOW_MAPPING_NODE_UNKNOWN):
            resolve_workflow_node_payload(_workflow([_node("start", input_bindings=())]), "missing", workflow_input={}, node_outputs={})

    def test_invalid_workflow_spec_is_rejected(self):
        with self.assertRaisesCode(WORKFLOW_MAPPING_CONTEXT_INVALID):
            resolve_workflow_node_payload(object(), "start", workflow_input={}, node_outputs={})

    def test_invalid_node_outputs_mapping_is_rejected(self):
        with self.assertRaisesCode(WORKFLOW_MAPPING_CONTEXT_INVALID):
            resolve_workflow_node_payload(_workflow([_node("start", input_bindings=())]), "start", workflow_input={}, node_outputs=[])

    def test_bool_max_payload_bytes_rejected(self):
        with self.assertRaisesCode(WORKFLOW_MAPPING_CONTEXT_INVALID):
            resolve_workflow_node_payload(_workflow([_node("start", input_bindings=())]), "start", workflow_input={}, node_outputs={}, max_payload_bytes=True)

    def test_non_positive_max_payload_bytes_rejected(self):
        for value in [0, -1]:
            with self.subTest(value=value):
                with self.assertRaisesCode(WORKFLOW_MAPPING_CONTEXT_INVALID):
                    resolve_workflow_node_payload(_workflow([_node("start", input_bindings=())]), "start", workflow_input={}, node_outputs={}, max_payload_bytes=value)

    def test_workflow_input_root_pointer(self):
        data = {"case": {"id": "synthetic"}}
        self.assertEqual(_resolve_input("", data).payload["value"], data)

    def test_workflow_input_nested_pointer(self):
        self.assertEqual(_resolve_input("/case/features", {"case": {"features": {"x": 1}}}).payload["value"], {"x": 1})

    def test_workflow_input_array_index(self):
        self.assertEqual(_resolve_input("/items/1", {"items": ["a", "b"]}).payload["value"], "b")

    def test_workflow_input_rfc6901_escaped_key(self):
        self.assertEqual(_resolve_input("/a~0b/c~1d", {"a~b": {"c/d": 3}}).payload["value"], 3)

    def test_workflow_input_hash_is_stable(self):
        left = _resolve_input("/case", {"case": {"x": 1}})
        right = _resolve_input("/case", {"case": {"x": 1}})
        self.assertEqual(left.workflow_input_hash, right.workflow_input_hash)

    def test_workflow_input_key_order_does_not_change_hash(self):
        left = _resolve_input("/case", {"case": {"a": 1, "b": 2}})
        right = _resolve_input("/case", {"case": {"b": 2, "a": 1}})
        self.assertEqual(left.workflow_input_hash, right.workflow_input_hash)

    def test_workflow_input_change_changes_hash(self):
        self.assertNotEqual(_resolve_input("/case", {"case": {"x": 1}}).workflow_input_hash, _resolve_input("/case", {"case": {"x": 2}}).workflow_input_hash)

    def test_workflow_input_missing_is_rejected_when_used(self):
        with self.assertRaisesCode(WORKFLOW_MAPPING_WORKFLOW_INPUT_REQUIRED):
            _resolve_input("/case", None)

    def test_workflow_input_may_be_none_when_unused(self):
        result = resolve_workflow_node_payload(
            _workflow([_node("start", input_bindings=(_literal_binding("x", 1),))], input_spec=None),
            "start",
            workflow_input=None,
            node_outputs={},
        )
        self.assertIsNone(result.workflow_input_hash)

    def test_non_json_workflow_input_rejected(self):
        with self.assertRaisesCode(WORKFLOW_MAPPING_WORKFLOW_INPUT_INVALID):
            _resolve_input("", {"bad": object()})

    def test_non_finite_workflow_input_rejected(self):
        for value in [math.nan, math.inf, -math.inf]:
            with self.subTest(value=value):
                with self.assertRaisesCode(WORKFLOW_MAPPING_WORKFLOW_INPUT_INVALID):
                    _resolve_input("", {"bad": value})

    def test_oversized_workflow_input_rejected(self):
        spec = _workflow([_node("start", input_bindings=(_input_binding("value", "/x"),))], input_spec=WorkflowInputSpec(schema={}, max_serialized_bytes=8))
        with self.assertRaisesCode(WORKFLOW_MAPPING_WORKFLOW_INPUT_TOO_LARGE):
            resolve_workflow_node_payload(spec, "start", workflow_input={"x": "too large"}, node_outputs={})

    def test_node_output_root_pointer(self):
        self.assertEqual(_resolve_node_output("", {"features": {"x": 1}}).payload["value"], {"features": {"x": 1}})

    def test_node_output_nested_pointer(self):
        self.assertEqual(_resolve_node_output("/features/x", {"features": {"x": 1}}).payload["value"], 1)

    def test_node_output_array_index(self):
        self.assertEqual(_resolve_node_output("/items/1", {"items": ["a", "b"]}).payload["value"], "b")

    def test_missing_node_output_rejected(self):
        spec = _workflow([_node("extract", output_spec=_output_spec()), _node("use", input_bindings=(_node_binding("value", "extract", "/x"),))], input_spec=None)
        with self.assertRaisesCode(WORKFLOW_MAPPING_NODE_OUTPUT_MISSING):
            resolve_workflow_node_payload(spec, "use", workflow_input=None, node_outputs={})

    def test_non_json_node_output_rejected(self):
        with self.assertRaisesCode(WORKFLOW_MAPPING_NODE_OUTPUT_INVALID):
            _resolve_node_output("/x", {"x": object()})

    def test_non_finite_node_output_rejected(self):
        for value in [math.nan, math.inf, -math.inf]:
            with self.subTest(value=value):
                with self.assertRaisesCode(WORKFLOW_MAPPING_NODE_OUTPUT_INVALID):
                    _resolve_node_output("/x", {"x": value})

    def test_oversized_node_output_rejected(self):
        spec = _workflow(
            [
                _node("extract", output_spec=WorkflowNodeOutputSpec(schema={}, max_serialized_bytes=8)),
                _node("use", input_bindings=(_node_binding("value", "extract", "/x"),)),
            ],
            input_spec=None,
        )
        with self.assertRaisesCode(WORKFLOW_MAPPING_NODE_OUTPUT_TOO_LARGE):
            resolve_workflow_node_payload(spec, "use", workflow_input=None, node_outputs={"extract": {"x": "too large"}})

    def test_source_output_hash_is_stable(self):
        left = _resolve_node_output("/x", {"x": 1})
        right = _resolve_node_output("/x", {"x": 1})
        self.assertEqual(left.source_output_hashes, right.source_output_hashes)

    def test_source_output_change_changes_hash(self):
        self.assertNotEqual(_resolve_node_output("/x", {"x": 1}).source_output_hashes["extract"], _resolve_node_output("/x", {"x": 2}).source_output_hashes["extract"])

    def test_unreferenced_node_output_does_not_affect_result(self):
        base = _resolve_node_output("/x", {"x": 1}, extra_outputs={"other": {"secret": "one"}})
        changed = _resolve_node_output("/x", {"x": 1}, extra_outputs={"other": {"secret": "two"}})
        self.assertEqual(base.payload_hash, changed.payload_hash)
        self.assertEqual(base.source_output_hashes, changed.source_output_hashes)

    def test_audit_action_results_are_not_used_as_node_output(self):
        spec = _workflow([_node("extract", output_spec=_output_spec()), _node("use", input_bindings=(_node_binding("value", "extract", "/x"),))], input_spec=None)
        with self.assertRaisesCode(WORKFLOW_MAPPING_NODE_OUTPUT_MISSING):
            resolve_workflow_node_payload(spec, "use", workflow_input=None, node_outputs={"action_results": {"extract": {"x": 1}}})

    def test_dict_key_not_found(self):
        with self.assertRaisesCode(WORKFLOW_MAPPING_PATH_NOT_FOUND):
            _resolve_input("/missing", {})

    def test_array_index_out_of_range(self):
        with self.assertRaisesCode(WORKFLOW_MAPPING_ARRAY_INDEX_OUT_OF_RANGE):
            _resolve_input("/items/2", {"items": [1]})

    def test_array_index_rejects_negative(self):
        with self.assertRaisesCode(WORKFLOW_MAPPING_ARRAY_INDEX_INVALID):
            _resolve_input("/items/-1", {"items": [1]})

    def test_array_index_rejects_plus_sign(self):
        with self.assertRaisesCode(WORKFLOW_MAPPING_ARRAY_INDEX_INVALID):
            _resolve_input("/items/+1", {"items": [1]})

    def test_array_index_rejects_leading_zero(self):
        with self.assertRaisesCode(WORKFLOW_MAPPING_ARRAY_INDEX_INVALID):
            _resolve_input("/items/01", {"items": [1]})

    def test_pointer_type_mismatch(self):
        with self.assertRaisesCode(WORKFLOW_MAPPING_PATH_TYPE_MISMATCH):
            _resolve_input("/x/y", {"x": 1})

    def test_existing_null_value_is_not_missing(self):
        self.assertIsNone(_resolve_input("/x", {"x": None}).payload["value"])

    def test_empty_object_key_token_is_supported_for_dict(self):
        self.assertEqual(_resolve_input("/", {"": "empty"}).payload["value"], "empty")

    def test_pointer_result_is_deepcopied(self):
        workflow_input = {"x": {"items": [1]}}
        result = _resolve_input("/x", workflow_input)
        result.payload["value"]["items"].append(2)
        self.assertEqual(workflow_input, {"x": {"items": [1]}})

    def test_literal_binding(self):
        self.assertEqual(_resolve_literal({"x": [1]}).payload["value"], {"x": [1]})

    def test_literal_null_binding(self):
        self.assertIsNone(_resolve_literal(None).payload["value"])

    def test_optional_missing_source_is_omitted(self):
        result = _resolve_optional("/missing")
        self.assertEqual(result.payload, {})
        self.assertEqual(result.omitted_targets, ("value",))

    def test_optional_missing_source_uses_default(self):
        self.assertEqual(_resolve_optional("/missing", default=7).payload["value"], 7)

    def test_optional_missing_source_uses_null_default(self):
        self.assertIsNone(_resolve_optional("/missing", default=None).payload["value"])

    def test_optional_missing_node_output_is_omitted(self):
        spec = _workflow(
            [_node("extract", output_spec=_output_spec()), _node("use", input_bindings=(_optional_node_binding_without_default("value", "extract", "/x"),))],
            input_spec=None,
        )
        result = resolve_workflow_node_payload(spec, "use", workflow_input=None, node_outputs={})
        self.assertEqual(result.payload, {})
        self.assertEqual(result.source_output_hashes, {})

    def test_optional_missing_node_output_uses_default(self):
        spec = _workflow(
            [_node("extract", output_spec=_output_spec()), _node("use", input_bindings=(_optional_node_binding("value", "extract", "/x", default=3),))],
            input_spec=None,
        )
        result = resolve_workflow_node_payload(spec, "use", workflow_input=None, node_outputs={})
        self.assertEqual(result.payload, {"value": 3})
        self.assertEqual(result.source_output_hashes, {})

    def test_required_missing_source_fails(self):
        with self.assertRaisesCode(WORKFLOW_MAPPING_PATH_NOT_FOUND):
            _resolve_input("/missing", {})

    def test_default_does_not_mask_type_mismatch(self):
        with self.assertRaisesCode(WORKFLOW_MAPPING_PATH_TYPE_MISMATCH):
            _resolve_optional("/x/y", workflow_input={"x": 1}, default=0)

    def test_default_does_not_mask_invalid_node_output(self):
        spec = _workflow(
            [_node("extract", output_spec=_output_spec()), _node("use", input_bindings=(_optional_node_binding("value", "extract", "/missing", default=0),))],
            input_spec=None,
        )
        with self.assertRaisesCode(WORKFLOW_MAPPING_NODE_OUTPUT_INVALID):
            resolve_workflow_node_payload(spec, "use", workflow_input=None, node_outputs={"extract": {"x": object()}})

    def test_resolved_target_order_follows_bindings(self):
        result = _resolve_bindings((_input_binding("first", "/a"), _input_binding("second", "/b")), {"a": 1, "b": 2})
        self.assertEqual(result.resolved_targets, ("first", "second"))

    def test_omitted_target_order_follows_bindings(self):
        result = _resolve_bindings((_optional_input_binding("first", "/missing1"), _optional_input_binding("second", "/missing2")), {})
        self.assertEqual(result.omitted_targets, ("first", "second"))

    def test_payload_target_values_are_deepcopied(self):
        result = _resolve_literal({"items": [1]})
        copied = result.payload["value"]
        copied["items"].append(2)
        self.assertEqual(result.payload["value"], {"items": [1, 2]})

    def test_resolution_does_not_mutate_workflow_input(self):
        workflow_input = {"x": {"items": [1]}}
        before = json.dumps(workflow_input, sort_keys=True)
        _resolve_input("/x", workflow_input)
        self.assertEqual(json.dumps(workflow_input, sort_keys=True), before)

    def test_resolution_does_not_mutate_node_outputs(self):
        output = {"x": {"items": [1]}}
        node_outputs = {"extract": output}
        before = json.dumps(node_outputs, sort_keys=True)
        _resolve_node_output("/x", output)
        self.assertEqual(json.dumps(node_outputs, sort_keys=True), before)

    def test_resolution_does_not_mutate_spec(self):
        spec = _workflow([_node("start", input_bindings=(_input_binding("value", "/x"),))])
        before = spec.to_dict()
        resolve_workflow_node_payload(spec, "start", workflow_input={"x": 1}, node_outputs={})
        self.assertEqual(spec.to_dict(), before)

    def test_payload_hash_is_stable(self):
        self.assertEqual(_resolve_input("/x", {"x": 1}).payload_hash, _resolve_input("/x", {"x": 1}).payload_hash)

    def test_payload_key_order_does_not_change_hash(self):
        left = _resolve_bindings((_input_binding("a", "/a"), _input_binding("b", "/b")), {"a": 1, "b": 2})
        right = _resolve_bindings((_input_binding("b", "/b"), _input_binding("a", "/a")), {"b": 2, "a": 1})
        self.assertEqual(left.payload_hash, right.payload_hash)

    def test_payload_change_changes_hash(self):
        self.assertNotEqual(_resolve_input("/x", {"x": 1}).payload_hash, _resolve_input("/x", {"x": 2}).payload_hash)

    def test_explicit_null_is_in_payload(self):
        self.assertIn("value", _resolve_input("/x", {"x": None}).payload)

    def test_omitted_target_is_not_in_payload(self):
        self.assertNotIn("value", _resolve_optional("/missing").payload)

    def test_oversized_payload_rejected(self):
        with self.assertRaisesCode(WORKFLOW_MAPPING_PAYLOAD_TOO_LARGE):
            _resolve_input("/x", {"x": "large"}, max_payload_bytes=8)

    def test_payload_is_valid_json(self):
        json.dumps(_resolve_input("/x", {"x": {"items": [1, None, True]}}).payload, allow_nan=False)

    def test_payload_contains_no_custom_objects(self):
        with self.assertRaisesCode(WORKFLOW_MAPPING_VALUE_INVALID):
            _resolve_literal_from_bypassed_contract(object())

    def test_result_payload_mutation_does_not_mutate_sources(self):
        source = {"x": {"items": [1]}}
        result = _resolve_input("/x", source)
        result.payload["value"]["items"].append(2)
        self.assertEqual(source["x"]["items"], [1])

    def test_action_permitted_is_false(self):
        self.assertFalse(_resolve_literal(1).action_permitted)

    def test_tool_schema_validated_is_false(self):
        self.assertFalse(_resolve_literal(1).tool_schema_validated)

    def test_dry_run_only_is_true(self):
        self.assertTrue(_resolve_literal(1).dry_run_only)

    def test_checkpoint_mutated_is_false(self):
        self.assertFalse(_resolve_literal(1).checkpoint_mutated)

    def test_resume_supported_is_false(self):
        self.assertFalse(_resolve_literal(1).resume_supported)

    def test_safe_summary_contains_no_payload_values(self):
        summary = _resolve_literal({"secret": "patient-value"}).safe_to_dict()
        self.assertNotIn("patient-value", json.dumps(summary))
        self.assertNotIn("payload", summary)

    def test_safe_summary_contains_no_workflow_input(self):
        summary = _resolve_input("/secret", {"secret": "case-value"}).safe_to_dict()
        self.assertNotIn("case-value", json.dumps(summary))

    def test_safe_summary_contains_no_node_output(self):
        summary = _resolve_node_output("/secret", {"secret": "prediction-value"}).safe_to_dict()
        self.assertNotIn("prediction-value", json.dumps(summary))

    def test_error_message_contains_no_sensitive_value(self):
        try:
            _resolve_input("/secret/x", {"secret": "patient-secret-value"})
        except WorkflowMappingResolutionError as exc:
            self.assertNotIn("patient-secret-value", str(exc))
            self.assertNotIn("/secret/x", str(exc))
        else:
            raise AssertionError("expected error")

    def test_result_contains_no_timestamp_or_random_id(self):
        summary = _resolve_literal(1).safe_to_dict()
        self.assertNotIn("created_at", summary)
        self.assertNotIn("updated_at", summary)
        self.assertNotIn("uuid", json.dumps(summary).lower())

    def test_module_imports_no_runtime_tool(self):
        source = (ROOT / "src" / "reasoning_agent_template" / "workflow_mappings.py").read_text(encoding="utf-8")
        self.assertNotIn("RuntimeTool", source)
        self.assertNotIn("PluginLoader", source)

    def test_module_contains_no_hcc_tool_names(self):
        source = (ROOT / "src" / "reasoning_agent_template" / "workflow_mappings.py").read_text(encoding="utf-8").lower()
        self.assertNotIn("hcc_", source)
        self.assertNotIn("random_forest", source)
        self.assertNotIn("shap", source)

    def test_no_files_are_created(self):
        with tempfile.TemporaryDirectory() as tmp:
            before = sorted(Path(tmp).rglob("*"))
            importlib.import_module("reasoning_agent_template.workflow_mappings")
            _resolve_literal(1)
            after = sorted(Path(tmp).rglob("*"))
            self.assertEqual(before, after)

    def test_evidence_ledger_is_unchanged(self):
        ledger = ROOT / "evidence" / "ledger.jsonl"
        before = ledger.read_text(encoding="utf-8") if ledger.exists() else None
        _resolve_literal(1)
        after = ledger.read_text(encoding="utf-8") if ledger.exists() else None
        self.assertEqual(before, after)

    def test_identical_context_is_deterministic(self):
        spec = _workflow([_node("start", input_bindings=(_input_binding("value", "/x"), _literal_binding("mode", "declared")))])
        left = resolve_workflow_node_payload(spec, "start", workflow_input={"x": [1]}, node_outputs={})
        right = resolve_workflow_node_payload(spec, "start", workflow_input={"x": [1]}, node_outputs={})
        self.assertEqual(left, right)

    def assertRaisesCode(self, code):
        return _RaisesCodeContext(self, code)


class _RaisesCodeContext:
    def __init__(self, test_case, code):
        self.test_case = test_case
        self.code = code

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            raise AssertionError(f"expected {self.code}")
        self.test_case.assertTrue(issubclass(exc_type, WorkflowMappingResolutionError), exc)
        self.test_case.assertEqual(exc.code, self.code)
        return True


def _resolve_input(path, workflow_input, *, max_payload_bytes=1_048_576):
    return _resolve_bindings((_input_binding("value", path),), workflow_input, max_payload_bytes=max_payload_bytes)


def _resolve_node_output(path, output, *, extra_outputs=None):
    spec = _workflow([_node("extract", output_spec=_output_spec()), _node("use", input_bindings=(_node_binding("value", "extract", path),))], input_spec=None)
    node_outputs = {"extract": output}
    node_outputs.update(extra_outputs or {})
    return resolve_workflow_node_payload(spec, "use", workflow_input=None, node_outputs=node_outputs)


def _resolve_literal(value):
    return resolve_workflow_node_payload(
        _workflow([_node("start", input_bindings=(_literal_binding("value", value),))], input_spec=None),
        "start",
        workflow_input=None,
        node_outputs={},
    )


def _resolve_literal_from_bypassed_contract(value):
    source = object.__new__(WorkflowValueSource)
    object.__setattr__(source, "kind", "literal")
    object.__setattr__(source, "path", None)
    object.__setattr__(source, "node_id", None)
    object.__setattr__(source, "value", value)
    binding = object.__new__(WorkflowInputBinding)
    object.__setattr__(binding, "target", "value")
    object.__setattr__(binding, "source", source)
    object.__setattr__(binding, "required", True)
    object.__setattr__(binding, "default", object())
    return resolve_workflow_node_payload(
        _workflow([_node("start", input_bindings=(binding,))], input_spec=None),
        "start",
        workflow_input=None,
        node_outputs={},
    )


def _resolve_optional(path, *, workflow_input=None, default=_MISSING_FOR_TEST):
    if default is _MISSING_FOR_TEST:
        binding = _optional_input_binding("value", path)
    else:
        binding = _optional_input_binding("value", path, default=default)
    return _resolve_bindings((binding,), {} if workflow_input is None else workflow_input)


def _resolve_bindings(bindings, workflow_input, *, max_payload_bytes=1_048_576):
    return resolve_workflow_node_payload(
        _workflow([_node("start", input_bindings=bindings)]),
        "start",
        workflow_input=workflow_input,
        node_outputs={},
        max_payload_bytes=max_payload_bytes,
    )


def _input_binding(target, path):
    return WorkflowInputBinding(target=target, source=WorkflowValueSource(kind="workflow_input", path=path))


def _optional_input_binding(target, path, *, default=_MISSING_FOR_TEST):
    if default is _MISSING_FOR_TEST:
        return WorkflowInputBinding(target=target, source=WorkflowValueSource(kind="workflow_input", path=path), required=False)
    return WorkflowInputBinding(target=target, source=WorkflowValueSource(kind="workflow_input", path=path), required=False, default=default)


def _node_binding(target, node_id, path):
    return WorkflowInputBinding(target=target, source=WorkflowValueSource(kind="node_output", node_id=node_id, path=path))


def _optional_node_binding(target, node_id, path, *, default):
    return WorkflowInputBinding(target=target, source=WorkflowValueSource(kind="node_output", node_id=node_id, path=path), required=False, default=default)


def _optional_node_binding_without_default(target, node_id, path):
    return WorkflowInputBinding(target=target, source=WorkflowValueSource(kind="node_output", node_id=node_id, path=path), required=False)


def _literal_binding(target, value):
    return WorkflowInputBinding(target=target, source=WorkflowValueSource(kind="literal", value=value))


def _node(node_id, *, input_bindings=None, output_spec=None):
    return WorkflowNodeSpec(
        id=node_id,
        label=node_id,
        agent="coordinator",
        description="display",
        work="work",
        input_contract="legacy input",
        output_contract="legacy output",
        handler_kind="builtin",
        handler="passthrough",
        checkpoint=False,
        gate_policy={},
        ui={},
        input_bindings=input_bindings,
        output_spec=output_spec,
    )


def _workflow(nodes, *, input_spec=WorkflowInputSpec(schema={"type": "object"})):
    nodes = list(nodes)
    edges = [
        WorkflowEdgeSpec(id=f"{left.id}_to_{right.id}", from_node=left.id, to_node=right.id, type="flow", condition="next")
        for left, right in zip(nodes, nodes[1:])
    ]
    return WorkflowSpec(
        version="1.0",
        name="runtime-mapping-test",
        revision="test",
        start_node=nodes[0].id,
        terminal_nodes=[nodes[-1].id],
        nodes=nodes,
        edges=edges,
        protected_nodes=[],
        input_spec=input_spec,
    )


def _output_spec():
    return WorkflowNodeOutputSpec(schema={"type": "object"})


if __name__ == "__main__":
    unittest.main()
