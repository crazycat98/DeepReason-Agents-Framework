import json
import re
import unittest
from pathlib import Path

from reasoning_agent_template.workflow_spec import (
    WORKFLOW_INPUT_SPEC_REQUIRED,
    WORKFLOW_MAPPING_DEFAULT_INVALID,
    WORKFLOW_MAPPING_FORWARD_REFERENCE,
    WORKFLOW_MAPPING_LIMIT_EXCEEDED,
    WORKFLOW_MAPPING_OUTPUT_UNDECLARED,
    WORKFLOW_MAPPING_PATH_INVALID,
    WORKFLOW_MAPPING_SELF_REFERENCE,
    WORKFLOW_MAPPING_SOURCE_KIND_INVALID,
    WORKFLOW_MAPPING_SOURCE_NODE_UNKNOWN,
    WORKFLOW_MAPPING_TARGET_DUPLICATE,
    WORKFLOW_MAPPING_TARGET_INVALID,
    WORKFLOW_NODE_OUTPUT_INVALID,
    WorkflowEdgeSpec,
    WorkflowInputBinding,
    WorkflowInputSpec,
    WorkflowMappingError,
    WorkflowNodeOutputSpec,
    WorkflowNodeSpec,
    WorkflowSpec,
    WorkflowValueSource,
)


class WorkflowMappingContractTests(unittest.TestCase):
    def test_workflow_input_spec_round_trips(self):
        spec = WorkflowInputSpec(
            schema={"type": "object", "properties": {"case": {"type": "object"}}},
            sensitive_paths=("/case", "/items/0", "/a~0b/c~1d"),
            max_serialized_bytes=1024,
        )

        restored = WorkflowInputSpec.from_dict(json.loads(json.dumps(spec.to_dict())))

        self.assertIsInstance(restored, WorkflowInputSpec)
        self.assertEqual(restored, spec)

    def test_workflow_input_spec_rejects_unknown_fields(self):
        with self.assertRaises(WorkflowMappingError):
            WorkflowInputSpec.from_dict({"schema": {}, "extra": True})

    def test_workflow_input_spec_rejects_bad_sensitivity(self):
        with self.assertRaisesRegex(WorkflowMappingError, "unexpected literal"):
            WorkflowInputSpec(schema={}, sensitivity="secret")

    def test_workflow_input_spec_rejects_non_string_sensitivity(self):
        with self.assertRaises(WorkflowMappingError):
            WorkflowInputSpec.from_dict({"schema": {}, "sensitivity": 1})

    def test_workflow_input_spec_rejects_non_json_schema_values(self):
        bad_values = [float("nan"), float("inf"), float("-inf"), b"bytes", {1, 2}, object()]
        for value in bad_values:
            with self.subTest(value_type=type(value).__name__):
                with self.assertRaises(WorkflowMappingError):
                    WorkflowInputSpec(schema={"value": value})

    def test_workflow_input_spec_rejects_non_string_schema_keys(self):
        with self.assertRaises(WorkflowMappingError):
            WorkflowInputSpec(schema={1: "silently unsafe"})

    def test_workflow_input_spec_rejects_duplicate_sensitive_paths(self):
        with self.assertRaisesRegex(WorkflowMappingError, "duplicate"):
            WorkflowInputSpec(schema={}, sensitive_paths=("/case", "/case"))

    def test_workflow_input_spec_rejects_bool_and_zero_size_limit(self):
        for value in [True, False, 0, -1]:
            with self.subTest(value=value):
                with self.assertRaisesRegex(WorkflowMappingError, WORKFLOW_MAPPING_LIMIT_EXCEEDED):
                    WorkflowInputSpec(schema={}, max_serialized_bytes=value)

    def test_json_pointer_valid_forms(self):
        valid = ["", "/case/features", "/items/0", "/a~0b/c~1d", "/"]
        for path in valid:
            with self.subTest(path=path):
                source = WorkflowValueSource(kind="workflow_input", path=path)
                self.assertEqual(source.path, path)

    def test_json_pointer_rejects_unsupported_syntax(self):
        invalid = [
            "case/features",
            "-",
            "/-",
            "/*",
            "/items/*",
            "$.case",
            "/$",
            "/items[0]",
            "/items?(@.x)",
            "/a..b",
            "/bad~2escape",
            "/bad~",
            "/" + "/".join(["x"] * 33),
            "/" + ("x" * 513),
            "/bad\npath",
        ]
        for path in invalid:
            with self.subTest(path=path):
                with self.assertRaisesRegex(WorkflowMappingError, WORKFLOW_MAPPING_PATH_INVALID):
                    WorkflowValueSource(kind="workflow_input", path=path)

    def test_workflow_value_source_workflow_input_shape(self):
        source = WorkflowValueSource(kind="workflow_input", path="/case")

        self.assertEqual(source.to_dict(), {"kind": "workflow_input", "path": "/case"})

    def test_workflow_value_source_workflow_input_forbids_node_and_value(self):
        with self.assertRaises(WorkflowMappingError):
            WorkflowValueSource(kind="workflow_input", path="/case", node_id="n1")
        with self.assertRaises(WorkflowMappingError):
            WorkflowValueSource(kind="workflow_input", path="/case", value=None)

    def test_workflow_value_source_node_output_shape(self):
        source = WorkflowValueSource(kind="node_output", node_id="extract", path="/features")

        self.assertEqual(source.to_dict(), {"kind": "node_output", "node_id": "extract", "path": "/features"})

    def test_workflow_value_source_node_output_requires_node_and_path(self):
        with self.assertRaises(WorkflowMappingError):
            WorkflowValueSource(kind="node_output", path="/value")
        with self.assertRaises(WorkflowMappingError):
            WorkflowValueSource(kind="node_output", node_id="extract")

    def test_workflow_value_source_literal_accepts_explicit_null(self):
        source = WorkflowValueSource(kind="literal", value=None)

        self.assertEqual(source.to_dict(), {"kind": "literal", "value": None})

    def test_workflow_value_source_literal_requires_explicit_value(self):
        with self.assertRaisesRegex(WorkflowMappingError, "literal"):
            WorkflowValueSource(kind="literal")

    def test_workflow_value_source_literal_forbids_path_or_node(self):
        with self.assertRaises(WorkflowMappingError):
            WorkflowValueSource(kind="literal", path="/x", value=1)
        with self.assertRaises(WorkflowMappingError):
            WorkflowValueSource(kind="literal", node_id="n1", value=1)

    def test_workflow_value_source_rejects_unknown_source_kinds(self):
        for kind in ["env", "file", "eval", "expression", "template"]:
            with self.subTest(kind=kind):
                with self.assertRaisesRegex(WorkflowMappingError, WORKFLOW_MAPPING_SOURCE_KIND_INVALID):
                    WorkflowValueSource(kind=kind, value="x")

    def test_workflow_value_source_does_not_reject_ordinary_literal_strings(self):
        source = WorkflowValueSource(kind="literal", value="env file eval expression template are just text here")

        self.assertEqual(source.value, "env file eval expression template are just text here")

    def test_workflow_value_source_from_dict_rejects_unknown_fields(self):
        with self.assertRaises(WorkflowMappingError):
            WorkflowValueSource.from_dict({"kind": "literal", "value": 1, "transform": "x"})

    def test_workflow_value_source_round_trips_to_dataclass(self):
        source = WorkflowValueSource(kind="literal", value={"items": [1, None, True]})

        restored = WorkflowValueSource.from_dict(json.loads(json.dumps(source.to_dict())))

        self.assertIsInstance(restored, WorkflowValueSource)
        self.assertEqual(restored.to_dict(), source.to_dict())

    def test_workflow_input_binding_round_trips(self):
        binding = WorkflowInputBinding(
            target="features",
            source=WorkflowValueSource(kind="workflow_input", path="/case/features"),
        )

        restored = WorkflowInputBinding.from_dict(json.loads(json.dumps(binding.to_dict())))

        self.assertIsInstance(restored, WorkflowInputBinding)
        self.assertIsInstance(restored.source, WorkflowValueSource)
        self.assertEqual(restored.to_dict(), binding.to_dict())

    def test_workflow_input_binding_rejects_nested_or_invalid_target(self):
        for target in ["features.x", "1features", "features/x", "features-x", ""]:
            with self.subTest(target=target):
                with self.assertRaisesRegex(WorkflowMappingError, WORKFLOW_MAPPING_TARGET_INVALID):
                    WorkflowInputBinding(target=target, source=WorkflowValueSource(kind="literal", value=1))

    def test_workflow_input_binding_required_must_be_bool(self):
        with self.assertRaises(WorkflowMappingError):
            WorkflowInputBinding.from_dict({"target": "x", "source": {"kind": "literal", "value": 1}, "required": 1})

    def test_workflow_input_binding_required_forbids_default(self):
        with self.assertRaisesRegex(WorkflowMappingError, WORKFLOW_MAPPING_DEFAULT_INVALID):
            WorkflowInputBinding(target="x", source=WorkflowValueSource(kind="workflow_input", path="/x"), default=0)

    def test_workflow_input_binding_optional_can_omit_default(self):
        binding = WorkflowInputBinding(target="x", source=WorkflowValueSource(kind="workflow_input", path="/x"), required=False)

        self.assertNotIn("default", binding.to_dict())

    def test_workflow_input_binding_optional_default_participates_in_dict(self):
        binding = WorkflowInputBinding(
            target="x",
            source=WorkflowValueSource(kind="workflow_input", path="/x"),
            required=False,
            default=None,
        )

        self.assertIn("default", binding.to_dict())
        self.assertIsNone(binding.to_dict()["default"])

    def test_workflow_input_binding_literal_forbids_default(self):
        with self.assertRaisesRegex(WorkflowMappingError, WORKFLOW_MAPPING_DEFAULT_INVALID):
            WorkflowInputBinding(target="x", source=WorkflowValueSource(kind="literal", value=1), required=False, default=0)

    def test_workflow_input_binding_rejects_unknown_fields(self):
        with self.assertRaises(WorkflowMappingError):
            WorkflowInputBinding.from_dict({"target": "x", "source": {"kind": "literal", "value": 1}, "transform": "x"})

    def test_workflow_input_binding_rejects_non_json_default(self):
        with self.assertRaises(WorkflowMappingError):
            WorkflowInputBinding(
                target="x",
                source=WorkflowValueSource(kind="workflow_input", path="/x"),
                required=False,
                default=float("nan"),
            )

    def test_workflow_node_output_spec_defaults_round_trip(self):
        spec = WorkflowNodeOutputSpec(schema={"type": "object"})

        restored = WorkflowNodeOutputSpec.from_dict(json.loads(json.dumps(spec.to_dict())))

        self.assertIsInstance(restored, WorkflowNodeOutputSpec)
        self.assertEqual(restored.sensitivity, "internal")
        self.assertEqual(restored.persist, "hash")
        self.assertFalse(restored.expose_in_trace)

    def test_workflow_node_output_spec_rejects_sensitive_inline(self):
        with self.assertRaisesRegex(WorkflowMappingError, WORKFLOW_NODE_OUTPUT_INVALID):
            WorkflowNodeOutputSpec(schema={}, sensitivity="sensitive", persist="inline")

    def test_workflow_node_output_spec_rejects_internal_trace_exposure(self):
        with self.assertRaisesRegex(WorkflowMappingError, WORKFLOW_NODE_OUTPUT_INVALID):
            WorkflowNodeOutputSpec(schema={}, sensitivity="internal", expose_in_trace=True)

    def test_workflow_node_output_spec_allows_public_trace_exposure(self):
        spec = WorkflowNodeOutputSpec(schema={}, sensitivity="public", persist="inline", expose_in_trace=True)

        self.assertTrue(spec.expose_in_trace)

    def test_workflow_node_output_spec_rejects_unknown_fields(self):
        with self.assertRaises(WorkflowMappingError):
            WorkflowNodeOutputSpec.from_dict({"schema": {}, "state_key": "x"})

    def test_workflow_node_output_spec_rejects_bad_persist_and_bool_size(self):
        with self.assertRaises(WorkflowMappingError):
            WorkflowNodeOutputSpec(schema={}, persist="state_key")
        with self.assertRaisesRegex(WorkflowMappingError, WORKFLOW_MAPPING_LIMIT_EXCEEDED):
            WorkflowNodeOutputSpec(schema={}, max_serialized_bytes=True)

    def test_workflow_node_spec_omits_missing_mapping_fields(self):
        node = _node("extract")
        data = node.to_dict()

        self.assertNotIn("input_bindings", data)
        self.assertNotIn("output_spec", data)
        self.assertNotIn("mapping_mode", data)

    def test_workflow_node_spec_preserves_explicit_empty_bindings(self):
        node = _node("extract", input_bindings=())
        data = node.to_dict()
        restored = WorkflowNodeSpec.from_dict(data)

        self.assertEqual(data["input_bindings"], [])
        self.assertEqual(restored.input_bindings, ())

    def test_workflow_node_spec_round_trips_bindings_and_output_spec(self):
        node = _node(
            "predict",
            input_bindings=(_binding("features", "/case/features"),),
            output_spec=_output_spec(),
        )

        restored = WorkflowNodeSpec.from_dict(json.loads(json.dumps(node.to_dict())))

        self.assertIsInstance(restored.input_bindings[0], WorkflowInputBinding)
        self.assertIsInstance(restored.output_spec, WorkflowNodeOutputSpec)
        self.assertEqual(restored.mapping_mode, "declared")

    def test_workflow_node_spec_rejects_duplicate_binding_targets(self):
        with self.assertRaisesRegex(WorkflowMappingError, WORKFLOW_MAPPING_TARGET_DUPLICATE):
            _node("predict", input_bindings=(_binding("features", "/x"), _binding("features", "/y")))

    def test_workflow_node_spec_rejects_too_many_bindings(self):
        bindings = tuple(_binding(f"x{i}", f"/x{i}") for i in range(65))

        with self.assertRaisesRegex(WorkflowMappingError, WORKFLOW_MAPPING_LIMIT_EXCEEDED):
            _node("predict", input_bindings=bindings)

    def test_workflow_node_spec_mapping_mode_is_derived(self):
        self.assertEqual(_node("predict", input_bindings=None).mapping_mode, "legacy")
        self.assertEqual(_node("predict", input_bindings=()).mapping_mode, "declared")

    def test_workflow_spec_old_json_loads_without_new_fields(self):
        data = _workflow([_node("start"), _node("finish")], input_spec=None).to_dict()
        data["nodes"][0].pop("input_bindings", None)
        data["nodes"][0].pop("output_spec", None)

        restored = WorkflowSpec.from_dict(json.loads(json.dumps(data)))

        self.assertIsNone(restored.input_spec)
        self.assertIsNone(restored.nodes[0].input_bindings)
        self.assertTrue(restored.validate().ok, restored.validate().to_dict())

    def test_workflow_spec_round_trips_input_spec(self):
        spec = _workflow([_node("start", input_bindings=(), output_spec=_output_spec())])

        restored = WorkflowSpec.from_dict(json.loads(json.dumps(spec.to_dict())))

        self.assertIsInstance(restored.input_spec, WorkflowInputSpec)

    def test_workflow_spec_requires_input_spec_for_workflow_input_source(self):
        spec = _workflow([_node("start", input_bindings=(_binding("features", "/features"),))], input_spec=None)

        validation = spec.validate()

        self.assertFalse(validation.ok)
        self.assertTrue(any(WORKFLOW_INPUT_SPEC_REQUIRED in error for error in validation.errors))

    def test_workflow_spec_allows_explicit_empty_mapping_without_input_spec(self):
        spec = _workflow([_node("start", input_bindings=())], input_spec=None)

        self.assertTrue(spec.validate().ok, spec.validate().to_dict())

    def test_workflow_spec_accepts_previous_node_output_source_with_declared_output(self):
        spec = _workflow(
            [
                _node("extract", output_spec=_output_spec()),
                _node("predict", input_bindings=(_node_binding("features", "extract", "/features"),)),
            ],
            input_spec=None,
        )

        self.assertTrue(spec.validate().ok, spec.validate().to_dict())

    def test_workflow_spec_rejects_unknown_node_output_source(self):
        spec = _workflow([_node("predict", input_bindings=(_node_binding("features", "missing", "/features"),))], input_spec=None)

        validation = spec.validate()

        self.assertFalse(validation.ok)
        self.assertTrue(any(WORKFLOW_MAPPING_SOURCE_NODE_UNKNOWN in error for error in validation.errors))

    def test_workflow_spec_rejects_duplicate_node_ids(self):
        spec = _workflow([_node("same"), _node("same")], input_spec=None)

        validation = spec.validate()

        self.assertFalse(validation.ok)
        self.assertTrue(any("duplicate node id: same" in error for error in validation.errors))

    def test_workflow_spec_rejects_self_reference(self):
        spec = _workflow(
            [_node("predict", input_bindings=(_node_binding("features", "predict", "/features"),), output_spec=_output_spec())],
            input_spec=None,
        )

        validation = spec.validate()

        self.assertFalse(validation.ok)
        self.assertTrue(any(WORKFLOW_MAPPING_SELF_REFERENCE in error for error in validation.errors))

    def test_workflow_spec_rejects_forward_reference(self):
        spec = _workflow(
            [
                _node("predict", input_bindings=(_node_binding("features", "explain", "/features"),)),
                _node("explain", output_spec=_output_spec()),
            ],
            input_spec=None,
        )

        validation = spec.validate()

        self.assertFalse(validation.ok)
        self.assertTrue(any(WORKFLOW_MAPPING_FORWARD_REFERENCE in error for error in validation.errors))

    def test_workflow_spec_rejects_source_node_without_output_spec(self):
        spec = _workflow(
            [_node("extract"), _node("predict", input_bindings=(_node_binding("features", "extract", "/features"),))],
            input_spec=None,
        )

        validation = spec.validate()

        self.assertFalse(validation.ok)
        self.assertTrue(any(WORKFLOW_MAPPING_OUTPUT_UNDECLARED in error for error in validation.errors))

    def test_workflow_spec_validation_reports_bad_pointer_safely(self):
        source = object.__new__(WorkflowValueSource)
        object.__setattr__(source, "kind", "workflow_input")
        object.__setattr__(source, "path", "/bad~")
        object.__setattr__(source, "node_id", None)
        object.__setattr__(source, "value", object())
        binding = object.__new__(WorkflowInputBinding)
        object.__setattr__(binding, "target", "features")
        object.__setattr__(binding, "source", source)
        object.__setattr__(binding, "required", True)
        object.__setattr__(binding, "default", object())
        spec = _workflow([_node("predict", input_bindings=(binding,))])

        validation = spec.validate()

        self.assertFalse(validation.ok)
        self.assertTrue(any(WORKFLOW_MAPPING_PATH_INVALID in error for error in validation.errors))
        self.assertNotIn("object at", json.dumps(validation.to_dict()))

    def test_workflow_spec_execution_nodes_unchanged(self):
        nodes = [_node("start"), _node("finish")]
        spec = _workflow(nodes, input_spec=None)

        self.assertEqual([node.id for node in spec.execution_nodes()], ["start", "finish"])

    def test_execution_contract_excludes_ui_and_descriptions(self):
        spec = _workflow([_node("start", ui={"x": 1}, description="display")])
        contract = spec.execution_contract_dict()

        self.assertNotIn("ui", contract["nodes"][0])
        self.assertNotIn("description", contract["nodes"][0])
        self.assertNotIn("input_contract", contract["nodes"][0])
        self.assertNotIn("output_contract", contract["nodes"][0])

    def test_execution_contract_hash_is_lowercase_sha256(self):
        digest = _workflow([_node("start")]).execution_contract_hash()

        self.assertRegex(digest, re.compile(r"^[0-9a-f]{64}$"))

    def test_execution_contract_hash_ignores_ui_changes(self):
        left = _workflow([_node("start", ui={"x": 1})])
        right = _workflow([_node("start", ui={"x": 2})])

        self.assertEqual(left.execution_contract_hash(), right.execution_contract_hash())

    def test_execution_contract_hash_ignores_description_changes(self):
        left = _workflow([_node("start", description="one")])
        right = _workflow([_node("start", description="two")])

        self.assertEqual(left.execution_contract_hash(), right.execution_contract_hash())

    def test_execution_contract_hash_changes_for_handler(self):
        left = _workflow([_node("start", handler="passthrough")])
        right = _workflow([_node("start", handler="review_note")])

        self.assertNotEqual(left.execution_contract_hash(), right.execution_contract_hash())

    def test_execution_contract_hash_changes_for_node_order(self):
        left = _workflow([_node("a", output_spec=_output_spec()), _node("b")], input_spec=None)
        right = _workflow([_node("b"), _node("a", output_spec=_output_spec())], input_spec=None)

        self.assertNotEqual(left.execution_contract_hash(), right.execution_contract_hash())

    def test_execution_contract_hash_changes_for_mapping_default(self):
        left = _workflow([_node("start", input_bindings=(_optional_binding("x", "/x", default=1),))])
        right = _workflow([_node("start", input_bindings=(_optional_binding("x", "/x", default=2),))])

        self.assertNotEqual(left.execution_contract_hash(), right.execution_contract_hash())

    def test_execution_contract_hash_changes_for_binding_target_and_path(self):
        left = _workflow([_node("start", input_bindings=(_binding("x", "/x"),))])
        target_changed = _workflow([_node("start", input_bindings=(_binding("y", "/x"),))])
        path_changed = _workflow([_node("start", input_bindings=(_binding("x", "/y"),))])

        self.assertNotEqual(left.execution_contract_hash(), target_changed.execution_contract_hash())
        self.assertNotEqual(left.execution_contract_hash(), path_changed.execution_contract_hash())

    def test_execution_contract_hash_changes_for_literal_value(self):
        left = _workflow([_node("start", input_bindings=(WorkflowInputBinding("x", WorkflowValueSource("literal", value=1)),))])
        right = _workflow([_node("start", input_bindings=(WorkflowInputBinding("x", WorkflowValueSource("literal", value=2)),))])

        self.assertNotEqual(left.execution_contract_hash(), right.execution_contract_hash())

    def test_execution_contract_hash_changes_for_output_spec(self):
        left = _workflow([_node("start", output_spec=WorkflowNodeOutputSpec(schema={"type": "object"}))])
        right = _workflow([_node("start", output_spec=WorkflowNodeOutputSpec(schema={"type": "array"}))])

        self.assertNotEqual(left.execution_contract_hash(), right.execution_contract_hash())

    def test_execution_contract_hash_changes_for_output_persist_and_sensitivity(self):
        left = _workflow([_node("start", output_spec=WorkflowNodeOutputSpec(schema={}, sensitivity="public", persist="inline", expose_in_trace=True))])
        persist_changed = _workflow([_node("start", output_spec=WorkflowNodeOutputSpec(schema={}, sensitivity="public", persist="hash", expose_in_trace=True))])
        sensitivity_changed = _workflow([_node("start", output_spec=WorkflowNodeOutputSpec(schema={}, sensitivity="internal", persist="hash"))])

        self.assertNotEqual(left.execution_contract_hash(), persist_changed.execution_contract_hash())
        self.assertNotEqual(persist_changed.execution_contract_hash(), sensitivity_changed.execution_contract_hash())

    def test_execution_contract_hash_changes_for_input_spec(self):
        left = _workflow([_node("start")], input_spec=WorkflowInputSpec(schema={"type": "object"}))
        right = _workflow([_node("start")], input_spec=WorkflowInputSpec(schema={"type": "array"}))

        self.assertNotEqual(left.execution_contract_hash(), right.execution_contract_hash())

    def test_execution_contract_distinguishes_legacy_and_explicit_empty_mapping(self):
        legacy = _workflow([_node("start", input_bindings=None)])
        declared_empty = _workflow([_node("start", input_bindings=())])

        self.assertNotEqual(legacy.execution_contract_dict(), declared_empty.execution_contract_dict())

    def test_to_dict_includes_ui_but_execution_contract_does_not(self):
        spec = _workflow([_node("start", ui={"color": "blue"})])

        self.assertIn("ui", spec.to_dict()["nodes"][0])
        self.assertNotIn("ui", spec.execution_contract_dict()["nodes"][0])

    def test_returned_dicts_do_not_mutate_internal_contracts(self):
        spec = _workflow([_node("start", input_bindings=(_binding("x", "/x"),), output_spec=_output_spec())])
        data = spec.to_dict()
        contract = spec.execution_contract_dict()

        data["input_spec"]["schema"]["type"] = "changed"
        data["nodes"][0]["input_bindings"][0]["source"]["path"] = "/changed"
        contract["nodes"][0]["output_spec"]["schema"]["type"] = "changed"

        self.assertEqual(spec.input_spec.schema["type"], "object")
        self.assertEqual(spec.nodes[0].input_bindings[0].source.path, "/x")
        self.assertNotEqual(spec.nodes[0].output_spec.schema.get("type"), "changed")

    def test_workflow_spec_module_contains_no_runtime_mapping_or_hcc_hardcoding(self):
        source = Path("src/reasoning_agent_template/workflow_spec.py").read_text(encoding="utf-8")

        self.assertNotIn("RuntimeTool", source)
        self.assertNotIn("hcc_", source.lower())
        self.assertNotIn("plugin_tool_payload_builder", source)
        self.assertNotIn("node_results", source)
        self.assertNotIn("resume_supported", source)

    def test_json_round_trip_restores_nested_dataclasses(self):
        spec = _workflow(
            [
                _node("extract", output_spec=_output_spec()),
                _node("predict", input_bindings=(_node_binding("features", "extract", "/features"),)),
            ],
            input_spec=WorkflowInputSpec(schema={"type": "object"}),
        )

        restored = WorkflowSpec.from_dict(json.loads(json.dumps(spec.to_dict())))

        self.assertIsInstance(restored.nodes[0].output_spec, WorkflowNodeOutputSpec)
        self.assertIsInstance(restored.nodes[1].input_bindings[0], WorkflowInputBinding)
        self.assertIsInstance(restored.nodes[1].input_bindings[0].source, WorkflowValueSource)

    def test_literal_tuple_becomes_json_array_on_round_trip(self):
        source = WorkflowValueSource(kind="literal", value=("a", "b"))

        restored = WorkflowValueSource.from_dict(json.loads(json.dumps(source.to_dict())))

        self.assertEqual(restored.value, ["a", "b"])

    def test_missing_value_and_explicit_null_are_distinct(self):
        with self.assertRaises(WorkflowMappingError):
            WorkflowValueSource.from_dict({"kind": "literal"})

        self.assertIsNone(WorkflowValueSource.from_dict({"kind": "literal", "value": None}).value)

    def test_optional_binding_missing_default_and_null_default_are_distinct(self):
        missing = WorkflowInputBinding("x", WorkflowValueSource("workflow_input", path="/x"), required=False)
        null = WorkflowInputBinding("x", WorkflowValueSource("workflow_input", path="/x"), required=False, default=None)

        self.assertNotIn("default", missing.to_dict())
        self.assertIn("default", null.to_dict())

    def test_evidence_ledger_is_not_modified_by_contract_operations(self):
        ledger = Path("evidence/ledger.jsonl")
        before = ledger.read_text(encoding="utf-8") if ledger.exists() else None

        _workflow([_node("start", input_bindings=(_binding("x", "/x"),))]).execution_contract_hash()

        after = ledger.read_text(encoding="utf-8") if ledger.exists() else None
        self.assertEqual(before, after)


def _input_spec() -> WorkflowInputSpec:
    return WorkflowInputSpec(schema={"type": "object", "properties": {"case": {"type": "object"}, "x": {"type": "number"}}})


def _output_spec() -> WorkflowNodeOutputSpec:
    return WorkflowNodeOutputSpec(schema={"type": "object", "properties": {"features": {"type": "object"}}})


def _binding(target: str, path: str) -> WorkflowInputBinding:
    return WorkflowInputBinding(target=target, source=WorkflowValueSource(kind="workflow_input", path=path))


def _optional_binding(target: str, path: str, *, default) -> WorkflowInputBinding:
    return WorkflowInputBinding(
        target=target,
        source=WorkflowValueSource(kind="workflow_input", path=path),
        required=False,
        default=default,
    )


def _node_binding(target: str, node_id: str, path: str) -> WorkflowInputBinding:
    return WorkflowInputBinding(target=target, source=WorkflowValueSource(kind="node_output", node_id=node_id, path=path))


def _node(
    node_id: str,
    *,
    handler: str = "passthrough",
    input_bindings=None,
    output_spec=None,
    ui=None,
    description: str = "display description",
) -> WorkflowNodeSpec:
    return WorkflowNodeSpec(
        id=node_id,
        label=node_id,
        agent="coordinator",
        description=description,
        work="work",
        input_contract="legacy input",
        output_contract="legacy output",
        handler_kind="builtin",
        handler=handler,
        checkpoint=False,
        gate_policy={},
        ui=dict(ui or {}),
        input_bindings=input_bindings,
        output_spec=output_spec,
    )


def _workflow(nodes, *, input_spec=_input_spec()) -> WorkflowSpec:
    nodes = list(nodes)
    edges = [
        WorkflowEdgeSpec(id=f"{left.id}_to_{right.id}", from_node=left.id, to_node=right.id, type="flow", condition="next")
        for left, right in zip(nodes, nodes[1:])
    ]
    return WorkflowSpec(
        version="1.0",
        name="mapping-test",
        revision="test",
        start_node=nodes[0].id,
        terminal_nodes=[nodes[-1].id],
        nodes=nodes,
        edges=edges,
        protected_nodes=[],
        input_spec=input_spec,
    )


if __name__ == "__main__":
    unittest.main()
