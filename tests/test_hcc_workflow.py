from __future__ import annotations

import json
import tempfile
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from reasoning_agent_template.config import AgentConfig
from reasoning_agent_template.hcc_contracts import HCC_FEATURE_NAMES, HccDomainError, REPORT_DISCLAIMER, SYNTHETIC_DATA_NOTICE
from reasoning_agent_template.hcc_ml_tools import (
    HCC_PREDICTION_TOOL_NAME,
    HCC_SHAP_TOOL_NAME,
    create_hcc_prediction_tool,
    create_hcc_shap_explanation_tool,
)
from reasoning_agent_template.hcc_tools import HCC_FEATURE_COMPLETENESS_TOOL_NAME
from reasoning_agent_template.runtime import RuntimeTool
from reasoning_agent_template.workflow import TemplateCoordinator
from reasoning_agent_template.workflow_spec import WorkflowSpec

import sys

ROOT = Path(__file__).resolve().parents[1]
HCC_PLUGIN_DIR = ROOT / "plugins" / "hcc"
sys.path.insert(0, str(HCC_PLUGIN_DIR))

from hcc_workflow import (  # noqa: E402
    HCC_FEATURE_COMPLETENESS_NODE_ID,
    HCC_FINAL_RESULT_NODE_ID,
    HCC_PREDICTION_NODE_ID,
    HCC_SHAP_NODE_ID,
    HCC_STRUCTURED_RESULT_TOOL_NAME,
    HCC_WORKFLOW_NAME,
    build_hcc_pathological_grade_workflow,
    create_hcc_checkpoint_safe_feature_completeness_tool,
    create_hcc_structured_case_result_tool,
    hcc_build_structured_case_result,
    hcc_structured_case_result_input_schema,
)


T0 = "2026-01-01T00:00:00Z"
ARTIFACT_ID = "hcc_pathological_grade_rf|synthetic-v1|abc123"
INPUT_HASH = "0" * 64


class HccWorkflowTests(unittest.TestCase):
    def test_workflow_builder_returns_workflow_spec(self):
        spec = build_hcc_pathological_grade_workflow()

        self.assertIsInstance(spec, WorkflowSpec)
        self.assertEqual(spec.name, HCC_WORKFLOW_NAME)
        self.assertEqual(spec.validate().errors, [])

    def test_workflow_node_order_and_tool_bindings_are_exact(self):
        spec = build_hcc_pathological_grade_workflow()

        self.assertEqual(
            [node.id for node in spec.nodes],
            [
                HCC_FEATURE_COMPLETENESS_NODE_ID,
                HCC_PREDICTION_NODE_ID,
                HCC_SHAP_NODE_ID,
                HCC_FINAL_RESULT_NODE_ID,
            ],
        )
        self.assertEqual(
            [node.handler for node in spec.nodes],
            [
                HCC_FEATURE_COMPLETENESS_TOOL_NAME,
                HCC_PREDICTION_TOOL_NAME,
                HCC_SHAP_TOOL_NAME,
                HCC_STRUCTURED_RESULT_TOOL_NAME,
            ],
        )
        self.assertTrue(all(node.handler_kind == "plugin_tool" for node in spec.nodes))
        self.assertTrue(all(node.checkpoint for node in spec.nodes))

    def test_all_nodes_use_declared_mapping(self):
        spec = build_hcc_pathological_grade_workflow()

        self.assertTrue(all(node.input_bindings is not None for node in spec.nodes))
        self.assertEqual([node.mapping_mode for node in spec.nodes], ["declared"] * 4)

    def test_workflow_input_schema_is_exact_complete_hcc_features(self):
        schema = build_hcc_pathological_grade_workflow().input_spec.schema

        self.assertEqual(schema["type"], "object")
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(schema["required"], ["features"])
        features = schema["properties"]["features"]
        self.assertFalse(features["additionalProperties"])
        self.assertEqual(features["required"], HCC_FEATURE_NAMES)
        self.assertEqual(set(features["properties"]), set(HCC_FEATURE_NAMES))
        self.assertEqual(
            features["properties"]["portal_vein_invasion"],
            {"anyOf": [{"type": "boolean"}, {"type": "integer", "enum": [0, 1]}]},
        )

    def test_feature_bindings_are_from_workflow_input_features(self):
        spec = build_hcc_pathological_grade_workflow()
        by_id = spec.node_map()

        for node_id in (HCC_FEATURE_COMPLETENESS_NODE_ID, HCC_PREDICTION_NODE_ID, HCC_SHAP_NODE_ID):
            binding = next(item for item in by_id[node_id].input_bindings if item.target == "features")
            self.assertEqual(binding.source.kind, "workflow_input")
            self.assertEqual(binding.source.path, "/features")

    def test_prediction_and_shap_feed_final_result_through_node_outputs(self):
        spec = build_hcc_pathological_grade_workflow()
        bindings = {item.target: item for item in spec.node_map()[HCC_FINAL_RESULT_NODE_ID].input_bindings}

        self.assertEqual(bindings["prediction"].source.kind, "node_output")
        self.assertEqual(bindings["prediction"].source.node_id, HCC_PREDICTION_NODE_ID)
        self.assertEqual(bindings["prediction"].source.path, "")
        self.assertEqual(bindings["shap"].source.node_id, HCC_SHAP_NODE_ID)
        self.assertEqual(bindings["feature_completeness"].source.node_id, HCC_FEATURE_COMPLETENESS_NODE_ID)

    def test_output_specs_use_reference_storage_for_resume_dependencies(self):
        spec = build_hcc_pathological_grade_workflow()
        specs = {node.id: node.output_spec for node in spec.nodes}

        self.assertEqual(specs[HCC_FEATURE_COMPLETENESS_NODE_ID].sensitivity, "internal")
        self.assertEqual(specs[HCC_FEATURE_COMPLETENESS_NODE_ID].persist, "reference")
        for node_id in (HCC_PREDICTION_NODE_ID, HCC_SHAP_NODE_ID, HCC_FINAL_RESULT_NODE_ID):
            self.assertEqual(specs[node_id].sensitivity, "sensitive")
            self.assertEqual(specs[node_id].persist, "reference")
            self.assertFalse(specs[node_id].expose_in_trace)

    def test_prediction_pending_approval_stops_before_prediction_action(self):
        with hcc_workflow_workspace() as ctx:
            result = ctx.coordinator(approval_statuses=["pending"]).run("hcc", workflow_input={"features": complete_features()})

        self.assertEqual(ctx.calls, [HCC_FEATURE_COMPLETENESS_TOOL_NAME])
        self.assertIn(HCC_FEATURE_COMPLETENESS_NODE_ID, result.state.node_results)
        self.assertNotIn(HCC_PREDICTION_NODE_ID, result.state.node_results)
        self.assertEqual(json_records(result, "plugin_tool_execution")[-1]["status"], "interrupted")

    def test_approved_prediction_then_pending_shap(self):
        with hcc_workflow_workspace() as ctx:
            result = ctx.coordinator(approval_statuses=["approved", "pending"]).run(
                "hcc",
                workflow_input={"features": complete_features()},
            )

        self.assertEqual(ctx.calls, [HCC_FEATURE_COMPLETENESS_TOOL_NAME, HCC_PREDICTION_TOOL_NAME])
        self.assertIn(HCC_PREDICTION_NODE_ID, result.state.node_results)
        self.assertNotIn(HCC_SHAP_NODE_ID, result.state.node_results)
        self.assertEqual(json_records(result, "plugin_tool_execution")[-1]["status"], "interrupted")

    def test_approved_prediction_and_shap_run_final_result(self):
        with hcc_workflow_workspace() as ctx:
            result = ctx.coordinator(approval_statuses=["approved", "approved"]).run(
                "hcc",
                workflow_input={"features": complete_features()},
            )

        self.assertEqual(
            ctx.calls,
            [
                HCC_FEATURE_COMPLETENESS_TOOL_NAME,
                HCC_PREDICTION_TOOL_NAME,
                HCC_SHAP_TOOL_NAME,
                HCC_STRUCTURED_RESULT_TOOL_NAME,
            ],
        )
        final = result.state.get_node_result(HCC_FINAL_RESULT_NODE_ID).output
        self.assertEqual(final["result_status"], "complete")
        self.assertEqual(final["pathological_grade_prediction"]["provenance"]["artifact_id"], ARTIFACT_ID)
        self.assertEqual(final["shap_explanation"]["provenance"]["input_hash"], INPUT_HASH)

    def test_execution_contract_hash_is_stable_and_ignores_ui_text(self):
        first = build_hcc_pathological_grade_workflow()
        second = build_hcc_pathological_grade_workflow()
        changed_ui = replace(
            first.nodes[0],
            label="Changed label",
            description="Changed visible description.",
            work="Changed work text.",
            ui={"hint": "changed"},
        )
        changed = replace(first, nodes=[changed_ui, *first.nodes[1:]])

        self.assertEqual(first.execution_contract_hash(), second.execution_contract_hash())
        self.assertEqual(first.execution_contract_hash(), changed.execution_contract_hash())
        self.assertEqual(first.to_dict(), second.to_dict())

    def test_action_results_and_stage_events_do_not_include_raw_features(self):
        secret_features = complete_features()
        secret_features["afp_ng_ml"] = 4321.25
        with hcc_workflow_workspace() as ctx:
            result = ctx.coordinator(approval_statuses=["approved", "approved"]).run(
                "hcc",
                workflow_input={"features": secret_features},
            )

        audit = json.dumps(result.state.action_results, ensure_ascii=False)
        events = json.dumps(result.state.stage_events, ensure_ascii=False)
        self.assertNotIn("4321.25", audit)
        self.assertNotIn("4321.25", events)
        final_records = [
            record
            for record in json_records(result, "plugin_tool_execution")
            if record["node_id"] == HCC_FINAL_RESULT_NODE_ID and record["status"] == "completed"
        ]
        self.assertNotIn("4321.25", json.dumps(final_records[-1]["result"], ensure_ascii=False))

    def test_structured_result_tool_runtime_configuration(self):
        tool = create_hcc_structured_case_result_tool()

        self.assertEqual(tool.name, HCC_STRUCTURED_RESULT_TOOL_NAME)
        self.assertEqual(tool.risk_level, "low")
        self.assertIsNone(tool.approval_action)
        self.assertIsNone(tool.target_path_argument)
        self.assertIsNone(tool.approved_by)
        self.assertEqual(tool.input_schema, hcc_structured_case_result_input_schema())

    def test_structured_result_tool_rejects_unknown_input(self):
        payload = summary_payload()
        payload["diagnosis"] = "not allowed"

        with self.assertRaises(HccDomainError) as raised:
            hcc_build_structured_case_result(payload)

        self.assertEqual(raised.exception.code, "hcc_structured_result_payload_invalid")

    def test_structured_result_tool_rejects_incomplete_features(self):
        payload = summary_payload()
        payload["feature_completeness"]["complete"] = False
        payload["feature_completeness"]["missing_features"] = ["afp_ng_ml"]

        with self.assertRaises(HccDomainError) as raised:
            hcc_build_structured_case_result(payload)

        self.assertEqual(raised.exception.code, "hcc_structured_result_incomplete")

    def test_structured_result_tool_rejects_prediction_shap_identity_mismatch(self):
        payload = summary_payload()
        payload["shap"]["provenance"]["input_hash"] = "1" * 64

        with self.assertRaises(HccDomainError) as raised:
            hcc_build_structured_case_result(payload)

        self.assertEqual(raised.exception.code, "hcc_structured_result_provenance_mismatch")

    def test_structured_result_tool_does_not_mutate_input_and_is_json_serializable(self):
        payload = summary_payload()
        before = deepcopy(payload)

        output = hcc_build_structured_case_result(payload)
        encoded = json.dumps(output, ensure_ascii=False, sort_keys=True)

        self.assertEqual(payload, before)
        self.assertEqual(json.loads(encoded), output)
        self.assertEqual(output["safety_notice"], SYNTHETIC_DATA_NOTICE)
        self.assertEqual(output["disclaimer"], REPORT_DISCLAIMER)


class hcc_workflow_workspace:
    def __init__(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.calls = []

    def __enter__(self):
        self.root = Path(self._tmp.__enter__())
        (self.root / "knowledge").mkdir()
        workflow_path = self.root / "configs" / "workflows" / "default.workflow.json"
        workflow_path.parent.mkdir(parents=True)
        workflow_path.write_text(
            json.dumps(build_hcc_pathological_grade_workflow().to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return self

    def __exit__(self, exc_type, exc, tb):
        return self._tmp.__exit__(exc_type, exc, tb)

    def coordinator(self, *, approval_statuses):
        statuses = list(approval_statuses)

        def resolver(request):
            status = statuses.pop(0)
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
            if status in {"approved", "denied"}:
                decision["decided_by"] = "unit-test"
            return decision

        config = AgentConfig.default(workspace_root=self.root)
        config.knowledge["directory"] = str(self.root / "knowledge")
        return TemplateCoordinator(
            config=config,
            workspace_root=self.root,
            tool_resolver=self.tool,
            plugin_tool_approval_resolver=resolver,
        )

    def tool(self, name):
        if name == HCC_FEATURE_COMPLETENESS_TOOL_NAME:
            tool = create_hcc_checkpoint_safe_feature_completeness_tool()
            return RuntimeTool(
                name=tool.name,
                description=tool.description,
                action=lambda payload: self._record(name, tool.action(payload)),
                input_schema=tool.input_schema,
                risk_level=tool.risk_level,
                approval_action=tool.approval_action,
            )
        if name == HCC_PREDICTION_TOOL_NAME:
            schema = create_hcc_prediction_tool(trusted_root=self.root, manifest_path=self.root / "manifest.json").input_schema
            return RuntimeTool(
                name=name,
                description="Fake deterministic HCC prediction.",
                action=lambda _payload: self._record(name, prediction_output()),
                input_schema=schema,
                risk_level="medium",
            )
        if name == HCC_SHAP_TOOL_NAME:
            schema = create_hcc_shap_explanation_tool(trusted_root=self.root, manifest_path=self.root / "manifest.json").input_schema
            return RuntimeTool(
                name=name,
                description="Fake deterministic HCC SHAP.",
                action=lambda _payload: self._record(name, shap_output()),
                input_schema=schema,
                risk_level="medium",
            )
        if name == HCC_STRUCTURED_RESULT_TOOL_NAME:
            tool = create_hcc_structured_case_result_tool()
            return RuntimeTool(
                name=tool.name,
                description=tool.description,
                action=lambda payload: self._record(name, tool.action(payload)),
                input_schema=tool.input_schema,
                risk_level=tool.risk_level,
                approval_action=tool.approval_action,
            )
        raise KeyError(name)

    def _record(self, name, output):
        self.calls.append(name)
        return output


def complete_features():
    return {
        "tumor_size_cm": 4.2,
        "afp_ng_ml": 1200.0,
        "alt_u_l": 55.0,
        "ast_u_l": 62.0,
        "bilirubin_umol_l": 18.0,
        "albumin_g_l": 38.0,
        "platelet_10e9_l": 145.0,
        "portal_vein_invasion": 1,
        "radiomics_entropy": 4.8,
        "radiomics_glcm_contrast": 92.0,
    }


def provenance(tool_kind, tool_name):
    return {
        "source_type": "deterministic_tool",
        "deterministic": True,
        "tool_kind": tool_kind,
        "tool_name": tool_name,
        "tool_version": "0.1.0",
        "model_name": "hcc_pathological_grade_rf",
        "model_version": "synthetic-v1",
        "generated_at": T0,
        "input_hash": INPUT_HASH,
        "artifact_id": ARTIFACT_ID,
    }


def prediction_output():
    return {
        "label": "synthetic_high_pathology_grade",
        "probability_high_grade": 0.73,
        "probability_low_or_intermediate": 0.27,
        "uncertain_probability_band": False,
        "provenance": provenance("random_forest_predictor", HCC_PREDICTION_TOOL_NAME),
        "features_used": list(HCC_FEATURE_NAMES),
        "safety_notice": SYNTHETIC_DATA_NOTICE,
        "disclaimer": REPORT_DISCLAIMER,
    }


def shap_output():
    return {
        "method": "shap.TreeExplainer",
        "target_class": "synthetic_high_pathology_grade",
        "top_n": 1,
        "base_value": 0.5,
        "top_features": [
            {
                "feature": "tumor_size_cm",
                "value": 4.2,
                "shap_value": 0.12,
                "abs_shap_value": 0.12,
                "direction": "pushes_toward_high_grade",
                "trust_level": "statistical_association_only",
                "consistency_note": "Deterministic fake SHAP value for workflow orchestration tests.",
                "provenance": None,
            }
        ],
        "provenance": provenance("shap_explainer", HCC_SHAP_TOOL_NAME),
        "causal_candidate_features": [],
        "high_trust_features": [],
        "statistical_only_features": ["tumor_size_cm"],
        "consistency_summary": "Prediction and SHAP fake outputs share input and artifact identity.",
        "caveat": "For orchestration tests only; not medical evidence.",
        "safety_notice": SYNTHETIC_DATA_NOTICE,
        "disclaimer": REPORT_DISCLAIMER,
    }


def summary_payload():
    return {
        "feature_completeness": {
            "complete": True,
            "missing_features": [],
            "received_features": list(HCC_FEATURE_NAMES),
            "required_features": list(HCC_FEATURE_NAMES),
            "safety_notice": SYNTHETIC_DATA_NOTICE,
            "updated_at": T0,
            "use_notice": "For research and auxiliary software analysis only; not for clinical decision-making.",
        },
        "prediction": prediction_output(),
        "shap": shap_output(),
    }


def json_records(result, kind):
    records = []
    for item in result.state.action_results:
        try:
            parsed = json.loads(item)
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(parsed, dict) and parsed.get("kind") == kind:
            records.append(parsed)
    return records


if __name__ == "__main__":
    unittest.main()
