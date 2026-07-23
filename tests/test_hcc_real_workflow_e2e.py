from __future__ import annotations

import json
import socket
import sys
import tempfile
import unittest
import warnings
from collections import Counter
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from reasoning_agent_template.config import AgentConfig
from reasoning_agent_template.hcc_contracts import HCC_FEATURE_NAMES
from reasoning_agent_template.hcc_ml_tools import HCC_PREDICTION_TOOL_NAME, HCC_SHAP_TOOL_NAME
from reasoning_agent_template.hcc_model_artifacts import compute_sha256
from reasoning_agent_template.hcc_tools import HCC_FEATURE_COMPLETENESS_TOOL_NAME
from reasoning_agent_template.plugins import PluginLoader
from reasoning_agent_template.runtime import RuntimeTool
from reasoning_agent_template.workflow import TemplateCoordinator
from reasoning_agent_template.workflow_checkpoints import CHECKPOINT_DIRECTORY_NAME, WORKFLOW_CHECKPOINT_VERSION, WorkflowCheckpointStore
from reasoning_agent_template.workflow_resume import WorkflowResumeRequest
from reasoning_agent_template.workflow_resume_execution import resume_workflow_from_checkpoint


ROOT = Path(__file__).resolve().parents[1]
PLUGINS_ROOT = ROOT / "plugins"
HCC_PLUGIN_ROOT = PLUGINS_ROOT / "hcc"
ARTIFACT_ROOT = HCC_PLUGIN_ROOT / "artifacts" / "hcc_pathological_grade_rf"
ARTIFACT_PATH = ARTIFACT_ROOT / "hcc_pathological_grade_rf_v1.joblib"
MANIFEST_PATH = ARTIFACT_ROOT / "manifest.json"
EXPECTED_ARTIFACT_SHA256 = "327cdcee2de66608f1796df965fdf9662e94cbdd7f09b0b1398f0816c2a75db7"
EXPECTED_ARTIFACT_SIZE = 6565244

sys.path.insert(0, str(HCC_PLUGIN_ROOT))

from hcc_workflow import (  # noqa: E402
    HCC_FEATURE_COMPLETENESS_NODE_ID,
    HCC_FINAL_RESULT_NODE_ID,
    HCC_PREDICTION_NODE_ID,
    HCC_SHAP_NODE_ID,
    HCC_STRUCTURED_RESULT_TOOL_NAME,
    build_hcc_pathological_grade_workflow,
)


# Synthetic smoke-test input only. It is not a real patient record and does not
# claim to represent any clinical state.
SYNTHETIC_SMOKE_INPUT = {
    "features": {
        "tumor_size_cm": 7.31,
        "afp_ng_ml": 4321.0,
        "alt_u_l": 88.0,
        "ast_u_l": 91.0,
        "bilirubin_umol_l": 24.0,
        "albumin_g_l": 36.0,
        "platelet_10e9_l": 132.0,
        "portal_vein_invasion": 1,
        "radiomics_entropy": 5.17,
        "radiomics_glcm_contrast": 143.0,
    }
}
SENSITIVE_SENTINELS = ("7.31", "4321", "143.0", "probability_high_grade", "shap_value")
EXPECTED_NODE_ORDER = [
    HCC_FEATURE_COMPLETENESS_NODE_ID,
    HCC_PREDICTION_NODE_ID,
    HCC_SHAP_NODE_ID,
    HCC_FINAL_RESULT_NODE_ID,
]


class HccRealWorkflowE2ETests(unittest.TestCase):
    def test_real_hcc_workflow_completes_across_two_approved_resumes(self):
        before_artifact = artifact_state()
        with RealHccWorkflowWorkspace() as ctx:
            with patch.object(socket, "create_connection", side_effect=AssertionError("network access is not allowed")):
                initial = ctx.run_initial()
                pending_a = ctx.pending_checkpoint(initial)
                initial_checkpoint_text = ctx.checkpoint_json(pending_a.checkpoint_id)

                self.assertEqual(initial.state.stage_trace, [HCC_FEATURE_COMPLETENESS_NODE_ID, HCC_PREDICTION_NODE_ID])
                self.assertEqual(pending_a.checkpoint_version, WORKFLOW_CHECKPOINT_VERSION)
                self.assertEqual(pending_a.status, "pending_approval")
                self.assertEqual(pending_a.pending_node_id, HCC_PREDICTION_NODE_ID)
                self.assertEqual(pending_a.pending_approval.tool_name, HCC_PREDICTION_TOOL_NAME)
                self.assertTrue(pending_a.pending_approval.payload_hash)
                self.assertTrue(pending_a.pending_approval.schema_hash)
                self.assertTrue(pending_a.pending_approval.payload_summary)
                self.assertEqual(pending_a.completed_node_ids, [HCC_FEATURE_COMPLETENESS_NODE_ID])
                self.assertTrue(interrupted_record(initial)["resume_supported"])
                self.assertEqual(ctx.call_counts(), {HCC_FEATURE_COMPLETENESS_TOOL_NAME: 1})
                self.assertNotIn(HCC_PREDICTION_NODE_ID, ctx.references.values_by_node)
                assert_safe_public_text(self, repr(initial))
                assert_safe_public_text(self, initial_checkpoint_text)
                assert_safe_public_text(self, json.dumps(initial.state.action_results + initial.state.stage_events, sort_keys=True))

                resume_a = ctx.resume(pending_a, claim_owner="runner-a")
                pending_b = ctx.store.load(pending_a.checkpoint_id)
                checkpoint_after_a = ctx.checkpoint_json(pending_a.checkpoint_id)

                self.assertEqual(resume_a.final_status, "pending_approval")
                self.assertTrue(resume_a.handoff_created)
                self.assertTrue(resume_a.action_invoked)
                self.assertTrue(resume_a.output_accepted)
                self.assertEqual(resume_a.pending_node_id, HCC_SHAP_NODE_ID)
                self.assertEqual(resume_a.current_pending_request_id, pending_b.pending_approval.request_id)
                self.assertEqual(pending_b.checkpoint_id, pending_a.checkpoint_id)
                self.assertEqual(pending_b.status, "pending_approval")
                self.assertEqual(pending_b.pending_node_id, HCC_SHAP_NODE_ID)
                self.assertEqual(pending_b.pending_approval.tool_name, HCC_SHAP_TOOL_NAME)
                self.assertEqual(len(pending_b.approval_cycle_history), 1)
                self.assertEqual(pending_b.approval_cycle_history[0].pending_approval.node_id, HCC_PREDICTION_NODE_ID)
                self.assertEqual(pending_b.approval_cycle_history[0].execution_claim.node_id, HCC_PREDICTION_NODE_ID)
                self.assertEqual(pending_b.approval_cycle_history[0].execution_claim.status, "completed")
                self.assertEqual([record.node_id for record in pending_b.node_result_records], [
                    HCC_FEATURE_COMPLETENESS_NODE_ID,
                    HCC_PREDICTION_NODE_ID,
                ])
                self.assertTrue(all(record.storage_kind == "reference" for record in pending_b.node_result_records))
                self.assertIn(HCC_PREDICTION_NODE_ID, ctx.references.values_by_node)
                self.assertNotIn(HCC_SHAP_NODE_ID, ctx.references.values_by_node)
                self.assertEqual(ctx.call_counts(), {
                    HCC_FEATURE_COMPLETENESS_TOOL_NAME: 1,
                    HCC_PREDICTION_TOOL_NAME: 1,
                })
                assert_safe_public_text(self, repr(resume_a))
                assert_safe_public_text(self, json.dumps(resume_a.to_dict(), sort_keys=True))
                assert_safe_public_text(self, checkpoint_after_a)

                resume_b = ctx.resume(pending_b, claim_owner="runner-b")
                completed = ctx.store.load(pending_a.checkpoint_id)
                final_checkpoint_text = ctx.checkpoint_json(pending_a.checkpoint_id)
                final_output = ctx.references.values_by_node[HCC_FINAL_RESULT_NODE_ID]

        after_artifact = artifact_state()

        self.assertEqual(after_artifact, before_artifact)
        self.assertEqual(after_artifact["size"], EXPECTED_ARTIFACT_SIZE)
        self.assertEqual(after_artifact["sha256"], EXPECTED_ARTIFACT_SHA256)
        self.assertFalse(after_artifact["is_symlink"])
        self.assertEqual(set(after_artifact["tree"]), {"hcc_pathological_grade_rf_v1.joblib", "manifest.json"})
        self.assertEqual(resume_b.final_status, "completed")
        self.assertFalse(resume_b.outcome_uncertain)
        self.assertTrue(resume_b.action_invoked)
        self.assertTrue(resume_b.output_accepted)
        self.assertEqual(completed.status, "completed")
        self.assertIsNone(completed.pending_approval)
        self.assertIsNone(completed.approval_decision)
        self.assertIsNone(completed.execution_claim)
        self.assertEqual(completed.completed_node_ids, EXPECTED_NODE_ORDER)
        self.assertEqual(completed.next_node_index, len(EXPECTED_NODE_ORDER))
        self.assertEqual([cycle.pending_approval.node_id for cycle in completed.approval_cycle_history], [
            HCC_PREDICTION_NODE_ID,
            HCC_SHAP_NODE_ID,
        ])
        self.assertEqual([cycle.execution_claim.status for cycle in completed.approval_cycle_history], ["completed", "completed"])
        self.assertEqual(len({cycle.execution_claim.execution_id for cycle in completed.approval_cycle_history}), 2)
        self.assertEqual([record.node_id for record in completed.node_result_records], EXPECTED_NODE_ORDER)
        self.assertTrue(all(record.storage_kind == "reference" for record in completed.node_result_records))
        self.assertTrue(all(record.output_hash and not record.has_inline_output for record in completed.node_result_records))
        self.assertEqual(ctx.call_counts(), {
            HCC_FEATURE_COMPLETENESS_TOOL_NAME: 1,
            HCC_PREDICTION_TOOL_NAME: 1,
            HCC_SHAP_TOOL_NAME: 1,
            HCC_STRUCTURED_RESULT_TOOL_NAME: 1,
        })
        self.assertEqual(set(ctx.references.values_by_node), set(EXPECTED_NODE_ORDER))
        self.assertEqual(
            ctx.references.values_by_node[HCC_PREDICTION_NODE_ID]["provenance"]["artifact_id"],
            ctx.references.values_by_node[HCC_SHAP_NODE_ID]["provenance"]["artifact_id"],
        )
        self.assertEqual(final_output["result_type"], "hcc_pathological_grade_case_result")
        self.assertEqual(final_output["result_status"], "complete")
        self.assertEqual(final_output["pathological_grade_prediction"]["provenance"]["model_name"], "hcc_pathological_grade_rf")
        self.assertEqual(final_output["pathological_grade_prediction"]["features_used"], list(HCC_FEATURE_NAMES))
        self.assertEqual(final_output["shap_explanation"]["target_class"], "synthetic_high_pathology_grade")
        self.assertIn("synthetic", final_output["safety_notice"].lower())
        self.assertIn("not a clinical diagnosis", final_output["disclaimer"].lower())
        assert_safe_public_text(self, repr(resume_b))
        assert_safe_public_text(self, json.dumps(resume_b.to_dict(), sort_keys=True))
        assert_safe_public_text(self, final_checkpoint_text)
        assert_safe_public_text(self, json.dumps(completed.action_results + completed.stage_events, sort_keys=True))
        assert_safe_public_text(self, json.dumps([cycle.safe_to_dict() for cycle in completed.approval_cycle_history], sort_keys=True))
        self.assertTrue(ctx.references.reads)
        self.assertTrue(ctx.warning_categories)
        self.assertTrue(set(ctx.warning_categories).issubset({"InconsistentVersionWarning"}))
        self.assertGreaterEqual(ctx.warning_categories.count("InconsistentVersionWarning"), 2)


class RealHccWorkflowWorkspace:
    def __init__(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.references = InMemoryReferences()
        self.calls: list[str] = []
        self.warning_categories: list[str] = []

    def __enter__(self):
        self.root = Path(self._tmp.__enter__())
        (self.root / "knowledge").mkdir()
        workflow_path = self.root / "configs" / "workflows" / "default.workflow.json"
        workflow_path.parent.mkdir(parents=True)
        workflow_path.write_text(
            json.dumps(build_hcc_pathological_grade_workflow().to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self.store = WorkflowCheckpointStore(self.root)
        self.loader = PluginLoader(PLUGINS_ROOT, workspace_root=self.root)
        self.initial_artifact_tree = artifact_tree()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.assert_artifact_tree_unchanged()
        return self._tmp.__exit__(exc_type, exc, tb)

    def run_initial(self):
        return self.coordinator().run("hcc synthetic smoke workflow", workflow_input=deepcopy(SYNTHETIC_SMOKE_INPUT))

    def resume(self, checkpoint, *, claim_owner: str):
        return resume_workflow_from_checkpoint(
            WorkflowResumeRequest(
                checkpoint_id=checkpoint.checkpoint_id,
                expected_revision=checkpoint.revision,
                status="approved",
                decided_by="hcc-reviewer",
                reason="synthetic smoke approval",
            ),
            workflow_spec=build_hcc_pathological_grade_workflow(),
            checkpoint_store=self.store,
            coordinator=self.coordinator(),
            workflow_input=deepcopy(SYNTHETIC_SMOKE_INPUT),
            checkpoint_node_result_reference_reader=self.references.read,
            checkpoint_node_result_reference_writer=self.references.write,
            claim_owner=claim_owner,
        )

    def coordinator(self):
        config = AgentConfig.default(workspace_root=self.root)
        config.knowledge["directory"] = str(self.root / "knowledge")
        return TemplateCoordinator(
            config=config,
            workspace_root=self.root,
            workflow_checkpoint_store=self.store,
            checkpoint_node_result_reference_writer=self.references.write,
            tool_resolver=self.resolve_tool,
        )

    def resolve_tool(self, tool_name: str):
        tool = self.loader.resolve_tool(tool_name)

        def action(payload):
            self.calls.append(tool_name)
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter("always")
                output = tool.action(payload)
            categories = [item.category.__name__ for item in captured]
            unexpected = sorted(set(categories) - {"InconsistentVersionWarning"})
            if unexpected:
                raise AssertionError(f"unexpected warning categories: {unexpected}")
            self.warning_categories.extend(categories)
            return output

        return RuntimeTool(
            name=tool.name,
            description=tool.description,
            action=action,
            input_schema=tool.input_schema,
            risk_level=tool.risk_level,
            approval_action=tool.approval_action,
            target_path_argument=tool.target_path_argument,
            approved_by=tool.approved_by,
        )

    def pending_checkpoint(self, result):
        record = interrupted_record(result)
        return self.store.load(record["checkpoint_id"])

    def checkpoint_json(self, checkpoint_id: str) -> str:
        path = self.root / CHECKPOINT_DIRECTORY_NAME / f"{checkpoint_id}.json"
        return path.read_text(encoding="utf-8")

    def call_counts(self) -> dict[str, int]:
        return dict(Counter(self.calls))

    def assert_artifact_tree_unchanged(self) -> None:
        if artifact_tree() != self.initial_artifact_tree:
            raise AssertionError("HCC artifact directory changed during real workflow E2E")


class InMemoryReferences:
    def __init__(self):
        self.values: dict[str, object] = {}
        self.values_by_node: dict[str, object] = {}
        self.writes: list[tuple[str, dict]] = []
        self.reads: list[tuple[str, dict]] = []

    def write(self, output, metadata):
        metadata = dict(metadata)
        node_id = metadata["node_id"]
        reference_id = f"ref_{len(self.values) + 1}_{node_id}"
        self.values[reference_id] = deepcopy(output)
        self.values_by_node[node_id] = deepcopy(output)
        self.writes.append((reference_id, metadata))
        return reference_id

    def read(self, reference_id, metadata):
        self.reads.append((reference_id, dict(metadata)))
        return deepcopy(self.values[reference_id])


def interrupted_record(result) -> dict:
    records = []
    for item in result.state.action_results:
        try:
            parsed = json.loads(item)
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(parsed, dict) and parsed.get("kind") == "plugin_tool_execution" and parsed.get("status") == "interrupted":
            records.append(parsed)
    if len(records) != 1:
        raise AssertionError(f"expected one interrupted plugin record, got {len(records)}")
    return records[0]


def artifact_state() -> dict[str, object]:
    return {
        "size": ARTIFACT_PATH.stat().st_size,
        "sha256": compute_sha256(ARTIFACT_PATH),
        "is_symlink": ARTIFACT_PATH.is_symlink(),
        "mtime": ARTIFACT_PATH.stat().st_mtime_ns,
        "manifest_sha256": compute_sha256(MANIFEST_PATH),
        "tree": artifact_tree(),
    }


def artifact_tree() -> dict[str, tuple[int, str]]:
    return {
        path.name: (path.stat().st_size, compute_sha256(path))
        for path in ARTIFACT_ROOT.iterdir()
        if path.is_file()
    }


def assert_safe_public_text(testcase: unittest.TestCase, text: str) -> None:
    for sentinel in SENSITIVE_SENTINELS:
        testcase.assertNotIn(sentinel, text)


if __name__ == "__main__":
    unittest.main()
