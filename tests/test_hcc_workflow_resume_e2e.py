from __future__ import annotations

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from reasoning_agent_template.config import AgentConfig
from reasoning_agent_template.hcc_ml_tools import (
    HCC_PREDICTION_TOOL_NAME,
    HCC_SHAP_TOOL_NAME,
    create_hcc_prediction_tool,
    create_hcc_shap_explanation_tool,
)
from reasoning_agent_template.hcc_tools import HCC_FEATURE_COMPLETENESS_TOOL_NAME
from reasoning_agent_template.runtime import RuntimeTool
from reasoning_agent_template.workflow import TemplateCoordinator
from reasoning_agent_template.workflow_checkpoints import WORKFLOW_CHECKPOINT_VERSION, WorkflowCheckpointStore
from reasoning_agent_template.workflow_resume import WorkflowResumeRequest
from reasoning_agent_template.workflow_resume_execution import (
    WORKFLOW_RESUME_REVISION_CONFLICT,
    WorkflowResumeExecutionError,
    resume_workflow_from_checkpoint,
)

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
    build_hcc_pathological_grade_workflow,
    create_hcc_checkpoint_safe_feature_completeness_tool,
    create_hcc_structured_case_result_tool,
)
from tests.test_hcc_workflow import complete_features, prediction_output, shap_output  # noqa: E402


class HccWorkflowResumeE2ETests(unittest.TestCase):
    def test_two_approval_resume_chain_completes_without_replay(self):
        with hcc_resume_workspace() as ctx:
            first = ctx.run_until_prediction_pending()
            pending_a = ctx.pending_checkpoint(first)
            resume_a = ctx.resume(pending_a, claim_owner="runner-a")
            pending_b = ctx.store.load(pending_a.checkpoint_id)
            resume_b = ctx.resume(pending_b, claim_owner="runner-b")
            completed = ctx.store.load(pending_a.checkpoint_id)

        self.assertEqual(first.state.stage_trace, [HCC_FEATURE_COMPLETENESS_NODE_ID, HCC_PREDICTION_NODE_ID])
        self.assertEqual(pending_a.checkpoint_version, WORKFLOW_CHECKPOINT_VERSION)
        self.assertEqual(pending_a.status, "pending_approval")
        self.assertEqual(pending_a.pending_node_id, HCC_PREDICTION_NODE_ID)
        self.assertEqual(pending_a.pending_approval.tool_name, HCC_PREDICTION_TOOL_NAME)
        self.assertTrue(pending_a.pending_approval.payload_hash)
        self.assertEqual(ctx.calls, [
            HCC_FEATURE_COMPLETENESS_TOOL_NAME,
            HCC_PREDICTION_TOOL_NAME,
            HCC_SHAP_TOOL_NAME,
            HCC_STRUCTURED_RESULT_TOOL_NAME,
        ])
        self.assertEqual(resume_a.final_status, "pending_approval")
        self.assertTrue(resume_a.handoff_created)
        self.assertEqual(resume_a.pending_node_id, HCC_SHAP_NODE_ID)
        self.assertEqual(pending_b.checkpoint_id, pending_a.checkpoint_id)
        self.assertEqual(pending_b.status, "pending_approval")
        self.assertEqual(pending_b.pending_node_id, HCC_SHAP_NODE_ID)
        self.assertEqual(pending_b.pending_approval.tool_name, HCC_SHAP_TOOL_NAME)
        self.assertEqual(len(pending_b.approval_cycle_history), 1)
        self.assertEqual(pending_b.approval_cycle_history[0].pending_approval.node_id, HCC_PREDICTION_NODE_ID)
        self.assertEqual([record.node_id for record in pending_b.node_result_records], [
            HCC_FEATURE_COMPLETENESS_NODE_ID,
            HCC_PREDICTION_NODE_ID,
        ])
        self.assertTrue(all(record.storage_kind == "reference" for record in pending_b.node_result_records))
        self.assertEqual(resume_b.final_status, "completed")
        self.assertFalse(resume_b.outcome_uncertain)
        self.assertEqual(completed.status, "completed")
        self.assertIsNone(completed.pending_approval)
        self.assertIsNone(completed.approval_decision)
        self.assertIsNone(completed.execution_claim)
        self.assertEqual(completed.completed_node_ids, [
            HCC_FEATURE_COMPLETENESS_NODE_ID,
            HCC_PREDICTION_NODE_ID,
            HCC_SHAP_NODE_ID,
            HCC_FINAL_RESULT_NODE_ID,
        ])
        self.assertEqual([cycle.pending_approval.node_id for cycle in completed.approval_cycle_history], [
            HCC_PREDICTION_NODE_ID,
            HCC_SHAP_NODE_ID,
        ])
        self.assertEqual([record.node_id for record in completed.node_result_records], completed.completed_node_ids)
        self.assertTrue(ctx.references.reads)
        self.assertGreaterEqual(len(ctx.references.writes), 6)

    def test_prediction_denied_does_not_execute_prediction(self):
        with hcc_resume_workspace() as ctx:
            first = ctx.run_until_prediction_pending()
            pending = ctx.pending_checkpoint(first)
            result = ctx.resume(pending, status="denied", claim_owner="runner-a")
            saved = ctx.store.load(pending.checkpoint_id)

        self.assertEqual(result.final_status, "denied")
        self.assertFalse(result.action_invoked)
        self.assertEqual(ctx.calls, [HCC_FEATURE_COMPLETENESS_TOOL_NAME])
        self.assertEqual(saved.status, "denied")
        self.assertEqual(saved.approval_decision.status, "denied")

    def test_shap_denied_keeps_prediction_history_without_executing_shap(self):
        with hcc_resume_workspace() as ctx:
            first = ctx.run_until_prediction_pending()
            pending_a = ctx.pending_checkpoint(first)
            ctx.resume(pending_a, claim_owner="runner-a")
            pending_b = ctx.store.load(pending_a.checkpoint_id)
            result = ctx.resume(pending_b, status="denied", claim_owner="runner-b")
            saved = ctx.store.load(pending_a.checkpoint_id)

        self.assertEqual(result.final_status, "denied")
        self.assertEqual(ctx.calls, [HCC_FEATURE_COMPLETENESS_TOOL_NAME, HCC_PREDICTION_TOOL_NAME])
        self.assertEqual(len(saved.approval_cycle_history), 1)
        self.assertEqual(saved.approval_cycle_history[0].pending_approval.node_id, HCC_PREDICTION_NODE_ID)
        self.assertEqual(saved.pending_approval.node_id, HCC_SHAP_NODE_ID)
        self.assertEqual(saved.approval_decision.status, "denied")

    def test_stale_revision_fails_before_tool_execution(self):
        with hcc_resume_workspace() as ctx:
            first = ctx.run_until_prediction_pending()
            pending = ctx.pending_checkpoint(first)
            with self.assertRaises(WorkflowResumeExecutionError) as raised:
                ctx.resume(pending, expected_revision=pending.revision - 1, claim_owner="runner-a")

        self.assertEqual(raised.exception.code, WORKFLOW_RESUME_REVISION_CONFLICT)
        self.assertEqual(ctx.calls, [HCC_FEATURE_COMPLETENESS_TOOL_NAME])

    def test_payload_hash_mismatch_fails_before_prediction_execution(self):
        with hcc_resume_workspace() as ctx:
            first = ctx.run_until_prediction_pending()
            pending = ctx.pending_checkpoint(first)
            changed = {"features": complete_features()}
            changed["features"]["tumor_size_cm"] = 5.1
            with self.assertRaises(WorkflowResumeExecutionError):
                ctx.resume(pending, workflow_input=changed, claim_owner="runner-a")

        self.assertEqual(ctx.calls, [HCC_FEATURE_COMPLETENESS_TOOL_NAME])

    def test_missing_reference_reader_fails_closed_before_shap_execution(self):
        with hcc_resume_workspace() as ctx:
            first = ctx.run_until_prediction_pending()
            pending_a = ctx.pending_checkpoint(first)
            ctx.resume(pending_a, claim_owner="runner-a")
            pending_b = ctx.store.load(pending_a.checkpoint_id)
            with self.assertRaises(WorkflowResumeExecutionError) as raised:
                ctx.resume(pending_b, reader=None, claim_owner="runner-b")

        self.assertEqual(raised.exception.code, "workflow_resume_reference_reader_required")
        self.assertEqual(ctx.calls, [HCC_FEATURE_COMPLETENESS_TOOL_NAME, HCC_PREDICTION_TOOL_NAME])

    def test_missing_reference_writer_during_handoff_reports_uncertain_after_prediction_once(self):
        with hcc_resume_workspace() as ctx:
            first = ctx.run_until_prediction_pending()
            pending_a = ctx.pending_checkpoint(first)
            result = ctx.resume(pending_a, writer=None, claim_owner="runner-a")
            saved = ctx.store.load(pending_a.checkpoint_id)

        self.assertTrue(result.outcome_uncertain)
        self.assertEqual(result.final_status, "executing_tool")
        self.assertEqual(ctx.calls, [HCC_FEATURE_COMPLETENESS_TOOL_NAME, HCC_PREDICTION_TOOL_NAME])
        self.assertEqual(saved.status, "executing_tool")

    def test_shap_output_schema_mismatch_fails_after_shap_once_without_final(self):
        with hcc_resume_workspace(bad_shap=True) as ctx:
            first = ctx.run_until_prediction_pending()
            pending_a = ctx.pending_checkpoint(first)
            ctx.resume(pending_a, claim_owner="runner-a")
            pending_b = ctx.store.load(pending_a.checkpoint_id)
            result = ctx.resume(pending_b, claim_owner="runner-b")
            saved = ctx.store.load(pending_a.checkpoint_id)

        self.assertEqual(result.final_status, "failed")
        self.assertTrue(result.action_invoked)
        self.assertFalse(result.output_accepted)
        self.assertEqual(ctx.calls, [HCC_FEATURE_COMPLETENESS_TOOL_NAME, HCC_PREDICTION_TOOL_NAME, HCC_SHAP_TOOL_NAME])
        self.assertEqual(saved.status, "failed")

    def test_resume_execution_result_and_audit_do_not_leak_business_payloads(self):
        with hcc_resume_workspace() as ctx:
            first = ctx.run_until_prediction_pending()
            pending_a = ctx.pending_checkpoint(first)
            resume_a = ctx.resume(pending_a, claim_owner="runner-a")
            pending_b = ctx.store.load(pending_a.checkpoint_id)
            resume_b = ctx.resume(pending_b, claim_owner="runner-b")
            completed = ctx.store.load(pending_a.checkpoint_id)

        public = json.dumps([resume_a.to_dict(), resume_b.to_dict()], ensure_ascii=False, sort_keys=True)
        audit = json.dumps(completed.action_results + completed.stage_events, ensure_ascii=False, sort_keys=True)
        self.assertNotIn("tumor_size_cm", public)
        self.assertNotIn("probability_high_grade", public)
        self.assertNotIn("shap_value", public)
        self.assertNotIn("1200.0", audit)


class hcc_resume_workspace:
    def __init__(self, *, bad_shap=False):
        self._tmp = tempfile.TemporaryDirectory()
        self.calls = []
        self.bad_shap = bad_shap
        self.references = InMemoryReferences()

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
        return self

    def __exit__(self, exc_type, exc, tb):
        return self._tmp.__exit__(exc_type, exc, tb)

    def run_until_prediction_pending(self):
        return self.coordinator().run("hcc", workflow_input={"features": complete_features()})

    def pending_checkpoint(self, result):
        records = json_records(result, "plugin_tool_execution")
        interrupted = next(record for record in records if record.get("status") == "interrupted")
        return self.store.load(interrupted["checkpoint_id"])

    def resume(
        self,
        checkpoint,
        *,
        status="approved",
        expected_revision=None,
        workflow_input=None,
        reader="default",
        writer="default",
        claim_owner,
    ):
        return resume_workflow_from_checkpoint(
            WorkflowResumeRequest(
                checkpoint_id=checkpoint.checkpoint_id,
                expected_revision=checkpoint.revision if expected_revision is None else expected_revision,
                status=status,
                decided_by="reviewer" if status in {"approved", "denied"} else None,
                reason="reviewed",
            ),
            workflow_spec=build_hcc_pathological_grade_workflow(),
            checkpoint_store=self.store,
            coordinator=self.coordinator(),
            workflow_input={"features": complete_features()} if workflow_input is None else workflow_input,
            checkpoint_node_result_reference_reader=self.references.read if reader == "default" else reader,
            checkpoint_node_result_reference_writer=self.references.write if writer == "default" else writer,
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
            tool_resolver=self.tool,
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

            def action(_payload):
                output = shap_output()
                if self.bad_shap:
                    output = dict(output)
                    output.pop("method")
                return self._record(name, output)

            return RuntimeTool(
                name=name,
                description="Fake deterministic HCC SHAP.",
                action=action,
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
        return deepcopy(output)


class InMemoryReferences:
    def __init__(self):
        self.values = {}
        self.writes = []
        self.reads = []

    def write(self, output, metadata):
        reference_id = f"ref_{len(self.values) + 1}"
        self.values[reference_id] = deepcopy(output)
        self.writes.append((reference_id, dict(metadata)))
        return reference_id

    def read(self, reference_id, metadata):
        self.reads.append((reference_id, dict(metadata)))
        return deepcopy(self.values[reference_id])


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
