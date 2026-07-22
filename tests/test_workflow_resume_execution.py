import json
import tempfile
import threading
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from reasoning_agent_template.config import AgentConfig
from reasoning_agent_template.models import create_node_result, stable_hash
from reasoning_agent_template.runtime import RuntimeTool
from reasoning_agent_template.workflow import TemplateCoordinator
from reasoning_agent_template.workflow_checkpoints import (
    WORKFLOW_CHECKPOINT_VERSION,
    PendingApprovalRecord,
    WorkflowCheckpoint,
    WorkflowCheckpointStore,
    compute_workspace_fingerprint,
    compute_workflow_spec_hash,
)
from reasoning_agent_template.workflow_node_result_checkpoints import snapshot_node_result
from reasoning_agent_template.workflow_resume import WorkflowResumeRequest
from reasoning_agent_template.workflow_resume_execution import (
    WORKFLOW_RESUME_CLAIM_OWNER_INVALID,
    WORKFLOW_RESUME_EXECUTION_IN_PROGRESS,
    WORKFLOW_RESUME_REVISION_CONFLICT,
    WORKFLOW_RESUME_TOOL_BINDING_MISMATCH,
    WorkflowResumeExecutionError,
    resume_workflow_from_checkpoint,
)
from reasoning_agent_template.workflow_spec import load_workflow_spec


ROOT = Path(__file__).resolve().parents[1]
EMPTY_OBJECT_HASH = stable_hash("{}")
T0 = "2026-01-01T00:00:00Z"


class WorkflowResumeExecutionTests(unittest.TestCase):
    def test_denied_persists_decision_without_tool_or_claim(self):
        with resume_workspace() as ctx:
            checkpoint = ctx.create_pending()
            result = resume_workflow_from_checkpoint(
                _request(checkpoint, status="denied"),
                workflow_spec=ctx.spec,
                checkpoint_store=ctx.store,
                coordinator=ctx.coordinator(),
                claim_owner="reviewer-1",
            )
            saved = ctx.store.load(checkpoint.checkpoint_id)

        self.assertEqual(result.final_status, "denied")
        self.assertFalse(result.action_invoked)
        self.assertIsNone(saved.execution_claim)
        self.assertEqual(saved.approval_decision.status, "denied")
        self.assertEqual(ctx.calls, [])

    def test_approved_claims_before_tool_and_completes(self):
        with resume_workspace() as ctx:
            checkpoint = ctx.create_pending()
            result = resume_workflow_from_checkpoint(
                _request(checkpoint),
                workflow_spec=ctx.spec,
                checkpoint_store=ctx.store,
                coordinator=ctx.coordinator(),
                claim_owner="runner-1",
            )
            saved = ctx.store.load(checkpoint.checkpoint_id)

        self.assertEqual(result.final_status, "completed")
        self.assertTrue(result.action_invoked)
        self.assertEqual(len(ctx.calls), 1)
        self.assertEqual(ctx.calls[0], {})
        self.assertEqual(saved.status, "completed")
        self.assertIsNone(saved.pending_approval)
        self.assertIsNone(saved.approval_decision)
        self.assertIsNone(saved.execution_claim)
        self.assertEqual(len(saved.approval_cycle_history), 1)
        self.assertEqual(saved.approval_cycle_history[0].execution_claim.status, "completed")
        self.assertEqual(saved.completed_node_ids, ["tool_node"])

    def test_stale_revision_does_not_execute_tool(self):
        with resume_workspace() as ctx:
            checkpoint = ctx.create_pending()
            ctx.store.save(replace(checkpoint, revision=1, status="denied", approval_decision=_decision_for(checkpoint, "denied")), expected_revision=1)
            with self.assertRaises(WorkflowResumeExecutionError) as err:
                resume_workflow_from_checkpoint(
                    _request(checkpoint),
                    workflow_spec=ctx.spec,
                    checkpoint_store=ctx.store,
                    coordinator=ctx.coordinator(),
                    claim_owner="runner-1",
                )

        self.assertEqual(err.exception.code, WORKFLOW_RESUME_REVISION_CONFLICT)
        self.assertEqual(ctx.calls, [])

    def test_concurrent_resume_executes_tool_at_most_once(self):
        with resume_workspace() as ctx:
            checkpoint = ctx.create_pending()
            barrier = threading.Barrier(2)
            outcomes = []

            def worker(owner):
                try:
                    barrier.wait()
                    result = resume_workflow_from_checkpoint(
                        _request(checkpoint),
                        workflow_spec=ctx.spec,
                        checkpoint_store=ctx.store,
                        coordinator=ctx.coordinator(),
                        claim_owner=owner,
                    )
                    outcomes.append(("ok", result.final_status))
                except Exception as exc:  # noqa: BLE001
                    outcomes.append(("error", getattr(exc, "code", exc.__class__.__name__)))

            threads = [threading.Thread(target=worker, args=(f"runner-{i}",)) for i in (1, 2)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()

        self.assertEqual(len(ctx.calls), 1)
        self.assertIn(("ok", "completed"), outcomes)
        self.assertIn(("error", WORKFLOW_RESUME_REVISION_CONFLICT), outcomes)

    def test_executing_checkpoint_rejects_second_resume(self):
        with resume_workspace() as ctx:
            checkpoint = ctx.create_pending()
            executing = ctx.store.save(
                replace(
                    checkpoint,
                    revision=1,
                    status="executing_tool",
                    approval_decision=_decision_for(checkpoint, "approved"),
                    execution_claim=_claim_for(checkpoint),
                ),
                expected_revision=1,
            )
            with self.assertRaises(WorkflowResumeExecutionError) as err:
                resume_workflow_from_checkpoint(
                    _request(executing, expected_revision=executing.revision),
                    workflow_spec=ctx.spec,
                    checkpoint_store=ctx.store,
                    coordinator=ctx.coordinator(),
                    claim_owner="runner-1",
                )

        self.assertEqual(err.exception.code, WORKFLOW_RESUME_EXECUTION_IN_PROGRESS)
        self.assertEqual(ctx.calls, [])

    def test_invalid_claim_owner_rejected(self):
        with resume_workspace() as ctx:
            checkpoint = ctx.create_pending()
            with self.assertRaises(WorkflowResumeExecutionError) as err:
                resume_workflow_from_checkpoint(
                    _request(checkpoint),
                    workflow_spec=ctx.spec,
                    checkpoint_store=ctx.store,
                    coordinator=ctx.coordinator(),
                    claim_owner="../bad",
                )

        self.assertEqual(err.exception.code, WORKFLOW_RESUME_CLAIM_OWNER_INVALID)

    def test_inline_prior_node_result_restored_and_prior_not_replayed(self):
        nodes = [
            plugin_node("first_node", "first_tool", input_bindings=[], output_spec=output_spec()),
            plugin_node("tool_node", "demo_tool", input_bindings=[node_output_binding("value", "first_node", "/value")], output_spec=output_spec()),
        ]
        with resume_workspace(nodes=nodes) as ctx:
            prior = create_node_result(
                node_id="first_node",
                output={"value": 9},
                output_schema={"type": "object"},
                persist="inline",
                created_at=T0,
            )
            checkpoint = ctx.create_pending(
                next_node_index=1,
                pending_node_id="tool_node",
                completed_node_ids=["first_node"],
                payload={"value": 9},
                records=(snapshot_node_result(prior),),
            )
            result = resume_workflow_from_checkpoint(
                _request(checkpoint),
                workflow_spec=ctx.spec,
                checkpoint_store=ctx.store,
                coordinator=ctx.coordinator(),
                claim_owner="runner-1",
            )

        self.assertEqual(result.final_status, "completed")
        self.assertEqual(ctx.calls, [{"value": 9}])

    def test_reference_prior_node_result_restored(self):
        nodes = [
            plugin_node("first_node", "first_tool", input_bindings=[], output_spec=output_spec(persist="reference")),
            plugin_node("tool_node", "demo_tool", input_bindings=[node_output_binding("value", "first_node", "/value")], output_spec=output_spec()),
        ]
        with resume_workspace(nodes=nodes) as ctx:
            prior = create_node_result(
                node_id="first_node",
                output={"value": 11},
                output_schema={"type": "object"},
                persist="reference",
                created_at=T0,
            )
            record = snapshot_node_result(prior, reference_writer=lambda _value, _metadata: "ref_prior")
            checkpoint = ctx.create_pending(
                next_node_index=1,
                pending_node_id="tool_node",
                completed_node_ids=["first_node"],
                payload={"value": 11},
                records=(record,),
            )
            result = resume_workflow_from_checkpoint(
                _request(checkpoint),
                workflow_spec=ctx.spec,
                checkpoint_store=ctx.store,
                coordinator=ctx.coordinator(),
                checkpoint_node_result_reference_reader=lambda _ref, _metadata: {"value": 11},
                checkpoint_node_result_reference_writer=lambda _value, _metadata: "ref_final",
                claim_owner="runner-1",
            )

        self.assertEqual(result.final_status, "completed")
        self.assertEqual(ctx.calls, [{"value": 11}])

    def test_payload_binding_drift_fails_without_tool_execution(self):
        with resume_workspace() as ctx:
            checkpoint = ctx.create_pending()
            ctx.tool_risk = "low"
            result = resume_workflow_from_checkpoint(
                _request(checkpoint),
                workflow_spec=ctx.spec,
                checkpoint_store=ctx.store,
                coordinator=ctx.coordinator(),
                claim_owner="runner-1",
            )
            saved = ctx.store.load(checkpoint.checkpoint_id)

        self.assertEqual(result.final_status, "failed")
        self.assertEqual(result.error_code, WORKFLOW_RESUME_TOOL_BINDING_MISMATCH)
        self.assertEqual(ctx.calls, [])
        self.assertEqual(saved.status, "failed")

    def test_output_schema_failure_records_action_invoked_and_failed(self):
        with resume_workspace(tool_output={"wrong": True}) as ctx:
            checkpoint = ctx.create_pending()
            result = resume_workflow_from_checkpoint(
                _request(checkpoint),
                workflow_spec=ctx.spec,
                checkpoint_store=ctx.store,
                coordinator=ctx.coordinator(),
                claim_owner="runner-1",
            )
            saved = ctx.store.load(checkpoint.checkpoint_id)

        self.assertEqual(result.final_status, "failed")
        self.assertTrue(result.action_invoked)
        self.assertFalse(result.output_accepted)
        self.assertEqual(saved.status, "failed")

    def test_followup_approval_handoffs_without_new_checkpoint(self):
        nodes = [
            plugin_node("tool_node", "demo_tool", input_bindings=[input_binding("value", "/value")], output_spec=output_spec()),
            plugin_node("second_node", "second_tool", input_bindings=[], output_spec=output_spec()),
        ]
        with resume_workspace(nodes=nodes) as ctx:
            checkpoint = ctx.create_pending(payload={"value": 1})
            before_paths = sorted((ctx.root / ".runtime" / "workflow_checkpoints").glob("*.json"))
            result = resume_workflow_from_checkpoint(
                _request(checkpoint),
                workflow_spec=ctx.spec,
                checkpoint_store=ctx.store,
                coordinator=ctx.coordinator(),
                workflow_input={"value": 1},
                claim_owner="runner-1",
            )
            after_paths = sorted((ctx.root / ".runtime" / "workflow_checkpoints").glob("*.json"))
            saved = ctx.store.load(checkpoint.checkpoint_id)

        self.assertEqual(result.final_status, "pending_approval")
        self.assertTrue(result.handoff_created)
        self.assertIsNone(result.error_code)
        self.assertEqual(before_paths, after_paths)
        self.assertEqual(saved.status, "pending_approval")
        self.assertEqual(saved.checkpoint_id, checkpoint.checkpoint_id)
        self.assertEqual(saved.pending_node_id, "second_node")
        self.assertEqual(saved.pending_approval.tool_name, "second_tool")
        self.assertIsNone(saved.approval_decision)
        self.assertIsNone(saved.execution_claim)
        self.assertEqual(len(saved.approval_cycle_history), 1)
        self.assertEqual(saved.approval_cycle_history[0].pending_approval.request_id, checkpoint.pending_approval.request_id)
        self.assertEqual(saved.completed_node_ids, ["tool_node"])
        self.assertEqual([record.node_id for record in saved.node_result_records], ["tool_node"])

    def test_second_resume_executes_after_handoff_without_replaying_first(self):
        nodes = [
            plugin_node("tool_node", "demo_tool", input_bindings=[input_binding("value", "/value")], output_spec=output_spec()),
            plugin_node("second_node", "second_tool", input_bindings=[], output_spec=output_spec()),
        ]
        with resume_workspace(nodes=nodes) as ctx:
            checkpoint = ctx.create_pending(payload={"value": 1})
            first = resume_workflow_from_checkpoint(
                _request(checkpoint),
                workflow_spec=ctx.spec,
                checkpoint_store=ctx.store,
                coordinator=ctx.coordinator(),
                workflow_input={"value": 1},
                claim_owner="runner-1",
            )
            handoff = ctx.store.load(checkpoint.checkpoint_id)
            second = resume_workflow_from_checkpoint(
                _request(handoff),
                workflow_spec=ctx.spec,
                checkpoint_store=ctx.store,
                coordinator=ctx.coordinator(),
                claim_owner="runner-2",
            )
            saved = ctx.store.load(checkpoint.checkpoint_id)

        self.assertEqual(first.final_status, "pending_approval")
        self.assertEqual(second.final_status, "completed")
        self.assertEqual(ctx.calls, [{"value": 1}, ("second_tool", {})])
        self.assertEqual(saved.status, "completed")
        self.assertIsNone(saved.pending_approval)
        self.assertIsNone(saved.approval_decision)
        self.assertIsNone(saved.execution_claim)
        self.assertEqual([cycle.cycle_index for cycle in saved.approval_cycle_history], [0, 1])
        self.assertEqual([cycle.pending_approval.node_id for cycle in saved.approval_cycle_history], ["tool_node", "second_node"])

    def test_three_approval_cycles_are_supported_without_replay(self):
        nodes = [
            plugin_node("tool_node", "demo_tool", input_bindings=[], output_spec=output_spec()),
            plugin_node("second_node", "second_tool", input_bindings=[], output_spec=output_spec()),
            plugin_node("third_node", "third_tool", input_bindings=[], output_spec=output_spec()),
        ]
        with resume_workspace(nodes=nodes) as ctx:
            checkpoint = ctx.create_pending()
            first = resume_workflow_from_checkpoint(
                _request(checkpoint),
                workflow_spec=ctx.spec,
                checkpoint_store=ctx.store,
                coordinator=ctx.coordinator(),
                claim_owner="runner-1",
            )
            second_pending = ctx.store.load(checkpoint.checkpoint_id)
            second = resume_workflow_from_checkpoint(
                _request(second_pending),
                workflow_spec=ctx.spec,
                checkpoint_store=ctx.store,
                coordinator=ctx.coordinator(),
                claim_owner="runner-2",
            )
            third_pending = ctx.store.load(checkpoint.checkpoint_id)
            third = resume_workflow_from_checkpoint(
                _request(third_pending),
                workflow_spec=ctx.spec,
                checkpoint_store=ctx.store,
                coordinator=ctx.coordinator(),
                claim_owner="runner-3",
            )
            saved = ctx.store.load(checkpoint.checkpoint_id)

        self.assertEqual(first.final_status, "pending_approval")
        self.assertEqual(second.final_status, "pending_approval")
        self.assertEqual(third.final_status, "completed")
        self.assertEqual(ctx.calls, [{}, ("second_tool", {}), ("third_tool", {})])
        self.assertEqual([cycle.cycle_index for cycle in saved.approval_cycle_history], [0, 1, 2])
        self.assertEqual([cycle.pending_approval.node_id for cycle in saved.approval_cycle_history], ["tool_node", "second_node", "third_node"])

    def test_denied_after_handoff_keeps_history_and_does_not_claim(self):
        nodes = [
            plugin_node("tool_node", "demo_tool", input_bindings=[], output_spec=output_spec()),
            plugin_node("second_node", "second_tool", input_bindings=[], output_spec=output_spec()),
        ]
        with resume_workspace(nodes=nodes) as ctx:
            checkpoint = ctx.create_pending()
            resume_workflow_from_checkpoint(
                _request(checkpoint),
                workflow_spec=ctx.spec,
                checkpoint_store=ctx.store,
                coordinator=ctx.coordinator(),
                claim_owner="runner-1",
            )
            pending_b = ctx.store.load(checkpoint.checkpoint_id)
            result = resume_workflow_from_checkpoint(
                _request(pending_b, status="denied"),
                workflow_spec=ctx.spec,
                checkpoint_store=ctx.store,
                coordinator=ctx.coordinator(),
                claim_owner="runner-2",
            )
            saved = ctx.store.load(checkpoint.checkpoint_id)

        self.assertEqual(result.final_status, "denied")
        self.assertEqual(ctx.calls, [{}])
        self.assertEqual(len(saved.approval_cycle_history), 1)
        self.assertEqual(saved.pending_approval.node_id, "second_node")
        self.assertEqual(saved.approval_decision.status, "denied")
        self.assertIsNone(saved.execution_claim)

    def test_action_after_finalize_save_failure_is_uncertain_and_not_retried(self):
        with resume_workspace(store_cls=FailingFinalizeStore) as ctx:
            checkpoint = ctx.create_pending()
            result = resume_workflow_from_checkpoint(
                _request(checkpoint),
                workflow_spec=ctx.spec,
                checkpoint_store=ctx.store,
                coordinator=ctx.coordinator(),
                claim_owner="runner-1",
            )
            saved = ctx.store.load(checkpoint.checkpoint_id)

        self.assertTrue(result.outcome_uncertain)
        self.assertEqual(saved.status, "executing_tool")
        self.assertEqual(len(ctx.calls), 1)

    def test_result_contains_no_payload_or_output(self):
        nodes = [
            plugin_node("tool_node", "demo_tool", input_bindings=[input_binding("value", "/value")], output_spec=output_spec())
        ]
        with resume_workspace(nodes=nodes) as ctx:
            checkpoint = ctx.create_pending(payload={"value": "SECRET"})
            result = resume_workflow_from_checkpoint(
                _request(checkpoint),
                workflow_spec=ctx.spec,
                checkpoint_store=ctx.store,
                coordinator=ctx.coordinator(),
                workflow_input={"value": "SECRET"},
                claim_owner="runner-1",
            )

        text = json.dumps(result.to_dict(), sort_keys=True)
        self.assertNotIn("SECRET", text)
        self.assertNotIn("payload", text)

    def test_evidence_ledger_is_unchanged(self):
        ledger = ROOT / "evidence" / "ledger.jsonl"
        before = ledger.read_text(encoding="utf-8") if ledger.exists() else None
        with resume_workspace() as ctx:
            checkpoint = ctx.create_pending()
            resume_workflow_from_checkpoint(
                _request(checkpoint),
                workflow_spec=ctx.spec,
                checkpoint_store=ctx.store,
                coordinator=ctx.coordinator(),
                claim_owner="runner-1",
            )
        after = ledger.read_text(encoding="utf-8") if ledger.exists() else None
        self.assertEqual(before, after)


class resume_workspace:
    def __init__(self, *, nodes=None, tool_output=None, store_cls=WorkflowCheckpointStore):
        self.nodes = nodes or [
            plugin_node("tool_node", "demo_tool", input_bindings=[], output_spec=output_spec())
        ]
        self.tool_output = tool_output if tool_output is not None else {"ok": True, "value": 1}
        self.store_cls = store_cls
        self._tmp = tempfile.TemporaryDirectory()
        self.calls = []
        self.tool_risk = "medium"

    def __enter__(self):
        self.root = Path(self._tmp.__enter__())
        (self.root / "knowledge").mkdir()
        workflow_path = self.root / "configs" / "workflows" / "default.workflow.json"
        workflow_path.parent.mkdir(parents=True)
        workflow = {
            "version": "1.0",
            "name": "resume-execution-test",
            "revision": "test",
            "start_node": self.nodes[0]["id"],
            "terminal_nodes": [self.nodes[-1]["id"]],
            "protected_nodes": [],
            "input_spec": {"schema": {"type": "object"}},
            "nodes": self.nodes,
            "edges": edges_for(self.nodes),
        }
        workflow_path.write_text(json.dumps(workflow, ensure_ascii=False, indent=2), encoding="utf-8")
        self.spec = load_workflow_spec(self.root, {})
        self.store = self.store_cls(self.root)
        return self

    def __exit__(self, exc_type, exc, tb):
        return self._tmp.__exit__(exc_type, exc, tb)

    def coordinator(self):
        config = AgentConfig.default(workspace_root=self.root)
        config.knowledge["directory"] = str(self.root / "knowledge")
        return TemplateCoordinator(
            config=config,
            workspace_root=self.root,
            workflow_checkpoint_store=self.store,
            tool_resolver=self.tool_resolver,
            plugin_tool_approval_resolver=lambda _request: (_ for _ in ()).throw(AssertionError("external resolver must not be called")),
        )

    def tool_resolver(self, name):
        risk = self.tool_risk if name == "demo_tool" else "medium"

        def action(payload):
            self.calls.append((name, deepcopy(payload)) if name != "demo_tool" else deepcopy(payload))
            return deepcopy(self.tool_output)

        return RuntimeTool(
            name=name,
            description=f"Fake {name}",
            action=action,
            input_schema={"type": "object"},
            risk_level=risk,
        )

    def create_pending(
        self,
        *,
        next_node_index=0,
        pending_node_id="tool_node",
        completed_node_ids=None,
        payload=None,
        records=(),
    ):
        payload_hash = stable_hash(json.dumps({} if payload is None else payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
        checkpoint = WorkflowCheckpoint(
            checkpoint_version=WORKFLOW_CHECKPOINT_VERSION,
            checkpoint_id="chk_resume_exec",
            workflow_run_id="workflow_run_resume_exec",
            workspace_fingerprint=compute_workspace_fingerprint(self.root),
            workflow_spec_hash=compute_workflow_spec_hash(self.spec.to_dict()),
            revision=0,
            status="pending_approval",
            created_at=T0,
            updated_at=T0,
            next_node_index=next_node_index,
            pending_node_id=pending_node_id,
            completed_node_ids=list(completed_node_ids or []),
            failed_node_id=None,
            action_results=["prior audit"],
            verification_notes=["prior note"],
            stage_events=[],
            pending_approval=PendingApprovalRecord(
                request_id="request_resume_exec",
                workflow_run_id="workflow_run_resume_exec",
                node_id=pending_node_id,
                tool_name="demo_tool",
                risk_level="medium",
                approval_action="execute_runtime_tool",
                payload_hash=EMPTY_OBJECT_HASH if payload is None else payload_hash,
                schema_hash=stable_hash('{"type":"object"}'),
                created_at=T0,
                status="pending",
                payload_summary={"type": "object", "key_count": 0, "top_level_keys": []},
            ),
            approval_decision=None,
            execution_claim=None,
            last_error_code=None,
            last_error_message=None,
            node_result_records=tuple(records),
        )
        return self.store.create(checkpoint)


class FailingFinalizeStore(WorkflowCheckpointStore):
    def save(self, checkpoint, *, expected_revision):
        if checkpoint.status in {"completed", "failed"}:
            raise RuntimeError("finalize blocked")
        return super().save(checkpoint, expected_revision=expected_revision)


def plugin_node(node_id, handler, *, input_bindings=None, output_spec=None):
    node = {
        "id": node_id,
        "label": node_id,
        "agent": "coordinator",
        "description": "Plugin node.",
        "work": "Run tool.",
        "input_contract": "declared",
        "output_contract": "declared",
        "handler_kind": "plugin_tool",
        "handler": handler,
    }
    if input_bindings is not None:
        node["input_bindings"] = list(input_bindings)
    if output_spec is not None:
        node["output_spec"] = output_spec
    return node


def input_binding(target, path):
    return {"target": target, "source": {"kind": "workflow_input", "path": path}}


def node_output_binding(target, node_id, path):
    return {"target": target, "source": {"kind": "node_output", "node_id": node_id, "path": path}}


def output_spec(*, persist="hash"):
    return {
        "schema": {
            "type": "object",
            "required": ["ok", "value"],
            "properties": {"ok": {"type": "boolean"}, "value": {}},
        },
        "sensitivity": "internal",
        "persist": persist,
    }


def edges_for(nodes):
    return [
        {
            "id": f"{left['id']}_to_{right['id']}",
            "from": left["id"],
            "to": right["id"],
            "type": "flow",
            "condition": "next",
        }
        for left, right in zip(nodes, nodes[1:])
    ]


def _request(checkpoint, *, status="approved", expected_revision=None):
    return WorkflowResumeRequest(
        checkpoint_id=checkpoint.checkpoint_id,
        expected_revision=checkpoint.revision if expected_revision is None else expected_revision,
        status=status,
        decided_by="reviewer" if status in {"approved", "denied"} else None,
        reason="reviewed",
    )


def _decision_for(checkpoint, status):
    pending = checkpoint.pending_approval
    from reasoning_agent_template.workflow_checkpoints import ApprovalDecisionRecord

    return ApprovalDecisionRecord(
        request_id=pending.request_id,
        checkpoint_id=checkpoint.checkpoint_id,
        checkpoint_revision=checkpoint.revision,
        workflow_run_id=pending.workflow_run_id,
        node_id=pending.node_id,
        tool_name=pending.tool_name,
        risk_level=pending.risk_level,
        approval_action=pending.approval_action,
        payload_hash=pending.payload_hash,
        schema_hash=pending.schema_hash,
        status=status,
        decided_at="2026-01-01T00:00:01Z",
        decided_by="reviewer",
        reason="reviewed",
    )


def _claim_for(checkpoint):
    from reasoning_agent_template.workflow_checkpoints import ExecutionClaim

    return ExecutionClaim(
        execution_id="exec_runner_1",
        checkpoint_id=checkpoint.checkpoint_id,
        node_id=checkpoint.pending_node_id,
        claim_revision=checkpoint.revision,
        claimed_at="2026-01-01T00:00:01Z",
        lease_expires_at="2026-01-01T00:05:01Z",
        consumed_at=None,
        result_hash=None,
        status="claimed",
    )


if __name__ == "__main__":
    unittest.main()
