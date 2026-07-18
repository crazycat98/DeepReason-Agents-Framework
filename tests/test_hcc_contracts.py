import json
import unittest

from reasoning_agent_template.hcc_contracts import (
    HCC_FEATURE_NAMES,
    FeatureCompletenessResult,
    HccCaseInput,
    HccClaim,
    HccClaimEvidenceBinding,
    HccDomainError,
    HccEvidenceItem,
    HccFeatureSet,
    HccGateResult,
    HccMemoryProposal,
    HccPredictionResult,
    HccProvenance,
    HccReport,
    HccReportSection,
    HccResearchPlan,
    HccResearchRequest,
    HccShapExplanation,
    HccShapFeatureContribution,
    HccTaskMode,
    HccWorkflowState,
)
from reasoning_agent_template.models import EvidenceItem


def rf_provenance():
    return HccProvenance(
        source_type="deterministic_tool",
        deterministic=True,
        tool_kind="random_forest_predictor",
        tool_name="hcc_random_forest_predictor",
        tool_version="1.0",
        model_name="RandomForestClassifier",
        model_version="rf-v1",
        generated_at="2026-07-18T00:00:00Z",
        input_hash="abc123",
    )


def shap_provenance():
    return HccProvenance(
        source_type="deterministic_tool",
        deterministic=True,
        tool_kind="shap_explainer",
        tool_name="hcc_shap_explainer",
        tool_version="1.0",
        model_name="shap.TreeExplainer",
        model_version="shap-v1",
        generated_at="2026-07-18T00:00:00Z",
        artifact_id="artifact-1",
    )


def complete_features():
    return HccFeatureSet(
        tumor_size_cm=3.0,
        afp_ng_ml=120.0,
        alt_u_l=50.0,
        ast_u_l=55.0,
        bilirubin_umol_l=18.0,
        albumin_g_l=41.0,
        platelet_10e9_l=180.0,
        portal_vein_invasion=0,
        radiomics_entropy=4.2,
        radiomics_glcm_contrast=80.0,
    )


def prediction():
    return HccPredictionResult(
        label="synthetic_high_pathology_grade",
        probability_high_grade=0.7,
        probability_low_or_intermediate=0.3,
        uncertain_probability_band=False,
        provenance=rf_provenance(),
    )


def shap_explanation():
    return HccShapExplanation(
        method="shap.TreeExplainer",
        target_class="synthetic_high_pathology_grade",
        top_n=1,
        base_value=0.2,
        top_features=[
            HccShapFeatureContribution(
                feature="tumor_size_cm",
                value=3.0,
                shap_value=0.12,
                abs_shap_value=0.12,
                direction="pushes_toward_high_grade",
                trust_level="high_trust_causal_candidate",
                consistency_note="Synthetic causal candidate feature.",
                provenance=shap_provenance(),
            )
        ],
        provenance=shap_provenance(),
        causal_candidate_features=["tumor_size_cm"],
        high_trust_features=["tumor_size_cm"],
    )


def generic_evidence(evidence_id="ev_case", source_type="model_prediction"):
    return EvidenceItem(
        id=evidence_id,
        source_type=source_type,
        uri="tool:hcc",
        locator="fixture",
        content_hash="abc",
        summary="fixture evidence",
        confidence=1.0,
        collected_at="2026-07-18T00:00:00Z",
        used_for=["claim-1"],
    )


class HccContractsTests(unittest.TestCase):
    def test_feature_set_accepts_partial_features(self):
        features = HccFeatureSet(tumor_size_cm=2.0, portal_vein_invasion=True)

        self.assertEqual(features.to_dict(), {"tumor_size_cm": 2.0, "portal_vein_invasion": True})
        self.assertIn("afp_ng_ml", features.missing_features())

    def test_feature_set_rejects_out_of_range_present_value(self):
        with self.assertRaises(HccDomainError) as caught:
            HccFeatureSet(tumor_size_cm=30.0)

        self.assertEqual(caught.exception.code, "feature_out_of_range")

    def test_portal_vein_invasion_rejects_non_binary_value(self):
        for value in (0.5, "1"):
            with self.subTest(value=value):
                with self.assertRaises(HccDomainError):
                    HccFeatureSet(portal_vein_invasion=value)

    def test_feature_completeness_reports_missing_without_filling(self):
        features = HccFeatureSet(tumor_size_cm=1.5)
        result = FeatureCompletenessResult.from_features(features)

        self.assertFalse(result.complete)
        self.assertIn("afp_ng_ml", result.missing_features)
        self.assertNotIn("afp_ng_ml", features.to_dict())

    def test_complete_feature_set_has_no_missing_fields(self):
        result = FeatureCompletenessResult.from_features(complete_features())

        self.assertTrue(result.complete)
        self.assertEqual(result.missing_features, [])
        self.assertEqual(result.received_features, HCC_FEATURE_NAMES)

    def test_prediction_requires_deterministic_rf_provenance(self):
        bad_provenance = HccProvenance(
            source_type="deterministic_tool",
            deterministic=False,
            tool_kind="random_forest_predictor",
            tool_name="assistant",
            tool_version="1",
            model_name="text_model",
            model_version="1",
            generated_at="2026-07-18T00:00:00Z",
            input_hash="abc123",
        )

        with self.assertRaises(HccDomainError):
            HccPredictionResult(
                label="synthetic_high_pathology_grade",
                probability_high_grade=0.7,
                probability_low_or_intermediate=0.3,
                uncertain_probability_band=False,
                provenance=bad_provenance,
            )

    def test_prediction_probabilities_are_valid(self):
        with self.assertRaises(HccDomainError):
            HccPredictionResult(
                label="synthetic_high_pathology_grade",
                probability_high_grade=0.8,
                probability_low_or_intermediate=0.3,
                uncertain_probability_band=False,
                provenance=rf_provenance(),
            )

    def test_shap_requires_deterministic_shap_provenance(self):
        bad_provenance = HccProvenance(
            source_type="deterministic_tool",
            deterministic=False,
            tool_kind="shap_explainer",
            tool_name="assistant",
            tool_version="1",
            model_name="text_model",
            model_version="1",
            generated_at="2026-07-18T00:00:00Z",
            input_hash="abc123",
        )

        with self.assertRaises(HccDomainError):
            HccShapExplanation(
                method="shap.TreeExplainer",
                target_class="synthetic_high_pathology_grade",
                top_n=1,
                base_value=0.2,
                top_features=[
                    HccShapFeatureContribution(
                        feature="tumor_size_cm",
                        value=3.0,
                        shap_value=0.1,
                        abs_shap_value=0.1,
                        direction="pushes_toward_high_grade",
                        trust_level="high_trust_causal_candidate",
                        consistency_note="fixture",
                    )
                ],
                provenance=bad_provenance,
            )

    def test_research_mode_forbids_case_tool_outputs(self):
        with self.assertRaises(HccDomainError):
            HccWorkflowState(
                mode=HccTaskMode.RESEARCH_ANALYSIS,
                research_request=HccResearchRequest(query="What is HCC grading?"),
                prediction=prediction(),
            )

    def test_case_mode_does_not_require_research_plan(self):
        state = HccWorkflowState(
            mode=HccTaskMode.CASE_ANALYSIS,
            case_input=HccCaseInput(features=HccFeatureSet(tumor_size_cm=2.0)),
        )

        self.assertIsNone(state.research_plan)

    def test_hybrid_state_keeps_case_and_research_sources_separate(self):
        state = HccWorkflowState(
            mode=HccTaskMode.HYBRID_ANALYSIS,
            case_input=HccCaseInput(features=complete_features()),
            research_request=HccResearchRequest(query="Find evidence for HCC imaging features."),
            evidence_items=[
                HccEvidenceItem(generic_evidence("ev_case", "model_prediction"), source_branch="case", claim_type="model_output"),
                HccEvidenceItem(generic_evidence("ev_research", "knowledge_base"), source_branch="research", claim_type="medical_background"),
            ],
        )

        self.assertEqual({item.source_branch for item in state.evidence_items}, {"case", "research"})
        self.assertIsInstance(state.evidence_items[0].to_ledger_evidence_item(), EvidenceItem)

    def test_gate_failure_prevents_ready_report(self):
        gate = HccGateResult(gate_id="gate-1", status="deny", risk_level="high", reasons=["missing evidence"])

        with self.assertRaises(HccDomainError):
            HccReport(
                report_id="report-1",
                status="ready",
                sections=[HccReportSection(title="Summary", content="Blocked.")],
                gate_result=gate,
            )

        blocked = HccReport(
            report_id="report-2",
            status="blocked",
            sections=[HccReportSection(title="Summary", content="Blocked.")],
            gate_result=gate,
        )
        self.assertEqual(blocked.status, "blocked")

    def test_memory_proposal_never_direct_writes(self):
        proposal = HccMemoryProposal(
            proposal_id="mem-1",
            mode=HccTaskMode.CASE_ANALYSIS,
        )

        self.assertFalse(proposal.direct_write)
        self.assertEqual(proposal.status, "pending_approval")

    def test_provenance_rejects_llm_impersonating_rf(self):
        provenance = HccProvenance(
            source_type="retrieval_source",
            deterministic=True,
            tool_kind="random_forest_predictor",
            tool_name="hcc_random_forest_predictor",
            tool_version="1.0",
            model_name="RandomForestClassifier",
            model_version="rf-v1",
            generated_at="2026-07-18T00:00:00Z",
            input_hash="abc123",
        )

        with self.assertRaises(HccDomainError):
            HccPredictionResult(
                label="synthetic_high_pathology_grade",
                probability_high_grade=0.7,
                probability_low_or_intermediate=0.3,
                uncertain_probability_band=False,
                provenance=provenance,
            )

    def test_provenance_rejects_tool_name_substring_spoofing(self):
        spoofed = HccProvenance(
            source_type="deterministic_tool",
            deterministic=True,
            tool_kind="feature_validator",
            tool_name="fake_random_forest_shap_tool",
            tool_version="1.0",
            model_name="RandomForest SHAP",
            model_version="rf-v1",
            generated_at="2026-07-18T00:00:00Z",
            input_hash="abc123",
        )

        with self.assertRaises(HccDomainError):
            HccPredictionResult(
                label="synthetic_high_pathology_grade",
                probability_high_grade=0.7,
                probability_low_or_intermediate=0.3,
                uncertain_probability_band=False,
                provenance=spoofed,
            )

    def test_provenance_requires_strict_boolean_deterministic(self):
        data = rf_provenance().to_dict()
        data["deterministic"] = "true"

        with self.assertRaises(HccDomainError):
            HccProvenance.from_dict(data)

    def test_provenance_requires_input_hash_or_artifact_id(self):
        with self.assertRaises(HccDomainError):
            HccProvenance(
                source_type="deterministic_tool",
                deterministic=True,
                tool_kind="random_forest_predictor",
                tool_name="hcc_random_forest_predictor",
                tool_version="1.0",
                model_name="RandomForestClassifier",
                model_version="rf-v1",
                generated_at="2026-07-18T00:00:00Z",
            )

    def test_provenance_rejects_unknown_source_type(self):
        with self.assertRaises(HccDomainError):
            HccProvenance(
                source_type="llm",
                deterministic=True,
                tool_kind="random_forest_predictor",
                tool_name="hcc_random_forest_predictor",
                tool_version="1.0",
                model_name="RandomForestClassifier",
                model_version="rf-v1",
                generated_at="2026-07-18T00:00:00Z",
                input_hash="abc123",
            )

    def test_feature_values_reject_nan_and_infinity(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(HccDomainError):
                    HccFeatureSet(tumor_size_cm=value)

    def test_probabilities_reject_nan_and_infinity(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(HccDomainError):
                    HccPredictionResult(
                        label="synthetic_high_pathology_grade",
                        probability_high_grade=value,
                        probability_low_or_intermediate=0.3,
                        uncertain_probability_band=False,
                        provenance=rf_provenance(),
                    )

    def test_shap_values_reject_nan_and_infinity(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaises(HccDomainError):
                    HccShapFeatureContribution(
                        feature="tumor_size_cm",
                        value=value,
                        shap_value=0.1,
                        abs_shap_value=0.1,
                        direction="pushes_toward_high_grade",
                        trust_level="high_trust_causal_candidate",
                        consistency_note="fixture",
                    )
                with self.assertRaises(HccDomainError):
                    HccShapExplanation(
                        method="shap.TreeExplainer",
                        target_class="synthetic_high_pathology_grade",
                        top_n=1,
                        base_value=value,
                        top_features=[],
                        provenance=shap_provenance(),
                    )

    def test_numeric_fields_reject_bool(self):
        cases = [
            lambda: HccFeatureSet(tumor_size_cm=True),
            lambda: HccPredictionResult(
                label="synthetic_high_pathology_grade",
                probability_high_grade=True,
                probability_low_or_intermediate=0.0,
                uncertain_probability_band=False,
                provenance=rf_provenance(),
            ),
            lambda: HccShapExplanation(
                method="shap.TreeExplainer",
                target_class="synthetic_high_pathology_grade",
                top_n=True,
                base_value=0.0,
                top_features=[],
                provenance=shap_provenance(),
            ),
            lambda: HccClaim(
                claim_id="claim-1",
                text="fixture",
                claim_type="medical_background",
                source_branch="research",
                min_evidence=True,
            ),
        ]
        for factory in cases:
            with self.subTest(factory=factory):
                with self.assertRaises(HccDomainError):
                    factory()

    def test_case_mode_requires_case_input(self):
        with self.assertRaises(HccDomainError):
            HccWorkflowState(mode=HccTaskMode.CASE_ANALYSIS)

    def test_research_mode_rejects_case_input(self):
        with self.assertRaises(HccDomainError):
            HccWorkflowState(
                mode=HccTaskMode.RESEARCH_ANALYSIS,
                research_request=HccResearchRequest(query="HCC evidence"),
                case_input=HccCaseInput(features=complete_features()),
            )

    def test_hybrid_mode_requires_case_and_research_inputs(self):
        with self.assertRaises(HccDomainError):
            HccWorkflowState(
                mode=HccTaskMode.HYBRID_ANALYSIS,
                case_input=HccCaseInput(features=complete_features()),
            )
        with self.assertRaises(HccDomainError):
            HccWorkflowState(
                mode=HccTaskMode.HYBRID_ANALYSIS,
                research_request=HccResearchRequest(query="HCC evidence"),
            )

    def test_research_mode_nested_payload_cannot_bypass_case_tool_restriction(self):
        payload = {
            "mode": "research_analysis",
            "research_request": HccResearchRequest(query="HCC evidence").to_dict(),
            "prediction": prediction().to_dict(),
        }

        with self.assertRaises(HccDomainError):
            HccWorkflowState.from_dict(payload)

    def test_hybrid_evidence_requires_valid_branch(self):
        with self.assertRaises(HccDomainError):
            HccEvidenceItem(
                generic_evidence("ev_bad", "knowledge_base"),
                source_branch="background",
                claim_type="medical_background",
            )

    def test_evidence_conversion_preserves_hcc_context(self):
        item = HccEvidenceItem(
            generic_evidence("ev_case", "model_prediction"),
            source_branch="case",
            claim_type="model_output",
            support_status="supported",
            metadata={"provenance": rf_provenance().to_dict()},
        )

        converted = item.to_evidence_conversion()

        self.assertIsInstance(converted.evidence, EvidenceItem)
        self.assertEqual(converted.hcc_context["source_branch"], "case")
        self.assertEqual(converted.hcc_context["claim_type"], "model_output")
        self.assertEqual(converted.hcc_context["metadata"]["provenance"]["tool_kind"], "random_forest_predictor")

    def test_gate_conversion_does_not_put_claim_ids_in_required_evidence(self):
        gate = HccGateResult(
            gate_id="gate-1",
            status="limited",
            risk_level="high",
            permitted_claim_ids=["claim-1"],
            denied_claim_ids=["claim-2"],
            evidence_gaps=["missing verified guideline evidence"],
        )

        decision = gate.to_gate_decision()

        self.assertEqual(decision.status, "interrupt")
        self.assertEqual(decision.required_evidence, ["missing verified guideline evidence"])
        self.assertNotIn("claim-1", decision.required_evidence)
        self.assertNotIn("claim-2", decision.required_evidence)

    def test_permitted_and_denied_claims_cannot_overlap(self):
        with self.assertRaises(HccDomainError):
            HccGateResult(
                gate_id="gate-1",
                status="deny",
                risk_level="high",
                permitted_claim_ids=["claim-1"],
                denied_claim_ids=["claim-1"],
            )

    def test_unknown_fields_are_rejected(self):
        cases = [
            (HccProvenance.from_dict, {**rf_provenance().to_dict(), "extra": True}),
            (HccFeatureSet.from_dict, {"tumor_size_cm": 2.0, "extra": True}),
            (HccCaseInput.from_dict, {**HccCaseInput(features=complete_features()).to_dict(), "extra": True}),
            (HccPredictionResult.from_dict, {**prediction().to_dict(), "extra": True}),
            (HccShapExplanation.from_dict, {**shap_explanation().to_dict(), "extra": True}),
            (HccResearchRequest.from_dict, {**HccResearchRequest(query="HCC evidence").to_dict(), "extra": True}),
            (HccGateResult.from_dict, {**HccGateResult(gate_id="gate-1", status="allow", risk_level="high").to_dict(), "extra": True}),
            (HccMemoryProposal.from_dict, {**HccMemoryProposal(proposal_id="mem-1", mode=HccTaskMode.CASE_ANALYSIS).to_dict(), "extra": True}),
            (
                HccReport.from_dict,
                {
                    **HccReport(
                        report_id="report-1",
                        status="ready",
                        sections=[HccReportSection(title="Summary", content="Ready.")],
                        gate_result=HccGateResult(gate_id="gate-1", status="allow", risk_level="high"),
                    ).to_dict(),
                    "extra": True,
                },
            ),
            (
                HccWorkflowState.from_dict,
                {
                    **HccWorkflowState(
                        mode=HccTaskMode.CASE_ANALYSIS,
                        case_input=HccCaseInput(features=complete_features()),
                    ).to_dict(),
                    "extra": True,
                },
            ),
        ]
        for factory, payload in cases:
            with self.subTest(factory=factory):
                with self.assertRaises(HccDomainError):
                    factory(payload)

    def test_memory_from_dict_rejects_direct_write_true(self):
        payload = HccMemoryProposal(proposal_id="mem-1", mode=HccTaskMode.CASE_ANALYSIS).to_dict()
        payload["direct_write"] = True

        with self.assertRaises(HccDomainError):
            HccMemoryProposal.from_dict(payload)

    def test_memory_from_dict_rejects_requires_approval_false(self):
        payload = HccMemoryProposal(proposal_id="mem-1", mode=HccTaskMode.CASE_ANALYSIS).to_dict()
        payload["requires_approval"] = False

        with self.assertRaises(HccDomainError):
            HccMemoryProposal.from_dict(payload)

    def test_nested_round_trip_restores_dataclass_types(self):
        state = HccWorkflowState(
            mode=HccTaskMode.HYBRID_ANALYSIS,
            case_input=HccCaseInput(features=complete_features()),
            prediction=prediction(),
            shap=shap_explanation(),
            research_request=HccResearchRequest(query="HCC evidence"),
            research_plan=HccResearchPlan(
                plan_id="plan-1",
                objective="Find support",
                retrieval_queries=["HCC pathology grade imaging features"],
            ),
            evidence_items=[
                HccEvidenceItem(generic_evidence("ev_case", "model_prediction"), source_branch="case", claim_type="model_output")
            ],
            gate_result=HccGateResult(gate_id="gate-1", status="allow", risk_level="high"),
            report=HccReport(
                report_id="report-1",
                status="ready",
                sections=[HccReportSection(title="Summary", content="Ready.")],
                gate_result=HccGateResult(gate_id="gate-1", status="allow", risk_level="high"),
            ),
            memory_proposals=[HccMemoryProposal(proposal_id="mem-1", mode=HccTaskMode.HYBRID_ANALYSIS)],
        )

        restored = HccWorkflowState.from_json(state.to_json())

        self.assertIsInstance(restored.case_input, HccCaseInput)
        self.assertIsInstance(restored.case_input.features, HccFeatureSet)
        self.assertIsInstance(restored.prediction, HccPredictionResult)
        self.assertIsInstance(restored.prediction.provenance, HccProvenance)
        self.assertIsInstance(restored.shap, HccShapExplanation)
        self.assertIsInstance(restored.shap.top_features[0], HccShapFeatureContribution)
        self.assertIsInstance(restored.research_request, HccResearchRequest)
        self.assertIsInstance(restored.research_plan, HccResearchPlan)
        self.assertIsInstance(restored.evidence_items[0], HccEvidenceItem)
        self.assertIsInstance(restored.gate_result, HccGateResult)
        self.assertIsInstance(restored.report, HccReport)
        self.assertIsInstance(restored.memory_proposals[0], HccMemoryProposal)

    def test_contracts_json_round_trip(self):
        gate = HccGateResult(
            gate_id="gate-1",
            status="allow",
            risk_level="high",
            permitted_claim_ids=["claim-1"],
            reasons=["allowed"],
        )
        state = HccWorkflowState(
            mode=HccTaskMode.HYBRID_ANALYSIS,
            case_input=HccCaseInput(features=complete_features(), case_id="case-1"),
            feature_completeness=FeatureCompletenessResult.from_features(complete_features()),
            prediction=prediction(),
            shap=shap_explanation(),
            research_request=HccResearchRequest(query="HCC background evidence"),
            research_plan=HccResearchPlan(
                plan_id="plan-1",
                objective="Find support",
                retrieval_queries=["HCC pathology grade imaging features"],
            ),
            evidence_items=[
                HccEvidenceItem(generic_evidence("ev_case", "model_prediction"), source_branch="case", claim_type="model_output")
            ],
            claims=[
                HccClaim(
                    claim_id="claim-1",
                    text="A deterministic prediction exists.",
                    claim_type="model_output",
                    source_branch="case",
                )
            ],
            claim_bindings=[
                HccClaimEvidenceBinding(
                    claim_id="claim-1",
                    evidence_ids=["ev_case"],
                    support_status="supported",
                    confidence=1.0,
                )
            ],
            gate_result=gate,
            report=HccReport(
                report_id="report-1",
                status="ready",
                sections=[HccReportSection(title="Summary", content="Evidence-bound summary.", evidence_ids=["ev_case"])],
                gate_result=gate,
                cited_evidence_ids=["ev_case"],
            ),
            memory_proposals=[
                HccMemoryProposal(
                    proposal_id="mem-1",
                    mode=HccTaskMode.HYBRID_ANALYSIS,
                    evidence_ids=["ev_case"],
                    gate_status="allow",
                )
            ],
        )

        payload = state.to_json()
        json.loads(payload)
        restored = HccWorkflowState.from_json(payload)

        self.assertEqual(restored.to_dict(), state.to_dict())

    def test_hcc_domain_error_to_dict(self):
        error = HccDomainError(
            "bad feature",
            code="bad_feature",
            field="tumor_size_cm",
            details={"minimum": 0.5},
        )

        self.assertEqual(
            error.to_dict(),
            {
                "code": "bad_feature",
                "message": "bad feature",
                "details": {"minimum": 0.5},
                "field": "tumor_size_cm",
            },
        )


if __name__ == "__main__":
    unittest.main()
