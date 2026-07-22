from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

from reasoning_agent_template.hcc_contracts import (
    FeatureCompletenessResult,
    HCC_FEATURE_NAMES,
    HccDomainError,
    HccPredictionResult,
    HccShapExplanation,
    REPORT_DISCLAIMER,
    SYNTHETIC_DATA_NOTICE,
)
from reasoning_agent_template.hcc_ml_tools import HCC_PREDICTION_TOOL_NAME, HCC_SHAP_TOOL_NAME
from reasoning_agent_template.hcc_tools import HCC_FEATURE_COMPLETENESS_TOOL_NAME, create_hcc_feature_completeness_tool
from reasoning_agent_template.runtime import RuntimeTool
from reasoning_agent_template.workflow_spec import (
    WorkflowEdgeSpec,
    WorkflowInputBinding,
    WorkflowInputSpec,
    WorkflowNodeOutputSpec,
    WorkflowNodeSpec,
    WorkflowSpec,
    WorkflowValueSource,
)


HCC_STRUCTURED_RESULT_TOOL_NAME = "hcc_build_structured_case_result"
HCC_WORKFLOW_NAME = "hcc_pathological_grade_workflow"
HCC_WORKFLOW_REVISION = "hcc-pathological-grade-v1"
HCC_WORKFLOW_INPUT_MAX_BYTES = 65536
HCC_WORKFLOW_OUTPUT_MAX_BYTES = 262144

HCC_FEATURE_COMPLETENESS_NODE_ID = "hcc_feature_completeness"
HCC_PREDICTION_NODE_ID = "hcc_pathological_grade_prediction"
HCC_SHAP_NODE_ID = "hcc_shap_explanation"
HCC_FINAL_RESULT_NODE_ID = "hcc_structured_case_result"

_SUMMARY_INPUT_FIELDS = {"feature_completeness", "prediction", "shap"}
_FEATURE_COMPLETENESS_FIELDS = {
    "complete",
    "missing_features",
    "received_features",
    "required_features",
    "safety_notice",
    "updated_at",
    "use_notice",
}


def build_hcc_pathological_grade_workflow() -> WorkflowSpec:
    """Build the formal HCC pathological grade workflow specification."""

    nodes = [
        _plugin_node(
            HCC_FEATURE_COMPLETENESS_NODE_ID,
            HCC_FEATURE_COMPLETENESS_TOOL_NAME,
            label="HCC feature completeness",
            description="Validate HCC feature completeness before deterministic analysis.",
            input_bindings=(_workflow_input_binding("features", "/features"),),
            output_spec=WorkflowNodeOutputSpec(
                schema=hcc_feature_completeness_output_schema(),
                sensitivity="internal",
                persist="reference",
                expose_in_trace=False,
                max_serialized_bytes=HCC_WORKFLOW_OUTPUT_MAX_BYTES,
            ),
        ),
        _plugin_node(
            HCC_PREDICTION_NODE_ID,
            HCC_PREDICTION_TOOL_NAME,
            label="HCC pathological grade RF prediction",
            description="Run the approved deterministic Random Forest pathological grade tool.",
            input_bindings=(_workflow_input_binding("features", "/features"),),
            output_spec=WorkflowNodeOutputSpec(
                schema=hcc_prediction_output_schema(),
                sensitivity="sensitive",
                persist="reference",
                expose_in_trace=False,
                max_serialized_bytes=HCC_WORKFLOW_OUTPUT_MAX_BYTES,
            ),
        ),
        _plugin_node(
            HCC_SHAP_NODE_ID,
            HCC_SHAP_TOOL_NAME,
            label="HCC SHAP explanation",
            description="Run the approved deterministic SHAP explanation tool.",
            input_bindings=(
                _workflow_input_binding("features", "/features"),
                _node_output_binding("prediction", HCC_PREDICTION_NODE_ID, ""),
            ),
            output_spec=WorkflowNodeOutputSpec(
                schema=hcc_shap_output_schema(),
                sensitivity="sensitive",
                persist="reference",
                expose_in_trace=False,
                max_serialized_bytes=HCC_WORKFLOW_OUTPUT_MAX_BYTES,
            ),
        ),
        _plugin_node(
            HCC_FINAL_RESULT_NODE_ID,
            HCC_STRUCTURED_RESULT_TOOL_NAME,
            label="HCC structured case result",
            description="Combine deterministic HCC workflow outputs into one structured result.",
            input_bindings=(
                _node_output_binding("feature_completeness", HCC_FEATURE_COMPLETENESS_NODE_ID, ""),
                _node_output_binding("prediction", HCC_PREDICTION_NODE_ID, ""),
                _node_output_binding("shap", HCC_SHAP_NODE_ID, ""),
            ),
            output_spec=WorkflowNodeOutputSpec(
                schema=hcc_structured_case_result_output_schema(),
                sensitivity="sensitive",
                persist="reference",
                expose_in_trace=False,
                max_serialized_bytes=HCC_WORKFLOW_OUTPUT_MAX_BYTES,
            ),
        ),
    ]
    return WorkflowSpec(
        version="1.0",
        name=HCC_WORKFLOW_NAME,
        revision=HCC_WORKFLOW_REVISION,
        start_node=HCC_FEATURE_COMPLETENESS_NODE_ID,
        terminal_nodes=[HCC_FINAL_RESULT_NODE_ID],
        protected_nodes=[],
        nodes=nodes,
        edges=[
            _edge(HCC_FEATURE_COMPLETENESS_NODE_ID, HCC_PREDICTION_NODE_ID),
            _edge(HCC_PREDICTION_NODE_ID, HCC_SHAP_NODE_ID),
            _edge(HCC_SHAP_NODE_ID, HCC_FINAL_RESULT_NODE_ID),
        ],
        input_spec=WorkflowInputSpec(
            schema=hcc_workflow_input_schema(),
            sensitivity="sensitive",
            sensitive_paths=("/features",),
            max_serialized_bytes=HCC_WORKFLOW_INPUT_MAX_BYTES,
        ),
    )


def hcc_build_structured_case_result(payload: dict[str, Any]) -> dict[str, Any]:
    data = _require_mapping(payload, "payload")
    unknown = sorted(set(data) - _SUMMARY_INPUT_FIELDS)
    if unknown:
        raise HccDomainError(
            "unknown HCC structured result input field(s)",
            code="hcc_structured_result_payload_invalid",
            details={"unknown": unknown},
        )
    for field_name in sorted(_SUMMARY_INPUT_FIELDS):
        if field_name not in data:
            raise HccDomainError(
                f"{field_name} is required",
                code="hcc_structured_result_payload_invalid",
                field=field_name,
            )

    completeness_payload = _require_mapping(data["feature_completeness"], "feature_completeness")
    unknown_completeness = sorted(set(completeness_payload) - _FEATURE_COMPLETENESS_FIELDS)
    if unknown_completeness:
        raise HccDomainError(
            "unknown feature completeness field(s)",
            code="hcc_structured_result_payload_invalid",
            field="feature_completeness",
            details={"unknown": unknown_completeness},
        )
    completeness = FeatureCompletenessResult.from_dict(_feature_completeness_core(completeness_payload))
    if not completeness.complete:
        raise HccDomainError(
            "HCC structured result requires complete features",
            code="hcc_structured_result_incomplete",
            field="feature_completeness.complete",
        )

    prediction = HccPredictionResult.from_dict(_require_mapping(data["prediction"], "prediction"))
    shap = HccShapExplanation.from_dict(_require_mapping(data["shap"], "shap"))
    _validate_prediction_and_shap_identity(prediction, shap)

    return {
        "result_type": "hcc_pathological_grade_case_result",
        "result_status": "complete",
        "feature_completeness": deepcopy(dict(completeness_payload)),
        "pathological_grade_prediction": prediction.to_dict(),
        "shap_explanation": shap.to_dict(),
        "safety_notice": SYNTHETIC_DATA_NOTICE,
        "disclaimer": REPORT_DISCLAIMER,
    }


def create_hcc_structured_case_result_tool() -> RuntimeTool:
    return RuntimeTool(
        name=HCC_STRUCTURED_RESULT_TOOL_NAME,
        description=(
            "Combine deterministic HCC feature completeness, Random Forest prediction, and SHAP outputs "
            "into a structured research result; does not diagnose, predict, explain, load models, write files, or call networks."
        ),
        action=hcc_build_structured_case_result,
        approval_action=None,
        risk_level="low",
        input_schema=hcc_structured_case_result_input_schema(),
        target_path_argument=None,
        approved_by=None,
    )


def create_hcc_checkpoint_safe_feature_completeness_tool() -> RuntimeTool:
    base_tool = create_hcc_feature_completeness_tool()

    def action(payload: dict[str, Any]) -> dict[str, Any]:
        result = dict(base_tool.action(payload))
        result.pop("features", None)
        return result

    return RuntimeTool(
        name=base_tool.name,
        description=base_tool.description,
        action=action,
        approval_action=base_tool.approval_action,
        risk_level=base_tool.risk_level,
        input_schema=base_tool.input_schema,
        target_path_argument=base_tool.target_path_argument,
        approved_by=base_tool.approved_by,
    )


def hcc_workflow_input_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["features"],
        "properties": {
            "features": _complete_features_schema(),
        },
    }


def hcc_structured_case_result_input_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["feature_completeness", "prediction", "shap"],
        "properties": {
            "feature_completeness": hcc_feature_completeness_output_schema(),
            "prediction": hcc_prediction_output_schema(),
            "shap": hcc_shap_output_schema(),
        },
    }


def hcc_structured_case_result_output_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "result_type",
            "result_status",
            "feature_completeness",
            "pathological_grade_prediction",
            "shap_explanation",
            "safety_notice",
            "disclaimer",
        ],
        "properties": {
            "result_type": {"type": "string", "const": "hcc_pathological_grade_case_result"},
            "result_status": {"type": "string", "const": "complete"},
            "feature_completeness": hcc_feature_completeness_output_schema(),
            "pathological_grade_prediction": hcc_prediction_output_schema(),
            "shap_explanation": hcc_shap_output_schema(),
            "safety_notice": {"type": "string", "const": SYNTHETIC_DATA_NOTICE},
            "disclaimer": {"type": "string", "const": REPORT_DISCLAIMER},
        },
    }


def hcc_feature_completeness_output_schema() -> dict[str, Any]:
    feature_name_array = {"type": "array", "items": {"type": "string", "enum": list(HCC_FEATURE_NAMES)}}
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "complete",
            "missing_features",
            "received_features",
            "required_features",
            "safety_notice",
            "updated_at",
            "use_notice",
        ],
        "properties": {
            "complete": {"type": "boolean"},
            "missing_features": feature_name_array,
            "received_features": feature_name_array,
            "required_features": feature_name_array,
            "safety_notice": {"type": "string", "const": SYNTHETIC_DATA_NOTICE},
            "updated_at": {"type": "string"},
            "use_notice": {"type": "string"},
        },
    }


def hcc_prediction_output_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "label",
            "probability_high_grade",
            "probability_low_or_intermediate",
            "uncertain_probability_band",
            "provenance",
            "features_used",
            "safety_notice",
            "disclaimer",
        ],
        "properties": {
            "label": {
                "type": "string",
                "enum": ["synthetic_high_pathology_grade", "synthetic_low_or_intermediate_grade"],
            },
            "probability_high_grade": {"type": "number", "minimum": 0, "maximum": 1},
            "probability_low_or_intermediate": {"type": "number", "minimum": 0, "maximum": 1},
            "uncertain_probability_band": {"type": "boolean"},
            "provenance": _provenance_schema(tool_kind="random_forest_predictor"),
            "features_used": {"type": "array", "items": {"type": "string", "enum": list(HCC_FEATURE_NAMES)}},
            "safety_notice": {"type": "string", "const": SYNTHETIC_DATA_NOTICE},
            "disclaimer": {"type": "string", "const": REPORT_DISCLAIMER},
        },
    }


def hcc_shap_output_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "method",
            "target_class",
            "top_n",
            "base_value",
            "top_features",
            "provenance",
            "causal_candidate_features",
            "high_trust_features",
            "statistical_only_features",
            "consistency_summary",
            "caveat",
            "safety_notice",
            "disclaimer",
        ],
        "properties": {
            "method": {"type": "string", "const": "shap.TreeExplainer"},
            "target_class": {"type": "string", "const": "synthetic_high_pathology_grade"},
            "top_n": {"type": "integer", "minimum": 1, "maximum": 10},
            "base_value": {"type": "number"},
            "top_features": {"type": "array", "items": _shap_feature_schema()},
            "provenance": _provenance_schema(tool_kind="shap_explainer"),
            "causal_candidate_features": {"type": "array", "items": {"type": "string", "enum": list(HCC_FEATURE_NAMES)}},
            "high_trust_features": {"type": "array", "items": {"type": "string", "enum": list(HCC_FEATURE_NAMES)}},
            "statistical_only_features": {"type": "array", "items": {"type": "string", "enum": list(HCC_FEATURE_NAMES)}},
            "consistency_summary": {"type": "string"},
            "caveat": {"type": "string"},
            "safety_notice": {"type": "string", "const": SYNTHETIC_DATA_NOTICE},
            "disclaimer": {"type": "string", "const": REPORT_DISCLAIMER},
        },
    }


def _plugin_node(
    node_id: str,
    handler: str,
    *,
    label: str,
    description: str,
    input_bindings: tuple[WorkflowInputBinding, ...],
    output_spec: WorkflowNodeOutputSpec,
) -> WorkflowNodeSpec:
    return WorkflowNodeSpec(
        id=node_id,
        label=label,
        agent="coordinator",
        description=description,
        work=description,
        input_contract="declared JSON payload",
        output_contract="strict JSON result",
        handler_kind="plugin_tool",
        handler=handler,
        checkpoint=True,
        input_bindings=input_bindings,
        output_spec=output_spec,
    )


def _edge(source: str, target: str) -> WorkflowEdgeSpec:
    return WorkflowEdgeSpec(
        id=f"{source}_to_{target}",
        from_node=source,
        to_node=target,
        type="flow",
        condition="deterministic HCC workflow step",
    )


def _workflow_input_binding(target: str, path: str) -> WorkflowInputBinding:
    return WorkflowInputBinding(target=target, source=WorkflowValueSource(kind="workflow_input", path=path))


def _node_output_binding(target: str, node_id: str, path: str) -> WorkflowInputBinding:
    return WorkflowInputBinding(target=target, source=WorkflowValueSource(kind="node_output", node_id=node_id, path=path))


def _complete_features_schema() -> dict[str, Any]:
    properties = {}
    for name in HCC_FEATURE_NAMES:
        if name == "portal_vein_invasion":
            properties[name] = {
                "anyOf": [
                    {"type": "boolean"},
                    {"type": "integer", "enum": [0, 1]},
                ]
            }
        else:
            properties[name] = {"type": "number"}
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(HCC_FEATURE_NAMES),
        "properties": properties,
    }


def _provenance_schema(*, tool_kind: str) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "source_type",
            "deterministic",
            "tool_kind",
            "tool_name",
            "tool_version",
            "model_name",
            "model_version",
            "generated_at",
            "input_hash",
            "artifact_id",
        ],
        "properties": {
            "source_type": {"type": "string", "const": "deterministic_tool"},
            "deterministic": {"type": "boolean", "const": True},
            "tool_kind": {"type": "string", "const": tool_kind},
            "tool_name": {"type": "string"},
            "tool_version": {"type": "string"},
            "model_name": {"type": "string"},
            "model_version": {"type": "string"},
            "generated_at": {"type": "string"},
            "input_hash": {"type": "string"},
            "artifact_id": {"type": "string"},
        },
    }


def _shap_feature_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "feature",
            "value",
            "shap_value",
            "abs_shap_value",
            "direction",
            "trust_level",
            "consistency_note",
            "provenance",
        ],
        "properties": {
            "feature": {"type": "string", "enum": list(HCC_FEATURE_NAMES)},
            "value": {"type": "number"},
            "shap_value": {"type": "number"},
            "abs_shap_value": {"type": "number", "minimum": 0},
            "direction": {
                "type": "string",
                "enum": ["pushes_toward_high_grade", "pushes_toward_low_or_intermediate"],
            },
            "trust_level": {
                "type": "string",
                "enum": ["high_trust_causal_candidate", "statistical_association_only"],
            },
            "consistency_note": {"type": "string"},
            "provenance": {"anyOf": [_provenance_schema(tool_kind="shap_explainer"), {"type": "null"}]},
        },
    }


def _require_mapping(value: Any, field_name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise HccDomainError(
            f"{field_name} must be an object",
            code="hcc_structured_result_payload_invalid",
            field=field_name,
        )
    return dict(value)


def _feature_completeness_core(data: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "complete": deepcopy(data.get("complete")),
        "missing_features": deepcopy(data.get("missing_features", [])),
        "received_features": deepcopy(data.get("received_features", [])),
        "required_features": deepcopy(data.get("required_features", HCC_FEATURE_NAMES)),
        "safety_notice": deepcopy(data.get("safety_notice", SYNTHETIC_DATA_NOTICE)),
        "updated_at": deepcopy(data.get("updated_at")),
    }


def _validate_prediction_and_shap_identity(prediction: HccPredictionResult, shap: HccShapExplanation) -> None:
    if shap.provenance.artifact_id != prediction.provenance.artifact_id:
        raise HccDomainError(
            "SHAP artifact identity must match prediction artifact identity",
            code="hcc_structured_result_provenance_mismatch",
            field="shap.provenance.artifact_id",
        )
    if shap.provenance.input_hash != prediction.provenance.input_hash:
        raise HccDomainError(
            "SHAP input hash must match prediction input hash",
            code="hcc_structured_result_provenance_mismatch",
            field="shap.provenance.input_hash",
        )
