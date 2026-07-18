from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from reasoning_agent_template.hcc_contracts import (
    FeatureCompletenessResult,
    HCC_FEATURE_NAMES,
    HccDomainError,
    HccFeatureSet,
)
from reasoning_agent_template.runtime import RuntimeTool


HCC_FEATURE_COMPLETENESS_TOOL_NAME = "hcc_check_feature_completeness"
HCC_FEATURE_TOOL_USE_NOTICE = (
    "For research and auxiliary software analysis only; not for clinical decision-making."
)

_ALLOWED_TOP_LEVEL_FIELDS = {"features"}


def hcc_check_feature_completeness(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate provided HCC feature values and report missing fields."""

    data = _require_mapping(payload, "payload")
    unknown_top_level = sorted(set(data) - _ALLOWED_TOP_LEVEL_FIELDS)
    if unknown_top_level:
        raise HccDomainError(
            "unknown HCC feature tool input field(s)",
            code="unknown_tool_input_field",
            details={"unknown": unknown_top_level},
        )

    if "features" not in data:
        raise HccDomainError("features is required", code="missing_field", field="features")

    features_payload = _require_mapping(data["features"], "features")
    feature_set = HccFeatureSet.from_dict(dict(features_payload))
    result = FeatureCompletenessResult.from_features(feature_set).to_dict()
    result["features"] = feature_set.to_dict()
    result["use_notice"] = HCC_FEATURE_TOOL_USE_NOTICE
    return result


def create_hcc_feature_completeness_tool() -> RuntimeTool:
    return RuntimeTool(
        name=HCC_FEATURE_COMPLETENESS_TOOL_NAME,
        description=(
            "Check synthetic or de-identified HCC feature completeness and value validity only; "
            "does not predict, provide clinical conclusions, run explanation tools, write memory, or call analysis backends."
        ),
        action=hcc_check_feature_completeness,
        approval_action=None,
        risk_level="low",
        input_schema=_feature_completeness_input_schema(),
        target_path_argument=None,
        approved_by=None,
    )


def _feature_completeness_input_schema() -> dict[str, Any]:
    continuous_features = {
        name: {"type": "number"}
        for name in HCC_FEATURE_NAMES
        if name != "portal_vein_invasion"
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["features"],
        "properties": {
            "features": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    **continuous_features,
                    "portal_vein_invasion": {
                        "anyOf": [
                            {"type": "boolean"},
                            {"type": "integer", "enum": [0, 1]},
                        ]
                    },
                },
            }
        },
    }


def _require_mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise HccDomainError(
            f"{field_name} must be an object",
            code="invalid_tool_input",
            field=field_name,
        )
    return value
