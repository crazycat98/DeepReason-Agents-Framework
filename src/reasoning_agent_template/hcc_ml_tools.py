from __future__ import annotations

import hashlib
import importlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from reasoning_agent_template.hcc_contracts import (
    HCC_FEATURE_NAMES,
    HccDomainError,
    HccFeatureSet,
    HccPredictionResult,
    HccProvenance,
)
from reasoning_agent_template.hcc_model_artifacts import (
    EXPECTED_MODEL_IDENTIFIER,
    ValidatedHccModelArtifact,
    validate_hcc_model_artifact,
)
from reasoning_agent_template.models import utc_now
from reasoning_agent_template.runtime import RuntimeTool


HCC_PREDICTION_TOOL_NAME = "hcc_predict_pathological_grade"
HCC_PREDICTION_TOOL_VERSION = "0.1.0"
HCC_PREDICTION_UNCERTAIN_BAND_WIDTH = 0.05

_ALLOWED_TOP_LEVEL_FIELDS = {"features"}
_FORBIDDEN_SCHEMA_PATH_FIELDS = {
    "artifact_path",
    "joblib_path",
    "model_path",
    "manifest_path",
    "trusted_root",
    "url",
    "URL",
}
_PROBABILITY_SUM_TOLERANCE = 1e-6

ModelLoader = Callable[[ValidatedHccModelArtifact], Any]
ArtifactValidator = Callable[..., ValidatedHccModelArtifact]


def create_hcc_prediction_tool(
    *,
    trusted_root: Path | str,
    manifest_path: Path | str,
    model_loader: ModelLoader | None = None,
    artifact_validator: ArtifactValidator = validate_hcc_model_artifact,
    expected_model_identifier: str = EXPECTED_MODEL_IDENTIFIER,
    expected_model_version: str | None = None,
) -> RuntimeTool:
    """Create a bound HCC Random Forest prediction tool.

    The returned RuntimeTool does not accept model paths from user input.
    Each action first validates the bound manifest and artifact bytes. Only a
    successfully validated artifact may cross into the joblib deserialization
    boundary. This validation does not prove clinical validity.
    """

    loader = default_hcc_model_loader if model_loader is None else model_loader

    def action(payload: dict[str, Any]) -> dict[str, Any]:
        return hcc_predict_pathological_grade(
            payload,
            trusted_root=trusted_root,
            manifest_path=manifest_path,
            model_loader=loader,
            artifact_validator=artifact_validator,
            expected_model_identifier=expected_model_identifier,
            expected_model_version=expected_model_version,
        )

    return RuntimeTool(
        name=HCC_PREDICTION_TOOL_NAME,
        description=(
            "Run a bound, trusted HCC Random Forest artifact for synthetic or de-identified research "
            "and auxiliary analysis only; this is not a clinical diagnosis or treatment recommendation."
        ),
        action=action,
        approval_action=None,
        risk_level="medium",
        input_schema=_prediction_input_schema(),
        target_path_argument=None,
        approved_by=None,
    )


def hcc_predict_pathological_grade(
    payload: dict[str, Any],
    *,
    trusted_root: Path | str,
    manifest_path: Path | str,
    model_loader: ModelLoader | None = None,
    artifact_validator: ArtifactValidator = validate_hcc_model_artifact,
    expected_model_identifier: str = EXPECTED_MODEL_IDENTIFIER,
    expected_model_version: str | None = None,
) -> dict[str, Any]:
    data = _require_mapping(payload, "payload")
    _reject_unknown_top_level(data)
    features_payload = _required_mapping_field(data, "features")
    features = HccFeatureSet.from_dict(dict(features_payload))
    missing = features.missing_features()
    if missing:
        raise HccDomainError(
            "HCC prediction requires a complete feature set",
            code="hcc_prediction_features_incomplete",
            field="features",
            details={"missing_features": missing},
        )

    ordered_values = _ordered_feature_values(features)
    input_matrix = [ordered_values]
    input_hash = compute_hcc_feature_input_hash(features)

    validated = _validate_artifact(
        artifact_validator=artifact_validator,
        manifest_path=manifest_path,
        trusted_root=trusted_root,
        expected_model_identifier=expected_model_identifier,
        expected_model_version=expected_model_version,
    )
    loader = default_hcc_model_loader if model_loader is None else model_loader
    model = _load_model(loader, validated)

    class_order = _validate_model_interface(model, validated)
    probabilities = _predict_probabilities(model, input_matrix, class_order)
    positive_index = class_order.index(validated.manifest.positive_class)
    negative_class = [value for value in class_order if value != validated.manifest.positive_class][0]
    negative_index = class_order.index(negative_class)
    probability_high = probabilities[positive_index]
    probability_low = probabilities[negative_index]

    label = (
        "synthetic_high_pathology_grade"
        if probability_high >= validated.manifest.decision_threshold
        else "synthetic_low_or_intermediate_grade"
    )
    provenance = HccProvenance(
        source_type="deterministic_tool",
        deterministic=True,
        tool_kind="random_forest_predictor",
        tool_name=HCC_PREDICTION_TOOL_NAME,
        tool_version=HCC_PREDICTION_TOOL_VERSION,
        model_name=validated.manifest.model_identifier,
        model_version=validated.manifest.model_version,
        generated_at=utc_now(),
        input_hash=input_hash,
        artifact_id=_artifact_id(validated),
    )
    result = HccPredictionResult(
        label=label,
        probability_high_grade=probability_high,
        probability_low_or_intermediate=probability_low,
        uncertain_probability_band=abs(probability_high - validated.manifest.decision_threshold)
        <= HCC_PREDICTION_UNCERTAIN_BAND_WIDTH,
        provenance=provenance,
        features_used=list(HCC_FEATURE_NAMES),
    )
    return result.to_dict()


def default_hcc_model_loader(validated_artifact: ValidatedHccModelArtifact) -> Any:
    if not isinstance(validated_artifact, ValidatedHccModelArtifact):
        raise HccDomainError(
            "default HCC model loader requires a validated model artifact",
            code="hcc_model_artifact_invalid",
        )
    try:
        joblib_module = importlib.import_module("joblib")
    except ImportError as exc:
        raise HccDomainError(
            "joblib is required to load the validated HCC model artifact",
            code="hcc_ml_dependency_unavailable",
        ) from exc
    try:
        load = getattr(joblib_module, "load")
        return load(validated_artifact.artifact_path)
    except Exception as exc:
        raise HccDomainError(
            "validated HCC model artifact could not be deserialized",
            code="hcc_model_deserialization_failed",
        ) from exc


def compute_hcc_feature_input_hash(features: HccFeatureSet) -> str:
    ordered = {name: getattr(features, name) for name in HCC_FEATURE_NAMES}
    encoded = json.dumps(ordered, ensure_ascii=False, separators=(",", ":"), sort_keys=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _validate_artifact(
    *,
    artifact_validator: ArtifactValidator,
    manifest_path: Path | str,
    trusted_root: Path | str,
    expected_model_identifier: str,
    expected_model_version: str | None,
) -> ValidatedHccModelArtifact:
    try:
        validated = artifact_validator(
            manifest_path=manifest_path,
            trusted_root=trusted_root,
            expected_model_identifier=expected_model_identifier,
            expected_model_version=expected_model_version,
        )
    except HccDomainError:
        raise
    except Exception as exc:
        raise HccDomainError(
            "HCC model artifact validation failed",
            code="hcc_model_artifact_invalid",
        ) from exc
    if not isinstance(validated, ValidatedHccModelArtifact):
        raise HccDomainError(
            "artifact validator must return ValidatedHccModelArtifact",
            code="hcc_model_artifact_invalid",
        )
    return validated


def _load_model(loader: ModelLoader, validated: ValidatedHccModelArtifact) -> Any:
    try:
        return loader(validated)
    except HccDomainError:
        raise
    except Exception as exc:
        raise HccDomainError(
            "HCC model deserialization failed",
            code="hcc_model_deserialization_failed",
        ) from exc


def _validate_model_interface(model: Any, validated: ValidatedHccModelArtifact) -> list[int]:
    predict_proba = getattr(model, "predict_proba", None)
    if not callable(predict_proba):
        raise HccDomainError(
            "HCC model must provide predict_proba",
            code="hcc_model_interface_invalid",
        )

    named_steps = getattr(model, "named_steps", None)
    final_estimator = None
    if named_steps is not None:
        if not hasattr(named_steps, "keys") or not hasattr(named_steps, "__getitem__"):
            raise HccDomainError(
                "HCC model named_steps must be mapping-like",
                code="hcc_model_pipeline_mismatch",
            )
        step_names = list(named_steps.keys())
        if step_names != validated.manifest.pipeline_steps:
            raise HccDomainError(
                "HCC model pipeline steps do not match manifest",
                code="hcc_model_pipeline_mismatch",
                details={"expected": list(validated.manifest.pipeline_steps), "value": step_names},
            )
        final_estimator = named_steps[step_names[-1]]

    raw_classes = getattr(model, "classes_", None)
    if raw_classes is None and final_estimator is not None:
        raw_classes = getattr(final_estimator, "classes_", None)
    if raw_classes is None:
        raise HccDomainError(
            "HCC model must expose actual class order",
            code="hcc_model_class_order_mismatch",
        )
    classes = _class_sequence(raw_classes)
    if classes != validated.manifest.class_order:
        raise HccDomainError(
            "HCC model class order does not match manifest",
            code="hcc_model_class_order_mismatch",
            details={"expected": list(validated.manifest.class_order), "value": classes},
        )
    if validated.manifest.positive_class not in classes:
        raise HccDomainError(
            "HCC model classes do not include manifest positive_class",
            code="hcc_model_class_order_mismatch",
        )
    return classes


def _predict_probabilities(model: Any, input_matrix: list[list[Any]], class_order: list[int]) -> list[float]:
    raw = model.predict_proba(input_matrix)
    rows = _sequence(raw, "predict_proba output")
    if len(rows) != 1:
        raise HccDomainError(
            "HCC predict_proba output must contain exactly one row",
            code="hcc_prediction_output_invalid",
        )
    row = _sequence(rows[0], "predict_proba row")
    if len(row) != len(class_order):
        raise HccDomainError(
            "HCC predict_proba row width must match class order",
            code="hcc_prediction_output_invalid",
        )
    probabilities = [_probability_value(value, "predict_proba") for value in row]
    total = sum(probabilities)
    if abs(total - 1.0) > _PROBABILITY_SUM_TOLERANCE:
        raise HccDomainError(
            "HCC prediction probabilities must sum to 1",
            code="hcc_prediction_probability_invalid",
            details={"sum": total},
        )
    return probabilities


def _ordered_feature_values(features: HccFeatureSet) -> list[Any]:
    return [getattr(features, name) for name in HCC_FEATURE_NAMES]


def _artifact_id(validated: ValidatedHccModelArtifact) -> str:
    return "|".join(
        [
            validated.manifest.model_identifier,
            validated.manifest.model_version,
            validated.verified_sha256,
        ]
    )


def _reject_unknown_top_level(data: Mapping[str, Any]) -> None:
    unknown = sorted(set(data) - _ALLOWED_TOP_LEVEL_FIELDS)
    if unknown:
        raise HccDomainError(
            "unknown HCC prediction input field(s)",
            code="hcc_prediction_payload_invalid",
            details={"unknown": unknown},
        )


def _require_mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise HccDomainError(
            f"{field_name} must be an object",
            code="hcc_prediction_payload_invalid",
            field=field_name,
        )
    return value


def _required_mapping_field(data: Mapping[str, Any], field_name: str) -> Mapping[str, Any]:
    if field_name not in data:
        raise HccDomainError(
            f"{field_name} is required",
            code="hcc_prediction_payload_invalid",
            field=field_name,
        )
    return _require_mapping(data[field_name], field_name)


def _class_sequence(value: Any) -> list[int]:
    raw = _sequence(value, "classes_")
    classes: list[int] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, int):
            raise HccDomainError(
                "HCC model classes_ must contain integer class labels",
                code="hcc_model_class_order_mismatch",
            )
        classes.append(item)
    return classes


def _sequence(value: Any, field_name: str) -> Sequence[Any]:
    if hasattr(value, "tolist") and callable(value.tolist):
        value = value.tolist()
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise HccDomainError(
            f"{field_name} must be sequence-like",
            code="hcc_prediction_output_invalid",
            field=field_name,
        )
    return value


def _probability_value(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HccDomainError(
            "HCC prediction probability must be a finite number",
            code="hcc_prediction_probability_invalid",
            field=field_name,
        )
    probability = float(value)
    if not math.isfinite(probability):
        raise HccDomainError(
            "HCC prediction probability must be finite",
            code="hcc_prediction_probability_invalid",
            field=field_name,
        )
    if not 0.0 <= probability <= 1.0:
        raise HccDomainError(
            "HCC prediction probability must be between 0 and 1",
            code="hcc_prediction_probability_invalid",
            field=field_name,
        )
    return probability


def _prediction_input_schema() -> dict[str, Any]:
    continuous_features = {
        name: {"type": "number"}
        for name in HCC_FEATURE_NAMES
        if name != "portal_vein_invasion"
    }
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["features"],
        "properties": {
            "features": {
                "type": "object",
                "additionalProperties": False,
                "required": list(HCC_FEATURE_NAMES),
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
    serialized = json.dumps(schema)
    if any(field in serialized for field in _FORBIDDEN_SCHEMA_PATH_FIELDS):
        raise HccDomainError(
            "HCC prediction schema must not expose model path fields",
            code="hcc_prediction_payload_invalid",
        )
    return schema
