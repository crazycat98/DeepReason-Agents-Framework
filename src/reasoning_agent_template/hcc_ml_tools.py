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
    HccShapExplanation,
    HccShapFeatureContribution,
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
HCC_SHAP_TOOL_NAME = "hcc_explain_prediction_with_shap"
HCC_SHAP_TOOL_VERSION = "0.1.0"
HCC_SHAP_DEFAULT_TOP_N = 5

_ALLOWED_TOP_LEVEL_FIELDS = {"features"}
_ALLOWED_SHAP_TOP_LEVEL_FIELDS = {"features", "prediction"}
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
ShapBackend = Callable[[Any, list[list[Any]], ValidatedHccModelArtifact, list[int]], Mapping[str, Any]]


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


def create_hcc_shap_explanation_tool(
    *,
    trusted_root: Path | str,
    manifest_path: Path | str,
    model_loader: ModelLoader | None = None,
    artifact_validator: ArtifactValidator = validate_hcc_model_artifact,
    shap_backend: ShapBackend | None = None,
    expected_model_identifier: str = EXPECTED_MODEL_IDENTIFIER,
    expected_model_version: str | None = None,
    top_n: int = HCC_SHAP_DEFAULT_TOP_N,
) -> RuntimeTool:
    loader = default_hcc_model_loader if model_loader is None else model_loader
    backend = default_hcc_shap_backend if shap_backend is None else shap_backend
    _validate_top_n(top_n)

    def action(payload: dict[str, Any]) -> dict[str, Any]:
        return hcc_explain_prediction_with_shap(
            payload,
            trusted_root=trusted_root,
            manifest_path=manifest_path,
            model_loader=loader,
            artifact_validator=artifact_validator,
            shap_backend=backend,
            expected_model_identifier=expected_model_identifier,
            expected_model_version=expected_model_version,
            top_n=top_n,
        )

    return RuntimeTool(
        name=HCC_SHAP_TOOL_NAME,
        description=(
            "Explain a previously verified HCC Random Forest prediction with deterministic SHAP values "
            "from the same validated artifact and feature input; for research and auxiliary analysis only, "
            "not a clinical diagnosis."
        ),
        action=action,
        approval_action=None,
        risk_level="medium",
        input_schema=_shap_input_schema(),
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


def hcc_explain_prediction_with_shap(
    payload: dict[str, Any],
    *,
    trusted_root: Path | str,
    manifest_path: Path | str,
    model_loader: ModelLoader | None = None,
    artifact_validator: ArtifactValidator = validate_hcc_model_artifact,
    shap_backend: ShapBackend | None = None,
    expected_model_identifier: str = EXPECTED_MODEL_IDENTIFIER,
    expected_model_version: str | None = None,
    top_n: int = HCC_SHAP_DEFAULT_TOP_N,
) -> dict[str, Any]:
    _validate_top_n(top_n)
    data = _require_mapping_with_code(payload, "payload", "hcc_shap_payload_invalid")
    _reject_unknown_shap_top_level(data)
    features_payload = _required_mapping_field_with_code(data, "features", "hcc_shap_payload_invalid")
    features = HccFeatureSet.from_dict(dict(features_payload))
    missing = features.missing_features()
    if missing:
        raise HccDomainError(
            "HCC SHAP explanation requires a complete feature set",
            code="hcc_shap_features_incomplete",
            field="features",
            details={"missing_features": missing},
        )
    prediction_payload = _required_mapping_field_with_code(data, "prediction", "hcc_shap_payload_invalid")
    prediction = _restore_prediction(prediction_payload, features)

    input_matrix = [_ordered_feature_values(features)]
    input_hash = compute_hcc_feature_input_hash(features)
    validated = _validate_artifact(
        artifact_validator=artifact_validator,
        manifest_path=manifest_path,
        trusted_root=trusted_root,
        expected_model_identifier=expected_model_identifier,
        expected_model_version=expected_model_version,
    )
    _validate_prediction_identity(prediction, features, validated, input_hash)

    loader = default_hcc_model_loader if model_loader is None else model_loader
    model = _load_model(loader, validated)
    class_order = _validate_model_interface(model, validated)
    probabilities = _predict_probabilities(model, input_matrix, class_order)
    _validate_prediction_output_matches(prediction, probabilities, class_order, validated)

    backend = default_hcc_shap_backend if shap_backend is None else shap_backend
    raw_shap = _run_shap_backend(backend, model, input_matrix, validated, class_order)
    shap_values, base_value = _extract_positive_shap_output(raw_shap, class_order, validated.manifest.positive_class)
    contributions = _rank_shap_contributions(features, shap_values, prediction.provenance, top_n)
    provenance = HccProvenance(
        source_type="deterministic_tool",
        deterministic=True,
        tool_kind="shap_explainer",
        tool_name=HCC_SHAP_TOOL_NAME,
        tool_version=HCC_SHAP_TOOL_VERSION,
        model_name=validated.manifest.model_identifier,
        model_version=validated.manifest.model_version,
        generated_at=utc_now(),
        input_hash=prediction.provenance.input_hash,
        artifact_id=prediction.provenance.artifact_id,
    )
    explanation = HccShapExplanation(
        method="shap.TreeExplainer",
        target_class="synthetic_high_pathology_grade",
        top_n=top_n,
        base_value=base_value,
        top_features=[
            HccShapFeatureContribution(
                feature=item.feature,
                value=item.value,
                shap_value=item.shap_value,
                abs_shap_value=item.abs_shap_value,
                direction=item.direction,
                trust_level=item.trust_level,
                consistency_note=item.consistency_note,
                provenance=provenance,
            )
            for item in contributions
        ],
        provenance=provenance,
        causal_candidate_features=[],
        high_trust_features=[],
        statistical_only_features=[item.feature for item in contributions],
        consistency_summary=(
            "Artifact verified; prediction reproduced by the same model and input; "
            "SHAP values generated from that validated artifact and feature row."
        ),
        caveat=(
            "SHAP values describe model attribution for synthetic or de-identified software validation only; "
            "they are not medical causality, diagnosis, or treatment evidence."
        ),
    )
    return explanation.to_dict()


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


def default_hcc_shap_backend(
    model: Any,
    input_matrix: list[list[Any]],
    validated_artifact: ValidatedHccModelArtifact,
    class_order: list[int],
) -> Mapping[str, Any]:
    if class_order != validated_artifact.manifest.class_order:
        raise HccDomainError(
            "HCC SHAP class order does not match manifest",
            code="hcc_shap_backend_failed",
        )
    named_steps = getattr(model, "named_steps", None)
    if not hasattr(named_steps, "__getitem__"):
        raise HccDomainError(
            "HCC SHAP backend requires a validated pipeline with named_steps",
            code="hcc_shap_backend_failed",
        )
    try:
        scaler = named_steps["scaler"]
        rf_model = named_steps["rf"]
    except Exception as exc:
        raise HccDomainError(
            "HCC SHAP backend requires scaler and rf pipeline steps",
            code="hcc_shap_backend_failed",
        ) from exc
    transform = getattr(scaler, "transform", None)
    if not callable(transform):
        raise HccDomainError(
            "HCC SHAP scaler must provide transform",
            code="hcc_shap_backend_failed",
        )
    try:
        shap_module = importlib.import_module("shap")
    except ImportError as exc:
        raise HccDomainError(
            "shap is required to compute HCC SHAP explanations",
            code="hcc_shap_dependency_unavailable",
        ) from exc
    try:
        transformed = transform(input_matrix)
        explainer = shap_module.TreeExplainer(rf_model)
        return {
            "values": explainer.shap_values(transformed),
            "base_values": getattr(explainer, "expected_value", None),
        }
    except HccDomainError:
        raise
    except Exception as exc:
        raise HccDomainError(
            "HCC SHAP backend failed",
            code="hcc_shap_backend_failed",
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


def _restore_prediction(data: Mapping[str, Any], features: HccFeatureSet) -> HccPredictionResult:
    prediction_data = dict(data)
    if "input_echo" in prediction_data:
        if prediction_data["input_echo"] != features.to_dict():
            raise HccDomainError(
                "HCC SHAP prediction input_echo does not match current features",
                code="hcc_shap_prediction_input_mismatch",
                field="prediction",
            )
        prediction_data.pop("input_echo")
    try:
        return HccPredictionResult.from_dict(prediction_data)
    except HccDomainError as exc:
        raise HccDomainError(
            "HCC SHAP prediction payload is invalid",
            code="hcc_shap_prediction_invalid",
            field="prediction",
        ) from exc


def _validate_prediction_identity(
    prediction: HccPredictionResult,
    features: HccFeatureSet,
    validated: ValidatedHccModelArtifact,
    input_hash: str,
) -> None:
    provenance = prediction.provenance
    if (
        provenance.source_type != "deterministic_tool"
        or provenance.deterministic is not True
        or provenance.tool_kind != "random_forest_predictor"
        or provenance.tool_name != HCC_PREDICTION_TOOL_NAME
    ):
        raise HccDomainError(
            "HCC SHAP requires a deterministic RF prediction provenance",
            code="hcc_shap_prediction_provenance_mismatch",
            field="prediction.provenance",
        )
    if provenance.model_name != validated.manifest.model_identifier or provenance.model_version != validated.manifest.model_version:
        raise HccDomainError(
            "HCC SHAP prediction model identity does not match current manifest",
            code="hcc_shap_prediction_provenance_mismatch",
            field="prediction.provenance",
        )
    if provenance.artifact_id != _artifact_id(validated):
        raise HccDomainError(
            "HCC SHAP prediction artifact identity does not match current artifact",
            code="hcc_shap_prediction_artifact_mismatch",
            field="prediction.provenance.artifact_id",
        )
    if provenance.input_hash != input_hash:
        raise HccDomainError(
            "HCC SHAP prediction input hash does not match current features",
            code="hcc_shap_prediction_input_mismatch",
            field="prediction.provenance.input_hash",
        )
    if prediction.features_used != HCC_FEATURE_NAMES:
        raise HccDomainError(
            "HCC SHAP prediction feature order does not match HCC contract",
            code="hcc_shap_prediction_input_mismatch",
            field="prediction.features_used",
        )
    if len(features.to_dict()) != len(HCC_FEATURE_NAMES):
        raise HccDomainError(
            "HCC SHAP features are incomplete",
            code="hcc_shap_features_incomplete",
            field="features",
        )


def _validate_prediction_output_matches(
    prediction: HccPredictionResult,
    probabilities: list[float],
    class_order: list[int],
    validated: ValidatedHccModelArtifact,
) -> None:
    positive_index = class_order.index(validated.manifest.positive_class)
    negative_class = [value for value in class_order if value != validated.manifest.positive_class][0]
    negative_index = class_order.index(negative_class)
    high = probabilities[positive_index]
    low = probabilities[negative_index]
    if (
        abs(prediction.probability_high_grade - high) > _PROBABILITY_SUM_TOLERANCE
        or abs(prediction.probability_low_or_intermediate - low) > _PROBABILITY_SUM_TOLERANCE
    ):
        raise HccDomainError(
            "HCC SHAP prediction probabilities do not match current model output",
            code="hcc_shap_prediction_output_mismatch",
            field="prediction",
        )
    expected_label = (
        "synthetic_high_pathology_grade"
        if high >= validated.manifest.decision_threshold
        else "synthetic_low_or_intermediate_grade"
    )
    if prediction.label != expected_label:
        raise HccDomainError(
            "HCC SHAP prediction label does not match current model threshold",
            code="hcc_shap_prediction_output_mismatch",
            field="prediction.label",
        )


def _run_shap_backend(
    backend: ShapBackend,
    model: Any,
    input_matrix: list[list[Any]],
    validated: ValidatedHccModelArtifact,
    class_order: list[int],
) -> Mapping[str, Any]:
    try:
        output = backend(model, input_matrix, validated, class_order)
    except HccDomainError:
        raise
    except Exception as exc:
        raise HccDomainError(
            "HCC SHAP backend failed",
            code="hcc_shap_backend_failed",
        ) from exc
    if not isinstance(output, Mapping):
        raise HccDomainError(
            "HCC SHAP backend must return a mapping",
            code="hcc_shap_output_shape_invalid",
        )
    return output


def _extract_positive_shap_output(raw_output: Mapping[str, Any], class_order: list[int], positive_class: int) -> tuple[list[float], float]:
    if positive_class not in class_order:
        raise HccDomainError(
            "HCC SHAP positive class is absent from class order",
            code="hcc_shap_output_shape_invalid",
        )
    positive_index = class_order.index(positive_class)
    raw_values = raw_output.get("values")
    if hasattr(raw_values, "values"):
        raw_values = raw_values.values
    values = _positive_class_values(raw_output, raw_values, positive_index, positive_class, len(class_order), len(HCC_FEATURE_NAMES))
    base_raw = raw_output.get("base_values")
    if base_raw is None and hasattr(raw_output.get("values"), "base_values"):
        base_raw = raw_output["values"].base_values
    base_value = _positive_base_value(base_raw, positive_index, len(class_order))
    return values, base_value


def _positive_class_values(
    raw_output: Mapping[str, Any],
    raw_values: Any,
    positive_index: int,
    positive_class: int,
    n_classes: int,
    n_features: int,
) -> list[float]:
    values = _plain(raw_values)
    if isinstance(values, list) and len(values) == n_classes and all(_shape(item) == (1, n_features) for item in values):
        return [_shap_value(item, "shap_value") for item in values[positive_index][0]]
    shape = _shape(values)
    if shape == (1, n_features):
        _require_single_output_targets_positive(raw_output, positive_index, positive_class)
        return [_shap_value(item, "shap_value") for item in values[0]]
    if shape == (1, n_features, n_classes):
        return [_shap_value(values[0][feature_index][positive_index], "shap_value") for feature_index in range(n_features)]
    if shape == (n_classes, 1, n_features):
        return [_shap_value(item, "shap_value") for item in values[positive_index][0]]
    raise HccDomainError(
        "HCC SHAP output shape is not a supported explicit binary-class shape",
        code="hcc_shap_output_shape_invalid",
        details={"shape": list(shape)},
    )


def _require_single_output_targets_positive(raw_output: Mapping[str, Any], positive_index: int, positive_class: int) -> None:
    target_class = raw_output.get("target_class")
    class_index = raw_output.get("class_index")
    if target_class == positive_class or class_index == positive_index:
        return
    raise HccDomainError(
        "single-output HCC SHAP values must explicitly identify the positive class",
        code="hcc_shap_output_shape_invalid",
    )


def _positive_base_value(raw_base: Any, positive_index: int, n_classes: int) -> float:
    base = _plain(raw_base)
    shape = _shape(base)
    if shape == ():
        return _shap_value(base, "base_value", code="hcc_shap_base_value_invalid")
    if shape == (n_classes,):
        return _shap_value(base[positive_index], "base_value", code="hcc_shap_base_value_invalid")
    if shape == (1, n_classes):
        return _shap_value(base[0][positive_index], "base_value", code="hcc_shap_base_value_invalid")
    raise HccDomainError(
        "HCC SHAP base value does not explicitly match positive class",
        code="hcc_shap_base_value_invalid",
        details={"shape": list(shape)},
    )


def _rank_shap_contributions(
    features: HccFeatureSet,
    shap_values: list[float],
    prediction_provenance: HccProvenance,
    top_n: int,
) -> list[HccShapFeatureContribution]:
    if len(shap_values) != len(HCC_FEATURE_NAMES):
        raise HccDomainError(
            "HCC SHAP contribution count must match feature count",
            code="hcc_shap_output_shape_invalid",
        )
    ranked = sorted(enumerate(shap_values), key=lambda item: (-abs(item[1]), item[0]))[:top_n]
    return [
        HccShapFeatureContribution(
            feature=HCC_FEATURE_NAMES[index],
            value=getattr(features, HCC_FEATURE_NAMES[index]),
            shap_value=value,
            abs_shap_value=abs(value),
            direction="pushes_toward_high_grade" if value >= 0 else "pushes_toward_low_or_intermediate",
            trust_level="statistical_association_only",
            consistency_note=(
                "Deterministic SHAP attribution from the validated artifact and current feature row; "
                "not a causal or clinical mechanism claim."
            ),
            provenance=None,
        )
        for index, value in ranked
    ]


def _plain(value: Any) -> Any:
    if hasattr(value, "tolist") and callable(value.tolist):
        return value.tolist()
    return value


def _shape(value: Any) -> tuple[int, ...]:
    value = _plain(value)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        return ()
    if len(value) == 0:
        raise HccDomainError(
            "HCC SHAP output cannot be empty",
            code="hcc_shap_output_shape_invalid",
        )
    child_shapes = [_shape(item) for item in value]
    first = child_shapes[0]
    if any(shape != first for shape in child_shapes):
        raise HccDomainError(
            "HCC SHAP output must be rectangular",
            code="hcc_shap_output_shape_invalid",
        )
    return (len(value), *first)


def _shap_value(value: Any, field_name: str, *, code: str = "hcc_shap_value_invalid") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HccDomainError(
            f"{field_name} must be a finite number",
            code=code,
            field=field_name,
        )
    numeric = float(value)
    if not math.isfinite(numeric):
        raise HccDomainError(
            f"{field_name} must be finite",
            code=code,
            field=field_name,
        )
    return numeric


def _validate_top_n(value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= len(HCC_FEATURE_NAMES):
        raise HccDomainError(
            "HCC SHAP top_n must be an integer between 1 and feature count",
            code="hcc_shap_payload_invalid",
            field="top_n",
        )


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


def _reject_unknown_shap_top_level(data: Mapping[str, Any]) -> None:
    unknown = sorted(set(data) - _ALLOWED_SHAP_TOP_LEVEL_FIELDS)
    if unknown:
        raise HccDomainError(
            "unknown HCC SHAP input field(s)",
            code="hcc_shap_payload_invalid",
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


def _require_mapping_with_code(value: Any, field_name: str, code: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise HccDomainError(
            f"{field_name} must be an object",
            code=code,
            field=field_name,
        )
    return value


def _required_mapping_field_with_code(data: Mapping[str, Any], field_name: str, code: str) -> Mapping[str, Any]:
    if field_name not in data:
        raise HccDomainError(
            f"{field_name} is required",
            code=code,
            field=field_name,
        )
    return _require_mapping_with_code(data[field_name], field_name, code)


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


def _shap_input_schema() -> dict[str, Any]:
    continuous_features = {
        name: {"type": "number"}
        for name in HCC_FEATURE_NAMES
        if name != "portal_vein_invasion"
    }
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["features", "prediction"],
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
            },
            "prediction": {
                "type": "object",
                "additionalProperties": True,
            },
        },
    }
    serialized = json.dumps(schema)
    if any(field in serialized for field in _FORBIDDEN_SCHEMA_PATH_FIELDS):
        raise HccDomainError(
            "HCC SHAP schema must not expose model path fields",
            code="hcc_shap_payload_invalid",
        )
    return schema
