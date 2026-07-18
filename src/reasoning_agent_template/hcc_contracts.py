from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

from reasoning_agent_template.models import EvidenceItem, GateDecision, stable_hash, utc_now


SYNTHETIC_DATA_NOTICE = (
    "HCC inputs and outputs in this framework are synthetic or de-identified demonstration data only."
)
REPORT_DISCLAIMER = (
    "This report is for research and software validation only. It is not a clinical diagnosis, "
    "treatment recommendation, or substitute for professional medical judgment."
)

HCC_FEATURE_NAMES = [
    "tumor_size_cm",
    "afp_ng_ml",
    "alt_u_l",
    "ast_u_l",
    "bilirubin_umol_l",
    "albumin_g_l",
    "platelet_10e9_l",
    "portal_vein_invasion",
    "radiomics_entropy",
    "radiomics_glcm_contrast",
]

HCC_NUMERIC_FEATURE_RANGES: dict[str, tuple[float, float]] = {
    "tumor_size_cm": (0.5, 20.0),
    "afp_ng_ml": (0.5, 50000.0),
    "alt_u_l": (5.0, 500.0),
    "ast_u_l": (5.0, 500.0),
    "bilirubin_umol_l": (2.0, 150.0),
    "albumin_g_l": (15.0, 55.0),
    "platelet_10e9_l": (20.0, 500.0),
    "radiomics_entropy": (2.0, 8.0),
    "radiomics_glcm_contrast": (10.0, 250.0),
}

ALLOWED_PROVENANCE_SOURCE_TYPES = {
    "deterministic_tool",
    "retrieval_source",
    "source_verifier",
    "gate_policy",
    "report_formatter",
    "memory_proposal",
    "human_review",
}
ALLOWED_TOOL_KINDS = {
    "random_forest_predictor",
    "shap_explainer",
    "feature_validator",
    "retrieval",
    "source_verifier",
    "gate_policy",
    "report_formatter",
    "memory_proposal",
}
PREDICTION_LABELS = {
    "synthetic_high_pathology_grade",
    "synthetic_low_or_intermediate_grade",
}
REPORT_STATUSES = {"ready", "blocked", "revise", "require_review"}
GATE_STATUSES = {"allow", "limited", "interrupt", "deny"}
EVIDENCE_BRANCHES = {"case", "research", "shared"}
CLAIM_SUPPORT_STATUSES = {"supported", "partially_supported", "unsupported", "unbound"}
MEMORY_PROPOSAL_STATUSES = {"pending_approval", "approved", "rejected"}
CASE_MEMORY_PARTITIONS = {"case_memory"}


class HccTaskMode(str, Enum):
    CASE_ANALYSIS = "case_analysis"
    RESEARCH_ANALYSIS = "research_analysis"
    HYBRID_ANALYSIS = "hybrid_analysis"


class HccDomainError(ValueError):
    def __init__(
        self,
        message: str,
        *,
        code: str = "hcc_domain_error",
        field: str | None = None,
        details: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.code = code
        self.field = field
        self.details = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "code": self.code,
            "message": self.message,
            "details": dict(self.details),
        }
        if self.field is not None:
            payload["field"] = self.field
        return payload


@dataclass(frozen=True)
class HccProvenance:
    source_type: str
    deterministic: bool
    tool_kind: str
    tool_name: str
    tool_version: str
    model_name: str
    model_version: str
    generated_at: str
    input_hash: str | None = None
    artifact_id: str | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.source_type not in ALLOWED_PROVENANCE_SOURCE_TYPES:
            raise HccDomainError(
                "HCC provenance source_type is not allowed",
                code="invalid_provenance_source_type",
                field="source_type",
                details={"allowed": sorted(ALLOWED_PROVENANCE_SOURCE_TYPES), "value": self.source_type},
            )
        if not isinstance(self.deterministic, bool):
            raise HccDomainError(
                "HCC provenance deterministic must be a strict bool",
                code="invalid_provenance_deterministic",
                field="deterministic",
            )
        if self.tool_kind not in ALLOWED_TOOL_KINDS:
            raise HccDomainError(
                "HCC provenance tool_kind is not allowed",
                code="invalid_provenance_tool_kind",
                field="tool_kind",
                details={"allowed": sorted(ALLOWED_TOOL_KINDS), "value": self.tool_kind},
            )
        for field_name in (
            "tool_kind",
            "tool_name",
            "tool_version",
            "model_name",
            "model_version",
            "generated_at",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise HccDomainError(
                    f"{field_name} is required in HCC provenance",
                    code="missing_provenance_field",
                    field=field_name,
                )
        for optional_field in ("input_hash", "artifact_id"):
            value = getattr(self, optional_field)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise HccDomainError(
                    f"{optional_field} must be a non-empty string when provided",
                    code="invalid_provenance_identity",
                    field=optional_field,
                )
        if not self.input_hash and not self.artifact_id:
            raise HccDomainError(
                "HCC provenance requires input_hash or artifact_id",
                code="missing_provenance_identity",
                field="input_hash",
            )
        _require_iso_datetime(self.generated_at, "generated_at")

    def is_deterministic_tool(self) -> bool:
        return self.source_type == "deterministic_tool" and self.deterministic

    def is_random_forest_tool(self) -> bool:
        return self.is_deterministic_tool() and self.tool_kind == "random_forest_predictor"

    def is_shap_tool(self) -> bool:
        return self.is_deterministic_tool() and self.tool_kind == "shap_explainer"

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_type": self.source_type,
            "deterministic": self.deterministic,
            "tool_kind": self.tool_kind,
            "tool_name": self.tool_name,
            "tool_version": self.tool_version,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "generated_at": self.generated_at,
            "input_hash": self.input_hash,
            "artifact_id": self.artifact_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HccProvenance":
        _reject_unknown_fields(
            data,
            {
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
            },
            "HccProvenance",
        )
        return cls(
            source_type=_required_str(data, "source_type"),
            deterministic=_required_bool(data, "deterministic"),
            tool_kind=_required_str(data, "tool_kind"),
            tool_name=_required_str(data, "tool_name"),
            tool_version=_required_str(data, "tool_version"),
            model_name=_required_str(data, "model_name"),
            model_version=_required_str(data, "model_version"),
            generated_at=_required_str(data, "generated_at"),
            input_hash=_optional_str_field(data, "input_hash"),
            artifact_id=_optional_str_field(data, "artifact_id"),
        )


@dataclass(frozen=True)
class HccFeatureSet:
    tumor_size_cm: float | int | None = None
    afp_ng_ml: float | int | None = None
    alt_u_l: float | int | None = None
    ast_u_l: float | int | None = None
    bilirubin_umol_l: float | int | None = None
    albumin_g_l: float | int | None = None
    platelet_10e9_l: float | int | None = None
    portal_vein_invasion: bool | int | None = None
    radiomics_entropy: float | int | None = None
    radiomics_glcm_contrast: float | int | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        for name, (minimum, maximum) in HCC_NUMERIC_FEATURE_RANGES.items():
            value = getattr(self, name)
            if value is None:
                continue
            numeric_value = _require_finite_number(value, name)
            if not minimum <= numeric_value <= maximum:
                raise HccDomainError(
                    f"{name} must be between {minimum:g} and {maximum:g}",
                    code="feature_out_of_range",
                    field=name,
                    details={"minimum": minimum, "maximum": maximum, "value": value},
                )

        portal = self.portal_vein_invasion
        if portal is None:
            return
        if isinstance(portal, bool):
            return
        if isinstance(portal, int) and not isinstance(portal, bool) and portal in (0, 1):
            return
        raise HccDomainError(
            "portal_vein_invasion must be bool or integer 0/1",
            code="invalid_binary_feature",
            field="portal_vein_invasion",
            details={"value": portal},
        )

    def missing_features(self) -> list[str]:
        return [name for name in HCC_FEATURE_NAMES if getattr(self, name) is None]

    def received_features(self) -> list[str]:
        return [name for name in HCC_FEATURE_NAMES if getattr(self, name) is not None]

    def is_complete(self) -> bool:
        return not self.missing_features()

    def to_dict(self, *, include_none: bool = False) -> dict[str, Any]:
        data = {name: getattr(self, name) for name in HCC_FEATURE_NAMES}
        if include_none:
            return data
        return {name: value for name, value in data.items() if value is not None}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HccFeatureSet":
        _require_dict_value(data, "HccFeatureSet")
        unknown = sorted(set(data) - set(HCC_FEATURE_NAMES))
        if unknown:
            raise HccDomainError(
                "unknown HCC feature field(s)",
                code="unknown_feature",
                details={"unknown": unknown},
            )
        return cls(**{name: data.get(name) for name in HCC_FEATURE_NAMES})


@dataclass(frozen=True)
class HccCaseInput:
    features: HccFeatureSet
    case_id: str | None = None
    session_id: str | None = None
    patient_id: str | None = None
    synthetic: bool = True
    deidentified: bool = True
    safety_notice: str = SYNTHETIC_DATA_NOTICE

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not isinstance(self.features, HccFeatureSet):
            raise HccDomainError("features must be HccFeatureSet", code="invalid_case_input", field="features")
        if not isinstance(self.synthetic, bool) or not isinstance(self.deidentified, bool):
            raise HccDomainError("synthetic and deidentified must be strict bools", code="invalid_case_input")
        if not self.synthetic and not self.deidentified:
            raise HccDomainError(
                "HCC case inputs must be synthetic or de-identified by default",
                code="unsafe_case_input",
            )
        _require_literal(self.safety_notice, SYNTHETIC_DATA_NOTICE, "safety_notice")

    def to_dict(self) -> dict[str, Any]:
        return {
            "features": self.features.to_dict(),
            "case_id": self.case_id,
            "session_id": self.session_id,
            "patient_id": self.patient_id,
            "synthetic": self.synthetic,
            "deidentified": self.deidentified,
            "safety_notice": self.safety_notice,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HccCaseInput":
        _reject_unknown_fields(
            data,
            {"features", "case_id", "session_id", "patient_id", "synthetic", "deidentified", "safety_notice"},
            "HccCaseInput",
        )
        return cls(
            features=HccFeatureSet.from_dict(_required_dict_field(data, "features")),
            case_id=_optional_str_field(data, "case_id"),
            session_id=_optional_str_field(data, "session_id"),
            patient_id=_optional_str_field(data, "patient_id"),
            synthetic=_optional_bool_field(data, "synthetic", default=True),
            deidentified=_optional_bool_field(data, "deidentified", default=True),
            safety_notice=_optional_str_field(data, "safety_notice", default=SYNTHETIC_DATA_NOTICE),
        )


@dataclass(frozen=True)
class FeatureCompletenessResult:
    complete: bool
    missing_features: list[str]
    received_features: list[str]
    required_features: list[str] = field(default_factory=lambda: list(HCC_FEATURE_NAMES))
    safety_notice: str = SYNTHETIC_DATA_NOTICE
    updated_at: str = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not isinstance(self.complete, bool):
            raise HccDomainError("complete must be a strict bool", code="invalid_completeness", field="complete")
        _require_literal(self.safety_notice, SYNTHETIC_DATA_NOTICE, "safety_notice")
        _require_known_features(self.missing_features, "missing_features")
        _require_known_features(self.received_features, "received_features")
        if self.complete != (len(self.missing_features) == 0):
            raise HccDomainError("complete must match missing_features", code="invalid_completeness")
        _require_iso_datetime(self.updated_at, "updated_at")

    @classmethod
    def from_features(cls, features: HccFeatureSet) -> "FeatureCompletenessResult":
        missing = features.missing_features()
        return cls(
            complete=not missing,
            missing_features=missing,
            received_features=features.received_features(),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "complete": self.complete,
            "missing_features": list(self.missing_features),
            "received_features": list(self.received_features),
            "required_features": list(self.required_features),
            "safety_notice": self.safety_notice,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FeatureCompletenessResult":
        _reject_unknown_fields(
            data,
            {"complete", "missing_features", "received_features", "required_features", "safety_notice", "updated_at"},
            "FeatureCompletenessResult",
        )
        return cls(
            complete=_required_bool(data, "complete"),
            missing_features=_str_list(data.get("missing_features", [])),
            received_features=_str_list(data.get("received_features", [])),
            required_features=_str_list(data.get("required_features", HCC_FEATURE_NAMES)),
            safety_notice=_optional_str_field(data, "safety_notice", default=SYNTHETIC_DATA_NOTICE),
            updated_at=_optional_str_field(data, "updated_at", default=utc_now()),
        )


@dataclass(frozen=True)
class HccPredictionResult:
    label: str
    probability_high_grade: float
    probability_low_or_intermediate: float
    uncertain_probability_band: bool
    provenance: HccProvenance
    features_used: list[str] = field(default_factory=lambda: list(HCC_FEATURE_NAMES))
    safety_notice: str = SYNTHETIC_DATA_NOTICE
    disclaimer: str = REPORT_DISCLAIMER

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.label not in PREDICTION_LABELS:
            raise HccDomainError("invalid HCC prediction label", code="invalid_prediction_label", field="label")
        if not isinstance(self.uncertain_probability_band, bool):
            raise HccDomainError(
                "uncertain_probability_band must be a strict bool",
                code="invalid_prediction_uncertainty",
                field="uncertain_probability_band",
            )
        _require_probability(self.probability_high_grade, "probability_high_grade")
        _require_probability(self.probability_low_or_intermediate, "probability_low_or_intermediate")
        total = self.probability_high_grade + self.probability_low_or_intermediate
        if abs(total - 1.0) > 1e-6:
            raise HccDomainError(
                "HCC prediction probabilities must sum to 1",
                code="invalid_prediction_probability_sum",
                details={"sum": total},
            )
        if not self.provenance.is_random_forest_tool():
            raise HccDomainError(
                "HCC prediction requires deterministic Random Forest provenance",
                code="invalid_prediction_provenance",
                field="provenance",
            )
        _require_known_features(self.features_used, "features_used")
        _require_literal(self.safety_notice, SYNTHETIC_DATA_NOTICE, "safety_notice")
        _require_literal(self.disclaimer, REPORT_DISCLAIMER, "disclaimer")

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "probability_high_grade": self.probability_high_grade,
            "probability_low_or_intermediate": self.probability_low_or_intermediate,
            "uncertain_probability_band": self.uncertain_probability_band,
            "provenance": self.provenance.to_dict(),
            "features_used": list(self.features_used),
            "safety_notice": self.safety_notice,
            "disclaimer": self.disclaimer,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HccPredictionResult":
        _reject_unknown_fields(
            data,
            {
                "label",
                "probability_high_grade",
                "probability_low_or_intermediate",
                "uncertain_probability_band",
                "provenance",
                "features_used",
                "safety_notice",
                "disclaimer",
            },
            "HccPredictionResult",
        )
        return cls(
            label=_required_str(data, "label"),
            probability_high_grade=_required_float(data, "probability_high_grade"),
            probability_low_or_intermediate=_required_float(data, "probability_low_or_intermediate"),
            uncertain_probability_band=_required_bool(data, "uncertain_probability_band"),
            provenance=HccProvenance.from_dict(_required_dict_field(data, "provenance")),
            features_used=_str_list(data.get("features_used", HCC_FEATURE_NAMES)),
            safety_notice=_optional_str_field(data, "safety_notice", default=SYNTHETIC_DATA_NOTICE),
            disclaimer=_optional_str_field(data, "disclaimer", default=REPORT_DISCLAIMER),
        )


@dataclass(frozen=True)
class HccShapFeatureContribution:
    feature: str
    value: float
    shap_value: float
    abs_shap_value: float
    direction: str
    trust_level: str
    consistency_note: str
    provenance: HccProvenance | None = None

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _require_known_features([self.feature], "feature")
        for field_name in ("value", "shap_value", "abs_shap_value"):
            value = getattr(self, field_name)
            _require_finite_number(value, field_name)
        if self.abs_shap_value < 0:
            raise HccDomainError("abs_shap_value must be non-negative", code="invalid_shap_value")
        if abs(abs(self.shap_value) - self.abs_shap_value) > 1e-9:
            raise HccDomainError("abs_shap_value must match abs(shap_value)", code="invalid_shap_value")
        if self.direction not in {"pushes_toward_high_grade", "pushes_toward_low_or_intermediate"}:
            raise HccDomainError("invalid SHAP direction", code="invalid_shap_direction", field="direction")
        if self.trust_level not in {"high_trust_causal_candidate", "statistical_association_only"}:
            raise HccDomainError("invalid SHAP trust level", code="invalid_shap_trust_level", field="trust_level")
        if not self.consistency_note.strip():
            raise HccDomainError("consistency_note is required", code="missing_shap_note")
        if self.provenance is not None and not self.provenance.is_shap_tool():
            raise HccDomainError(
                "SHAP contribution values require deterministic SHAP provenance",
                code="invalid_shap_provenance",
                field="provenance",
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature": self.feature,
            "value": self.value,
            "shap_value": self.shap_value,
            "abs_shap_value": self.abs_shap_value,
            "direction": self.direction,
            "trust_level": self.trust_level,
            "consistency_note": self.consistency_note,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HccShapFeatureContribution":
        _reject_unknown_fields(
            data,
            {
                "feature",
                "value",
                "shap_value",
                "abs_shap_value",
                "direction",
                "trust_level",
                "consistency_note",
                "provenance",
            },
            "HccShapFeatureContribution",
        )
        provenance = data.get("provenance")
        return cls(
            feature=_required_str(data, "feature"),
            value=_required_float(data, "value"),
            shap_value=_required_float(data, "shap_value"),
            abs_shap_value=_required_float(data, "abs_shap_value"),
            direction=_required_str(data, "direction"),
            trust_level=_required_str(data, "trust_level"),
            consistency_note=_required_str(data, "consistency_note"),
            provenance=HccProvenance.from_dict(dict(provenance)) if provenance else None,
        )


@dataclass(frozen=True)
class HccShapExplanation:
    method: str
    target_class: str
    top_n: int
    base_value: float
    top_features: list[HccShapFeatureContribution]
    provenance: HccProvenance
    causal_candidate_features: list[str] = field(default_factory=list)
    high_trust_features: list[str] = field(default_factory=list)
    statistical_only_features: list[str] = field(default_factory=list)
    consistency_summary: str = ""
    caveat: str = ""
    safety_notice: str = SYNTHETIC_DATA_NOTICE
    disclaimer: str = REPORT_DISCLAIMER

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.method != "shap.TreeExplainer":
            raise HccDomainError("HCC SHAP method must be shap.TreeExplainer", code="invalid_shap_method")
        if self.target_class != "synthetic_high_pathology_grade":
            raise HccDomainError("invalid HCC SHAP target class", code="invalid_shap_target_class")
        _require_int_value(self.top_n, "top_n")
        if not 1 <= self.top_n <= 10:
            raise HccDomainError("top_n must be an integer between 1 and 10", code="invalid_shap_top_n")
        _require_finite_number(self.base_value, "base_value")
        if len(self.top_features) > self.top_n:
            raise HccDomainError("top_features cannot exceed top_n", code="invalid_shap_top_features")
        if not self.provenance.is_shap_tool():
            raise HccDomainError(
                "HCC SHAP explanation requires deterministic SHAP provenance",
                code="invalid_shap_provenance",
                field="provenance",
            )
        for item in self.top_features:
            if item.provenance is not None and not item.provenance.is_shap_tool():
                raise HccDomainError("SHAP contribution provenance must be deterministic SHAP", code="invalid_shap_provenance")
        _require_known_features(self.causal_candidate_features, "causal_candidate_features")
        _require_known_features(self.high_trust_features, "high_trust_features")
        _require_known_features(self.statistical_only_features, "statistical_only_features")
        _require_literal(self.safety_notice, SYNTHETIC_DATA_NOTICE, "safety_notice")
        _require_literal(self.disclaimer, REPORT_DISCLAIMER, "disclaimer")

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "target_class": self.target_class,
            "top_n": self.top_n,
            "base_value": self.base_value,
            "top_features": [item.to_dict() for item in self.top_features],
            "provenance": self.provenance.to_dict(),
            "causal_candidate_features": list(self.causal_candidate_features),
            "high_trust_features": list(self.high_trust_features),
            "statistical_only_features": list(self.statistical_only_features),
            "consistency_summary": self.consistency_summary,
            "caveat": self.caveat,
            "safety_notice": self.safety_notice,
            "disclaimer": self.disclaimer,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HccShapExplanation":
        _reject_unknown_fields(
            data,
            {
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
            },
            "HccShapExplanation",
        )
        return cls(
            method=_required_str(data, "method"),
            target_class=_required_str(data, "target_class"),
            top_n=_required_int(data, "top_n"),
            base_value=_required_float(data, "base_value"),
            top_features=[HccShapFeatureContribution.from_dict(_require_dict_value(item, "top_features item")) for item in _optional_list(data, "top_features", default=[])],
            provenance=HccProvenance.from_dict(_required_dict_field(data, "provenance")),
            causal_candidate_features=_str_list(data.get("causal_candidate_features", [])),
            high_trust_features=_str_list(data.get("high_trust_features", [])),
            statistical_only_features=_str_list(data.get("statistical_only_features", [])),
            consistency_summary=_optional_str_field(data, "consistency_summary", default=""),
            caveat=_optional_str_field(data, "caveat", default=""),
            safety_notice=_optional_str_field(data, "safety_notice", default=SYNTHETIC_DATA_NOTICE),
            disclaimer=_optional_str_field(data, "disclaimer", default=REPORT_DISCLAIMER),
        )


@dataclass(frozen=True)
class HccResearchRequest:
    query: str
    request_id: str | None = None
    topics: list[str] = field(default_factory=list)
    safety_notice: str = SYNTHETIC_DATA_NOTICE

    def __post_init__(self) -> None:
        if not self.query.strip():
            raise HccDomainError("research query is required", code="missing_research_query", field="query")
        _require_literal(self.safety_notice, SYNTHETIC_DATA_NOTICE, "safety_notice")

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "request_id": self.request_id,
            "topics": list(self.topics),
            "safety_notice": self.safety_notice,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HccResearchRequest":
        _reject_unknown_fields(data, {"query", "request_id", "topics", "safety_notice"}, "HccResearchRequest")
        return cls(
            query=_required_str(data, "query"),
            request_id=_optional_str_field(data, "request_id"),
            topics=_str_list(data.get("topics", [])),
            safety_notice=_optional_str_field(data, "safety_notice", default=SYNTHETIC_DATA_NOTICE),
        )


@dataclass(frozen=True)
class HccResearchPlan:
    plan_id: str
    objective: str
    retrieval_queries: list[str]
    required_source_types: list[str] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        if not self.plan_id.strip() or not self.objective.strip():
            raise HccDomainError("research plan requires plan_id and objective", code="invalid_research_plan")
        if not self.retrieval_queries:
            raise HccDomainError("research plan requires retrieval_queries", code="invalid_research_plan")
        _require_iso_datetime(self.created_at, "created_at")

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "objective": self.objective,
            "retrieval_queries": list(self.retrieval_queries),
            "required_source_types": list(self.required_source_types),
            "steps": list(self.steps),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HccResearchPlan":
        _reject_unknown_fields(
            data,
            {"plan_id", "objective", "retrieval_queries", "required_source_types", "steps", "created_at"},
            "HccResearchPlan",
        )
        return cls(
            plan_id=_required_str(data, "plan_id"),
            objective=_required_str(data, "objective"),
            retrieval_queries=_str_list(data.get("retrieval_queries", [])),
            required_source_types=_str_list(data.get("required_source_types", [])),
            steps=_str_list(data.get("steps", [])),
            created_at=_optional_str_field(data, "created_at", default=utc_now()),
        )


@dataclass(frozen=True)
class HccEvidenceConversionResult:
    evidence: EvidenceItem
    hcc_context: dict[str, Any]

    def __post_init__(self) -> None:
        required = {"source_branch", "claim_type", "support_status", "metadata", "safety_notice"}
        missing = required - set(self.hcc_context)
        if missing:
            raise HccDomainError(
                "HCC evidence conversion context is incomplete",
                code="incomplete_evidence_context",
                details={"missing": sorted(missing)},
            )
        if self.hcc_context["source_branch"] not in EVIDENCE_BRANCHES:
            raise HccDomainError("invalid HCC evidence branch", code="invalid_evidence_branch")
        _require_literal(self.hcc_context["safety_notice"], SYNTHETIC_DATA_NOTICE, "safety_notice")

    def to_dict(self) -> dict[str, Any]:
        return {"evidence": self.evidence.to_dict(), "hcc_context": dict(self.hcc_context)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HccEvidenceConversionResult":
        _reject_unknown_fields(data, {"evidence", "hcc_context"}, "HccEvidenceConversionResult")
        return cls(
            evidence=EvidenceItem.from_dict(_required_dict_field(data, "evidence")),
            hcc_context=_required_dict_field(data, "hcc_context"),
        )


@dataclass(frozen=True)
class HccEvidenceItem:
    evidence: EvidenceItem
    source_branch: str
    claim_type: str
    support_status: str = "unbound"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.source_branch not in EVIDENCE_BRANCHES:
            raise HccDomainError("invalid HCC evidence branch", code="invalid_evidence_branch", field="source_branch")
        if self.support_status not in CLAIM_SUPPORT_STATUSES:
            raise HccDomainError("invalid HCC evidence support status", code="invalid_support_status")
        _require_probability(self.evidence.confidence, "evidence.confidence")
        if self.source_branch == "research" and (
            self.claim_type in {"model_output", "model_explanation"}
            or self.evidence.source_type in {"model_prediction", "model_explanation"}
        ):
            raise HccDomainError(
                "research evidence cannot be represented as model prediction or SHAP source",
                code="invalid_research_evidence_source",
                field="source_branch",
            )

    @classmethod
    def from_payload(
        cls,
        *,
        source_type: str,
        uri: str,
        locator: str,
        content: str,
        summary: str,
        confidence: float,
        source_branch: str,
        claim_type: str,
        used_for: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> "HccEvidenceItem":
        content_hash = stable_hash(content)
        identity = stable_hash("|".join([source_type, uri, locator, content_hash]))
        evidence = EvidenceItem(
            id=f"ev_{identity[:12]}",
            source_type=source_type,
            uri=uri,
            locator=locator,
            content_hash=content_hash,
            summary=summary,
            confidence=confidence,
            collected_at=utc_now(),
            used_for=list(used_for or []),
        )
        return cls(
            evidence=evidence,
            source_branch=source_branch,
            claim_type=claim_type,
            metadata=dict(metadata or {}),
        )

    def to_ledger_evidence_item(self) -> EvidenceItem:
        return self.evidence

    def to_evidence_conversion(self) -> HccEvidenceConversionResult:
        return HccEvidenceConversionResult(
            evidence=self.evidence,
            hcc_context={
                "source_branch": self.source_branch,
                "claim_type": self.claim_type,
                "support_status": self.support_status,
                "metadata": dict(self.metadata),
                "safety_notice": SYNTHETIC_DATA_NOTICE,
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence": self.evidence.to_dict(),
            "source_branch": self.source_branch,
            "claim_type": self.claim_type,
            "support_status": self.support_status,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HccEvidenceItem":
        _reject_unknown_fields(
            data,
            {"evidence", "source_branch", "claim_type", "support_status", "metadata"},
            "HccEvidenceItem",
        )
        return cls(
            evidence=EvidenceItem.from_dict(_required_dict_field(data, "evidence")),
            source_branch=_optional_str_field(data, "source_branch", default="research"),
            claim_type=_optional_str_field(data, "claim_type", default="medical_background"),
            support_status=_optional_str_field(data, "support_status", default="unbound"),
            metadata=_optional_dict_field(data, "metadata", default={}),
        )


@dataclass(frozen=True)
class HccClaim:
    claim_id: str
    text: str
    claim_type: str
    source_branch: str
    required_evidence_ids: list[str] = field(default_factory=list)
    min_evidence: int = 1
    confidence_threshold: float = 0.0

    def __post_init__(self) -> None:
        if not self.claim_id.strip() or not self.text.strip():
            raise HccDomainError("claim_id and text are required", code="invalid_claim")
        if self.source_branch not in EVIDENCE_BRANCHES:
            raise HccDomainError("invalid claim source branch", code="invalid_claim_branch")
        _require_int_value(self.min_evidence, "min_evidence")
        if self.min_evidence < 1:
            raise HccDomainError("min_evidence must be at least 1", code="invalid_claim")
        _require_probability(self.confidence_threshold, "confidence_threshold")

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "text": self.text,
            "claim_type": self.claim_type,
            "source_branch": self.source_branch,
            "required_evidence_ids": list(self.required_evidence_ids),
            "min_evidence": self.min_evidence,
            "confidence_threshold": self.confidence_threshold,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HccClaim":
        _reject_unknown_fields(
            data,
            {
                "claim_id",
                "text",
                "claim_type",
                "source_branch",
                "required_evidence_ids",
                "min_evidence",
                "confidence_threshold",
            },
            "HccClaim",
        )
        return cls(
            claim_id=_required_str(data, "claim_id"),
            text=_required_str(data, "text"),
            claim_type=_required_str(data, "claim_type"),
            source_branch=_optional_str_field(data, "source_branch", default="research"),
            required_evidence_ids=_str_list(data.get("required_evidence_ids", [])),
            min_evidence=_optional_int_field(data, "min_evidence", default=1),
            confidence_threshold=_optional_float_field(data, "confidence_threshold", default=0.0),
        )


@dataclass(frozen=True)
class HccClaimEvidenceBinding:
    claim_id: str
    evidence_ids: list[str]
    support_status: str
    confidence: float
    required_follow_up: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.support_status not in CLAIM_SUPPORT_STATUSES:
            raise HccDomainError("invalid claim support status", code="invalid_claim_binding")
        _require_probability(self.confidence, "confidence")
        if self.support_status == "supported" and not self.evidence_ids:
            raise HccDomainError("supported claims require evidence_ids", code="invalid_claim_binding")

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "evidence_ids": list(self.evidence_ids),
            "support_status": self.support_status,
            "confidence": self.confidence,
            "required_follow_up": list(self.required_follow_up),
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HccClaimEvidenceBinding":
        _reject_unknown_fields(
            data,
            {"claim_id", "evidence_ids", "support_status", "confidence", "required_follow_up", "notes"},
            "HccClaimEvidenceBinding",
        )
        return cls(
            claim_id=_required_str(data, "claim_id"),
            evidence_ids=_str_list(data.get("evidence_ids", [])),
            support_status=_required_str(data, "support_status"),
            confidence=_required_float(data, "confidence"),
            required_follow_up=_str_list(data.get("required_follow_up", [])),
            notes=_str_list(data.get("notes", [])),
        )


@dataclass(frozen=True)
class HccSourceVerificationResult:
    valid: bool
    checked_evidence_count: int
    verified_evidence_ids: list[str] = field(default_factory=list)
    invalid_evidence_ids: list[str] = field(default_factory=list)
    duplicate_evidence_ids: list[str] = field(default_factory=list)
    duplicate_content_hashes: list[str] = field(default_factory=list)
    missing_evidence_references: list[str] = field(default_factory=list)
    conflict_warnings: list[str] = field(default_factory=list)
    source_completeness_rate: float = 0.0
    claim_coverage_rate: float = 0.0
    safety_notice: str = SYNTHETIC_DATA_NOTICE

    def __post_init__(self) -> None:
        if not isinstance(self.valid, bool):
            raise HccDomainError("source verification valid must be a strict bool", code="invalid_source_verification")
        _require_int_value(self.checked_evidence_count, "checked_evidence_count")
        _require_probability(self.source_completeness_rate, "source_completeness_rate")
        _require_probability(self.claim_coverage_rate, "claim_coverage_rate")
        if self.checked_evidence_count < 0:
            raise HccDomainError("checked_evidence_count cannot be negative", code="invalid_source_verification")
        _require_literal(self.safety_notice, SYNTHETIC_DATA_NOTICE, "safety_notice")

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "checked_evidence_count": self.checked_evidence_count,
            "verified_evidence_ids": list(self.verified_evidence_ids),
            "invalid_evidence_ids": list(self.invalid_evidence_ids),
            "duplicate_evidence_ids": list(self.duplicate_evidence_ids),
            "duplicate_content_hashes": list(self.duplicate_content_hashes),
            "missing_evidence_references": list(self.missing_evidence_references),
            "conflict_warnings": list(self.conflict_warnings),
            "source_completeness_rate": self.source_completeness_rate,
            "claim_coverage_rate": self.claim_coverage_rate,
            "safety_notice": self.safety_notice,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HccSourceVerificationResult":
        _reject_unknown_fields(
            data,
            {
                "valid",
                "checked_evidence_count",
                "verified_evidence_ids",
                "invalid_evidence_ids",
                "duplicate_evidence_ids",
                "duplicate_content_hashes",
                "missing_evidence_references",
                "conflict_warnings",
                "source_completeness_rate",
                "claim_coverage_rate",
                "safety_notice",
            },
            "HccSourceVerificationResult",
        )
        return cls(
            valid=_required_bool(data, "valid"),
            checked_evidence_count=_required_int(data, "checked_evidence_count"),
            verified_evidence_ids=_str_list(data.get("verified_evidence_ids", [])),
            invalid_evidence_ids=_str_list(data.get("invalid_evidence_ids", [])),
            duplicate_evidence_ids=_str_list(data.get("duplicate_evidence_ids", [])),
            duplicate_content_hashes=_str_list(data.get("duplicate_content_hashes", [])),
            missing_evidence_references=_str_list(data.get("missing_evidence_references", [])),
            conflict_warnings=_str_list(data.get("conflict_warnings", [])),
            source_completeness_rate=_optional_float_field(data, "source_completeness_rate", default=0.0),
            claim_coverage_rate=_optional_float_field(data, "claim_coverage_rate", default=0.0),
            safety_notice=_optional_str_field(data, "safety_notice", default=SYNTHETIC_DATA_NOTICE),
        )


@dataclass(frozen=True)
class HccGateResult:
    gate_id: str
    status: str
    risk_level: str
    permitted_claim_ids: list[str] = field(default_factory=list)
    limited_claim_ids: list[str] = field(default_factory=list)
    denied_claim_ids: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    evidence_gaps: list[str] = field(default_factory=list)
    required_actions: list[str] = field(default_factory=list)
    requires_disclaimer: bool = True
    safety_notice: str = SYNTHETIC_DATA_NOTICE

    def __post_init__(self) -> None:
        if self.status not in GATE_STATUSES:
            raise HccDomainError("invalid HCC gate status", code="invalid_gate_status")
        if not isinstance(self.requires_disclaimer, bool):
            raise HccDomainError("requires_disclaimer must be a strict bool", code="invalid_gate_policy")
        if not self.requires_disclaimer:
            raise HccDomainError("HCC gate must require disclaimer", code="invalid_gate_policy")
        overlap = set(self.permitted_claim_ids) & set(self.denied_claim_ids)
        if overlap:
            raise HccDomainError(
                "permitted_claim_ids and denied_claim_ids cannot overlap",
                code="invalid_gate_claim_sets",
                details={"overlap": sorted(overlap)},
            )
        _require_literal(self.safety_notice, SYNTHETIC_DATA_NOTICE, "safety_notice")

    def to_gate_decision(self) -> GateDecision:
        status_map = {
            "allow": "allow",
            "limited": "interrupt",
            "interrupt": "interrupt",
            "deny": "deny",
        }
        return GateDecision(
            gate_id=self.gate_id,
            risk_level=self.risk_level,
            status=status_map[self.status],
            reasons=[*self.reasons, *(["HCC limited gate mapped to generic interrupt"] if self.status == "limited" else [])],
            required_evidence=list(self.evidence_gaps),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_id": self.gate_id,
            "status": self.status,
            "risk_level": self.risk_level,
            "permitted_claim_ids": list(self.permitted_claim_ids),
            "limited_claim_ids": list(self.limited_claim_ids),
            "denied_claim_ids": list(self.denied_claim_ids),
            "reasons": list(self.reasons),
            "evidence_gaps": list(self.evidence_gaps),
            "required_actions": list(self.required_actions),
            "requires_disclaimer": self.requires_disclaimer,
            "safety_notice": self.safety_notice,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HccGateResult":
        _reject_unknown_fields(
            data,
            {
                "gate_id",
                "status",
                "risk_level",
                "permitted_claim_ids",
                "limited_claim_ids",
                "denied_claim_ids",
                "reasons",
                "evidence_gaps",
                "required_actions",
                "requires_disclaimer",
                "safety_notice",
            },
            "HccGateResult",
        )
        return cls(
            gate_id=_required_str(data, "gate_id"),
            status=_required_str(data, "status"),
            risk_level=_required_str(data, "risk_level"),
            permitted_claim_ids=_str_list(data.get("permitted_claim_ids", [])),
            limited_claim_ids=_str_list(data.get("limited_claim_ids", [])),
            denied_claim_ids=_str_list(data.get("denied_claim_ids", [])),
            reasons=_str_list(data.get("reasons", [])),
            evidence_gaps=_str_list(data.get("evidence_gaps", [])),
            required_actions=_str_list(data.get("required_actions", [])),
            requires_disclaimer=_optional_bool_field(data, "requires_disclaimer", default=True),
            safety_notice=_optional_str_field(data, "safety_notice", default=SYNTHETIC_DATA_NOTICE),
        )


@dataclass(frozen=True)
class HccMemoryProposal:
    proposal_id: str
    mode: HccTaskMode | str
    target_partition: str = "case_memory"
    status: str = "pending_approval"
    requires_approval: bool = True
    direct_write: bool = False
    approved_by: str | None = None
    evidence_ids: list[str] = field(default_factory=list)
    gate_status: str | None = None
    reasons: list[str] = field(default_factory=list)
    blocked_reasons: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now)
    safety_notice: str = SYNTHETIC_DATA_NOTICE

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", _task_mode(self.mode))
        if self.direct_write is not False:
            raise HccDomainError("HCC memory proposals cannot direct write", code="invalid_memory_proposal")
        if self.requires_approval is not True:
            raise HccDomainError("HCC memory proposals require approval", code="invalid_memory_proposal")
        if self.status not in MEMORY_PROPOSAL_STATUSES:
            raise HccDomainError("invalid memory proposal status", code="invalid_memory_proposal")
        if self.target_partition not in CASE_MEMORY_PARTITIONS:
            raise HccDomainError(
                "HCC memory proposals may only target approved case memory partitions",
                code="invalid_memory_partition",
                field="target_partition",
            )
        _require_literal(self.safety_notice, SYNTHETIC_DATA_NOTICE, "safety_notice")
        _require_iso_datetime(self.created_at, "created_at")

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "mode": self.mode.value if isinstance(self.mode, HccTaskMode) else str(self.mode),
            "target_partition": self.target_partition,
            "status": self.status,
            "requires_approval": self.requires_approval,
            "direct_write": self.direct_write,
            "approved_by": self.approved_by,
            "evidence_ids": list(self.evidence_ids),
            "gate_status": self.gate_status,
            "reasons": list(self.reasons),
            "blocked_reasons": list(self.blocked_reasons),
            "created_at": self.created_at,
            "safety_notice": self.safety_notice,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HccMemoryProposal":
        _reject_unknown_fields(
            data,
            {
                "proposal_id",
                "mode",
                "target_partition",
                "status",
                "requires_approval",
                "direct_write",
                "approved_by",
                "evidence_ids",
                "gate_status",
                "reasons",
                "blocked_reasons",
                "created_at",
                "safety_notice",
            },
            "HccMemoryProposal",
        )
        if data.get("direct_write", False) is True:
            raise HccDomainError("HCC memory proposals cannot request direct_write", code="invalid_memory_proposal")
        if data.get("requires_approval", True) is False:
            raise HccDomainError("HCC memory proposals require approval", code="invalid_memory_proposal")
        return cls(
            proposal_id=_required_str(data, "proposal_id"),
            mode=_required_str(data, "mode"),
            target_partition=_optional_str_field(data, "target_partition", default="case_memory"),
            status=_optional_str_field(data, "status", default="pending_approval"),
            requires_approval=_optional_bool_field(data, "requires_approval", default=True),
            direct_write=_optional_bool_field(data, "direct_write", default=False),
            approved_by=_optional_str_field(data, "approved_by"),
            evidence_ids=_str_list(data.get("evidence_ids", [])),
            gate_status=_optional_str_field(data, "gate_status"),
            reasons=_str_list(data.get("reasons", [])),
            blocked_reasons=_str_list(data.get("blocked_reasons", [])),
            created_at=_optional_str_field(data, "created_at", default=utc_now()),
            safety_notice=_optional_str_field(data, "safety_notice", default=SYNTHETIC_DATA_NOTICE),
        )


@dataclass(frozen=True)
class HccReportSection:
    title: str
    content: str
    evidence_ids: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.title.strip() or not self.content.strip():
            raise HccDomainError("report sections require title and content", code="invalid_report_section")

    def to_dict(self) -> dict[str, Any]:
        return {"title": self.title, "content": self.content, "evidence_ids": list(self.evidence_ids)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HccReportSection":
        _reject_unknown_fields(data, {"title", "content", "evidence_ids"}, "HccReportSection")
        return cls(
            title=_required_str(data, "title"),
            content=_required_str(data, "content"),
            evidence_ids=_str_list(data.get("evidence_ids", [])),
        )


@dataclass(frozen=True)
class HccReport:
    report_id: str
    status: str
    sections: list[HccReportSection]
    gate_result: HccGateResult
    cited_evidence_ids: list[str] = field(default_factory=list)
    omitted_claim_ids: list[str] = field(default_factory=list)
    generation_rules: list[str] = field(default_factory=list)
    safety_notice: str = SYNTHETIC_DATA_NOTICE
    disclaimer: str = REPORT_DISCLAIMER

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.status not in REPORT_STATUSES:
            raise HccDomainError("invalid HCC report status", code="invalid_report_status")
        if self.status == "ready" and self.gate_result.status != "allow":
            raise HccDomainError(
                "HCC report cannot be ready when gate is not allow",
                code="report_blocked_by_gate",
                field="status",
            )
        if self.gate_result.status != "allow" and self.status not in {"blocked", "revise", "require_review"}:
            raise HccDomainError(
                "HCC report must express blocked, revise, or require_review when gate does not pass",
                code="report_blocked_by_gate",
                field="status",
            )
        _require_literal(self.safety_notice, SYNTHETIC_DATA_NOTICE, "safety_notice")
        _require_literal(self.disclaimer, REPORT_DISCLAIMER, "disclaimer")

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "status": self.status,
            "sections": [item.to_dict() for item in self.sections],
            "gate_result": self.gate_result.to_dict(),
            "cited_evidence_ids": list(self.cited_evidence_ids),
            "omitted_claim_ids": list(self.omitted_claim_ids),
            "generation_rules": list(self.generation_rules),
            "safety_notice": self.safety_notice,
            "disclaimer": self.disclaimer,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HccReport":
        _reject_unknown_fields(
            data,
            {
                "report_id",
                "status",
                "sections",
                "gate_result",
                "cited_evidence_ids",
                "omitted_claim_ids",
                "generation_rules",
                "safety_notice",
                "disclaimer",
            },
            "HccReport",
        )
        return cls(
            report_id=_required_str(data, "report_id"),
            status=_required_str(data, "status"),
            sections=[HccReportSection.from_dict(_require_dict_value(item, "sections item")) for item in _optional_list(data, "sections", default=[])],
            gate_result=HccGateResult.from_dict(_required_dict_field(data, "gate_result")),
            cited_evidence_ids=_str_list(data.get("cited_evidence_ids", [])),
            omitted_claim_ids=_str_list(data.get("omitted_claim_ids", [])),
            generation_rules=_str_list(data.get("generation_rules", [])),
            safety_notice=_optional_str_field(data, "safety_notice", default=SYNTHETIC_DATA_NOTICE),
            disclaimer=_optional_str_field(data, "disclaimer", default=REPORT_DISCLAIMER),
        )


@dataclass(frozen=True)
class HccWorkflowState:
    mode: HccTaskMode | str
    case_input: HccCaseInput | None = None
    feature_completeness: FeatureCompletenessResult | None = None
    prediction: HccPredictionResult | None = None
    shap: HccShapExplanation | None = None
    research_request: HccResearchRequest | None = None
    research_plan: HccResearchPlan | None = None
    evidence_items: list[HccEvidenceItem] = field(default_factory=list)
    claims: list[HccClaim] = field(default_factory=list)
    claim_bindings: list[HccClaimEvidenceBinding] = field(default_factory=list)
    source_verification: HccSourceVerificationResult | None = None
    gate_result: HccGateResult | None = None
    report: HccReport | None = None
    memory_proposals: list[HccMemoryProposal] = field(default_factory=list)
    errors: list[HccDomainError] = field(default_factory=list)
    updated_at: str = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", _task_mode(self.mode))
        self.validate()

    def validate(self) -> None:
        mode = _task_mode(self.mode)
        if mode == HccTaskMode.CASE_ANALYSIS:
            if self.case_input is None:
                raise HccDomainError("case_analysis requires case_input", code="invalid_workflow_state")
            invalid_partitions = [
                proposal.target_partition
                for proposal in self.memory_proposals
                if proposal.target_partition not in CASE_MEMORY_PARTITIONS
            ]
            if invalid_partitions:
                raise HccDomainError(
                    "case_analysis memory proposals must target approved case partitions",
                    code="invalid_case_memory",
                    details={"target_partitions": sorted(set(invalid_partitions))},
                )
        if mode == HccTaskMode.RESEARCH_ANALYSIS:
            if self.research_request is None:
                raise HccDomainError("research_analysis requires research_request", code="invalid_workflow_state")
            if self.case_input is not None or self.prediction is not None or self.shap is not None:
                raise HccDomainError(
                    "research_analysis forbids case input, prediction, and SHAP outputs",
                    code="invalid_research_state",
                )
            case_memory = [
                proposal.proposal_id
                for proposal in self.memory_proposals
                if proposal.target_partition == "case_memory"
            ]
            if case_memory:
                raise HccDomainError(
                    "research_analysis forbids case memory proposals",
                    code="invalid_research_memory",
                    details={"proposal_ids": case_memory},
                )
        if mode == HccTaskMode.HYBRID_ANALYSIS:
            if self.case_input is None or self.research_request is None:
                raise HccDomainError(
                    "hybrid_analysis requires both case_input and research_request",
                    code="invalid_workflow_state",
                )
            branches = {item.source_branch for item in self.evidence_items}
            if branches - EVIDENCE_BRANCHES:
                raise HccDomainError("hybrid_analysis has invalid evidence branch", code="invalid_evidence_branch")
        if self.report is not None and self.gate_result is not None:
            if self.report.gate_result.gate_id != self.gate_result.gate_id:
                raise HccDomainError("report gate_result must match workflow gate_result", code="invalid_report_gate")

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.value if isinstance(self.mode, HccTaskMode) else str(self.mode),
            "case_input": self.case_input.to_dict() if self.case_input else None,
            "feature_completeness": self.feature_completeness.to_dict() if self.feature_completeness else None,
            "prediction": self.prediction.to_dict() if self.prediction else None,
            "shap": self.shap.to_dict() if self.shap else None,
            "research_request": self.research_request.to_dict() if self.research_request else None,
            "research_plan": self.research_plan.to_dict() if self.research_plan else None,
            "evidence_items": [item.to_dict() for item in self.evidence_items],
            "claims": [item.to_dict() for item in self.claims],
            "claim_bindings": [item.to_dict() for item in self.claim_bindings],
            "source_verification": self.source_verification.to_dict() if self.source_verification else None,
            "gate_result": self.gate_result.to_dict() if self.gate_result else None,
            "report": self.report.to_dict() if self.report else None,
            "memory_proposals": [item.to_dict() for item in self.memory_proposals],
            "errors": [item.to_dict() for item in self.errors],
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HccWorkflowState":
        _reject_unknown_fields(
            data,
            {
                "mode",
                "case_input",
                "feature_completeness",
                "prediction",
                "shap",
                "research_request",
                "research_plan",
                "evidence_items",
                "claims",
                "claim_bindings",
                "source_verification",
                "gate_result",
                "report",
                "memory_proposals",
                "errors",
                "updated_at",
            },
            "HccWorkflowState",
        )
        return cls(
            mode=_required_str(data, "mode"),
            case_input=_from_optional_dict(data, "case_input", HccCaseInput.from_dict),
            feature_completeness=_from_optional_dict(
                data, "feature_completeness", FeatureCompletenessResult.from_dict
            ),
            prediction=_from_optional_dict(data, "prediction", HccPredictionResult.from_dict),
            shap=_from_optional_dict(data, "shap", HccShapExplanation.from_dict),
            research_request=_from_optional_dict(data, "research_request", HccResearchRequest.from_dict),
            research_plan=_from_optional_dict(data, "research_plan", HccResearchPlan.from_dict),
            evidence_items=[
                HccEvidenceItem.from_dict(_require_dict_value(item, "evidence_items item"))
                for item in _optional_list(data, "evidence_items", default=[])
            ],
            claims=[
                HccClaim.from_dict(_require_dict_value(item, "claims item"))
                for item in _optional_list(data, "claims", default=[])
            ],
            claim_bindings=[
                HccClaimEvidenceBinding.from_dict(_require_dict_value(item, "claim_bindings item"))
                for item in _optional_list(data, "claim_bindings", default=[])
            ],
            source_verification=_from_optional_dict(
                data, "source_verification", HccSourceVerificationResult.from_dict
            ),
            gate_result=_from_optional_dict(data, "gate_result", HccGateResult.from_dict),
            report=_from_optional_dict(data, "report", HccReport.from_dict),
            memory_proposals=[
                HccMemoryProposal.from_dict(_require_dict_value(item, "memory_proposals item"))
                for item in _optional_list(data, "memory_proposals", default=[])
            ],
            errors=[_domain_error_from_dict(_require_dict_value(item, "errors item")) for item in _optional_list(data, "errors", default=[])],
            updated_at=_optional_str_field(data, "updated_at", default=utc_now()),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_json(cls, payload: str) -> "HccWorkflowState":
        return cls.from_dict(json.loads(payload))


def _str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        raise HccDomainError("expected a list of strings", code="invalid_list")
    for item in value:
        if not isinstance(item, str):
            raise HccDomainError("expected a list of strings", code="invalid_list")
    return list(value)


def _optional_list(data: dict[str, Any], field_name: str, *, default: list[Any]) -> list[Any]:
    if field_name not in data:
        return list(default)
    value = data[field_name]
    if value is None:
        raise HccDomainError(f"{field_name} cannot be None", code="invalid_list", field=field_name)
    if not isinstance(value, list):
        raise HccDomainError(f"{field_name} must be a list", code="invalid_list", field=field_name)
    return list(value)


def _require_dict_value(value: Any, field_name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise HccDomainError(f"{field_name} must be an object", code="invalid_object", field=field_name)
    return dict(value)


def _required_dict_field(data: dict[str, Any], field_name: str) -> dict[str, Any]:
    if field_name not in data:
        raise HccDomainError(f"{field_name} is required", code="missing_field", field=field_name)
    return _require_dict_value(data[field_name], field_name)


def _optional_dict_field(data: dict[str, Any], field_name: str, *, default: dict[str, Any]) -> dict[str, Any]:
    if field_name not in data:
        return dict(default)
    if data[field_name] is None:
        raise HccDomainError(f"{field_name} cannot be None", code="invalid_object", field=field_name)
    return _require_dict_value(data[field_name], field_name)


def _reject_unknown_fields(data: dict[str, Any], allowed_fields: set[str], class_name: str) -> None:
    _require_dict_value(data, class_name)
    unknown = sorted(set(data) - allowed_fields)
    if unknown:
        raise HccDomainError(
            f"{class_name} contains unknown field(s)",
            code="unknown_field",
            details={"unknown": unknown},
        )


def _required_str(data: dict[str, Any], field_name: str) -> str:
    if field_name not in data:
        raise HccDomainError(f"{field_name} is required", code="missing_field", field=field_name)
    value = data[field_name]
    if not isinstance(value, str) or not value.strip():
        raise HccDomainError(f"{field_name} must be a non-empty string", code="invalid_string", field=field_name)
    return value


def _optional_str_field(data: dict[str, Any], field_name: str, *, default: str | None = None) -> str | None:
    if field_name not in data:
        return default
    value = data[field_name]
    if value is None:
        return None
    if not isinstance(value, str):
        raise HccDomainError(f"{field_name} must be a string", code="invalid_string", field=field_name)
    return value


def _required_bool(data: dict[str, Any], field_name: str) -> bool:
    if field_name not in data:
        raise HccDomainError(f"{field_name} is required", code="missing_field", field=field_name)
    value = data[field_name]
    if not isinstance(value, bool):
        raise HccDomainError(f"{field_name} must be a strict bool", code="invalid_bool", field=field_name)
    return value


def _optional_bool_field(data: dict[str, Any], field_name: str, *, default: bool) -> bool:
    if field_name not in data:
        return default
    return _required_bool(data, field_name)


def _require_finite_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HccDomainError(f"{field_name} must be a finite number", code="invalid_number", field=field_name)
    numeric = float(value)
    if not math.isfinite(numeric):
        raise HccDomainError(f"{field_name} must be finite", code="invalid_number", field=field_name)
    return numeric


def _required_float(data: dict[str, Any], field_name: str) -> float:
    if field_name not in data:
        raise HccDomainError(f"{field_name} is required", code="missing_field", field=field_name)
    return _require_finite_number(data[field_name], field_name)


def _optional_float_field(data: dict[str, Any], field_name: str, *, default: float) -> float:
    if field_name not in data:
        return default
    return _required_float(data, field_name)


def _require_int_value(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise HccDomainError(f"{field_name} must be an integer", code="invalid_integer", field=field_name)
    return value


def _required_int(data: dict[str, Any], field_name: str) -> int:
    if field_name not in data:
        raise HccDomainError(f"{field_name} is required", code="missing_field", field=field_name)
    return _require_int_value(data[field_name], field_name)


def _optional_int_field(data: dict[str, Any], field_name: str, *, default: int) -> int:
    if field_name not in data:
        return default
    return _required_int(data, field_name)


def _require_probability(value: Any, field_name: str) -> None:
    numeric = _require_finite_number(value, field_name)
    if not 0.0 <= numeric <= 1.0:
        raise HccDomainError(f"{field_name} must be between 0 and 1", code="invalid_probability", field=field_name)


def _require_known_features(values: list[str], field_name: str) -> None:
    unknown = sorted(set(values) - set(HCC_FEATURE_NAMES))
    if unknown:
        raise HccDomainError(
            f"{field_name} contains unknown HCC feature(s)",
            code="unknown_feature",
            field=field_name,
            details={"unknown": unknown},
        )


def _require_literal(value: str, expected: str, field_name: str) -> None:
    if not isinstance(value, str):
        raise HccDomainError(
            f"{field_name} must be a string literal",
            code="invalid_safety_text",
            field=field_name,
        )
    if value != expected:
        raise HccDomainError(
            f"{field_name} must use the centralized HCC safety text",
            code="invalid_safety_text",
            field=field_name,
        )


def _require_iso_datetime(value: Any, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise HccDomainError(f"{field_name} must be an ISO 8601 string", code="invalid_datetime", field=field_name)
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise HccDomainError(
            f"{field_name} must be a valid ISO 8601 datetime",
            code="invalid_datetime",
            field=field_name,
        ) from exc


def _from_optional_dict(data: dict[str, Any], field_name: str, factory: Any) -> Any:
    if field_name not in data or data[field_name] is None:
        return None
    return factory(_require_dict_value(data[field_name], field_name))


def _task_mode(value: HccTaskMode | str) -> HccTaskMode:
    try:
        return value if isinstance(value, HccTaskMode) else HccTaskMode(str(value))
    except ValueError as exc:
        raise HccDomainError("invalid HCC task mode", code="invalid_task_mode", field="mode") from exc


def _domain_error_from_dict(data: dict[str, Any]) -> HccDomainError:
    _reject_unknown_fields(data, {"code", "message", "field", "details"}, "HccDomainError")
    return HccDomainError(
        _optional_str_field(data, "message", default="") or "",
        code=_optional_str_field(data, "code", default="hcc_domain_error") or "hcc_domain_error",
        field=_optional_str_field(data, "field"),
        details=_optional_dict_field(data, "details", default={}),
    )
