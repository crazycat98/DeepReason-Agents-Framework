from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from reasoning_agent_template.hcc_contracts import HCC_FEATURE_NAMES, HccDomainError
from reasoning_agent_template.models import utc_now


EXPECTED_MANIFEST_VERSION = 1
EXPECTED_MODEL_IDENTIFIER = "hcc_pathological_grade_rf"
EXPECTED_MODEL_FAMILY = "random_forest_classifier"
EXPECTED_ARTIFACT_FORMAT = "joblib"
EXPECTED_CLASS_ORDER = [0, 1]
EXPECTED_POSITIVE_CLASS = 1
EXPECTED_CLASS_LABELS = {
    "0": "synthetic_low_or_intermediate_pathology_grade",
    "1": "synthetic_high_pathology_grade",
}
EXPECTED_PIPELINE_STEPS = ["scaler", "rf"]
EXPECTED_TRAINING_DATA_USE = "synthetic"

_MANIFEST_FIELDS = {
    "manifest_version",
    "model_identifier",
    "model_version",
    "model_family",
    "artifact_format",
    "artifact_filename",
    "artifact_sha256",
    "artifact_size_bytes",
    "feature_order",
    "class_order",
    "positive_class",
    "class_labels",
    "decision_threshold",
    "pipeline_steps",
    "python_version",
    "numpy_version",
    "scikit_learn_version",
    "joblib_version",
    "training_data_use",
    "training_seed",
    "created_at",
}
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class HccModelArtifactManifest:
    """Loading-precondition manifest for an HCC model artifact.

    joblib and pickle formats are executable deserialization boundaries. This
    manifest verifies bytes and compatibility metadata before any later loading
    step; it does not prove clinical validity and does not load, train, or
    download models.
    """

    manifest_version: int
    model_identifier: str
    model_version: str
    model_family: str
    artifact_format: str
    artifact_filename: str
    artifact_sha256: str
    artifact_size_bytes: int
    feature_order: list[str]
    class_order: list[int]
    positive_class: int
    class_labels: dict[str, str]
    decision_threshold: float
    pipeline_steps: list[str]
    python_version: str
    numpy_version: str
    scikit_learn_version: str
    joblib_version: str
    training_data_use: str
    training_seed: int
    created_at: str

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _require_exact_int(
            self.manifest_version,
            EXPECTED_MANIFEST_VERSION,
            "manifest_version",
            code="artifact_manifest_invalid",
        )
        _require_literal(
            self.model_identifier,
            EXPECTED_MODEL_IDENTIFIER,
            "model_identifier",
            code="artifact_identifier_mismatch",
        )
        _require_non_empty_string(self.model_version, "model_version")
        _require_literal(
            self.model_family,
            EXPECTED_MODEL_FAMILY,
            "model_family",
            code="artifact_manifest_invalid",
        )
        _require_literal(
            self.artifact_format,
            EXPECTED_ARTIFACT_FORMAT,
            "artifact_format",
            code="artifact_manifest_invalid",
        )
        _require_non_empty_string(self.artifact_filename, "artifact_filename")
        _require_sha256(self.artifact_sha256, "artifact_sha256")
        _require_positive_int(self.artifact_size_bytes, "artifact_size_bytes")
        if self.feature_order != HCC_FEATURE_NAMES:
            raise HccDomainError(
                "HCC model artifact feature_order does not match the contract",
                code="artifact_feature_order_mismatch",
                field="feature_order",
                details={"expected": list(HCC_FEATURE_NAMES), "value": list(self.feature_order)},
            )
        if self.class_order != EXPECTED_CLASS_ORDER:
            raise HccDomainError(
                "HCC model artifact class_order must be [0, 1]",
                code="artifact_class_order_mismatch",
                field="class_order",
                details={"expected": EXPECTED_CLASS_ORDER, "value": list(self.class_order)},
            )
        _require_exact_int(
            self.positive_class,
            EXPECTED_POSITIVE_CLASS,
            "positive_class",
            code="artifact_class_order_mismatch",
        )
        if self.class_labels != EXPECTED_CLASS_LABELS:
            raise HccDomainError(
                "HCC model artifact class_labels are not the expected synthetic labels",
                code="artifact_class_order_mismatch",
                field="class_labels",
                details={"expected": dict(EXPECTED_CLASS_LABELS), "value": dict(self.class_labels)},
            )
        _require_probability(self.decision_threshold, "decision_threshold")
        if self.pipeline_steps != EXPECTED_PIPELINE_STEPS:
            raise HccDomainError(
                "HCC model artifact pipeline_steps must be ['scaler', 'rf']",
                code="artifact_manifest_invalid",
                field="pipeline_steps",
                details={"expected": EXPECTED_PIPELINE_STEPS, "value": list(self.pipeline_steps)},
            )
        _require_non_empty_string(self.python_version, "python_version")
        _require_non_empty_string(self.numpy_version, "numpy_version")
        _require_non_empty_string(self.scikit_learn_version, "scikit_learn_version")
        _require_non_empty_string(self.joblib_version, "joblib_version")
        _require_literal(
            self.training_data_use,
            EXPECTED_TRAINING_DATA_USE,
            "training_data_use",
            code="artifact_manifest_invalid",
        )
        _require_non_negative_int(self.training_seed, "training_seed")
        _require_iso_datetime(self.created_at, "created_at")

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest_version": self.manifest_version,
            "model_identifier": self.model_identifier,
            "model_version": self.model_version,
            "model_family": self.model_family,
            "artifact_format": self.artifact_format,
            "artifact_filename": self.artifact_filename,
            "artifact_sha256": self.artifact_sha256,
            "artifact_size_bytes": self.artifact_size_bytes,
            "feature_order": list(self.feature_order),
            "class_order": list(self.class_order),
            "positive_class": self.positive_class,
            "class_labels": dict(self.class_labels),
            "decision_threshold": self.decision_threshold,
            "pipeline_steps": list(self.pipeline_steps),
            "python_version": self.python_version,
            "numpy_version": self.numpy_version,
            "scikit_learn_version": self.scikit_learn_version,
            "joblib_version": self.joblib_version,
            "training_data_use": self.training_data_use,
            "training_seed": self.training_seed,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HccModelArtifactManifest":
        if not isinstance(data, dict):
            raise HccDomainError(
                "HCC model manifest must be a JSON object",
                code="artifact_manifest_invalid",
            )
        unknown = sorted(set(data) - _MANIFEST_FIELDS)
        if unknown:
            raise HccDomainError(
                "HCC model manifest contains unknown field(s)",
                code="artifact_manifest_unknown_field",
                details={"unknown": unknown},
            )
        missing = sorted(_MANIFEST_FIELDS - set(data))
        if missing:
            raise HccDomainError(
                "HCC model manifest missing required field(s)",
                code="artifact_manifest_invalid",
                details={"missing": missing},
            )
        return cls(
            manifest_version=_required_int(data, "manifest_version"),
            model_identifier=_required_str(data, "model_identifier"),
            model_version=_required_str(data, "model_version"),
            model_family=_required_str(data, "model_family"),
            artifact_format=_required_str(data, "artifact_format"),
            artifact_filename=_required_str(data, "artifact_filename"),
            artifact_sha256=_required_str(data, "artifact_sha256"),
            artifact_size_bytes=_required_int(data, "artifact_size_bytes"),
            feature_order=_required_str_list(data, "feature_order"),
            class_order=_required_int_list(data, "class_order"),
            positive_class=_required_int(data, "positive_class"),
            class_labels=_required_str_dict(data, "class_labels"),
            decision_threshold=_required_float(data, "decision_threshold"),
            pipeline_steps=_required_str_list(data, "pipeline_steps"),
            python_version=_required_str(data, "python_version"),
            numpy_version=_required_str(data, "numpy_version"),
            scikit_learn_version=_required_str(data, "scikit_learn_version"),
            joblib_version=_required_str(data, "joblib_version"),
            training_data_use=_required_str(data, "training_data_use"),
            training_seed=_required_int(data, "training_seed"),
            created_at=_required_str(data, "created_at"),
        )


@dataclass(frozen=True)
class ValidatedHccModelArtifact:
    manifest: HccModelArtifactManifest
    manifest_path: Path
    artifact_path: Path
    verified_sha256: str
    verified_size_bytes: int
    trusted_root: Path
    validation_timestamp: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest": self.manifest.to_dict(),
            "manifest_path": str(self.manifest_path),
            "artifact_path": str(self.artifact_path),
            "verified_sha256": self.verified_sha256,
            "verified_size_bytes": self.verified_size_bytes,
            "trusted_root": str(self.trusted_root),
            "validation_timestamp": self.validation_timestamp,
        }


def load_hcc_model_manifest(manifest_path: Path | str) -> HccModelArtifactManifest:
    path = Path(manifest_path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HccDomainError(
            "HCC model manifest is not valid JSON",
            code="artifact_manifest_invalid",
            field="manifest_path",
        ) from exc
    except OSError as exc:
        raise HccDomainError(
            "HCC model manifest cannot be read",
            code="artifact_manifest_invalid",
            field="manifest_path",
        ) from exc
    return HccModelArtifactManifest.from_dict(raw)


def validate_hcc_model_artifact(
    *,
    manifest_path: Path | str,
    trusted_root: Path | str,
    expected_model_identifier: str = EXPECTED_MODEL_IDENTIFIER,
    expected_model_version: str | None = None,
) -> ValidatedHccModelArtifact:
    root = _resolve_trusted_root(trusted_root)
    manifest_resolved = _resolve_existing_path(manifest_path, "manifest_path")
    _require_inside_root(
        manifest_resolved,
        root,
        code="artifact_manifest_outside_trusted_root",
        field="manifest_path",
    )
    if not manifest_resolved.is_file():
        raise HccDomainError(
            "HCC model manifest path must be a file",
            code="artifact_manifest_invalid",
            field="manifest_path",
        )

    manifest = load_hcc_model_manifest(manifest_resolved)
    if manifest.model_identifier != expected_model_identifier:
        raise HccDomainError(
            "HCC model artifact identifier does not match expectation",
            code="artifact_identifier_mismatch",
            field="model_identifier",
            details={"expected": expected_model_identifier, "value": manifest.model_identifier},
        )
    if expected_model_version is not None and manifest.model_version != expected_model_version:
        raise HccDomainError(
            "HCC model artifact version does not match expectation",
            code="artifact_version_mismatch",
            field="model_version",
            details={"expected": expected_model_version, "value": manifest.model_version},
        )

    artifact_path = _artifact_path(root, manifest.artifact_filename)
    if not artifact_path.exists():
        raise HccDomainError(
            "HCC model artifact file is missing",
            code="artifact_missing",
            field="artifact_filename",
        )
    artifact_resolved = artifact_path.resolve(strict=True)
    _require_inside_root(
        artifact_resolved,
        root,
        code="artifact_path_escape",
        field="artifact_filename",
    )
    if not artifact_resolved.is_file():
        raise HccDomainError(
            "HCC model artifact path must be a regular file",
            code="artifact_not_file",
            field="artifact_filename",
        )

    verified_size = artifact_resolved.stat().st_size
    if verified_size != manifest.artifact_size_bytes:
        raise HccDomainError(
            "HCC model artifact size does not match manifest",
            code="artifact_size_mismatch",
            field="artifact_size_bytes",
            details={"expected": manifest.artifact_size_bytes, "value": verified_size},
        )

    verified_sha256 = compute_sha256(artifact_resolved)
    if verified_sha256 != manifest.artifact_sha256:
        raise HccDomainError(
            "HCC model artifact SHA-256 does not match manifest",
            code="artifact_hash_mismatch",
            field="artifact_sha256",
            details={"expected": manifest.artifact_sha256, "value": verified_sha256},
        )

    return ValidatedHccModelArtifact(
        manifest=manifest,
        manifest_path=manifest_resolved,
        artifact_path=artifact_resolved,
        verified_sha256=verified_sha256,
        verified_size_bytes=verified_size,
        trusted_root=root,
        validation_timestamp=utc_now(),
    )


def compute_sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_trusted_root(value: Path | str) -> Path:
    root = Path(value)
    try:
        resolved = root.resolve(strict=True)
    except OSError as exc:
        raise HccDomainError(
            "HCC trusted artifact root must exist",
            code="artifact_trusted_root_invalid",
            field="trusted_root",
        ) from exc
    if not resolved.is_dir():
        raise HccDomainError(
            "HCC trusted artifact root must be a directory",
            code="artifact_trusted_root_invalid",
            field="trusted_root",
        )
    return resolved


def _resolve_existing_path(value: Path | str, field_name: str) -> Path:
    try:
        return Path(value).resolve(strict=True)
    except OSError as exc:
        raise HccDomainError(
            f"{field_name} must exist",
            code="artifact_manifest_invalid",
            field=field_name,
        ) from exc


def _artifact_path(root: Path, filename: str) -> Path:
    raw_path = Path(filename)
    if raw_path.is_absolute():
        raise HccDomainError(
            "HCC model artifact filename must be relative",
            code="artifact_path_escape",
            field="artifact_filename",
        )
    if ".." in raw_path.parts:
        raise HccDomainError(
            "HCC model artifact filename cannot contain parent directory traversal",
            code="artifact_path_escape",
            field="artifact_filename",
        )
    candidate = root / raw_path
    try:
        candidate.resolve(strict=False).relative_to(root)
    except ValueError as exc:
        raise HccDomainError(
            "HCC model artifact path escapes trusted root",
            code="artifact_path_escape",
            field="artifact_filename",
        ) from exc
    return candidate


def _require_inside_root(path: Path, root: Path, *, code: str, field: str) -> None:
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise HccDomainError(
            "HCC model artifact path is outside trusted root",
            code=code,
            field=field,
        ) from exc


def _required_str(data: dict[str, Any], field_name: str) -> str:
    value = data[field_name]
    if not isinstance(value, str) or not value:
        raise HccDomainError(
            f"{field_name} must be a non-empty string",
            code="artifact_manifest_invalid",
            field=field_name,
        )
    return value


def _required_int(data: dict[str, Any], field_name: str) -> int:
    value = data[field_name]
    if isinstance(value, bool) or not isinstance(value, int):
        raise HccDomainError(
            f"{field_name} must be an integer",
            code="artifact_manifest_invalid",
            field=field_name,
        )
    return value


def _required_float(data: dict[str, Any], field_name: str) -> float:
    value = data[field_name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise HccDomainError(
            f"{field_name} must be a finite number",
            code="artifact_manifest_invalid",
            field=field_name,
        )
    numeric = float(value)
    if not math.isfinite(numeric):
        raise HccDomainError(
            f"{field_name} must be finite",
            code="artifact_manifest_invalid",
            field=field_name,
        )
    return numeric


def _required_str_list(data: dict[str, Any], field_name: str) -> list[str]:
    value = data[field_name]
    if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
        raise HccDomainError(
            f"{field_name} must be a list of non-empty strings",
            code="artifact_manifest_invalid",
            field=field_name,
        )
    return list(value)


def _required_int_list(data: dict[str, Any], field_name: str) -> list[int]:
    value = data[field_name]
    if not isinstance(value, list) or any(isinstance(item, bool) or not isinstance(item, int) for item in value):
        raise HccDomainError(
            f"{field_name} must be a list of integers",
            code="artifact_manifest_invalid",
            field=field_name,
        )
    return list(value)


def _required_str_dict(data: dict[str, Any], field_name: str) -> dict[str, str]:
    value = data[field_name]
    if not isinstance(value, dict):
        raise HccDomainError(
            f"{field_name} must be an object",
            code="artifact_manifest_invalid",
            field=field_name,
        )
    result: dict[str, str] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not isinstance(item, str) or not item:
            raise HccDomainError(
                f"{field_name} must map strings to non-empty strings",
                code="artifact_manifest_invalid",
                field=field_name,
            )
        result[key] = item
    return result


def _require_non_empty_string(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value:
        raise HccDomainError(
            f"{field_name} must be a non-empty string",
            code="artifact_manifest_invalid",
            field=field_name,
        )


def _require_literal(value: str, expected: str, field_name: str, *, code: str) -> None:
    if value != expected:
        raise HccDomainError(
            f"{field_name} does not match expected value",
            code=code,
            field=field_name,
            details={"expected": expected, "value": value},
        )


def _require_exact_int(value: int, expected: int, field_name: str, *, code: str) -> None:
    if isinstance(value, bool) or value != expected:
        raise HccDomainError(
            f"{field_name} does not match expected value",
            code=code,
            field=field_name,
            details={"expected": expected, "value": value},
        )


def _require_positive_int(value: int, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise HccDomainError(
            f"{field_name} must be a positive integer",
            code="artifact_manifest_invalid",
            field=field_name,
        )


def _require_non_negative_int(value: int, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise HccDomainError(
            f"{field_name} must be a non-negative integer",
            code="artifact_manifest_invalid",
            field=field_name,
        )


def _require_probability(value: float, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise HccDomainError(
            f"{field_name} must be a finite number",
            code="artifact_manifest_invalid",
            field=field_name,
        )
    if not 0.0 <= float(value) <= 1.0:
        raise HccDomainError(
            f"{field_name} must be between 0 and 1",
            code="artifact_manifest_invalid",
            field=field_name,
        )


def _require_sha256(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise HccDomainError(
            f"{field_name} must be a canonical lowercase SHA-256 hex digest",
            code="artifact_manifest_invalid",
            field=field_name,
        )


def _require_iso_datetime(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value:
        raise HccDomainError(
            f"{field_name} must be an ISO 8601 string",
            code="artifact_manifest_invalid",
            field=field_name,
        )
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise HccDomainError(
            f"{field_name} must be a valid ISO 8601 string",
            code="artifact_manifest_invalid",
            field=field_name,
        ) from exc
