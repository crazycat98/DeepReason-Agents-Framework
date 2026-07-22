from __future__ import annotations

"""Checkpoint-safe NodeResult record contracts.

This module defines pure data conversion helpers between in-memory
``NodeResult`` objects and checkpoint-ready node result records. It does not
read or write checkpoint files, resume workflows, execute tools, or provide a
reference storage backend.
"""

import json
import re
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Mapping

from reasoning_agent_template.models import (
    NodeResult,
    NodeResultError,
    stable_hash,
)


CHECKPOINT_NODE_RESULT_RECORD_VERSION = 1
DEFAULT_MAX_INLINE_OUTPUT_BYTES = 262_144

CHECKPOINT_NODE_RESULT_INVALID = "checkpoint_node_result_invalid"
CHECKPOINT_NODE_RESULT_VERSION_UNSUPPORTED = "checkpoint_node_result_version_unsupported"
CHECKPOINT_NODE_RESULT_NODE_ID_INVALID = "checkpoint_node_result_node_id_invalid"
CHECKPOINT_NODE_RESULT_STATUS_INVALID = "checkpoint_node_result_status_invalid"
CHECKPOINT_NODE_RESULT_MODE_INVALID = "checkpoint_node_result_mode_invalid"
CHECKPOINT_NODE_RESULT_SENSITIVITY_INVALID = "checkpoint_node_result_sensitivity_invalid"
CHECKPOINT_NODE_RESULT_POLICY_VIOLATION = "checkpoint_node_result_policy_violation"
CHECKPOINT_NODE_RESULT_OUTPUT_INVALID = "checkpoint_node_result_output_invalid"
CHECKPOINT_NODE_RESULT_OUTPUT_TOO_LARGE = "checkpoint_node_result_output_too_large"
CHECKPOINT_NODE_RESULT_HASH_INVALID = "checkpoint_node_result_hash_invalid"
CHECKPOINT_NODE_RESULT_HASH_MISMATCH = "checkpoint_node_result_hash_mismatch"
CHECKPOINT_NODE_RESULT_SCHEMA_HASH_INVALID = "checkpoint_node_result_schema_hash_invalid"
CHECKPOINT_NODE_RESULT_TIMESTAMP_INVALID = "checkpoint_node_result_timestamp_invalid"
CHECKPOINT_NODE_RESULT_REFERENCE_INVALID = "checkpoint_node_result_reference_invalid"
CHECKPOINT_NODE_RESULT_REFERENCE_WRITER_REQUIRED = "checkpoint_node_result_reference_writer_required"
CHECKPOINT_NODE_RESULT_REFERENCE_WRITER_FAILED = "checkpoint_node_result_reference_writer_failed"
CHECKPOINT_NODE_RESULT_REFERENCE_READER_REQUIRED = "checkpoint_node_result_reference_reader_required"
CHECKPOINT_NODE_RESULT_REFERENCE_READER_FAILED = "checkpoint_node_result_reference_reader_failed"
CHECKPOINT_NODE_RESULT_NOT_RESTORABLE = "checkpoint_node_result_not_restorable"
CHECKPOINT_NODE_RESULT_LIMIT_INVALID = "checkpoint_node_result_limit_invalid"

_STATUSES = frozenset({"completed", "failed", "skipped"})
_SENSITIVITIES = frozenset({"public", "internal", "sensitive"})
_STORAGE_KINDS = frozenset({"none", "hash", "inline", "reference"})
_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
_REFERENCE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_FIELDS = frozenset(
    {
        "record_version",
        "node_id",
        "status",
        "sensitivity",
        "storage_kind",
        "created_at",
        "output_hash",
        "output_schema_hash",
        "has_inline_output",
        "inline_output",
        "output_reference",
    }
)


class CheckpointNodeResultError(ValueError):
    def __init__(self, message: str, *, code: str = CHECKPOINT_NODE_RESULT_INVALID, field: str | None = None):
        super().__init__(f"{code}: {message}")
        self.message = message
        self.code = code
        self.field = field


@dataclass(frozen=True, repr=False, init=False)
class CheckpointNodeResultRecord:
    record_version: int
    node_id: str
    status: str
    sensitivity: str
    storage_kind: str
    created_at: str
    output_hash: str | None
    output_schema_hash: str | None
    has_inline_output: bool
    output_reference: str | None
    _inline_output_json: str | None = field(repr=False, compare=False)

    def __init__(
        self,
        *,
        record_version: int,
        node_id: str,
        status: str,
        sensitivity: str,
        storage_kind: str,
        created_at: str,
        output_hash: str | None,
        output_schema_hash: str | None,
        has_inline_output: bool,
        inline_output: Any | None,
        output_reference: str | None,
    ):
        if isinstance(record_version, bool) or not isinstance(record_version, int):
            raise CheckpointNodeResultError(
                "record version must be an integer",
                code=CHECKPOINT_NODE_RESULT_VERSION_UNSUPPORTED,
                field="record_version",
            )
        if record_version != CHECKPOINT_NODE_RESULT_RECORD_VERSION:
            raise CheckpointNodeResultError(
                "checkpoint node result record version is unsupported",
                code=CHECKPOINT_NODE_RESULT_VERSION_UNSUPPORTED,
                field="record_version",
            )
        _require_literal(status, _STATUSES, "status", CHECKPOINT_NODE_RESULT_STATUS_INVALID)
        _require_literal(sensitivity, _SENSITIVITIES, "sensitivity", CHECKPOINT_NODE_RESULT_SENSITIVITY_INVALID)
        _require_literal(storage_kind, _STORAGE_KINDS, "storage_kind", CHECKPOINT_NODE_RESULT_MODE_INVALID)
        if not isinstance(has_inline_output, bool):
            raise CheckpointNodeResultError(
                "has_inline_output must be boolean",
                code=CHECKPOINT_NODE_RESULT_INVALID,
                field="has_inline_output",
            )
        _require_optional_sha256(output_schema_hash, "output_schema_hash", CHECKPOINT_NODE_RESULT_SCHEMA_HASH_INVALID)
        _validate_storage_fields(
            storage_kind=storage_kind,
            sensitivity=sensitivity,
            output_hash=output_hash,
            has_inline_output=has_inline_output,
            inline_output=inline_output,
            output_reference=output_reference,
        )

        inline_json: str | None = None
        normalized_created_at = _validate_identity_fields(
            node_id=node_id,
            status=status,
            sensitivity=sensitivity,
            storage_kind=storage_kind,
            created_at=created_at,
            output_schema_hash=output_schema_hash,
        )
        if storage_kind == "inline":
            validated = _node_result_from_parts(
                node_id=node_id,
                status=status,
                output=inline_output,
                output_hash=output_hash,
                output_schema_hash=output_schema_hash,
                sensitivity=sensitivity,
                persist="inline",
                created_at=created_at,
            )
            inline_json = _canonical_json_text(validated.output)
            normalized_created_at = validated.created_at

        object.__setattr__(self, "record_version", record_version)
        object.__setattr__(self, "node_id", node_id)
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "sensitivity", sensitivity)
        object.__setattr__(self, "storage_kind", storage_kind)
        object.__setattr__(self, "created_at", normalized_created_at)
        object.__setattr__(self, "output_hash", output_hash)
        object.__setattr__(self, "output_schema_hash", output_schema_hash)
        object.__setattr__(self, "has_inline_output", has_inline_output)
        object.__setattr__(self, "output_reference", output_reference)
        object.__setattr__(self, "_inline_output_json", inline_json)

    @property
    def inline_output(self) -> Any | None:
        if self._inline_output_json is None:
            return None
        return json.loads(self._inline_output_json)

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_version": self.record_version,
            "node_id": self.node_id,
            "status": self.status,
            "sensitivity": self.sensitivity,
            "storage_kind": self.storage_kind,
            "created_at": self.created_at,
            "output_hash": self.output_hash,
            "output_schema_hash": self.output_schema_hash,
            "has_inline_output": self.has_inline_output,
            "inline_output": self.inline_output,
            "output_reference": self.output_reference,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CheckpointNodeResultRecord":
        if not isinstance(data, dict):
            raise CheckpointNodeResultError("record must be an object", field="record")
        unknown = sorted(set(data) - _FIELDS)
        if unknown:
            raise CheckpointNodeResultError("record contains unknown field(s)", field="record")
        missing = sorted(_FIELDS - set(data))
        if missing:
            raise CheckpointNodeResultError("record is missing required field(s)", field="record")
        return cls(
            record_version=data["record_version"],
            node_id=data["node_id"],
            status=data["status"],
            sensitivity=data["sensitivity"],
            storage_kind=data["storage_kind"],
            created_at=data["created_at"],
            output_hash=data["output_hash"],
            output_schema_hash=data["output_schema_hash"],
            has_inline_output=data["has_inline_output"],
            inline_output=data["inline_output"],
            output_reference=data["output_reference"],
        )

    def safe_to_dict(self) -> dict[str, Any]:
        return {
            "record_version": self.record_version,
            "node_id": self.node_id,
            "status": self.status,
            "sensitivity": self.sensitivity,
            "storage_kind": self.storage_kind,
            "created_at": self.created_at,
            "output_hash": self.output_hash,
            "output_schema_hash": self.output_schema_hash,
            "has_inline_output": self.has_inline_output,
            "has_output_reference": self.output_reference is not None,
            "potentially_restorable": self.storage_kind in {"inline", "reference"},
        }

    def __repr__(self) -> str:
        return (
            "CheckpointNodeResultRecord("
            f"record_version={self.record_version!r}, "
            f"node_id={self.node_id!r}, "
            f"status={self.status!r}, "
            f"sensitivity={self.sensitivity!r}, "
            f"storage_kind={self.storage_kind!r}, "
            f"created_at={self.created_at!r}, "
            f"output_hash={self.output_hash!r}, "
            f"output_schema_hash={self.output_schema_hash!r}, "
            f"has_inline_output={self.has_inline_output!r}, "
            f"has_output_reference={self.output_reference is not None!r}"
            ")"
        )


def snapshot_node_result(
    result: NodeResult,
    *,
    reference_writer: Callable[[Any, Mapping[str, Any]], str] | None = None,
    max_inline_output_bytes: int = DEFAULT_MAX_INLINE_OUTPUT_BYTES,
) -> CheckpointNodeResultRecord:
    if type(result) is not NodeResult:
        raise CheckpointNodeResultError("result must be a NodeResult", field="result")
    _require_positive_int(max_inline_output_bytes, "max_inline_output_bytes")
    metadata = _metadata_for_result(result)
    if result.persist == "none":
        return CheckpointNodeResultRecord(
            record_version=CHECKPOINT_NODE_RESULT_RECORD_VERSION,
            node_id=result.node_id,
            status=result.status,
            sensitivity=result.sensitivity,
            storage_kind="none",
            created_at=result.created_at,
            output_hash=None,
            output_schema_hash=result.output_schema_hash,
            has_inline_output=False,
            inline_output=None,
            output_reference=None,
        )
    if result.persist == "hash":
        return CheckpointNodeResultRecord(
            record_version=CHECKPOINT_NODE_RESULT_RECORD_VERSION,
            node_id=result.node_id,
            status=result.status,
            sensitivity=result.sensitivity,
            storage_kind="hash",
            created_at=result.created_at,
            output_hash=result.output_hash,
            output_schema_hash=result.output_schema_hash,
            has_inline_output=False,
            inline_output=None,
            output_reference=None,
        )
    if result.persist == "inline":
        if result.sensitivity == "sensitive":
            raise CheckpointNodeResultError(
                "sensitive output must not persist inline",
                code=CHECKPOINT_NODE_RESULT_POLICY_VIOLATION,
                field="sensitivity",
            )
        if result.output_size_bytes > max_inline_output_bytes:
            raise CheckpointNodeResultError(
                "inline output exceeds size limit",
                code=CHECKPOINT_NODE_RESULT_OUTPUT_TOO_LARGE,
                field="inline_output",
            )
        return CheckpointNodeResultRecord(
            record_version=CHECKPOINT_NODE_RESULT_RECORD_VERSION,
            node_id=result.node_id,
            status=result.status,
            sensitivity=result.sensitivity,
            storage_kind="inline",
            created_at=result.created_at,
            output_hash=result.output_hash,
            output_schema_hash=result.output_schema_hash,
            has_inline_output=True,
            inline_output=result.output,
            output_reference=None,
        )
    if result.persist == "reference":
        if reference_writer is None:
            raise CheckpointNodeResultError(
                "reference writer is required",
                code=CHECKPOINT_NODE_RESULT_REFERENCE_WRITER_REQUIRED,
                field="reference_writer",
            )
        try:
            reference_id = reference_writer(result.output, MappingProxyType(dict(metadata)))
        except Exception as exc:
            raise CheckpointNodeResultError(
                "reference writer failed",
                code=CHECKPOINT_NODE_RESULT_REFERENCE_WRITER_FAILED,
                field="reference_writer",
            ) from exc
        reference_id = _require_reference_id(reference_id)
        return CheckpointNodeResultRecord(
            record_version=CHECKPOINT_NODE_RESULT_RECORD_VERSION,
            node_id=result.node_id,
            status=result.status,
            sensitivity=result.sensitivity,
            storage_kind="reference",
            created_at=result.created_at,
            output_hash=result.output_hash,
            output_schema_hash=result.output_schema_hash,
            has_inline_output=False,
            inline_output=None,
            output_reference=reference_id,
        )
    raise CheckpointNodeResultError("storage mode is unsupported", code=CHECKPOINT_NODE_RESULT_MODE_INVALID, field="storage_kind")


def restore_node_result(
    record: CheckpointNodeResultRecord,
    *,
    reference_reader: Callable[[str, Mapping[str, Any]], Any] | None = None,
) -> NodeResult:
    if type(record) is not CheckpointNodeResultRecord:
        raise CheckpointNodeResultError("record must be a CheckpointNodeResultRecord", field="record")
    if record.storage_kind in {"none", "hash"}:
        raise CheckpointNodeResultError(
            "checkpoint node result record is not restorable",
            code=CHECKPOINT_NODE_RESULT_NOT_RESTORABLE,
            field="storage_kind",
        )
    if record.storage_kind == "inline":
        return _restore_from_output(record, record.inline_output)
    if record.storage_kind == "reference":
        if reference_reader is None:
            raise CheckpointNodeResultError(
                "reference reader is required",
                code=CHECKPOINT_NODE_RESULT_REFERENCE_READER_REQUIRED,
                field="reference_reader",
            )
        try:
            output = reference_reader(record.output_reference or "", MappingProxyType(_metadata_for_record(record)))
        except Exception as exc:
            raise CheckpointNodeResultError(
                "reference reader failed",
                code=CHECKPOINT_NODE_RESULT_REFERENCE_READER_FAILED,
                field="reference_reader",
            ) from exc
        return _restore_from_output(record, output)
    raise CheckpointNodeResultError("storage mode is unsupported", code=CHECKPOINT_NODE_RESULT_MODE_INVALID, field="storage_kind")


def _restore_from_output(record: CheckpointNodeResultRecord, output: Any) -> NodeResult:
    return _node_result_from_parts(
        node_id=record.node_id,
        status=record.status,
        output=output,
        output_hash=record.output_hash,
        output_schema_hash=record.output_schema_hash,
        sensitivity=record.sensitivity,
        persist=record.storage_kind,
        created_at=record.created_at,
    )


def _validate_storage_fields(
    *,
    storage_kind: str,
    sensitivity: str,
    output_hash: str | None,
    has_inline_output: bool,
    inline_output: Any | None,
    output_reference: str | None,
) -> None:
    if storage_kind == "none":
        if output_hash is not None or has_inline_output or inline_output is not None or output_reference is not None:
            raise CheckpointNodeResultError("none records must not contain output storage fields", code=CHECKPOINT_NODE_RESULT_MODE_INVALID)
        return
    if storage_kind == "hash":
        _require_sha256(output_hash, "output_hash", CHECKPOINT_NODE_RESULT_HASH_INVALID)
        if has_inline_output or inline_output is not None or output_reference is not None:
            raise CheckpointNodeResultError("hash records must not contain output data", code=CHECKPOINT_NODE_RESULT_MODE_INVALID)
        return
    if storage_kind == "inline":
        _require_sha256(output_hash, "output_hash", CHECKPOINT_NODE_RESULT_HASH_INVALID)
        if sensitivity == "sensitive":
            raise CheckpointNodeResultError(
                "sensitive output must not persist inline",
                code=CHECKPOINT_NODE_RESULT_POLICY_VIOLATION,
                field="sensitivity",
            )
        if not has_inline_output:
            raise CheckpointNodeResultError("inline records must declare inline output", code=CHECKPOINT_NODE_RESULT_MODE_INVALID)
        if output_reference is not None:
            raise CheckpointNodeResultError("inline records must not contain output reference", code=CHECKPOINT_NODE_RESULT_MODE_INVALID)
        return
    if storage_kind == "reference":
        _require_sha256(output_hash, "output_hash", CHECKPOINT_NODE_RESULT_HASH_INVALID)
        if has_inline_output or inline_output is not None:
            raise CheckpointNodeResultError("reference records must not contain inline output", code=CHECKPOINT_NODE_RESULT_MODE_INVALID)
        _require_reference_id(output_reference)


def _validate_identity_fields(
    *,
    node_id: str,
    status: str,
    sensitivity: str,
    storage_kind: str,
    created_at: str,
    output_schema_hash: str | None,
) -> str:
    result = _node_result_from_parts(
        node_id=node_id,
        status=status,
        output=None,
        output_hash=stable_hash("null"),
        output_schema_hash=output_schema_hash,
        sensitivity=sensitivity,
        persist=storage_kind,
        created_at=created_at,
    )
    return result.created_at


def _node_result_from_parts(
    *,
    node_id: str,
    status: str,
    output: Any,
    output_hash: str | None,
    output_schema_hash: str | None,
    sensitivity: str,
    persist: str,
    created_at: str,
) -> NodeResult:
    if output_hash is None:
        raise CheckpointNodeResultError("output hash is required", code=CHECKPOINT_NODE_RESULT_HASH_INVALID, field="output_hash")
    try:
        return NodeResult.from_dict(
            {
                "node_id": node_id,
                "status": status,
                "output": output,
                "output_hash": output_hash,
                "output_schema_hash": output_schema_hash,
                "sensitivity": sensitivity,
                "persist": persist,
                "created_at": created_at,
            }
        )
    except NodeResultError as exc:
        raise CheckpointNodeResultError(
            _safe_node_result_message(exc),
            code=_map_node_result_error_code(exc),
            field=exc.field,
        ) from exc


def _metadata_for_result(result: NodeResult) -> dict[str, Any]:
    return {
        "node_id": result.node_id,
        "status": result.status,
        "sensitivity": result.sensitivity,
        "output_hash": result.output_hash,
        "output_schema_hash": result.output_schema_hash,
        "created_at": result.created_at,
    }


def _metadata_for_record(record: CheckpointNodeResultRecord) -> dict[str, Any]:
    return {
        "node_id": record.node_id,
        "status": record.status,
        "sensitivity": record.sensitivity,
        "output_hash": record.output_hash,
        "output_schema_hash": record.output_schema_hash,
        "created_at": record.created_at,
    }


def _canonical_json_text(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise CheckpointNodeResultError(
            "output must be JSON compatible",
            code=CHECKPOINT_NODE_RESULT_OUTPUT_INVALID,
            field="inline_output",
        ) from exc


def _require_literal(value: Any, allowed: frozenset[str], field_name: str, code: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise CheckpointNodeResultError("field value is not allowed", code=code, field=field_name)
    return value


def _require_sha256(value: Any, field_name: str, code: str) -> str:
    if not isinstance(value, str) or _SHA256_HEX.fullmatch(value) is None:
        raise CheckpointNodeResultError("expected sha256 hex digest", code=code, field=field_name)
    return value


def _require_optional_sha256(value: Any, field_name: str, code: str) -> str | None:
    if value is None:
        return None
    return _require_sha256(value, field_name, code)


def _require_reference_id(value: Any) -> str:
    if not isinstance(value, str) or _REFERENCE_ID.fullmatch(value) is None:
        raise CheckpointNodeResultError(
            "reference id is invalid",
            code=CHECKPOINT_NODE_RESULT_REFERENCE_INVALID,
            field="output_reference",
        )
    return value


def _require_positive_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise CheckpointNodeResultError(
            "expected positive integer limit",
            code=CHECKPOINT_NODE_RESULT_LIMIT_INVALID,
            field=field_name,
        )
    return value


def _map_node_result_error_code(exc: NodeResultError) -> str:
    mapping = {
        "node_result_node_id_invalid": CHECKPOINT_NODE_RESULT_NODE_ID_INVALID,
        "node_result_status_invalid": CHECKPOINT_NODE_RESULT_STATUS_INVALID,
        "node_result_output_invalid": CHECKPOINT_NODE_RESULT_OUTPUT_INVALID,
        "node_result_output_too_large": CHECKPOINT_NODE_RESULT_OUTPUT_TOO_LARGE,
        "node_result_output_hash_mismatch": CHECKPOINT_NODE_RESULT_HASH_MISMATCH,
        "node_result_schema_hash_invalid": CHECKPOINT_NODE_RESULT_SCHEMA_HASH_INVALID,
        "node_result_sensitivity_invalid": CHECKPOINT_NODE_RESULT_SENSITIVITY_INVALID,
        "node_result_persist_invalid": CHECKPOINT_NODE_RESULT_MODE_INVALID,
        "node_result_persistence_policy_violation": CHECKPOINT_NODE_RESULT_POLICY_VIOLATION,
        "node_result_timestamp_invalid": CHECKPOINT_NODE_RESULT_TIMESTAMP_INVALID,
        "node_result_limit_invalid": CHECKPOINT_NODE_RESULT_LIMIT_INVALID,
    }
    return mapping.get(exc.code, CHECKPOINT_NODE_RESULT_INVALID)


def _safe_node_result_message(exc: NodeResultError) -> str:
    messages = {
        "node_result_node_id_invalid": "node id is invalid",
        "node_result_status_invalid": "status is invalid",
        "node_result_output_invalid": "output is invalid",
        "node_result_output_too_large": "output exceeds size limit",
        "node_result_output_hash_mismatch": "output hash mismatch",
        "node_result_schema_hash_invalid": "schema hash is invalid",
        "node_result_sensitivity_invalid": "sensitivity is invalid",
        "node_result_persist_invalid": "storage mode is invalid",
        "node_result_persistence_policy_violation": "persistence policy was violated",
        "node_result_timestamp_invalid": "timestamp is invalid",
        "node_result_limit_invalid": "limit is invalid",
    }
    return messages.get(exc.code, "checkpoint node result is invalid")


__all__ = [
    "CHECKPOINT_NODE_RESULT_HASH_INVALID",
    "CHECKPOINT_NODE_RESULT_HASH_MISMATCH",
    "CHECKPOINT_NODE_RESULT_INVALID",
    "CHECKPOINT_NODE_RESULT_LIMIT_INVALID",
    "CHECKPOINT_NODE_RESULT_MODE_INVALID",
    "CHECKPOINT_NODE_RESULT_NODE_ID_INVALID",
    "CHECKPOINT_NODE_RESULT_NOT_RESTORABLE",
    "CHECKPOINT_NODE_RESULT_OUTPUT_INVALID",
    "CHECKPOINT_NODE_RESULT_OUTPUT_TOO_LARGE",
    "CHECKPOINT_NODE_RESULT_POLICY_VIOLATION",
    "CHECKPOINT_NODE_RESULT_RECORD_VERSION",
    "CHECKPOINT_NODE_RESULT_REFERENCE_INVALID",
    "CHECKPOINT_NODE_RESULT_REFERENCE_READER_FAILED",
    "CHECKPOINT_NODE_RESULT_REFERENCE_READER_REQUIRED",
    "CHECKPOINT_NODE_RESULT_REFERENCE_WRITER_FAILED",
    "CHECKPOINT_NODE_RESULT_REFERENCE_WRITER_REQUIRED",
    "CHECKPOINT_NODE_RESULT_SCHEMA_HASH_INVALID",
    "CHECKPOINT_NODE_RESULT_SENSITIVITY_INVALID",
    "CHECKPOINT_NODE_RESULT_STATUS_INVALID",
    "CHECKPOINT_NODE_RESULT_TIMESTAMP_INVALID",
    "CHECKPOINT_NODE_RESULT_VERSION_UNSUPPORTED",
    "CheckpointNodeResultError",
    "CheckpointNodeResultRecord",
    "restore_node_result",
    "snapshot_node_result",
]
