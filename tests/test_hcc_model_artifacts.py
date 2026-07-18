import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from reasoning_agent_template.hcc_contracts import HCC_FEATURE_NAMES, HccDomainError
from reasoning_agent_template.hcc_model_artifacts import (
    EXPECTED_CLASS_LABELS,
    EXPECTED_CLASS_ORDER,
    EXPECTED_MANIFEST_VERSION,
    EXPECTED_MODEL_FAMILY,
    EXPECTED_MODEL_IDENTIFIER,
    EXPECTED_PIPELINE_STEPS,
    EXPECTED_POSITIVE_CLASS,
    HccModelArtifactManifest,
    ValidatedHccModelArtifact,
    compute_sha256,
    load_hcc_model_manifest,
    validate_hcc_model_artifact,
)


MODEL_BYTES = b"fake trusted hcc model bytes"


def write_fixture(root: Path, *, artifact_name: str = "hcc_rf_pipeline.joblib") -> tuple[Path, Path, dict]:
    artifact = root / artifact_name
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_bytes(MODEL_BYTES)
    manifest = valid_manifest(artifact_name=artifact_name, artifact=artifact)
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest_path, artifact, manifest


def valid_manifest(*, artifact_name: str = "hcc_rf_pipeline.joblib", artifact: Path | None = None) -> dict:
    content = MODEL_BYTES if artifact is None else artifact.read_bytes()
    return {
        "manifest_version": EXPECTED_MANIFEST_VERSION,
        "model_identifier": EXPECTED_MODEL_IDENTIFIER,
        "model_version": "synthetic-rf-v1",
        "model_family": EXPECTED_MODEL_FAMILY,
        "artifact_format": "joblib",
        "artifact_filename": artifact_name,
        "artifact_sha256": compute_bytes_sha256(content),
        "artifact_size_bytes": len(content),
        "feature_order": list(HCC_FEATURE_NAMES),
        "class_order": list(EXPECTED_CLASS_ORDER),
        "positive_class": EXPECTED_POSITIVE_CLASS,
        "class_labels": dict(EXPECTED_CLASS_LABELS),
        "decision_threshold": 0.5,
        "pipeline_steps": list(EXPECTED_PIPELINE_STEPS),
        "python_version": "3.11.0",
        "numpy_version": "1.26.0",
        "scikit_learn_version": "1.4.0",
        "joblib_version": "1.3.0",
        "training_data_use": "synthetic",
        "training_seed": 42,
        "created_at": "2026-07-18T00:00:00Z",
    }


def compute_bytes_sha256(content: bytes) -> str:
    import hashlib

    return hashlib.sha256(content).hexdigest()


class HccModelArtifactTests(unittest.TestCase):
    def test_valid_manifest_and_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path, artifact, _manifest = write_fixture(root)

            validated = validate_hcc_model_artifact(manifest_path=manifest_path, trusted_root=root)

        self.assertIsInstance(validated, ValidatedHccModelArtifact)
        self.assertEqual(validated.artifact_path.name, artifact.name)
        self.assertEqual(validated.verified_sha256, compute_bytes_sha256(MODEL_BYTES))
        self.assertEqual(validated.verified_size_bytes, len(MODEL_BYTES))

    def test_manifest_round_trip(self):
        manifest = HccModelArtifactManifest.from_dict(valid_manifest())
        encoded = json.dumps(manifest.to_dict(), sort_keys=True)

        restored = HccModelArtifactManifest.from_dict(json.loads(encoded))

        self.assertEqual(restored, manifest)

    def test_manifest_rejects_unknown_field(self):
        data = valid_manifest()
        data["extra"] = True

        with self.assertRaises(HccDomainError) as raised:
            HccModelArtifactManifest.from_dict(data)

        self.assertEqual(raised.exception.code, "artifact_manifest_unknown_field")

    def test_manifest_rejects_missing_required_field(self):
        data = valid_manifest()
        del data["model_version"]

        with self.assertRaises(HccDomainError) as raised:
            HccModelArtifactManifest.from_dict(data)

        self.assertEqual(raised.exception.code, "artifact_manifest_invalid")

    def test_manifest_rejects_invalid_sha256(self):
        for value in ("abc", "A" * 64, "g" * 64):
            with self.subTest(value=value):
                data = valid_manifest()
                data["artifact_sha256"] = value
                with self.assertRaises(HccDomainError) as raised:
                    HccModelArtifactManifest.from_dict(data)
                self.assertEqual(raised.exception.code, "artifact_manifest_invalid")

    def test_manifest_rejects_bool_for_integer_fields(self):
        for field in ("manifest_version", "artifact_size_bytes", "positive_class", "training_seed"):
            with self.subTest(field=field):
                data = valid_manifest()
                data[field] = True
                with self.assertRaises(HccDomainError) as raised:
                    HccModelArtifactManifest.from_dict(data)
                self.assertEqual(raised.exception.code, "artifact_manifest_invalid")

    def test_manifest_rejects_invalid_timestamp(self):
        data = valid_manifest()
        data["created_at"] = "not-a-date"

        with self.assertRaises(HccDomainError) as raised:
            HccModelArtifactManifest.from_dict(data)

        self.assertEqual(raised.exception.code, "artifact_manifest_invalid")

    def test_manifest_rejects_wrong_feature_order(self):
        data = valid_manifest()
        data["feature_order"] = list(reversed(HCC_FEATURE_NAMES))

        with self.assertRaises(HccDomainError) as raised:
            HccModelArtifactManifest.from_dict(data)

        self.assertEqual(raised.exception.code, "artifact_feature_order_mismatch")

    def test_manifest_rejects_wrong_class_order(self):
        data = valid_manifest()
        data["class_order"] = [1, 0]

        with self.assertRaises(HccDomainError) as raised:
            HccModelArtifactManifest.from_dict(data)

        self.assertEqual(raised.exception.code, "artifact_class_order_mismatch")

    def test_manifest_rejects_wrong_positive_class(self):
        data = valid_manifest()
        data["positive_class"] = 0

        with self.assertRaises(HccDomainError) as raised:
            HccModelArtifactManifest.from_dict(data)

        self.assertEqual(raised.exception.code, "artifact_class_order_mismatch")

    def test_manifest_rejects_wrong_model_identifier(self):
        data = valid_manifest()
        data["model_identifier"] = "other"

        with self.assertRaises(HccDomainError) as raised:
            HccModelArtifactManifest.from_dict(data)

        self.assertEqual(raised.exception.code, "artifact_identifier_mismatch")

    def test_validator_rejects_wrong_expected_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path, _artifact, _manifest = write_fixture(root)
            with self.assertRaises(HccDomainError) as raised:
                validate_hcc_model_artifact(
                    manifest_path=manifest_path,
                    trusted_root=root,
                    expected_model_version="different",
                )

        self.assertEqual(raised.exception.code, "artifact_version_mismatch")

    def test_validator_rejects_missing_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path, artifact, _manifest = write_fixture(root)
            artifact.unlink()
            with self.assertRaises(HccDomainError) as raised:
                validate_hcc_model_artifact(manifest_path=manifest_path, trusted_root=root)

        self.assertEqual(raised.exception.code, "artifact_missing")

    def test_validator_rejects_artifact_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact_dir = root / "artifact-dir"
            artifact_dir.mkdir()
            data = valid_manifest(artifact_name="artifact-dir")
            data["artifact_size_bytes"] = 1
            data["artifact_sha256"] = "0" * 64
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(HccDomainError) as raised:
                validate_hcc_model_artifact(manifest_path=manifest_path, trusted_root=root)

        self.assertEqual(raised.exception.code, "artifact_not_file")

    def test_validator_rejects_size_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path, _artifact, data = write_fixture(root)
            data["artifact_size_bytes"] = len(MODEL_BYTES) + 1
            manifest_path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(HccDomainError) as raised:
                validate_hcc_model_artifact(manifest_path=manifest_path, trusted_root=root)

        self.assertEqual(raised.exception.code, "artifact_size_mismatch")

    def test_validator_rejects_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path, _artifact, data = write_fixture(root)
            data["artifact_sha256"] = "0" * 64
            manifest_path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(HccDomainError) as raised:
                validate_hcc_model_artifact(manifest_path=manifest_path, trusted_root=root)

        self.assertEqual(raised.exception.code, "artifact_hash_mismatch")

    def test_validator_rejects_absolute_artifact_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path, artifact, data = write_fixture(root)
            data["artifact_filename"] = str(artifact.resolve())
            manifest_path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(HccDomainError) as raised:
                validate_hcc_model_artifact(manifest_path=manifest_path, trusted_root=root)

        self.assertEqual(raised.exception.code, "artifact_path_escape")

    def test_validator_rejects_parent_path_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path, _artifact, data = write_fixture(root)
            data["artifact_filename"] = "../escape.joblib"
            manifest_path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(HccDomainError) as raised:
                validate_hcc_model_artifact(manifest_path=manifest_path, trusted_root=root)

        self.assertEqual(raised.exception.code, "artifact_path_escape")

    def test_validator_rejects_manifest_outside_trusted_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "trusted"
            root.mkdir()
            outside = base / "outside"
            outside.mkdir()
            manifest_path, _artifact, _manifest = write_fixture(outside)
            with self.assertRaises(HccDomainError) as raised:
                validate_hcc_model_artifact(manifest_path=manifest_path, trusted_root=root)

        self.assertEqual(raised.exception.code, "artifact_manifest_outside_trusted_root")

    def test_validator_rejects_symlink_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "trusted"
            outside = base / "outside"
            root.mkdir()
            outside.mkdir()
            target = outside / "outside.joblib"
            target.write_bytes(MODEL_BYTES)
            link = root / "linked.joblib"
            try:
                link.symlink_to(target)
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f"symlink creation is unavailable: {exc}")
            data = valid_manifest(artifact_name="linked.joblib", artifact=target)
            manifest_path = root / "manifest.json"
            manifest_path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(HccDomainError) as raised:
                validate_hcc_model_artifact(manifest_path=manifest_path, trusted_root=root)

        self.assertEqual(raised.exception.code, "artifact_path_escape")

    def test_validator_does_not_modify_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path, artifact, _manifest = write_fixture(root)
            before = artifact.read_bytes()

            validate_hcc_model_artifact(manifest_path=manifest_path, trusted_root=root)

            self.assertEqual(artifact.read_bytes(), before)

    def test_validated_result_is_json_serializable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path, _artifact, _manifest = write_fixture(root)
            validated = validate_hcc_model_artifact(manifest_path=manifest_path, trusted_root=root)

            encoded = json.dumps(validated.to_dict(), sort_keys=True)

        self.assertEqual(json.loads(encoded)["verified_sha256"], compute_bytes_sha256(MODEL_BYTES))

    def test_module_does_not_import_joblib_sklearn_numpy_or_shap(self):
        source = Path("src/reasoning_agent_template/hcc_model_artifacts.py").read_text(encoding="utf-8")

        self.assertNotIn("import joblib", source)
        self.assertNotIn("import sklearn", source)
        self.assertNotIn("import numpy", source)
        self.assertNotIn("import shap", source)

    def test_validation_does_not_deserialize_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path, _artifact, _manifest = write_fixture(root)
            with patch("pickle.load", side_effect=AssertionError("pickle.load must not run")):
                validated = validate_hcc_model_artifact(manifest_path=manifest_path, trusted_root=root)

        self.assertEqual(validated.verified_size_bytes, len(MODEL_BYTES))

    def test_validation_does_not_create_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path, _artifact, _manifest = write_fixture(root)
            before = {path.relative_to(root) for path in root.rglob("*")}

            validate_hcc_model_artifact(manifest_path=manifest_path, trusted_root=root)

            after = {path.relative_to(root) for path in root.rglob("*")}
            self.assertEqual(after, before)

    def test_compute_sha256_reads_file_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bytes.bin"
            path.write_bytes(b"abc")

            digest = compute_sha256(path)

        self.assertEqual(digest, compute_bytes_sha256(b"abc"))

    def test_trusted_root_must_exist_and_be_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path, artifact, _manifest = write_fixture(root)
            with self.assertRaises(HccDomainError) as missing:
                validate_hcc_model_artifact(manifest_path=manifest_path, trusted_root=root / "missing")
            with self.assertRaises(HccDomainError) as not_directory:
                validate_hcc_model_artifact(manifest_path=manifest_path, trusted_root=artifact)

        self.assertEqual(missing.exception.code, "artifact_trusted_root_invalid")
        self.assertEqual(not_directory.exception.code, "artifact_trusted_root_invalid")

    def test_load_manifest_rejects_invalid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text("{not-json", encoding="utf-8")

            with self.assertRaises(HccDomainError) as raised:
                load_hcc_model_manifest(path)

        self.assertEqual(raised.exception.code, "artifact_manifest_invalid")

    def test_validator_rejects_wrong_expected_identifier(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path, _artifact, _manifest = write_fixture(root)

            with self.assertRaises(HccDomainError) as raised:
                validate_hcc_model_artifact(
                    manifest_path=manifest_path,
                    trusted_root=root,
                    expected_model_identifier="other",
                )

        self.assertEqual(raised.exception.code, "artifact_identifier_mismatch")

    def test_validation_does_not_access_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path, _artifact, _manifest = write_fixture(root)
            before_env = dict(os.environ)

            validate_hcc_model_artifact(manifest_path=manifest_path, trusted_root=root)

        self.assertEqual(os.environ, before_env)


if __name__ == "__main__":
    unittest.main()
