from __future__ import annotations

import json
import math
import socket
import sys
import unittest
import warnings
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from reasoning_agent_template.hcc_contracts import HCC_FEATURE_NAMES, HccPredictionResult, HccShapExplanation
from reasoning_agent_template.hcc_model_artifacts import (
    EXPECTED_CLASS_ORDER,
    EXPECTED_MODEL_IDENTIFIER,
    EXPECTED_PIPELINE_STEPS,
    EXPECTED_POSITIVE_CLASS,
    HccModelArtifactManifest,
    compute_sha256,
    load_hcc_model_manifest,
    validate_hcc_model_artifact,
)
from reasoning_agent_template.hcc_ml_tools import HCC_PREDICTION_TOOL_NAME, HCC_SHAP_TOOL_NAME
from reasoning_agent_template.plugins import PluginLoader


ROOT = Path(__file__).resolve().parents[1]
PLUGIN_ROOT = ROOT / "plugins" / "hcc"
ARTIFACT_ROOT = PLUGIN_ROOT / "artifacts" / "hcc_pathological_grade_rf"
MANIFEST_PATH = ARTIFACT_ROOT / "manifest.json"
ARTIFACT_PATH = ARTIFACT_ROOT / "hcc_pathological_grade_rf_v1.joblib"
PLUGIN_DIR = ROOT / "plugins"

sys.path.insert(0, str(PLUGIN_ROOT))

from hcc_plugin import _load_hcc_pipeline_from_legacy_bundle  # noqa: E402


# Synthetic smoke-test data only; it is not a real patient record and does not
# claim to represent any clinical state.
SYNTHETIC_SMOKE_FEATURES = {
    "tumor_size_cm": 4.2,
    "afp_ng_ml": 1200.0,
    "alt_u_l": 55.0,
    "ast_u_l": 62.0,
    "bilirubin_umol_l": 18.0,
    "albumin_g_l": 38.0,
    "platelet_10e9_l": 145.0,
    "portal_vein_invasion": 1,
    "radiomics_entropy": 4.8,
    "radiomics_glcm_contrast": 92.0,
}


class HccRealModelArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = load_hcc_model_manifest(MANIFEST_PATH)
        cls.validated = validate_hcc_model_artifact(
            manifest_path=MANIFEST_PATH,
            trusted_root=ARTIFACT_ROOT,
        )

    def test_manifest_strictly_parses(self):
        self.assertIsInstance(self.manifest, HccModelArtifactManifest)
        self.assertEqual(self.manifest.manifest_version, 1)
        self.assertEqual(self.manifest.model_identifier, EXPECTED_MODEL_IDENTIFIER)

    def test_artifact_file_exists(self):
        self.assertTrue(ARTIFACT_PATH.exists())
        self.assertTrue(ARTIFACT_PATH.is_file())

    def test_artifact_is_inside_trusted_root(self):
        ARTIFACT_PATH.resolve(strict=True).relative_to(ARTIFACT_ROOT.resolve(strict=True))
        MANIFEST_PATH.resolve(strict=True).relative_to(ARTIFACT_ROOT.resolve(strict=True))

    def test_artifact_is_not_symlink_escape(self):
        self.assertFalse(ARTIFACT_PATH.is_symlink())
        self.assertFalse(MANIFEST_PATH.is_symlink())

    def test_artifact_size_matches_manifest(self):
        self.assertEqual(ARTIFACT_PATH.stat().st_size, self.manifest.artifact_size_bytes)
        self.assertEqual(self.validated.verified_size_bytes, self.manifest.artifact_size_bytes)

    def test_artifact_sha256_matches_manifest(self):
        self.assertEqual(compute_sha256(ARTIFACT_PATH), self.manifest.artifact_sha256)
        self.assertEqual(self.validated.verified_sha256, self.manifest.artifact_sha256)

    def test_manifest_task_is_pathological_grade(self):
        self.assertEqual(self.manifest.model_identifier, "hcc_pathological_grade_rf")
        self.assertEqual(self.manifest.model_family, "random_forest_classifier")
        self.assertEqual(self.manifest.training_data_use, "synthetic")

    def test_manifest_records_sklearn_version_difference_and_smoke_scope(self):
        sklearn_metadata = self.manifest.scikit_learn_version

        self.assertIn("artifact=1.8.0", sklearn_metadata)
        self.assertIn("validated_runtime=1.7.2", sklearn_metadata)
        self.assertIn("scope=prediction_shap_plugin_smoke_only", sklearn_metadata)
        self.assertIn("no_cross_version_compatibility_claim", sklearn_metadata)
        self.assertIn("no_clinical_validation_claim", sklearn_metadata)
        self.assertIn("prefer_artifact_version_for_deployment", sklearn_metadata)

    def test_feature_order_is_fixed_ten_features(self):
        self.assertEqual(self.manifest.feature_order, HCC_FEATURE_NAMES)
        self.assertEqual(len(self.manifest.feature_order), 10)

    def test_classes_and_positive_class_are_fixed(self):
        self.assertEqual(self.manifest.class_order, EXPECTED_CLASS_ORDER)
        self.assertEqual(self.manifest.positive_class, EXPECTED_POSITIVE_CLASS)

    def test_pipeline_structure_validation_passes(self):
        model = self._load_model()

        self.assertEqual(list(model.named_steps.keys()), EXPECTED_PIPELINE_STEPS)
        self.assertEqual(type(model.named_steps["scaler"]).__name__, "StandardScaler")
        self.assertEqual(type(model.named_steps["rf"]).__name__, "RandomForestClassifier")
        self.assertEqual(model.n_features_in_, len(HCC_FEATURE_NAMES))

    def test_prediction_smoke_succeeds(self):
        prediction = self._predict(SYNTHETIC_SMOKE_FEATURES)

        self.assertIn(prediction["label"], {"synthetic_high_pathology_grade", "synthetic_low_or_intermediate_grade"})
        self.assertProbability(prediction["probability_high_grade"])
        self.assertProbability(prediction["probability_low_or_intermediate"])

    def test_prediction_accepts_boolean_and_integer_portal_vein_invasion(self):
        integer_prediction = self._predict({**SYNTHETIC_SMOKE_FEATURES, "portal_vein_invasion": 1})
        boolean_prediction = self._predict({**SYNTHETIC_SMOKE_FEATURES, "portal_vein_invasion": True})

        self.assertIn(integer_prediction["label"], {"synthetic_high_pathology_grade", "synthetic_low_or_intermediate_grade"})
        self.assertIn(boolean_prediction["label"], {"synthetic_high_pathology_grade", "synthetic_low_or_intermediate_grade"})
        self.assertAlmostEqual(
            integer_prediction["probability_high_grade"],
            boolean_prediction["probability_high_grade"],
            places=12,
        )

    def test_prediction_provenance_matches_existing_schema(self):
        prediction = HccPredictionResult.from_dict(self._predict(SYNTHETIC_SMOKE_FEATURES)).to_dict()

        self.assertEqual(prediction["features_used"], HCC_FEATURE_NAMES)
        self.assertEqual(prediction["provenance"]["model_name"], EXPECTED_MODEL_IDENTIFIER)
        self.assertIn(self.manifest.artifact_sha256, prediction["provenance"]["artifact_id"])

    def test_prediction_repeated_calls_are_deterministic_for_stable_fields(self):
        first = self._predict(SYNTHETIC_SMOKE_FEATURES)
        second = self._predict(SYNTHETIC_SMOKE_FEATURES)

        self.assertEqual(first["label"], second["label"])
        self.assertEqual(first["provenance"]["input_hash"], second["provenance"]["input_hash"])
        self.assertEqual(first["provenance"]["artifact_id"], second["provenance"]["artifact_id"])
        self.assertEqual(first["features_used"], second["features_used"])
        self.assertAlmostEqual(first["probability_high_grade"], second["probability_high_grade"], places=12)
        self.assertAlmostEqual(
            first["probability_low_or_intermediate"],
            second["probability_low_or_intermediate"],
            places=12,
        )

    def test_shap_smoke_succeeds(self):
        prediction = self._predict(SYNTHETIC_SMOKE_FEATURES)
        explanation = self._shap(SYNTHETIC_SMOKE_FEATURES, prediction)

        self.assertEqual(explanation["method"], "shap.TreeExplainer")
        self.assertEqual(explanation["target_class"], "synthetic_high_pathology_grade")
        self.assertGreater(len(explanation["top_features"]), 0)

    def test_shap_uses_same_artifact_identity_as_prediction(self):
        prediction = self._predict(SYNTHETIC_SMOKE_FEATURES)
        explanation = self._shap(SYNTHETIC_SMOKE_FEATURES, prediction)

        self.assertEqual(explanation["provenance"]["artifact_id"], prediction["provenance"]["artifact_id"])
        self.assertEqual(explanation["provenance"]["input_hash"], prediction["provenance"]["input_hash"])

    def test_shap_feature_names_and_values_are_json_plain(self):
        prediction = self._predict(SYNTHETIC_SMOKE_FEATURES)
        explanation = HccShapExplanation.from_dict(self._shap(SYNTHETIC_SMOKE_FEATURES, prediction)).to_dict()

        names = [item["feature"] for item in explanation["top_features"]]
        self.assertTrue(set(names).issubset(set(HCC_FEATURE_NAMES)))
        for item in explanation["top_features"]:
            self.assertIs(type(item["shap_value"]), float)
            self.assertTrue(math.isfinite(item["shap_value"]))
        self.assertEqual(json.loads(json.dumps(explanation, sort_keys=True)), explanation)

    def test_shap_repeated_calls_are_deterministic_for_stable_fields(self):
        prediction = self._predict(SYNTHETIC_SMOKE_FEATURES)
        first = self._shap(SYNTHETIC_SMOKE_FEATURES, prediction)
        second = self._shap(SYNTHETIC_SMOKE_FEATURES, prediction)

        self.assertEqual(self._stable_shap(first), self._stable_shap(second))

    def test_plugin_tools_use_bound_real_artifact_without_path_override(self):
        loader = PluginLoader(PLUGIN_DIR, workspace_root=ROOT)
        prediction_tool = loader.resolve_tool(HCC_PREDICTION_TOOL_NAME)
        shap_tool = loader.resolve_tool(HCC_SHAP_TOOL_NAME)

        self.assertEqual(prediction_tool.risk_level, "medium")
        self.assertEqual(shap_tool.risk_level, "medium")
        self.assertIsNone(prediction_tool.approval_action)
        self.assertIsNone(shap_tool.approval_action)
        self.assertNotIn("model_path", json.dumps(prediction_tool.input_schema))
        self.assertNotIn("model_path", json.dumps(shap_tool.input_schema))
        prediction = self._run_no_network(lambda: prediction_tool.action({"features": deepcopy(SYNTHETIC_SMOKE_FEATURES)}))
        explanation = self._run_no_network(
            lambda: shap_tool.action({"features": deepcopy(SYNTHETIC_SMOKE_FEATURES), "prediction": prediction})
        )
        self.assertEqual(explanation["provenance"]["artifact_id"], prediction["provenance"]["artifact_id"])

    def test_completeness_and_structured_result_do_not_load_model(self):
        loader = PluginLoader(PLUGIN_DIR, workspace_root=ROOT)
        completeness_tool = loader.resolve_tool("hcc_check_feature_completeness")
        structured_tool = loader.resolve_tool("hcc_build_structured_case_result")

        with patch("importlib.import_module", side_effect=AssertionError("ML imports must not run")):
            completeness = completeness_tool.action({"features": deepcopy(SYNTHETIC_SMOKE_FEATURES)})
            self.assertTrue(completeness["complete"])
        self.assertEqual(structured_tool.risk_level, "low")

    def test_prediction_and_shap_do_not_write_artifact_directory(self):
        before = self._artifact_tree()
        prediction = self._predict(SYNTHETIC_SMOKE_FEATURES)
        self._shap(SYNTHETIC_SMOKE_FEATURES, prediction)
        after = self._artifact_tree()

        self.assertEqual(after, before)

    def _predict(self, features: dict) -> dict:
        loader = PluginLoader(PLUGIN_DIR, workspace_root=ROOT)
        tool = loader.resolve_tool(HCC_PREDICTION_TOOL_NAME)
        return self._run_no_network(lambda: tool.action({"features": deepcopy(features)}))

    def _shap(self, features: dict, prediction: dict) -> dict:
        loader = PluginLoader(PLUGIN_DIR, workspace_root=ROOT)
        tool = loader.resolve_tool(HCC_SHAP_TOOL_NAME)
        return self._run_no_network(lambda: tool.action({"features": deepcopy(features), "prediction": deepcopy(prediction)}))

    def _load_model(self):
        return self._capture_expected_sklearn_version_warnings(
            lambda: _load_hcc_pipeline_from_legacy_bundle(self.validated)
        )

    def _run_no_network(self, callback):
        return self._capture_expected_sklearn_version_warnings(
            lambda: self._run_with_network_blocked(callback)
        )

    def _run_with_network_blocked(self, callback):
        with patch.object(socket, "create_connection", side_effect=AssertionError("network access is not allowed")):
            return callback()

    def _capture_expected_sklearn_version_warnings(self, callback):
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            result = callback()
        warning_names = {item.category.__name__ for item in captured}
        self.assertTrue(warning_names.issubset({"InconsistentVersionWarning"}))
        self.assertIn("InconsistentVersionWarning", warning_names)
        return result

    def _artifact_tree(self) -> dict[str, tuple[int, str]]:
        return {
            str(path.relative_to(ARTIFACT_ROOT)): (path.stat().st_size, compute_sha256(path))
            for path in ARTIFACT_ROOT.rglob("*")
            if path.is_file()
        }

    def _stable_shap(self, explanation: dict) -> dict:
        return {
            "base_value": explanation["base_value"],
            "top_features": [
                {
                    "feature": item["feature"],
                    "value": item["value"],
                    "shap_value": item["shap_value"],
                    "direction": item["direction"],
                }
                for item in explanation["top_features"]
            ],
            "artifact_id": explanation["provenance"]["artifact_id"],
            "input_hash": explanation["provenance"]["input_hash"],
        }

    def assertProbability(self, value: float) -> None:
        self.assertIs(type(value), float)
        self.assertTrue(math.isfinite(value))
        self.assertGreaterEqual(value, 0.0)
        self.assertLessEqual(value, 1.0)


if __name__ == "__main__":
    unittest.main()
