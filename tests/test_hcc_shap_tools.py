import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from reasoning_agent_template.hcc_contracts import HCC_FEATURE_NAMES, HccDomainError
from reasoning_agent_template.hcc_ml_tools import (
    HCC_PREDICTION_TOOL_NAME,
    HCC_SHAP_TOOL_NAME,
    HCC_SHAP_TOOL_VERSION,
    create_hcc_shap_explanation_tool,
    default_hcc_shap_backend,
    hcc_explain_prediction_with_shap,
    hcc_predict_pathological_grade,
)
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
)


MODEL_BYTES = b"fake hcc shap artifact"


def complete_features() -> dict:
    return {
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


def manifest() -> HccModelArtifactManifest:
    return HccModelArtifactManifest(
        manifest_version=EXPECTED_MANIFEST_VERSION,
        model_identifier=EXPECTED_MODEL_IDENTIFIER,
        model_version="synthetic-rf-v1",
        model_family=EXPECTED_MODEL_FAMILY,
        artifact_format="joblib",
        artifact_filename="hcc_rf_pipeline.joblib",
        artifact_sha256="0" * 64,
        artifact_size_bytes=len(MODEL_BYTES),
        feature_order=list(HCC_FEATURE_NAMES),
        class_order=list(EXPECTED_CLASS_ORDER),
        positive_class=EXPECTED_POSITIVE_CLASS,
        class_labels=dict(EXPECTED_CLASS_LABELS),
        decision_threshold=0.5,
        pipeline_steps=list(EXPECTED_PIPELINE_STEPS),
        python_version="3.11.0",
        numpy_version="1.26.0",
        scikit_learn_version="1.4.0",
        joblib_version="1.3.0",
        training_data_use="synthetic",
        training_seed=42,
        created_at="2026-07-18T00:00:00Z",
    )


def validated_artifact(root: Path, custom_manifest: HccModelArtifactManifest | None = None) -> ValidatedHccModelArtifact:
    artifact = root / "hcc_rf_pipeline.joblib"
    artifact.write_bytes(MODEL_BYTES)
    manifest_path = root / "manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")
    return ValidatedHccModelArtifact(
        manifest=custom_manifest or manifest(),
        manifest_path=manifest_path,
        artifact_path=artifact,
        verified_sha256="0" * 64,
        verified_size_bytes=len(MODEL_BYTES),
        trusted_root=root,
        validation_timestamp="2026-07-18T00:00:00Z",
    )


class FakeValidator:
    def __init__(self, validated=None, error: Exception | None = None, order: list[str] | None = None):
        self.validated = validated
        self.error = error
        self.calls = []
        self.order = order

    def __call__(self, **kwargs):
        if self.order is not None:
            self.order.append("validator")
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.validated


class FakeLoader:
    def __init__(self, model=None, error: Exception | None = None, order: list[str] | None = None):
        self.model = model or FakePipeline()
        self.error = error
        self.calls = []
        self.order = order

    def __call__(self, validated):
        if self.order is not None:
            self.order.append("loader")
        self.calls.append(validated)
        if self.error is not None:
            raise self.error
        return self.model


class FakeScaler:
    def __init__(self):
        self.transform_calls = []

    def transform(self, matrix):
        self.transform_calls.append(matrix)
        return matrix


class FakeEstimator:
    def __init__(self, classes=None):
        self.classes_ = list(EXPECTED_CLASS_ORDER if classes is None else classes)


class FakePipeline:
    def __init__(self, probabilities=None, classes=None, step_names=None):
        names = list(EXPECTED_PIPELINE_STEPS if step_names is None else step_names)
        self.scaler = FakeScaler()
        final = FakeEstimator(classes=classes)
        self.named_steps = {names[0]: self.scaler, names[-1]: final}
        self.probabilities = [[0.3, 0.7]] if probabilities is None else probabilities
        self.predict_calls = []

    def predict_proba(self, matrix):
        self.predict_calls.append(matrix)
        return self.probabilities


class FakeShapBackend:
    def __init__(
        self,
        values=None,
        base_values=None,
        error: Exception | None = None,
        order: list[str] | None = None,
        target_class: int | None = 1,
    ):
        self.values = [[0.1, -0.4, 0.3, 0.2, -0.05, 0.01, -0.7, 0.6, 0.5, -0.2]] if values is None else values
        self.base_values = [0.4, 0.6] if base_values is None else base_values
        self.error = error
        self.calls = []
        self.order = order
        self.target_class = target_class

    def __call__(self, model, input_matrix, validated, class_order):
        if self.order is not None:
            self.order.append("shap")
        self.calls.append((model, input_matrix, validated, class_order))
        if self.error is not None:
            raise self.error
        output = {"values": self.values, "base_values": self.base_values}
        if self.target_class is not None:
            output["target_class"] = self.target_class
        return output


class FakeExplanationValues:
    def __init__(self, values, base_values=None):
        self.values = values
        self.base_values = base_values


class HccShapToolTests(unittest.TestCase):
    def _valid_prediction(self, root: Path, validated: ValidatedHccModelArtifact, model=None, features=None):
        return hcc_predict_pathological_grade(
            {"features": features or complete_features()},
            trusted_root=root,
            manifest_path=root / "manifest.json",
            artifact_validator=FakeValidator(validated),
            model_loader=FakeLoader(model or FakePipeline()),
        )

    def _run_shap(self, model=None, validator=None, loader=None, shap_backend=None, payload=None, top_n=5):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            validated = validated_artifact(root)
            model = model or FakePipeline()
            prediction = self._valid_prediction(root, validated, model=FakePipeline())
            validator = validator or FakeValidator(validated)
            loader = loader or FakeLoader(model)
            shap_backend = shap_backend or FakeShapBackend()
            output = hcc_explain_prediction_with_shap(
                payload or {"features": complete_features(), "prediction": prediction},
                trusted_root=root,
                manifest_path=root / "manifest.json",
                artifact_validator=validator,
                model_loader=loader,
                shap_backend=shap_backend,
                top_n=top_n,
            )
            return output, validator, loader, shap_backend, model, prediction

    def test_shap_tool_runtime_configuration(self):
        tool = create_hcc_shap_explanation_tool(
            trusted_root="trusted",
            manifest_path="manifest.json",
            model_loader=FakeLoader(),
            artifact_validator=FakeValidator(),
            shap_backend=FakeShapBackend(),
        )

        self.assertEqual(tool.name, HCC_SHAP_TOOL_NAME)
        self.assertEqual(tool.risk_level, "medium")
        self.assertIsNone(tool.approval_action)
        self.assertIsNone(tool.target_path_argument)
        self.assertIsNone(tool.approved_by)
        self.assertIn("deterministic SHAP", tool.description)
        self.assertIn("not a clinical diagnosis", tool.description)
        self.assertEqual(tool.input_schema["required"], ["features", "prediction"])
        self.assertFalse(tool.input_schema["additionalProperties"])

    def test_shap_tool_schema_excludes_model_paths(self):
        schema = create_hcc_shap_explanation_tool(
            trusted_root="trusted",
            manifest_path="manifest.json",
            model_loader=FakeLoader(),
            artifact_validator=FakeValidator(),
            shap_backend=FakeShapBackend(),
        ).input_schema
        serialized = json.dumps(schema)

        for forbidden in ("artifact_path", "joblib_path", "model_path", "manifest_path", "trusted_root", "url"):
            self.assertNotIn(forbidden, serialized)

    def test_shap_tool_accepts_valid_prediction(self):
        output, _validator, _loader, _backend, _model, prediction = self._run_shap()

        self.assertEqual(output["method"], "shap.TreeExplainer")
        self.assertEqual(output["target_class"], "synthetic_high_pathology_grade")
        self.assertEqual(output["top_n"], 5)
        self.assertEqual(output["base_value"], 0.6)
        self.assertEqual(output["provenance"]["artifact_id"], prediction["provenance"]["artifact_id"])

    def test_shap_tool_rejects_missing_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            validated = validated_artifact(root)
            prediction = self._valid_prediction(root, validated)
            with self.assertRaises(HccDomainError) as raised:
                hcc_explain_prediction_with_shap(
                    {"features": {"tumor_size_cm": 4.2}, "prediction": prediction},
                    trusted_root=root,
                    manifest_path=root / "manifest.json",
                    artifact_validator=FakeValidator(validated),
                    model_loader=FakeLoader(),
                    shap_backend=FakeShapBackend(),
                )

        self.assertEqual(raised.exception.code, "hcc_shap_features_incomplete")

    def test_shap_tool_rejects_missing_prediction(self):
        with self.assertRaises(HccDomainError) as raised:
            self._run_shap(payload={"features": complete_features()})

        self.assertEqual(raised.exception.code, "hcc_shap_payload_invalid")

    def test_shap_tool_rejects_unknown_top_level_field(self):
        with self.assertRaises(HccDomainError) as raised:
            self._run_shap(payload={"features": complete_features(), "prediction": {}, "model_path": "x"})

        self.assertEqual(raised.exception.code, "hcc_shap_payload_invalid")

    def test_shap_tool_rejects_prediction_from_llm(self):
        _output, _validator, _loader, _backend, _model, prediction = self._run_shap()
        prediction["provenance"]["source_type"] = "retrieval_source"
        prediction["provenance"]["deterministic"] = False

        with self.assertRaises(HccDomainError) as raised:
            self._run_shap(payload={"features": complete_features(), "prediction": prediction})

        self.assertEqual(raised.exception.code, "hcc_shap_prediction_invalid")

    def test_shap_tool_rejects_wrong_prediction_tool_kind(self):
        _output, _validator, _loader, _backend, _model, prediction = self._run_shap()
        prediction["provenance"]["tool_kind"] = "retrieval"

        with self.assertRaises(HccDomainError) as raised:
            self._run_shap(payload={"features": complete_features(), "prediction": prediction})

        self.assertEqual(raised.exception.code, "hcc_shap_prediction_invalid")

    def test_shap_tool_rejects_wrong_prediction_tool_name(self):
        _output, _validator, _loader, _backend, _model, prediction = self._run_shap()
        prediction["provenance"]["tool_name"] = "other_tool"

        with self.assertRaises(HccDomainError) as raised:
            self._run_shap(payload={"features": complete_features(), "prediction": prediction})

        self.assertEqual(raised.exception.code, "hcc_shap_prediction_provenance_mismatch")

    def test_shap_tool_rejects_model_version_mismatch(self):
        _output, _validator, _loader, _backend, _model, prediction = self._run_shap()
        prediction["provenance"]["model_version"] = "other"

        with self.assertRaises(HccDomainError) as raised:
            self._run_shap(payload={"features": complete_features(), "prediction": prediction})

        self.assertEqual(raised.exception.code, "hcc_shap_prediction_provenance_mismatch")

    def test_shap_tool_rejects_artifact_id_mismatch(self):
        _output, _validator, _loader, _backend, _model, prediction = self._run_shap()
        prediction["provenance"]["artifact_id"] = "different"

        with self.assertRaises(HccDomainError) as raised:
            self._run_shap(payload={"features": complete_features(), "prediction": prediction})

        self.assertEqual(raised.exception.code, "hcc_shap_prediction_artifact_mismatch")

    def test_shap_tool_rejects_input_hash_mismatch(self):
        _output, _validator, _loader, _backend, _model, prediction = self._run_shap()
        prediction["provenance"]["input_hash"] = "different"

        with self.assertRaises(HccDomainError) as raised:
            self._run_shap(payload={"features": complete_features(), "prediction": prediction})

        self.assertEqual(raised.exception.code, "hcc_shap_prediction_input_mismatch")

    def test_shap_tool_rejects_input_echo_mismatch(self):
        _output, _validator, _loader, _backend, _model, prediction = self._run_shap()
        prediction["input_echo"] = {**complete_features(), "tumor_size_cm": 4.3}

        with self.assertRaises(HccDomainError) as raised:
            self._run_shap(payload={"features": complete_features(), "prediction": prediction})

        self.assertEqual(raised.exception.code, "hcc_shap_prediction_input_mismatch")

    def test_shap_tool_rejects_feature_order_mismatch(self):
        _output, _validator, _loader, _backend, _model, prediction = self._run_shap()
        prediction["features_used"] = list(reversed(HCC_FEATURE_NAMES))

        with self.assertRaises(HccDomainError) as raised:
            self._run_shap(payload={"features": complete_features(), "prediction": prediction})

        self.assertEqual(raised.exception.code, "hcc_shap_prediction_input_mismatch")

    def test_shap_tool_rejects_modified_prediction_probability(self):
        _output, _validator, _loader, _backend, _model, prediction = self._run_shap()
        prediction["probability_high_grade"] = 0.6
        prediction["probability_low_or_intermediate"] = 0.4

        with self.assertRaises(HccDomainError) as raised:
            self._run_shap(payload={"features": complete_features(), "prediction": prediction})

        self.assertEqual(raised.exception.code, "hcc_shap_prediction_output_mismatch")

    def test_shap_tool_rejects_modified_prediction_label(self):
        _output, _validator, _loader, _backend, _model, prediction = self._run_shap()
        prediction["label"] = "synthetic_low_or_intermediate_grade"

        with self.assertRaises(HccDomainError) as raised:
            self._run_shap(payload={"features": complete_features(), "prediction": prediction})

        self.assertEqual(raised.exception.code, "hcc_shap_prediction_output_mismatch")

    def test_artifact_validation_occurs_before_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            validated = validated_artifact(root)
            prediction = self._valid_prediction(root, validated)
            order = []
            hcc_explain_prediction_with_shap(
                {"features": complete_features(), "prediction": prediction},
                trusted_root=root,
                manifest_path=root / "manifest.json",
                artifact_validator=FakeValidator(validated, order=order),
                model_loader=FakeLoader(order=order),
                shap_backend=FakeShapBackend(order=order),
            )

        self.assertEqual(order, ["validator", "loader", "shap"])

    def test_invalid_artifact_prevents_loader_and_shap(self):
        validator = FakeValidator(error=HccDomainError("bad", code="artifact_hash_mismatch"))
        loader = FakeLoader()
        backend = FakeShapBackend()

        with self.assertRaises(HccDomainError):
            self._run_shap(validator=validator, loader=loader, shap_backend=backend)

        self.assertEqual(loader.calls, [])
        self.assertEqual(backend.calls, [])

    def test_loader_receives_validated_artifact(self):
        _output, validator, loader, _backend, _model, _prediction = self._run_shap()

        self.assertIs(loader.calls[0], validator.validated)

    def test_prediction_is_recomputed_before_shap(self):
        output, _validator, _loader, backend, model, _prediction = self._run_shap()

        self.assertEqual(output["provenance"]["tool_name"], HCC_SHAP_TOOL_NAME)
        self.assertEqual(len(model.predict_calls), 1)
        self.assertEqual(len(backend.calls), 1)

    def test_prediction_mismatch_prevents_shap(self):
        model = FakePipeline(probabilities=[[0.8, 0.2]])
        backend = FakeShapBackend()

        with self.assertRaises(HccDomainError) as raised:
            self._run_shap(model=model, shap_backend=backend)

        self.assertEqual(raised.exception.code, "hcc_shap_prediction_output_mismatch")
        self.assertEqual(backend.calls, [])

    def test_missing_shap_dependency_fails_explicitly(self):
        model = FakePipeline()
        with tempfile.TemporaryDirectory() as tmp:
            validated = validated_artifact(Path(tmp))
            with patch("importlib.import_module", side_effect=ImportError("no shap")):
                with self.assertRaises(HccDomainError) as raised:
                    default_hcc_shap_backend(model, [[complete_features()[name] for name in HCC_FEATURE_NAMES]], validated, [0, 1])

        self.assertEqual(raised.exception.code, "hcc_shap_dependency_unavailable")

    def test_shap_backend_called_once(self):
        _output, _validator, _loader, backend, _model, _prediction = self._run_shap()

        self.assertEqual(len(backend.calls), 1)

    def test_shap_uses_positive_class(self):
        backend = FakeShapBackend(values=[[[0.1, 0.9] for _name in HCC_FEATURE_NAMES]], base_values=[[0.2, 0.8]])
        output, _validator, _loader, _backend, _model, _prediction = self._run_shap(shap_backend=backend, top_n=1)

        self.assertEqual(output["top_features"][0]["shap_value"], 0.9)
        self.assertEqual(output["base_value"], 0.8)

    def test_shap_preserves_feature_order(self):
        backend = FakeShapBackend(values=[[index / 100 for index in range(10)]])
        output, _validator, _loader, _backend, _model, _prediction = self._run_shap(shap_backend=backend, top_n=10)
        features_by_output = [item["feature"] for item in output["top_features"]]

        self.assertEqual(features_by_output[0], HCC_FEATURE_NAMES[-1])
        self.assertEqual(set(features_by_output), set(HCC_FEATURE_NAMES))

    def test_shap_contributions_sorted_by_absolute_value(self):
        output, _validator, _loader, _backend, _model, _prediction = self._run_shap()
        abs_values = [item["abs_shap_value"] for item in output["top_features"]]

        self.assertEqual(abs_values, sorted(abs_values, reverse=True))

    def test_shap_sort_is_stable_for_ties(self):
        backend = FakeShapBackend(values=[[0.5, -0.5, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]])
        output, _validator, _loader, _backend, _model, _prediction = self._run_shap(shap_backend=backend, top_n=2)

        self.assertEqual([item["feature"] for item in output["top_features"]], HCC_FEATURE_NAMES[:2])

    def test_shap_preserves_contribution_sign(self):
        output, _validator, _loader, _backend, _model, _prediction = self._run_shap()
        negative = [item for item in output["top_features"] if item["shap_value"] < 0][0]

        self.assertEqual(negative["direction"], "pushes_toward_low_or_intermediate")

    def test_shap_rejects_wrong_feature_count(self):
        with self.assertRaises(HccDomainError) as raised:
            self._run_shap(shap_backend=FakeShapBackend(values=[[0.1] * 9]))

        self.assertEqual(raised.exception.code, "hcc_shap_output_shape_invalid")

    def test_shap_rejects_wrong_row_count(self):
        with self.assertRaises(HccDomainError) as raised:
            self._run_shap(shap_backend=FakeShapBackend(values=[[0.1] * 10, [0.2] * 10]))

        self.assertEqual(raised.exception.code, "hcc_shap_output_shape_invalid")

    def test_shap_rejects_ambiguous_class_dimension(self):
        cases = (
            FakeShapBackend(values=[[[0.1, 0.2, 0.3] for _name in HCC_FEATURE_NAMES]]),
            FakeShapBackend(values=[[0.1] * 10], target_class=None),
        )
        for backend in cases:
            with self.subTest(backend=backend):
                with self.assertRaises(HccDomainError) as raised:
                    self._run_shap(shap_backend=backend)
                self.assertEqual(raised.exception.code, "hcc_shap_output_shape_invalid")

    def test_shap_rejects_nan_and_infinity(self):
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                with self.assertRaises(HccDomainError) as raised:
                    self._run_shap(shap_backend=FakeShapBackend(values=[[value] + [0.1] * 9]))
                self.assertEqual(raised.exception.code, "hcc_shap_value_invalid")

    def test_shap_rejects_bool_values(self):
        with self.assertRaises(HccDomainError) as raised:
            self._run_shap(shap_backend=FakeShapBackend(values=[[True] + [0.1] * 9]))

        self.assertEqual(raised.exception.code, "hcc_shap_value_invalid")

    def test_shap_rejects_invalid_base_value(self):
        with self.assertRaises(HccDomainError) as raised:
            self._run_shap(shap_backend=FakeShapBackend(base_values=[0.1, math.inf]))

        self.assertEqual(raised.exception.code, "hcc_shap_base_value_invalid")

    def test_shap_provenance_matches_prediction_artifact(self):
        output, _validator, _loader, _backend, _model, prediction = self._run_shap()

        self.assertEqual(output["provenance"]["artifact_id"], prediction["provenance"]["artifact_id"])

    def test_shap_provenance_matches_prediction_input_hash(self):
        output, _validator, _loader, _backend, _model, prediction = self._run_shap()

        self.assertEqual(output["provenance"]["input_hash"], prediction["provenance"]["input_hash"])

    def test_shap_output_is_json_serializable(self):
        output, _validator, _loader, _backend, _model, _prediction = self._run_shap()
        encoded = json.dumps(output, sort_keys=True)

        self.assertEqual(json.loads(encoded), output)

    def test_shap_output_contains_no_clinical_diagnosis(self):
        output, _validator, _loader, _backend, _model, _prediction = self._run_shap()
        serialized = json.dumps(output, ensure_ascii=False).lower()

        for forbidden in ("clinical_decision", "treatment_plan", "survival_prediction", "feature_importances_"):
            self.assertNotIn(forbidden, output)
            self.assertNotIn(forbidden, serialized)
        self.assertIn("not", output["disclaimer"].lower())

    def test_shap_does_not_mutate_input(self):
        _output, _validator, _loader, _backend, _model, prediction = self._run_shap()
        payload = {"features": complete_features(), "prediction": prediction}
        before = copy.deepcopy(payload)

        self._run_shap(payload=payload)

        self.assertEqual(payload, before)

    def test_shap_does_not_train_write_or_create_files(self):
        class ModelWithTrainingMethods(FakePipeline):
            def fit(self, matrix, labels):
                raise AssertionError("fit must not be called")

            def partial_fit(self, matrix, labels):
                raise AssertionError("partial_fit must not be called")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            validated = validated_artifact(root)
            model = ModelWithTrainingMethods()
            prediction = self._valid_prediction(root, validated, model=FakePipeline(probabilities=model.probabilities))
            before = {path.relative_to(root) for path in root.rglob("*")}

            hcc_explain_prediction_with_shap(
                {"features": complete_features(), "prediction": prediction},
                trusted_root=root,
                manifest_path=root / "manifest.json",
                artifact_validator=FakeValidator(validated),
                model_loader=FakeLoader(model),
                shap_backend=FakeShapBackend(),
            )

            after = {path.relative_to(root) for path in root.rglob("*")}

        self.assertEqual(after, before)

    def test_legacy_list_shape_is_supported(self):
        backend = FakeShapBackend(values=[[[0.0] * 10], [[0.2] * 10]], base_values=[0.3, 0.7])
        output, _validator, _loader, _backend, _model, _prediction = self._run_shap(shap_backend=backend, top_n=1)

        self.assertEqual(output["top_features"][0]["shap_value"], 0.2)
        self.assertEqual(output["base_value"], 0.7)

    def test_explanation_values_shape_is_supported(self):
        explanation = FakeExplanationValues(values=[[0.1] * 10], base_values=0.4)
        def backend(model, input_matrix, validated, class_order):
            return {"values": explanation, "target_class": 1}

        output, _validator, _loader, _backend, _model, _prediction = self._run_shap(shap_backend=backend, top_n=1)

        self.assertEqual(output["base_value"], 0.4)


if __name__ == "__main__":
    unittest.main()
