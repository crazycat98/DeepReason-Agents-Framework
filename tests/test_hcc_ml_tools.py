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
    HCC_PREDICTION_TOOL_VERSION,
    compute_hcc_feature_input_hash,
    create_hcc_prediction_tool,
    default_hcc_model_loader,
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


MODEL_BYTES = b"fake hcc rf artifact"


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
    def __init__(self, validated: ValidatedHccModelArtifact | None = None, error: Exception | None = None):
        self.validated = validated
        self.error = error
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.validated


class FakeLoader:
    def __init__(self, model=None, error: Exception | None = None):
        self.model = model or FakeModel()
        self.error = error
        self.calls: list[ValidatedHccModelArtifact] = []

    def __call__(self, validated):
        self.calls.append(validated)
        if self.error is not None:
            raise self.error
        return self.model


class FakeModel:
    def __init__(self, probabilities=None, classes=None, named_steps=None):
        self.classes_ = list(EXPECTED_CLASS_ORDER if classes is None else classes)
        self.probabilities = [[0.3, 0.7]] if probabilities is None else probabilities
        self.predict_calls: list[list[list[float]]] = []
        if named_steps is not None:
            self.named_steps = named_steps

    def predict_proba(self, matrix):
        self.predict_calls.append(matrix)
        return self.probabilities


class FakePipeline:
    def __init__(self, probabilities=None, classes=None, step_names=None):
        final = FakeEstimator(classes=EXPECTED_CLASS_ORDER if classes is None else classes)
        names = list(EXPECTED_PIPELINE_STEPS if step_names is None else step_names)
        self.named_steps = {name: object() for name in names[:-1]}
        self.named_steps[names[-1]] = final
        self.probabilities = [[0.3, 0.7]] if probabilities is None else probabilities
        self.predict_calls: list[list[list[float]]] = []

    def predict_proba(self, matrix):
        self.predict_calls.append(matrix)
        return self.probabilities


class FakeEstimator:
    def __init__(self, classes):
        self.classes_ = list(classes)


class HccPredictionToolTests(unittest.TestCase):
    def _run_prediction(self, model=None, validator=None, loader=None, payload=None):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            validated = validated_artifact(root)
            validator = validator or FakeValidator(validated)
            loader = loader or FakeLoader(model=model or FakeModel())
            output = hcc_predict_pathological_grade(
                payload or {"features": complete_features()},
                trusted_root=root,
                manifest_path=root / "manifest.json",
                artifact_validator=validator,
                model_loader=loader,
            )
            return output, validator, loader

    def test_prediction_tool_runtime_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tool = create_hcc_prediction_tool(
                trusted_root=root,
                manifest_path=root / "manifest.json",
                model_loader=FakeLoader(),
                artifact_validator=FakeValidator(validated_artifact(root)),
            )

        self.assertEqual(tool.name, HCC_PREDICTION_TOOL_NAME)
        self.assertEqual(tool.risk_level, "medium")
        self.assertIsNone(tool.target_path_argument)
        self.assertIsNone(tool.approval_action)
        self.assertIsNone(tool.approved_by)
        self.assertIn("Random Forest", tool.description)
        self.assertIn("not a clinical diagnosis", tool.description)
        self.assertEqual(tool.input_schema["required"], ["features"])
        self.assertFalse(tool.input_schema["additionalProperties"])

    def test_prediction_tool_schema_excludes_model_paths(self):
        schema = create_hcc_prediction_tool(
            trusted_root="trusted",
            manifest_path="manifest.json",
            model_loader=FakeLoader(),
            artifact_validator=FakeValidator(),
        ).input_schema
        serialized = json.dumps(schema)

        for forbidden in ("artifact_path", "joblib_path", "model_path", "manifest_path", "trusted_root", "url"):
            self.assertNotIn(forbidden, serialized)
        self.assertEqual(schema["properties"]["features"]["required"], HCC_FEATURE_NAMES)
        self.assertFalse(schema["properties"]["features"]["additionalProperties"])

    def test_prediction_tool_accepts_complete_features(self):
        output, _validator, _loader = self._run_prediction(model=FakeModel(probabilities=[[0.25, 0.75]]))

        self.assertEqual(output["label"], "synthetic_high_pathology_grade")
        self.assertEqual(output["probability_low_or_intermediate"], 0.25)
        self.assertEqual(output["probability_high_grade"], 0.75)
        self.assertEqual(output["features_used"], HCC_FEATURE_NAMES)

    def test_prediction_tool_rejects_missing_features(self):
        payload = {"features": {"tumor_size_cm": 4.2}}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            loader = FakeLoader()
            with self.assertRaises(HccDomainError) as raised:
                hcc_predict_pathological_grade(
                    payload,
                    trusted_root=root,
                    manifest_path=root / "manifest.json",
                    artifact_validator=FakeValidator(validated_artifact(root)),
                    model_loader=loader,
                )

        self.assertEqual(raised.exception.code, "hcc_prediction_features_incomplete")
        self.assertEqual(loader.calls, [])

    def test_prediction_tool_rejects_unknown_top_level_field(self):
        with self.assertRaises(HccDomainError) as raised:
            self._run_prediction(payload={"features": complete_features(), "model_path": "x"})

        self.assertEqual(raised.exception.code, "hcc_prediction_payload_invalid")

    def test_prediction_tool_rejects_unknown_feature(self):
        payload = {"features": {**complete_features(), "unknown": 1}}

        with self.assertRaises(HccDomainError) as raised:
            self._run_prediction(payload=payload)

        self.assertEqual(raised.exception.code, "unknown_feature")

    def test_prediction_tool_preserves_feature_order(self):
        model = FakeModel()
        self._run_prediction(model=model)

        self.assertEqual(model.predict_calls[0], [[complete_features()[name] for name in HCC_FEATURE_NAMES]])

    def test_prediction_tool_does_not_mutate_input(self):
        payload = {"features": complete_features()}
        before = copy.deepcopy(payload)

        self._run_prediction(payload=payload)

        self.assertEqual(payload, before)

    def test_artifact_validation_occurs_before_model_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            order = []
            validated = validated_artifact(root)

            def validator(**kwargs):
                order.append("validator")
                return validated

            def loader(value):
                order.append("loader")
                return FakeModel()

            hcc_predict_pathological_grade(
                {"features": complete_features()},
                trusted_root=root,
                manifest_path=root / "manifest.json",
                artifact_validator=validator,
                model_loader=loader,
            )

        self.assertEqual(order, ["validator", "loader"])

    def test_invalid_artifact_prevents_model_loader_call(self):
        validator = FakeValidator(error=HccDomainError("bad artifact", code="artifact_hash_mismatch"))
        loader = FakeLoader()

        with self.assertRaises(HccDomainError) as raised:
            self._run_prediction(validator=validator, loader=loader)

        self.assertEqual(raised.exception.code, "artifact_hash_mismatch")
        self.assertEqual(loader.calls, [])

    def test_loader_receives_only_validated_artifact(self):
        output, validator, loader = self._run_prediction()

        self.assertEqual(output["provenance"]["model_name"], EXPECTED_MODEL_IDENTIFIER)
        self.assertIs(loader.calls[0], validator.validated)
        self.assertIsInstance(loader.calls[0], ValidatedHccModelArtifact)

    def test_missing_joblib_dependency_fails_explicitly(self):
        with tempfile.TemporaryDirectory() as tmp:
            validated = validated_artifact(Path(tmp))
            with patch("importlib.import_module", side_effect=ImportError("no joblib")):
                with self.assertRaises(HccDomainError) as raised:
                    default_hcc_model_loader(validated)

        self.assertEqual(raised.exception.code, "hcc_ml_dependency_unavailable")

    def test_model_requires_predict_proba(self):
        with self.assertRaises(HccDomainError) as raised:
            self._run_prediction(model=object())

        self.assertEqual(raised.exception.code, "hcc_model_interface_invalid")

    def test_model_requires_class_order(self):
        class ModelWithoutClasses:
            def predict_proba(self, matrix):
                return [[0.4, 0.6]]

        with self.assertRaises(HccDomainError) as raised:
            self._run_prediction(model=ModelWithoutClasses())

        self.assertEqual(raised.exception.code, "hcc_model_class_order_mismatch")

    def test_model_rejects_manifest_class_order_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            custom_manifest = manifest()
            object.__setattr__(custom_manifest, "class_order", [1, 0])
            validator = FakeValidator(validated_artifact(root, custom_manifest))
            loader = FakeLoader(FakeModel(classes=[0, 1]))

            with self.assertRaises(HccDomainError) as raised:
                hcc_predict_pathological_grade(
                    {"features": complete_features()},
                    trusted_root=root,
                    manifest_path=root / "manifest.json",
                    artifact_validator=validator,
                    model_loader=loader,
                )

        self.assertEqual(raised.exception.code, "hcc_model_class_order_mismatch")

    def test_model_rejects_pipeline_steps_mismatch(self):
        model = FakePipeline(step_names=["scale", "rf"])

        with self.assertRaises(HccDomainError) as raised:
            self._run_prediction(model=model)

        self.assertEqual(raised.exception.code, "hcc_model_pipeline_mismatch")

    def test_positive_probability_uses_classes_not_fixed_column(self):
        model = FakeModel(probabilities=[[0.88, 0.12]], classes=[0, 1])
        output, _validator, _loader = self._run_prediction(model=model)

        self.assertEqual(output["probability_high_grade"], 0.12)
        self.assertEqual(output["probability_low_or_intermediate"], 0.88)

    def test_prediction_probability_mapping(self):
        output, _validator, _loader = self._run_prediction(model=FakeModel(probabilities=[[0.33, 0.67]]))

        self.assertEqual(output["probability_low_or_intermediate"], 0.33)
        self.assertEqual(output["probability_high_grade"], 0.67)

    def test_prediction_threshold_mapping(self):
        low, _validator, _loader = self._run_prediction(model=FakeModel(probabilities=[[0.51, 0.49]]))
        high, _validator, _loader = self._run_prediction(model=FakeModel(probabilities=[[0.5, 0.5]]))

        self.assertEqual(low["label"], "synthetic_low_or_intermediate_grade")
        self.assertEqual(high["label"], "synthetic_high_pathology_grade")

    def test_prediction_rejects_wrong_output_shape(self):
        for probabilities in ([[0.4, 0.6], [0.5, 0.5]], [[0.2, 0.3, 0.5]], [0.4, 0.6]):
            with self.subTest(probabilities=probabilities):
                with self.assertRaises(HccDomainError) as raised:
                    self._run_prediction(model=FakeModel(probabilities=probabilities))
                self.assertEqual(raised.exception.code, "hcc_prediction_output_invalid")

    def test_prediction_rejects_nan_and_infinity(self):
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                with self.assertRaises(HccDomainError) as raised:
                    self._run_prediction(model=FakeModel(probabilities=[[0.4, value]]))
                self.assertEqual(raised.exception.code, "hcc_prediction_probability_invalid")

    def test_prediction_rejects_probability_out_of_range(self):
        for value in (-0.1, 1.1, True):
            with self.subTest(value=value):
                with self.assertRaises(HccDomainError) as raised:
                    self._run_prediction(model=FakeModel(probabilities=[[value, 1.0 - float(value)]]))
                self.assertEqual(raised.exception.code, "hcc_prediction_probability_invalid")

    def test_prediction_rejects_probability_sum_mismatch(self):
        with self.assertRaises(HccDomainError) as raised:
            self._run_prediction(model=FakeModel(probabilities=[[0.2, 0.2]]))

        self.assertEqual(raised.exception.code, "hcc_prediction_probability_invalid")

    def test_prediction_does_not_normalize_invalid_probabilities(self):
        with self.assertRaises(HccDomainError) as raised:
            self._run_prediction(model=FakeModel(probabilities=[[2.0, 2.0]]))

        self.assertEqual(raised.exception.code, "hcc_prediction_probability_invalid")

    def test_predict_proba_called_once(self):
        model = FakeModel()

        self._run_prediction(model=model)

        self.assertEqual(len(model.predict_calls), 1)

    def test_prediction_provenance_is_deterministic(self):
        output, _validator, _loader = self._run_prediction()
        provenance = output["provenance"]

        self.assertEqual(provenance["source_type"], "deterministic_tool")
        self.assertTrue(provenance["deterministic"])
        self.assertEqual(provenance["tool_kind"], "random_forest_predictor")
        self.assertEqual(provenance["tool_name"], HCC_PREDICTION_TOOL_NAME)
        self.assertEqual(provenance["tool_version"], HCC_PREDICTION_TOOL_VERSION)

    def test_prediction_provenance_contains_artifact_hash(self):
        output, _validator, _loader = self._run_prediction()

        self.assertIn(EXPECTED_MODEL_IDENTIFIER, output["provenance"]["artifact_id"])
        self.assertIn("synthetic-rf-v1", output["provenance"]["artifact_id"])
        self.assertIn("0" * 64, output["provenance"]["artifact_id"])

    def test_input_hash_is_stable_for_same_ordered_features(self):
        features_one = complete_features()
        features_two = dict(reversed(list(features_one.items())))

        one, _validator, _loader = self._run_prediction(payload={"features": features_one})
        two, _validator, _loader = self._run_prediction(payload={"features": features_two})

        self.assertEqual(one["provenance"]["input_hash"], two["provenance"]["input_hash"])

    def test_input_hash_changes_when_feature_changes(self):
        original, _validator, _loader = self._run_prediction()
        changed = complete_features()
        changed["tumor_size_cm"] = 4.3
        updated, _validator, _loader = self._run_prediction(payload={"features": changed})

        self.assertNotEqual(original["provenance"]["input_hash"], updated["provenance"]["input_hash"])

    def test_prediction_output_is_json_serializable(self):
        output, _validator, _loader = self._run_prediction()
        encoded = json.dumps(output, sort_keys=True)

        self.assertEqual(json.loads(encoded), output)

    def test_prediction_output_contains_no_clinical_diagnosis(self):
        output, _validator, _loader = self._run_prediction()
        serialized = json.dumps(output, ensure_ascii=False).lower()

        for forbidden in ("clinical_decision", "model_path", "treatment_plan", "survival_prediction"):
            self.assertNotIn(forbidden, output)
            self.assertNotIn(forbidden, serialized)
        self.assertIn("not a clinical diagnosis", output["disclaimer"].lower())
        self.assertIn("not", output["disclaimer"].lower())

    def test_prediction_does_not_train_or_write_files(self):
        class ModelWithTrainingMethods(FakeModel):
            def fit(self, matrix, labels):
                raise AssertionError("fit must not be called")

            def partial_fit(self, matrix, labels):
                raise AssertionError("partial_fit must not be called")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            validated = validated_artifact(root)
            before = {path.relative_to(root) for path in root.rglob("*")}

            hcc_predict_pathological_grade(
                {"features": complete_features()},
                trusted_root=root,
                manifest_path=root / "manifest.json",
                artifact_validator=FakeValidator(validated),
                model_loader=FakeLoader(ModelWithTrainingMethods()),
            )

            after = {path.relative_to(root) for path in root.rglob("*")}

        self.assertEqual(after, before)

    def test_pipeline_classes_can_come_from_final_estimator(self):
        output, _validator, _loader = self._run_prediction(model=FakePipeline(probabilities=[[0.1, 0.9]]))

        self.assertEqual(output["probability_high_grade"], 0.9)

    def test_validator_must_return_validated_artifact(self):
        with self.assertRaises(HccDomainError) as raised:
            self._run_prediction(validator=FakeValidator(validated=object()))

        self.assertEqual(raised.exception.code, "hcc_model_artifact_invalid")


if __name__ == "__main__":
    unittest.main()
