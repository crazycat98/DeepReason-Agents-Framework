import copy
import json
import math
import unittest

from reasoning_agent_template.hcc_contracts import HCC_FEATURE_NAMES, HccDomainError, SYNTHETIC_DATA_NOTICE
from reasoning_agent_template.hcc_tools import (
    HCC_FEATURE_TOOL_USE_NOTICE,
    HCC_FEATURE_COMPLETENESS_TOOL_NAME,
    create_hcc_feature_completeness_tool,
    hcc_check_feature_completeness,
)


def complete_features():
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


class HccFeatureCompletenessToolTests(unittest.TestCase):
    def test_feature_tool_runtime_configuration(self):
        tool = create_hcc_feature_completeness_tool()

        self.assertEqual(tool.name, HCC_FEATURE_COMPLETENESS_TOOL_NAME)
        self.assertIs(tool.action, hcc_check_feature_completeness)
        self.assertIsNone(tool.approval_action)
        self.assertEqual(tool.risk_level, "low")
        self.assertIsNone(tool.target_path_argument)
        self.assertIsNone(tool.approved_by)
        self.assertIn("does not predict", tool.description)
        self.assertIn("does not", tool.description)
        self.assertEqual(tool.input_schema["type"], "object")
        self.assertFalse(tool.input_schema["additionalProperties"])
        self.assertEqual(tool.input_schema["required"], ["features"])
        self.assertFalse(tool.input_schema["properties"]["features"]["additionalProperties"])
        self.assertEqual(
            tool.input_schema["properties"]["features"]["properties"]["portal_vein_invasion"],
            {"anyOf": [{"type": "boolean"}, {"type": "integer", "enum": [0, 1]}]},
        )

    def test_feature_tool_accepts_complete_input(self):
        output = hcc_check_feature_completeness({"features": complete_features()})

        self.assertTrue(output["complete"])
        self.assertEqual(output["missing_features"], [])
        self.assertEqual(output["received_features"], HCC_FEATURE_NAMES)
        self.assertEqual(output["required_features"], HCC_FEATURE_NAMES)
        self.assertEqual(output["features"], complete_features())
        self.assertEqual(output["safety_notice"], SYNTHETIC_DATA_NOTICE)
        self.assertEqual(output["use_notice"], HCC_FEATURE_TOOL_USE_NOTICE)

    def test_feature_tool_reports_missing_features(self):
        output = hcc_check_feature_completeness(
            {
                "features": {
                    "tumor_size_cm": 4.2,
                    "portal_vein_invasion": False,
                    "radiomics_entropy": 4.8,
                }
            }
        )

        self.assertFalse(output["complete"])
        self.assertEqual(
            output["missing_features"],
            [name for name in HCC_FEATURE_NAMES if name not in output["received_features"]],
        )
        self.assertEqual(
            output["received_features"],
            ["tumor_size_cm", "portal_vein_invasion", "radiomics_entropy"],
        )

    def test_feature_tool_preserves_required_feature_order(self):
        shuffled = {
            "radiomics_glcm_contrast": 92.0,
            "portal_vein_invasion": 0,
            "tumor_size_cm": 4.2,
            "afp_ng_ml": 1200.0,
            "alt_u_l": 55.0,
            "ast_u_l": 62.0,
            "bilirubin_umol_l": 18.0,
            "albumin_g_l": 38.0,
            "platelet_10e9_l": 145.0,
            "radiomics_entropy": 4.8,
        }

        output = hcc_check_feature_completeness({"features": shuffled})

        self.assertEqual(output["required_features"], HCC_FEATURE_NAMES)
        self.assertEqual(output["received_features"], HCC_FEATURE_NAMES)
        self.assertEqual(list(output["features"]), HCC_FEATURE_NAMES)

    def test_feature_tool_does_not_fill_missing_values(self):
        output = hcc_check_feature_completeness({"features": {"tumor_size_cm": 4.2}})

        self.assertFalse(output["complete"])
        self.assertEqual(output["features"], {"tumor_size_cm": 4.2})
        self.assertNotIn("afp_ng_ml", output["features"])
        self.assertNotIn(None, output["features"].values())
        self.assertNotIn(0, output["features"].values())

    def test_feature_tool_rejects_unknown_top_level_field(self):
        with self.assertRaises(HccDomainError) as raised:
            hcc_check_feature_completeness({"features": {}, "prediction": {}})

        self.assertEqual(raised.exception.code, "unknown_tool_input_field")

    def test_feature_tool_rejects_unknown_feature(self):
        with self.assertRaises(HccDomainError) as raised:
            hcc_check_feature_completeness({"features": {"tumor_size_cm": 4.2, "unknown": 1}})

        self.assertEqual(raised.exception.code, "unknown_feature")

    def test_feature_tool_rejects_non_mapping_features(self):
        with self.assertRaises(HccDomainError) as raised:
            hcc_check_feature_completeness({"features": []})

        self.assertEqual(raised.exception.code, "invalid_tool_input")

    def test_feature_tool_rejects_string_numeric_value(self):
        with self.assertRaises(HccDomainError) as raised:
            hcc_check_feature_completeness({"features": {"tumor_size_cm": "4.2"}})

        self.assertEqual(raised.exception.code, "invalid_number")

    def test_feature_tool_rejects_nan_and_infinity(self):
        for value in (math.nan, math.inf, -math.inf):
            with self.subTest(value=value):
                with self.assertRaises(HccDomainError) as raised:
                    hcc_check_feature_completeness({"features": {"tumor_size_cm": value}})
                self.assertEqual(raised.exception.code, "invalid_number")

    def test_feature_tool_rejects_bool_for_continuous_feature(self):
        with self.assertRaises(HccDomainError) as raised:
            hcc_check_feature_completeness({"features": {"tumor_size_cm": True}})

        self.assertEqual(raised.exception.code, "invalid_number")

    def test_feature_tool_enforces_binary_portal_vein_invasion(self):
        for accepted in (True, False, 0, 1):
            with self.subTest(accepted=accepted):
                output = hcc_check_feature_completeness({"features": {"portal_vein_invasion": accepted}})
                self.assertEqual(output["features"], {"portal_vein_invasion": accepted})

        for rejected in (0.0, 1.0, 0.5, "0", "1", 2):
            with self.subTest(rejected=rejected):
                with self.assertRaises(HccDomainError) as raised:
                    hcc_check_feature_completeness({"features": {"portal_vein_invasion": rejected}})
                self.assertEqual(raised.exception.code, "invalid_binary_feature")

    def test_feature_tool_does_not_mutate_input(self):
        payload = {"features": {"tumor_size_cm": 4.2, "portal_vein_invasion": 1}}
        before = copy.deepcopy(payload)

        hcc_check_feature_completeness(payload)

        self.assertEqual(payload, before)

    def test_feature_tool_output_is_json_serializable(self):
        output = hcc_check_feature_completeness({"features": complete_features()})
        encoded = json.dumps(output, ensure_ascii=False, sort_keys=True)

        self.assertEqual(json.loads(encoded), output)
        self.assertIn("synthetic", output["safety_notice"].lower())
        self.assertIn("de-identified", output["safety_notice"].lower())
        self.assertIn("research", output["use_notice"].lower())
        self.assertIn("auxiliary", output["use_notice"].lower())
        self.assertIn("not for clinical", output["use_notice"].lower())

    def test_feature_tool_contains_no_prediction_or_shap_output(self):
        output = hcc_check_feature_completeness({"features": complete_features()})
        serialized = json.dumps(output, ensure_ascii=False).lower()

        for forbidden in ("probability", "prediction", "label", "shap", "diagnosis"):
            self.assertNotIn(forbidden, output)
            self.assertNotIn(forbidden, serialized)


if __name__ == "__main__":
    unittest.main()
