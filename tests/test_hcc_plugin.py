import json
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLUGINS_ROOT = ROOT / "plugins"
HCC_PLUGIN_DIR = PLUGINS_ROOT / "hcc"
sys.path.insert(0, str(HCC_PLUGIN_DIR))

from reasoning_agent_template.hcc_contracts import HCC_FEATURE_NAMES, HccDomainError
from reasoning_agent_template.hcc_ml_tools import (
    create_hcc_prediction_tool,
    create_hcc_shap_explanation_tool,
)
from reasoning_agent_template.hcc_tools import create_hcc_feature_completeness_tool
from hcc_workflow import create_hcc_structured_case_result_tool
from reasoning_agent_template.plugins import PluginContractError, PluginLoader
from reasoning_agent_template.runtime import RuntimeTool


HCC_PLUGIN_MANIFEST = HCC_PLUGIN_DIR / "plugin.json"
HCC_PLUGIN_MODULE = HCC_PLUGIN_DIR / "hcc_plugin.py"
LEDGER = ROOT / "evidence" / "ledger.jsonl"
HCC_TOOL_NAMES = [
    "hcc_check_feature_completeness",
    "hcc_predict_pathological_grade",
    "hcc_explain_prediction_with_shap",
    "hcc_build_structured_case_result",
]
ML_MODULES = {"numpy", "sklearn", "joblib", "shap"}
MODEL_PATH_KEYS = (
    "trusted_root",
    "manifest_path",
    "artifact_path",
    "model_path",
    "joblib_path",
    "url",
    "URL",
)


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


def manifest_data() -> dict:
    return json.loads(HCC_PLUGIN_MANIFEST.read_text(encoding="utf-8"))


class HccPluginTests(unittest.TestCase):
    def test_hcc_plugin_manifest_is_discovered(self):
        manifests = PluginLoader(PLUGINS_ROOT, workspace_root=ROOT).discover()

        self.assertIn("hcc", manifests)
        self.assertEqual(manifests["hcc"].entrypoint, "hcc_plugin:create_plugin")
        self.assertEqual(manifests["hcc"].load_level, "L3")

    def test_hcc_plugin_declares_exactly_four_tools(self):
        manifest = PluginLoader(PLUGINS_ROOT, workspace_root=ROOT).discover()["hcc"]

        self.assertEqual(len(manifest.tools), 4)

    def test_hcc_plugin_tool_names_are_exact(self):
        manifest = PluginLoader(PLUGINS_ROOT, workspace_root=ROOT).discover()["hcc"]

        self.assertEqual([tool.name for tool in manifest.tools], HCC_TOOL_NAMES)

    def test_hcc_plugin_proxies_are_runtime_tools(self):
        proxies = PluginLoader(PLUGINS_ROOT, workspace_root=ROOT).tool_proxies(capability="hcc")

        self.assertEqual([tool.name for tool in proxies], HCC_TOOL_NAMES)
        self.assertTrue(all(isinstance(tool, RuntimeTool) for tool in proxies))

    def test_hcc_plugin_discovery_is_lazy(self):
        self._assert_subprocess(
            """
            import sys
            from pathlib import Path
            from reasoning_agent_template.plugins import PluginLoader

            root = Path(r'{root}')
            loader = PluginLoader(root / 'plugins', workspace_root=root)
            manifests = loader.discover()
            proxies = loader.tool_proxies(capability='hcc')
            assert 'hcc' in manifests
            assert len(proxies) == 4
            assert not any('hcc_plugin' in name for name in sys.modules)
            """
        )

    def test_hcc_plugin_discovery_does_not_import_ml_dependencies(self):
        self._assert_subprocess_with_ml_blocked(
            """
            from pathlib import Path
            from reasoning_agent_template.plugins import PluginLoader

            root = Path(r'{root}')
            loader = PluginLoader(root / 'plugins', workspace_root=root)
            proxies = loader.tool_proxies(capability='hcc')
            assert [tool.name for tool in proxies] == {tool_names!r}
            """
        )

    def test_hcc_plugin_resolution_does_not_import_ml_dependencies(self):
        self._assert_subprocess_with_ml_blocked(
            """
            from pathlib import Path
            from reasoning_agent_template.plugins import PluginLoader

            root = Path(r'{root}')
            loader = PluginLoader(root / 'plugins', workspace_root=root)
            for name in {tool_names!r}:
                tool = loader.resolve_tool(name)
                assert tool.name == name
            """
        )

    def test_hcc_feature_tool_resolves(self):
        tool = self._loader().resolve_tool("hcc_check_feature_completeness")

        self.assertEqual(tool.name, "hcc_check_feature_completeness")
        self.assertEqual(tool.risk_level, "low")

    def test_hcc_prediction_tool_resolves(self):
        tool = self._loader().resolve_tool("hcc_predict_pathological_grade")

        self.assertEqual(tool.name, "hcc_predict_pathological_grade")
        self.assertEqual(tool.risk_level, "medium")

    def test_hcc_shap_tool_resolves(self):
        tool = self._loader().resolve_tool("hcc_explain_prediction_with_shap")

        self.assertEqual(tool.name, "hcc_explain_prediction_with_shap")
        self.assertEqual(tool.risk_level, "medium")

    def test_hcc_structured_result_tool_resolves(self):
        tool = self._loader().resolve_tool("hcc_build_structured_case_result")

        self.assertEqual(tool.name, "hcc_build_structured_case_result")
        self.assertEqual(tool.risk_level, "low")
        self.assertIsNone(tool.approval_action)

    def test_hcc_feature_tool_can_execute_without_ml_dependencies(self):
        self._assert_subprocess_with_ml_blocked(
            """
            from pathlib import Path
            from reasoning_agent_template.plugins import PluginLoader

            root = Path(r'{root}')
            tool = PluginLoader(root / 'plugins', workspace_root=root).resolve_tool('hcc_check_feature_completeness')
            output = tool.action({{'features': {features!r}}})
            assert output['complete'] is True
            assert output['missing_features'] == []
            """
        )

    def test_hcc_tool_risk_levels_match_factories(self):
        self._assert_manifest_matches_factories("risk_level")

    def test_hcc_tool_approval_actions_match_factories(self):
        self._assert_manifest_matches_factories("approval_action")

    def test_hcc_tool_schemas_match_factories(self):
        expected = self._factory_tools()
        manifest = PluginLoader(PLUGINS_ROOT, workspace_root=ROOT).discover()["hcc"]

        for spec in manifest.tools:
            with self.subTest(tool=spec.name):
                self.assertEqual(spec.input_schema, expected[spec.name].input_schema)

    def test_prediction_schema_excludes_model_paths(self):
        schema = self._loader().resolve_tool("hcc_predict_pathological_grade").input_schema
        serialized = json.dumps(schema)

        for key in MODEL_PATH_KEYS:
            self.assertNotIn(key, serialized)

    def test_shap_schema_excludes_model_paths(self):
        schema = self._loader().resolve_tool("hcc_explain_prediction_with_shap").input_schema
        serialized = json.dumps(schema)

        for key in (*MODEL_PATH_KEYS, "target_class", "positive_class"):
            self.assertNotIn(key, serialized)

    def test_plugin_uses_plugin_relative_artifact_location(self):
        module = self._load_plugin_module()
        expected_root = HCC_PLUGIN_DIR.resolve() / "artifacts" / "hcc_pathological_grade_rf"
        expected_manifest = expected_root / "manifest.json"

        self.assertEqual(HCC_PLUGIN_DIR.resolve() / module.HCC_MODEL_ARTIFACT_DIR, expected_root)
        self.assertEqual(expected_manifest.name, module.HCC_MODEL_MANIFEST_NAME)

    def test_plugin_manifest_contains_no_absolute_paths(self):
        serialized = HCC_PLUGIN_MANIFEST.read_text(encoding="utf-8")
        data = manifest_data()

        self.assertNotIn(str(ROOT), serialized)
        self.assertNotIn("hcc-causal-agent-prototype", serialized)
        self.assertNotIn("http://", serialized)
        self.assertNotIn("https://", serialized)
        self.assertNotIn("file://", serialized)
        self.assertEqual(data["name"], "hcc")

    def test_plugin_does_not_create_artifact_directories(self):
        artifact_root = HCC_PLUGIN_DIR / "artifacts"
        before = artifact_root.exists()

        self._loader().resolve_tool("hcc_predict_pathological_grade")

        self.assertEqual(artifact_root.exists(), before)

    def test_plugin_does_not_download_or_train(self):
        source = HCC_PLUGIN_MODULE.read_text(encoding="utf-8").lower()

        for forbidden in ("download", "urllib", "requests", "socket", ".fit(", "partial_fit", "train"):
            self.assertNotIn(forbidden, source)

    def test_unknown_hcc_tool_resolution_fails(self):
        with self.assertRaises(KeyError):
            self._loader().resolve_tool("hcc_unknown_tool")

    def test_manifest_and_resolved_tool_names_match(self):
        loader = self._loader()
        manifest_names = [tool.name for tool in loader.discover()["hcc"].tools]
        resolved_names = [loader.resolve_tool(name).name for name in manifest_names]

        self.assertEqual(resolved_names, manifest_names)

    def test_plugin_discovery_creates_no_files(self):
        before = self._plugin_files()

        PluginLoader(PLUGINS_ROOT, workspace_root=ROOT).tool_proxies(capability="hcc")

        self.assertEqual(self._plugin_files(), before)

    def test_plugin_resolution_creates_no_files(self):
        before = self._plugin_files()
        loader = self._loader()

        for name in HCC_TOOL_NAMES:
            loader.resolve_tool(name)

        self.assertEqual(self._plugin_files(), before)

    def test_hcc_plugin_does_not_modify_evidence_ledger(self):
        before = LEDGER.read_bytes()
        loader = self._loader()
        loader.tool_proxies(capability="hcc")
        for name in HCC_TOOL_NAMES:
            loader.resolve_tool(name)
        loader.resolve_tool("hcc_check_feature_completeness").action({"features": complete_features()})

        self.assertEqual(LEDGER.read_bytes(), before)

    def test_prediction_missing_artifact_fails_at_action_without_loading_model(self):
        before = self._plugin_files()
        with tempfile.TemporaryDirectory() as temporary_root:
            plugin_root = Path(temporary_root) / "plugins" / "hcc"
            plugin_root.mkdir(parents=True)
            for filename in ("plugin.json", "hcc_plugin.py", "hcc_workflow.py"):
                shutil.copy2(HCC_PLUGIN_DIR / filename, plugin_root / filename)

            tool = PluginLoader(plugin_root.parent, workspace_root=ROOT).resolve_tool("hcc_predict_pathological_grade")

            with self.assertRaises(HccDomainError) as raised:
                tool.action({"features": complete_features()})

            self.assertIn(raised.exception.code, {"artifact_trusted_root_invalid", "artifact_manifest_path_invalid"})
            self.assertFalse((plugin_root / "artifacts").exists())
        self.assertEqual(self._plugin_files(), before)

    def _loader(self) -> PluginLoader:
        return PluginLoader(PLUGINS_ROOT, workspace_root=ROOT)

    def _factory_tools(self) -> dict[str, RuntimeTool]:
        trusted_root = HCC_PLUGIN_DIR.resolve() / "artifacts" / "hcc_pathological_grade_rf"
        manifest_path = trusted_root / "manifest.json"
        tools = [
            create_hcc_feature_completeness_tool(),
            create_hcc_prediction_tool(trusted_root=trusted_root, manifest_path=manifest_path),
            create_hcc_shap_explanation_tool(trusted_root=trusted_root, manifest_path=manifest_path),
            create_hcc_structured_case_result_tool(),
        ]
        return {tool.name: tool for tool in tools}

    def _assert_manifest_matches_factories(self, field: str):
        expected = self._factory_tools()
        manifest = PluginLoader(PLUGINS_ROOT, workspace_root=ROOT).discover()["hcc"]

        for spec in manifest.tools:
            with self.subTest(tool=spec.name, field=field):
                self.assertEqual(getattr(spec, field), getattr(expected[spec.name], field))

    def _load_plugin_module(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location("_hcc_plugin_test_module", HCC_PLUGIN_MODULE)
        module = importlib.util.module_from_spec(spec)
        assert spec is not None
        assert spec.loader is not None
        spec.loader.exec_module(module)
        return module

    def _plugin_files(self) -> set[Path]:
        return {path.relative_to(HCC_PLUGIN_DIR) for path in HCC_PLUGIN_DIR.rglob("*")}

    def _assert_subprocess(self, template: str):
        path_setup = """
            import sys
            from pathlib import Path

            root = Path(r'{root}')
            sys.path.insert(0, str(root / 'src'))
        """
        script = textwrap.dedent(path_setup).format(root=str(ROOT)) + "\n" + textwrap.dedent(template).format(
            root=str(ROOT),
            tool_names=HCC_TOOL_NAMES,
            features=complete_features(),
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}")

    def _assert_subprocess_with_ml_blocked(self, template: str):
        block_imports = """
            import importlib.abc
            import sys
            from pathlib import Path

            root = Path(r'{root}')
            sys.path.insert(0, str(root / 'src'))

            blocked = {blocked!r}

            class BlockMlImports(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname.split('.')[0] in blocked:
                        raise ImportError(f'blocked optional ML dependency: {{fullname}}')
                    return None

            sys.meta_path.insert(0, BlockMlImports())
        """
        script = textwrap.dedent(block_imports).format(root=str(ROOT), blocked=ML_MODULES) + "\n" + textwrap.dedent(template).format(
            root=str(ROOT),
            tool_names=HCC_TOOL_NAMES,
            features=complete_features(),
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}")


if __name__ == "__main__":
    unittest.main()
