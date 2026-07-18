import ast
import importlib.util
import re
import subprocess
import sys
import textwrap
import tomllib
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = ROOT / "pyproject.toml"
SRC = ROOT / "src"
HCC_ML_PACKAGES = {"joblib", "numpy", "scikit-learn"}
HCC_SHAP_PACKAGES = {"joblib", "numpy", "scikit-learn", "shap"}


def load_pyproject() -> dict:
    with PYPROJECT.open("rb") as handle:
        return tomllib.load(handle)


def normalize_package_name(value: str) -> str:
    match = re.match(r"\s*([A-Za-z0-9_.-]+)", value)
    if not match:
        raise AssertionError(f"dependency entry has no package name: {value!r}")
    return re.sub(r"[-_.]+", "-", match.group(1)).lower()


def optional_dependencies() -> dict[str, list[str]]:
    return load_pyproject()["project"]["optional-dependencies"]


class HccOptionalDependencyTests(unittest.TestCase):
    def test_base_dependencies_do_not_include_hcc_ml_packages(self):
        dependencies = {normalize_package_name(item) for item in load_pyproject()["project"]["dependencies"]}

        self.assertTrue(dependencies.isdisjoint(HCC_SHAP_PACKAGES))

    def test_hcc_ml_extra_exists(self):
        self.assertIn("hcc-ml", optional_dependencies())

    def test_hcc_ml_extra_contains_required_packages(self):
        hcc_ml = {normalize_package_name(item) for item in optional_dependencies()["hcc-ml"]}

        self.assertEqual(hcc_ml, HCC_ML_PACKAGES)

    def test_hcc_shap_extra_exists(self):
        self.assertIn("hcc-shap", optional_dependencies())

    def test_hcc_shap_extra_contains_ml_dependencies_and_shap(self):
        hcc_shap = {normalize_package_name(item) for item in optional_dependencies()["hcc-shap"]}

        self.assertEqual(hcc_shap, HCC_SHAP_PACKAGES)

    def test_hcc_shap_is_self_contained(self):
        extras = optional_dependencies()
        hcc_ml = {normalize_package_name(item) for item in extras["hcc-ml"]}
        hcc_shap = {normalize_package_name(item) for item in extras["hcc-shap"]}

        self.assertTrue(hcc_ml.issubset(hcc_shap))
        self.assertIn("shap", hcc_shap)

    def test_optional_dependency_groups_have_no_duplicate_entries(self):
        for group, entries in optional_dependencies().items():
            with self.subTest(group=group):
                normalized = [normalize_package_name(item) for item in entries]
                self.assertEqual(len(normalized), len(set(normalized)))

    def test_existing_optional_dependency_groups_are_preserved(self):
        extras = optional_dependencies()

        self.assertIn("deepagents", extras)
        self.assertIn("dev", extras)
        self.assertEqual({normalize_package_name(item) for item in extras["deepagents"]}, {"deepagents", "langgraph"})
        self.assertEqual(extras["dev"], [])

    def test_hcc_modules_use_lazy_ml_imports(self):
        source = (SRC / "reasoning_agent_template" / "hcc_ml_tools.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        imported_roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_roots.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_roots.add(node.module.split(".")[0])

        self.assertTrue(imported_roots.isdisjoint({"joblib", "numpy", "sklearn", "shap"}))
        self.assertIn('importlib.import_module("joblib")', source)
        self.assertIn('importlib.import_module("shap")', source)

    def test_base_hcc_modules_import_without_ml_dependencies(self):
        self._assert_modules_import_with_ml_imports_blocked(
            [
                "reasoning_agent_template.hcc_contracts",
                "reasoning_agent_template.hcc_tools",
                "reasoning_agent_template.hcc_model_artifacts",
            ]
        )

    def test_hcc_ml_tools_module_imports_without_ml_dependencies(self):
        self._assert_modules_import_with_ml_imports_blocked(["reasoning_agent_template.hcc_ml_tools"])

    def test_pyproject_remains_valid_toml(self):
        data = load_pyproject()

        self.assertEqual(data["build-system"]["build-backend"], "setuptools.build_meta")
        self.assertEqual(data["project"]["requires-python"], ">=3.11")

    def _assert_modules_import_with_ml_imports_blocked(self, modules: list[str]):
        module_literals = repr(modules)
        script = textwrap.dedent(
            f"""
            import importlib
            import importlib.abc
            import sys
            from pathlib import Path

            sys.path.insert(0, str(Path({str(SRC)!r})))
            blocked = {{"numpy", "sklearn", "joblib", "shap"}}

            class BlockMlImports(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    root = fullname.split(".")[0]
                    if root in blocked:
                        raise ImportError(f"blocked optional ML dependency: {{fullname}}")
                    return None

            sys.meta_path.insert(0, BlockMlImports())
            for module in {module_literals}:
                importlib.import_module(module)
            """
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
