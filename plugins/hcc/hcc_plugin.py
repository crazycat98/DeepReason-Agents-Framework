from __future__ import annotations

from pathlib import Path

from reasoning_agent_template.hcc_ml_tools import (
    create_hcc_prediction_tool,
    create_hcc_shap_explanation_tool,
)
from reasoning_agent_template.hcc_tools import create_hcc_feature_completeness_tool
from reasoning_agent_template.plugins import PluginContext, PluginHandle, PluginContractError
from reasoning_agent_template.runtime import RuntimeTool


HCC_MODEL_ARTIFACT_DIR = Path("artifacts") / "hcc_pathological_grade_rf"
HCC_MODEL_MANIFEST_NAME = "manifest.json"
HCC_PLUGIN_TOOL_NAMES = (
    "hcc_check_feature_completeness",
    "hcc_predict_pathological_grade",
    "hcc_explain_prediction_with_shap",
)


def create_plugin(context: PluginContext) -> PluginHandle:
    plugin_root = _plugin_root(context)
    trusted_model_root = plugin_root / HCC_MODEL_ARTIFACT_DIR
    manifest_path = trusted_model_root / HCC_MODEL_MANIFEST_NAME

    tools = [
        create_hcc_feature_completeness_tool(),
        create_hcc_prediction_tool(
            trusted_root=trusted_model_root,
            manifest_path=manifest_path,
        ),
        create_hcc_shap_explanation_tool(
            trusted_root=trusted_model_root,
            manifest_path=manifest_path,
        ),
    ]
    _validate_declared_tools(context, tools)
    return PluginHandle(
        manifest_name=context.manifest.name,
        tools={tool.name: tool for tool in tools},
    )


def _plugin_root(context: PluginContext) -> Path:
    manifest = getattr(context, "manifest", None)
    directory = getattr(manifest, "directory", None)
    if isinstance(directory, Path):
        return directory.resolve()
    return Path(__file__).resolve().parent


def _validate_declared_tools(context: PluginContext, tools: list[RuntimeTool]) -> None:
    actual = [tool.name for tool in tools]
    if len(actual) != len(set(actual)):
        raise PluginContractError("HCC plugin produced duplicate tool names")
    declared = [tool.name for tool in context.manifest.tools]
    if declared != list(HCC_PLUGIN_TOOL_NAMES):
        raise PluginContractError("HCC plugin manifest does not declare the expected tool set")
    if actual != declared:
        raise PluginContractError("HCC plugin tools do not match the manifest declarations")
