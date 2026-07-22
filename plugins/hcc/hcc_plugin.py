from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any

from reasoning_agent_template.hcc_contracts import HCC_FEATURE_NAMES, HccDomainError
from reasoning_agent_template.hcc_model_artifacts import ValidatedHccModelArtifact
from reasoning_agent_template.hcc_ml_tools import (
    create_hcc_prediction_tool,
    create_hcc_shap_explanation_tool,
)
from reasoning_agent_template.plugins import PluginContext, PluginHandle, PluginContractError
from reasoning_agent_template.runtime import RuntimeTool


HCC_MODEL_ARTIFACT_DIR = Path("artifacts") / "hcc_pathological_grade_rf"
HCC_MODEL_MANIFEST_NAME = "manifest.json"
HCC_PLUGIN_TOOL_NAMES = (
    "hcc_check_feature_completeness",
    "hcc_predict_pathological_grade",
    "hcc_explain_prediction_with_shap",
    "hcc_build_structured_case_result",
)


def create_plugin(context: PluginContext) -> PluginHandle:
    plugin_root = _plugin_root(context)
    trusted_model_root = plugin_root / HCC_MODEL_ARTIFACT_DIR
    manifest_path = trusted_model_root / HCC_MODEL_MANIFEST_NAME
    workflow_module = _load_hcc_workflow_module()

    tools = [
        workflow_module.create_hcc_checkpoint_safe_feature_completeness_tool(),
        create_hcc_prediction_tool(
            trusted_root=trusted_model_root,
            manifest_path=manifest_path,
            model_loader=_load_hcc_pipeline_from_legacy_bundle,
        ),
        create_hcc_shap_explanation_tool(
            trusted_root=trusted_model_root,
            manifest_path=manifest_path,
            model_loader=_load_hcc_pipeline_from_legacy_bundle,
        ),
        workflow_module.create_hcc_structured_case_result_tool(),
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


def _load_hcc_pipeline_from_legacy_bundle(validated_artifact: ValidatedHccModelArtifact) -> Any:
    if not isinstance(validated_artifact, ValidatedHccModelArtifact):
        raise HccDomainError(
            "HCC plugin model loader requires a validated model artifact",
            code="hcc_model_artifact_invalid",
        )
    try:
        joblib_module = importlib.import_module("joblib")
        raw = joblib_module.load(validated_artifact.artifact_path)
    except ImportError as exc:
        raise HccDomainError(
            "joblib is required to load the validated HCC model artifact",
            code="hcc_ml_dependency_unavailable",
        ) from exc
    except Exception as exc:
        raise HccDomainError(
            "validated HCC model artifact could not be deserialized",
            code="hcc_model_deserialization_failed",
        ) from exc

    if isinstance(raw, dict):
        selected_features = raw.get("selected_features")
        if selected_features != HCC_FEATURE_NAMES:
            raise HccDomainError(
                "HCC model bundle feature order does not match the contract",
                code="hcc_model_pipeline_mismatch",
            )
        model = raw.get("model")
    else:
        model = raw
    if model is None:
        raise HccDomainError(
            "HCC model bundle does not contain a model",
            code="hcc_model_pipeline_mismatch",
        )
    return model


def _load_hcc_workflow_module() -> ModuleType:
    module_path = Path(__file__).resolve().with_name("hcc_workflow.py")
    spec = importlib.util.spec_from_file_location("_hcc_plugin_workflow", module_path)
    if spec is None or spec.loader is None:
        raise PluginContractError("HCC workflow module could not be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _validate_declared_tools(context: PluginContext, tools: list[RuntimeTool]) -> None:
    actual = [tool.name for tool in tools]
    if len(actual) != len(set(actual)):
        raise PluginContractError("HCC plugin produced duplicate tool names")
    declared = [tool.name for tool in context.manifest.tools]
    if declared != list(HCC_PLUGIN_TOOL_NAMES):
        raise PluginContractError("HCC plugin manifest does not declare the expected tool set")
    if actual != declared:
        raise PluginContractError("HCC plugin tools do not match the manifest declarations")
