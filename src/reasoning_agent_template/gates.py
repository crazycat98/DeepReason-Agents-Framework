from __future__ import annotations

from pathlib import Path

from reasoning_agent_template.models import EvidenceItem, GateDecision, stable_hash


DEFAULT_RUNTIME_TOOL_APPROVAL_ACTION = "execute_runtime_tool"
TOOL_RISK_CONFIGURATION_INVALID = "tool_risk_configuration_invalid"
SUPPORTED_RUNTIME_TOOL_RISK_LEVELS = frozenset({"none", "low", "medium", "high", "critical"})
RUNTIME_TOOL_APPROVAL_REQUIRED_RISKS = frozenset({"medium", "high", "critical"})


class ToolRiskConfigurationError(ValueError):
    code = TOOL_RISK_CONFIGURATION_INVALID


def normalize_tool_risk(risk_level: object) -> str:
    if not isinstance(risk_level, str):
        raise ToolRiskConfigurationError("runtime tool risk_level must be a string")
    normalized = risk_level.strip().lower()
    if not normalized:
        raise ToolRiskConfigurationError("runtime tool risk_level must not be empty")
    if normalized not in SUPPORTED_RUNTIME_TOOL_RISK_LEVELS:
        raise ToolRiskConfigurationError(
            "runtime tool risk_level must be one of: "
            + ", ".join(sorted(SUPPORTED_RUNTIME_TOOL_RISK_LEVELS))
        )
    return normalized


def runtime_tool_requires_gate(
    *,
    risk_level: object,
    approval_action: object,
) -> bool:
    normalized = normalize_tool_risk(risk_level)
    if normalized in RUNTIME_TOOL_APPROVAL_REQUIRED_RISKS:
        return True
    return _has_explicit_approval_action(approval_action)


def runtime_tool_gate_action(
    *,
    risk_level: object,
    tool_name: str,
    approval_action: object,
) -> str | None:
    del tool_name
    normalized = normalize_tool_risk(risk_level)
    if _has_explicit_approval_action(approval_action):
        return str(approval_action).strip()
    if normalized in RUNTIME_TOOL_APPROVAL_REQUIRED_RISKS:
        return DEFAULT_RUNTIME_TOOL_APPROVAL_ACTION
    return None


def _has_explicit_approval_action(approval_action: object) -> bool:
    return isinstance(approval_action, str) and bool(approval_action.strip())


class GatePolicy:
    """Evidence, approval, and workspace boundary checks for risky actions."""

    def __init__(
        self,
        *,
        workspace_root: Path,
        min_evidence_by_risk: dict[str, int] | None = None,
        approval_required_actions: set[str] | list[str] | None = None,
    ):
        self.workspace_root = Path(workspace_root).resolve()
        self.min_evidence_by_risk = {
            "none": 0,
            "low": 0,
            "medium": 1,
            "high": 2,
            "critical": 2,
            **(min_evidence_by_risk or {}),
        }
        self.approval_required_actions = set(approval_required_actions or [])

    def evaluate(
        self,
        *,
        action: str,
        risk_level: str,
        evidence: list[EvidenceItem],
        target_path: Path | None = None,
        approved_by: str | None = None,
        state_snapshot_id: str | None = None,
    ) -> GateDecision:
        reasons: list[str] = []
        status = "allow"

        if target_path is not None and not self._inside_workspace(target_path):
            reasons.append(f"target path is outside workspace: {target_path}")
            status = "deny"

        required_count = self.min_evidence_by_risk.get(risk_level, 1)
        if len(evidence) < required_count:
            reasons.append(
                f"{risk_level} action requires at least {required_count} evidence item(s); got {len(evidence)}"
            )
            if status != "deny":
                status = "interrupt"

        if action in self.approval_required_actions and not approved_by:
            reasons.append(f"{action} requires human approval")
            if status != "deny":
                status = "interrupt"

        gate_id = f"gate_{stable_hash('|'.join([action, risk_level, status, *reasons]))[:12]}"
        return GateDecision(
            gate_id=gate_id,
            risk_level=risk_level,
            status=status,
            reasons=reasons,
            required_evidence=[item.id for item in evidence],
            approved_by=approved_by,
            state_snapshot_id=state_snapshot_id,
        )

    def _inside_workspace(self, target_path: Path) -> bool:
        target = Path(target_path)
        if not target.is_absolute():
            target = self.workspace_root / target
        try:
            target.resolve(strict=False).relative_to(self.workspace_root)
            return True
        except ValueError:
            return False
