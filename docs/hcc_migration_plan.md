# HCC Migration Plan

## Project Goal

The HCC migration will bring the existing synthetic HCC causal agent prototype into DeepReason as a domain-specific layer while preserving DeepReason as a general-purpose reasoning framework.

The immediate goal is a development baseline: document the migration target, safety boundaries, module mapping, and staged acceptance criteria. This stage does not implement HCC Python modules, move model artifacts, replace the workflow runtime, or change business code under `src`, `tests`, `configs`, or `knowledge`.

## Task Modes

### `case_analysis`

Analyze one synthetic patient-like HCC case. The workflow checks whether the required synthetic features are complete, retrieves prior approved case memory if available, calls deterministic Random Forest prediction, calls deterministic SHAP explanation, retrieves traceable medical background evidence, binds claims to evidence, applies gates, produces a limited non-clinical report, and creates a memory proposal instead of directly writing long-term memory.

### `research_analysis`

Answer research or background questions about HCC-related concepts, methods, or evidence. This mode should use retrieval and evidence governance without running patient-case prediction or SHAP tools unless the user explicitly supplies a synthetic case and asks for case analysis.

### `hybrid_analysis`

Combine synthetic case analysis with research context. The workflow may use deterministic case tools and retrieval, but the report must keep case-derived outputs, research evidence, and uncertainty boundaries separate. Any medical statement must remain evidence-bound and gate-approved.

## Migration Scope

- Add HCC domain documentation and OpenCode-native constraints.
- Define how HCC roles, workflows, deterministic tools, evidence, gates, and memory proposals map onto DeepReason concepts.
- Keep the old HCC project as read-only reference material.
- Treat Random Forest and SHAP as deterministic runtime tools or external services.
- Use DeepReason `EvidenceLedger`, `GatePolicy`, and Memory proposal patterns for HCC report and memory safety.
- Preserve DeepReason's general architecture, skills, gates, memory, plugins, and configurable workflows.

## Out Of Scope

- No HCC Python business module creation in this stage.
- No model artifact migration.
- No workflow executor modification.
- No `src`, `tests`, `configs`, or `knowledge` business-file changes.
- No dependency install, dependency removal, training, evaluation, cache-generating command, or artifact generation.
- No replacement of the legacy Vercel AI SDK Agent loop in this stage.
- No clinical validation claim. The HCC prototype remains synthetic, non-clinical, and demonstration-only.

## Module Migration Order

1. **Baseline documentation**
   - Establish project rules, migration plan, architecture boundary, and module mapping.
2. **OpenCode-native configuration design**
   - Draft HCC agents, commands, skills, permissions, and MCP/tool adapter boundaries as docs or disabled-by-default config.
3. **Deterministic tool adapter specification**
   - Specify how Random Forest, SHAP, retrieval, and source verification will be invoked as thin adapters.
4. **Evidence and gate contract design**
   - Define HCC Evidence items, claim-evidence mapping, report gate policy, and limited-output behavior.
5. **Memory proposal contract design**
   - Define proposal payloads, approval metadata, rejected-write reasons, and audit requirements.
6. **Runtime integration plan**
   - Only after the above is accepted, plan a minimal DeepReason/OpenCode execution path without carrying over the Vercel AI SDK loop as the main runtime.
7. **Evaluation and parity plan**
   - Define regression, safety, and parity metrics before switching any user-facing path.

## Phase Acceptance Criteria

| Phase | Acceptance criteria |
| --- | --- |
| Baseline documentation | `AGENTS.md` contains HCC constraints; the three HCC docs exist; no business code is modified. |
| Configuration design | HCC roles and commands are described using OpenCode-native ownership; examples are disabled by default when risk exists. |
| Tool adapter specification | Each deterministic tool has inputs, outputs, owner, failure mode, evidence output, and gate requirements. |
| Evidence and gate contract | Medical report generation is impossible without approved evidence and a gate decision in the design. |
| Memory proposal contract | Long-term memory writes require proposal metadata and approval; no direct write path is part of the target design. |
| Runtime integration plan | The planned runtime uses OpenCode/DeepReason capabilities first and limits custom code to thin adapters. |
| Evaluation and parity plan | Case, research, hybrid, safety, and legacy-parity metrics are documented before implementation. |

## Risks

- **Over-migration risk:** Rebuilding the old local agent framework or Vercel AI SDK loop inside DeepReason would increase maintenance cost.
- **Medical safety risk:** Allowing an Agent to invent probabilities, SHAP values, citations, or conclusions would break the evidence boundary.
- **Memory risk:** Direct long-term writes could store unsafe or unsupported synthetic case interpretations.
- **Framework regression risk:** HCC-specific assumptions could narrow DeepReason's general-purpose workflows.
- **Artifact risk:** Training or evaluation commands could generate caches, reports, or model files outside this phase's scope.
- **Encoding risk:** Some legacy HCC docs contain mojibake; use them for architecture intent, but rewrite new docs cleanly.

## Rollback Principles

- Keep changes small and document-first.
- Do not delete or rewrite existing DeepReason capabilities to support HCC.
- If a migration step changes runtime behavior unexpectedly, revert that step before continuing to the next milestone.
- Keep the old HCC project read-only so it remains a stable comparison source.
- Prefer disabled configuration, design docs, and explicit approval gates before executable integration.

