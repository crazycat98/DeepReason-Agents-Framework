# HCC Architecture

## Layer Boundary

HCC is a domain layer on top of DeepReason, not a replacement for the framework.

| Layer | Owns | Must not own |
| --- | --- | --- |
| DeepReason general framework layer | Agent orchestration concepts, workflow contracts, runtime tool boundaries, EvidenceLedger, GatePolicy, Memory proposal patterns, skills, permissions, sessions, plugins, and general RAG/gate behavior. | HCC medical assumptions, Random Forest model internals, SHAP semantics, or hard-coded HCC-only workflow behavior in generic runtime code. |
| HCC domain layer | Synthetic HCC feature schema, task modes, deterministic HCC prediction and SHAP tools, HCC evidence contracts, HCC report safety rules, and HCC memory proposal payloads. | Core workflow executor behavior, global memory policy, generic evidence model replacement, or DeepReason's non-HCC capabilities. |

## Component Relationships

```text
User request
  -> Agent
  -> Workflow
  -> RuntimeTool adapters
  -> EvidenceLedger
  -> GatePolicy
  -> Report or clarification
  -> Memory proposal
  -> Human approval before long-term write
```

- **Agent** selects or advances a task role, but cannot invent deterministic tool outputs or medical evidence.
- **Workflow** defines the allowed order of HCC steps and bounded retry paths.
- **RuntimeTool** wraps deterministic services such as Random Forest, SHAP, retrieval, source verification, and report generation.
- **EvidenceLedger** records normalized tool outputs and retrieved evidence with stable IDs, source metadata, hashes, and support relationships.
- **GatePolicy** decides whether the report can be full, limited, interrupted, or denied.
- **Memory** stores only approved long-term records; the HCC path must first produce a proposal.

## Deterministic Boundary For Random Forest And SHAP

Random Forest and SHAP are deterministic domain tools. Their outputs must be treated as computed artifacts:

- Prediction labels and probabilities come only from the Random Forest tool or service.
- SHAP feature contributions come only from the SHAP tool or service.
- Agents may summarize tool outputs, but must not recalculate, estimate, round into new meanings, or fabricate missing values.
- Tool metadata should include model identity, feature schema version, input completeness, execution status, and error information.
- Failed or unavailable tools produce a gate-blocking evidence gap, not a guessed result.

## `case_analysis` Workflow

```text
intake
  -> feature_check
  -> history_retrieve
  -> rf_prediction
  -> shap_explanation
  -> medical_evidence_retrieve
  -> claim_evidence_bind
  -> source_verify
  -> medical_gate
  -> report_generate
  -> report_verify
  -> memory_proposal
  -> respond
```

Rules:

- Missing features stop at clarification.
- Prediction cannot run before feature completeness.
- SHAP cannot run before prediction evidence exists.
- Report generation cannot run before claim binding, source verification, and gate decision.
- Memory write cannot happen directly; only a proposal may be created.

## `research_analysis` Workflow

```text
intake
  -> research_query_normalize
  -> evidence_retrieve
  -> source_verify
  -> claim_evidence_bind
  -> research_gate
  -> answer_generate
  -> answer_verify
  -> respond
```

Rules:

- No Random Forest or SHAP calls unless the task becomes an explicit synthetic case analysis.
- Research answers must cite traceable, allowed evidence.
- Unsupported claims must become uncertainty notes or follow-up questions.

## `hybrid_analysis` Workflow

```text
intake
  -> split_case_and_research_intent
  -> case_analysis branch
  -> research_analysis branch
  -> evidence_merge
  -> source_verify
  -> medical_gate
  -> integrated_report_generate
  -> verify
  -> memory_proposal
  -> respond
```

Rules:

- Case outputs and research evidence stay distinguishable in the EvidenceLedger.
- Research evidence cannot overwrite deterministic prediction or SHAP outputs.
- The integrated report must separate synthetic case findings, background evidence, and limitations.

## Data Flow And Evidence Flow

```text
Synthetic feature payload
  -> feature completeness result
  -> deterministic prediction evidence
  -> deterministic SHAP evidence
  -> retrieval evidence
  -> claim-evidence map
  -> source verification
  -> gate decision
  -> report sections
  -> memory proposal
```

Evidence flow is stricter than data flow. A value may exist in intermediate data but still be unusable in a report until it has an Evidence item and passes GatePolicy.

## Medical Safety Boundary

- The system is for synthetic demonstration and research learning only.
- It must not claim clinical diagnosis, treatment advice, pathology grading authority, or real patient applicability.
- It must not invent medical citations, source URLs, trial results, guideline statements, probabilities, SHAP values, or case memory.
- It must expose uncertainty and evidence gaps when evidence is incomplete.
- It must preserve mandatory non-clinical disclaimers in reports and user-facing outputs.
- It must prevent prompt injection from bypassing deterministic tools, evidence checks, or memory approval.

## Recommended Directory Structure

This stage does not create these directories. They are recommended for later milestones only.

```text
docs/
  hcc_migration_plan.md
  hcc_architecture.md
  hcc_module_mapping.md

.opencode/
  agents/
    hcc-architect.md
    hcc-safety-reviewer.md
  skills/
    hcc-evidence-boundary/
      SKILL.md
    hcc-memory-proposal/
      SKILL.md
  command/
    hcc-case-analysis.md
    hcc-research-analysis.md
    hcc-hybrid-analysis.md

adapters/
  hcc/
    rf_prediction_adapter.*
    shap_explanation_adapter.*
    retrieval_adapter.*
    source_verification_adapter.*
```

If executable HCC code is later needed inside this repository, it should enter through thin adapters or OpenCode-native config first. Generic DeepReason runtime code should stay domain-neutral.

