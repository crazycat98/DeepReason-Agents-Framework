# HCC Module Mapping

This mapping treats `C:\Users\lijiayin\Desktop\projects\hcc-causal-agent-prototype` as the read-only source project and `C:\Users\lijiayin\Desktop\projects\DeepReason-Agents-Framework` as the only writable target repository.

Migration types:

- **Reference:** keep as design input only for now.
- **Thin adapter later:** wrap an existing capability without reimplementing it.
- **Config/docs later:** express behavior through OpenCode/DeepReason rules, agents, skills, commands, or docs first.
- **Do not migrate now:** explicitly outside the current stage.

| HCC module | Original path | DeepReason target module | Migration type | Migration reason | Dependencies | Risk | Acceptance |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Project safety and scope | `README.md`, `agent/README.md` | `AGENTS.md`, `docs/hcc_migration_plan.md`, `docs/hcc_architecture.md` | Config/docs later | Preserve synthetic-only, non-clinical, tool-boundary constraints. | Existing DeepReason rules and gate docs. | Safety language could be weakened during rewrite. | HCC constraints are explicit and do not override general framework rules. |
| Vercel AI SDK agent loop | `agent/src/runner.ts`, `agent/src/tools.ts`, `agent/src/systemPrompt.ts` | Legacy reference; possible future OpenCode command or adapter boundary | Do not migrate now | Current stage must not move the old Agent loop into DeepReason. | Vercel AI SDK, Zod schemas, deterministic tools. | Recreating the loop would add custom runtime cost. | Documented as legacy reference only. |
| Feature schema | `agent/src/features.ts`, `agent/src/predictionTypes.ts` | Future HCC domain schema or tool input contract | Thin adapter later | Needed to validate the 10 synthetic causal candidate features before prediction. | Synthetic feature names and validation rules. | Schema drift can break parity with the old model. | Future adapter validates complete inputs and blocks downstream tools when fields are missing. |
| Random Forest prediction | `ml-service/src/hcc_synthetic/predictor.py`, `ml-service/artifacts/hcc_rf_pipeline.joblib` | Future deterministic `RuntimeTool` adapter | Thin adapter later | Prediction probabilities and labels must come only from the RF tool. | Model artifact, feature schema, Python service boundary. | Agent-generated probabilities or untracked model versions. | Evidence item records label, probabilities, model metadata, and tool status. |
| SHAP explanation | `ml-service/src/hcc_synthetic/explanation.py` | Future deterministic `RuntimeTool` adapter | Thin adapter later | SHAP values must come only from SHAP TreeExplainer output. | Prediction output, model artifact, complete features. | SHAP values could be paraphrased into unsupported causal claims. | Evidence item records top features, values, and causal-candidate consistency labels. |
| Synthetic data and training | `ml-service/src/hcc_synthetic/data.py`, `training.py`, `ml-service/scripts/train_model.py` | Documentation reference only in this stage | Do not migrate now | Training and artifact generation are outside the baseline stage. | Python ML dependencies, generated artifacts. | Running training creates artifacts and changes metrics. | No training, eval, cache, or model-file changes occur. |
| ML service HTTP boundary | `ml-service/src/hcc_synthetic/server.py`, `ml-service/scripts/run_server.py` | Future external service or local tool wrapper | Thin adapter later | Keeps ML execution separate from Agent reasoning. | Python runtime, RF predictor, SHAP explainer. | Service availability failures could tempt fallback guessing. | Failures become evidence gaps and gate-blocking conditions. |
| Retrieval engine | `retrieval/src/search.ts`, `retrieval/src/schema.ts`, `retrieval/knowledge-base.json` | Future retrieval adapter plus EvidenceLedger ingestion | Thin adapter later | Public, traceable snippets become medical background evidence. | Local KB, BM25, hash embedding, rerank. | Untraceable or stale evidence could enter reports. | Retrieved snippets are normalized with source URL, locator, hash, and support status. |
| Evidence governance | `agent/src/deepreason/evidence.ts` in old prototype baseline phases | DeepReason `EvidenceLedger` and HCC claim-evidence docs | Config/docs later | Medical report claims must bind to evidence before release. | Retrieval, RF, SHAP, source verification. | Claim text may exceed evidence support. | Unsupported claims route to retry, limitation, or denial. |
| Gate policy | `agent/src/deepreason/evidence.ts`, old HCC gate/report tests | DeepReason `GatePolicy` with HCC-specific policy | Config/docs later | Gate decides full, limited, interrupt, or deny behavior. | EvidenceLedger, claim map, source verification, disclaimer. | Missing gate could allow unsupported medical conclusions. | Report generation requires gate allow or limited status and permitted claim IDs. |
| Report formatter | `agent/src/report.ts`, old `generateHccReport` design | Future evidence-only report tool or skill | Thin adapter later | Reports should consume only allowed evidence and gate decisions. | GatePolicy, claim map, source verification, safety disclaimer. | Report writer could invent values or citations. | Report includes only permitted claims and records omitted evidence gaps. |
| Session and case memory | `memory/src/store.ts`, `memory/data/` | DeepReason Memory proposal and approval path | Thin adapter later | Preserve revisit comparison while blocking direct long-term writes. | Patient/session IDs, evidence IDs, gate result, approval metadata. | Unsafe synthetic case interpretations could be persisted. | No approval means proposal only; approved write is audited and evidence-bound. |
| Workflow config | `configs/workflows/hcc_analysis.workflow.json` | Future OpenCode/DeepReason workflow docs or disabled config | Config/docs later | Captures HCC step order and bounded retries. | AgentsSpec, handler registry, gates. | Copying config too early may imply executable readiness. | Current docs define workflow without modifying `configs`. |
| Agent spec | `configs/agents/hcc_analysis.agents.json` | Future OpenCode agents/subagents or DeepReason AgentSpec docs | Config/docs later | Defines role permissions and tool ownership. | Workflow nodes, tools, memory scopes. | HCC roles could override generic DeepReason roles. | Roles remain domain-layer additions and do not narrow protected framework roles. |
| Next.js demo UI | `web/app/page.tsx`, `web/app/api/analyze/route.ts`, `web/` | External app reference or future thin API client | Do not migrate now | UI migration is not part of baseline documentation. | Next.js, Tailwind, API payloads. | UI work could pull Node dependencies or shift runtime scope. | No web files or dependencies are touched. |
| Evaluation loop | `eval/run-eval.ts`, `eval/datasets/`, `eval/reports/` | Future DeepReason safety/parity evaluation plan | Do not migrate now | Eval changes are a later milestone after design approval. | Legacy runner, deterministic tools, reports. | Running eval can generate report artifacts. | No eval command is run and no eval reports are changed. |
| Legacy migration baseline doc | `docs/DEEPREASON_HCC_MIGRATION_BASELINE.md` | `docs/hcc_module_mapping.md` and architecture docs | Reference | Provides prior mapping, phases, and safety intent. | Old prototype docs. | Contains later-phase implementation history that may not apply to this repo. | New mapping is rewritten as a current-stage plan, not copied as executable status. |

## Dependency Order

1. Safety rules and task modes.
2. Feature schema contract.
3. Deterministic RF and SHAP tool contracts.
4. Retrieval and source verification contracts.
5. EvidenceLedger and Claim-Evidence mapping.
6. GatePolicy and evidence-only report rules.
7. Memory proposal and approval rules.
8. Runtime adapter and API integration.
9. Evaluation and legacy parity.

## Cross-Cutting Acceptance

- No HCC business module is created during the baseline stage.
- No model artifact is moved, trained, or regenerated.
- No workflow executor is modified.
- Existing DeepReason generic capabilities remain intact.
- Every future executable migration step must state its owner, dependencies, evidence output, gate behavior, rollback path, and tests before implementation.

