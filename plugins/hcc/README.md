# HCC Plugin

## Scope

This plugin provides a synthetic HCC pathological grade classification workflow for research, template integration, and software validation. It is not an MVI predictor, survival predictor, treatment recommender, clinical diagnosis system, or production-use care model.

The migrated HCC path is a domain layer on top of the framework. It does not replace the general workflow, checkpoint, resume, or plugin infrastructure.

## Workflow

The formal workflow is built by `build_hcc_pathological_grade_workflow()` and runs four plugin-tool nodes in order:

1. `hcc_check_feature_completeness`
2. `hcc_predict_pathological_grade`
3. `hcc_explain_prediction_with_shap`
4. `hcc_build_structured_case_result`

Feature completeness and structured result assembly are low-risk tools. Prediction and SHAP are medium-risk tools and require independent approval checkpoints in the workflow resume path. Tests may use synthetic approval resolvers, but those resolvers are test fixtures, not production approval guidance.

## Model Artifact

The plugin binds prediction and SHAP to one trusted artifact:

- Artifact id: `hcc_pathological_grade_rf`
- Relative artifact path: `artifacts/hcc_pathological_grade_rf/hcc_pathological_grade_rf_v1.joblib`
- Relative manifest path: `artifacts/hcc_pathological_grade_rf/manifest.json`
- SHA-256: `327cdcee2de66608f1796df965fdf9662e94cbdd7f09b0b1398f0816c2a75db7`
- Size: `6565244` bytes
- Pipeline structure: sklearn `Pipeline` with `StandardScaler` then `RandomForestClassifier`
- Classes: `[0, 1]`
- Positive class: `1`
- Decision threshold: `0.5`
- Training scope: synthetic

The feature order is fixed:

1. `tumor_size_cm`
2. `afp_ng_ml`
3. `alt_u_l`
4. `ast_u_l`
5. `bilirubin_umol_l`
6. `albumin_g_l`
7. `platelet_10e9_l`
8. `portal_vein_invasion`
9. `radiomics_entropy`
10. `radiomics_glcm_contrast`

## Sklearn Compatibility

The artifact was serialized with scikit-learn `1.8.0`. The current acceptance runtime used scikit-learn `1.7.2` and passed prediction, SHAP, plugin, and workflow smoke tests.

That smoke result is not a guarantee of complete cross-version deserialization compatibility. Deployment should prefer the scikit-learn version used to create the artifact. Version warnings must remain visible to validation code or be captured and asserted as the expected `InconsistentVersionWarning`; they must not be globally hidden or treated as proof of full compatibility.

## Security

Workflow payloads do not accept model paths. The plugin derives the trusted root from its own directory and uses the fixed manifest under `artifacts/hcc_pathological_grade_rf`.

Before joblib deserialization, the HCC artifact path is checked against the trusted root, the manifest is strictly parsed, the artifact size is verified, and the SHA-256 digest is matched. There is no automatic download, URL fallback, environment-variable override, glob search for newer files, or temporary synthetic model fallback.

Joblib and pickle formats can execute serialized object code during loading. This plugin only loads the fixed trusted artifact after manifest and hash validation. Sensitive workflow outputs are persisted through checkpoint reference storage. This repository does not provide a production reference backend; deployments must provide a suitable reader and writer.

## Resume Semantics

HCC workflow approval checkpoints use checkpoint version 3. Multi-approval runs archive completed approval cycles in history. Approved resumes acquire a durable execution claim before invoking the pending tool and support at-most-once invocation after the claim within the local checkpoint protocol.

The resume protocol does not promise exactly-once behavior for external side effects. If checkpoint finalization reports an uncertain outcome, operators must inspect and decide the recovery path manually. Reference reader and writer callbacks are supplied by the deployment.

## Limitations

The artifact and tests use synthetic data only. There is no clinical validation, fairness validation, generalization guarantee, external validation guarantee, regulated-device compliance claim, or production-grade reference backend. The cross-version runtime result only means the specified smoke validation passed in the tested environment.
