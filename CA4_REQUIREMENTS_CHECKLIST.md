# CA4 Requirements Checklist

Use this alongside the official 12-page instruction document. Tick each item only after you have run it and verified the evidence.

- [ ] Problem definition, stakeholders, classification target and success criteria
- [ ] Dataset source, suitability, records/features/target, numeric/categorical discussion and limitations
- [ ] Rows/columns/types, missing values, duplicates, unusual values, target distribution, before/after cleaning
- [ ] EDA: target, feature distributions, feature-target relationships, correlation, domain-specific plot and written interpretations
- [ ] X/y split; train/validation/test; fixed random state; imputation; encoding if needed (numeric-only selected predictors, so explain why none is needed); scaling; IQR outlier inspection and justified treatment; train-only fitting; reproducible pipeline
- [ ] Feature engineering, identifiers removed, transformations and feature-selection rationale
- [ ] Baseline model and metrics
- [ ] At least four algorithms trained and compared
- [ ] Accuracy, precision, recall, F1, ROC-AUC, PR-AUC and confusion matrix
- [ ] Stratified cross-validation, results, stability/generalisation discussion
- [ ] GridSearchCV/RandomizedSearchCV, search space, best parameters, CV score and untouched test evaluation
- [ ] At least four ensemble approaches: Random Forest, two boosting methods, and Voting/Stacking/Blending
- [ ] Model diversity and prediction disagreement analysis
- [ ] Feature importance, permutation importance, SHAP/LIME where feasible, plain-language interpretation and no causal claims
- [ ] Error analysis including false positives/false negatives and patterns
- [ ] Final model selected using validation/CV evidence, interpretability, complexity and usefulness
- [ ] Complete fitted preprocessing + model pipeline saved as `model_pipeline.joblib`; reload verification
- [ ] Flask backend loads saved model; no retraining per request; GET `/health`; POST `/predict`; JSON; probability; validation/errors
- [ ] Functional frontend, dashboard/form, real API call, prediction/probability and model information
- [ ] End-to-end integration demonstrated; successful and invalid-input tests
- [ ] Deployment attempted/documented; URLs included only if actually live
- [ ] Git/GitHub, requirements files, README, fixed random state, relative paths, organised folders and setup instructions
- [ ] Real-world meaning, stakeholders, limitations, ethical/fairness risks, future work and production-readiness discussion
- [ ] Notebook contains the required sections; report contains the required report sections; live demo prepared for viva
