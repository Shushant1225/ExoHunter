# ExoHunter: Is It a Real Planet?
## Machine Learning CA4 Project Report

> Replace every bracketed item with actual results from your completed notebook. Do not submit fabricated metrics.

### 1. Abstract
This project develops ExoHunter, a machine-learning application that analyses Kepler Objects of Interest (KOIs). It uses the NASA Exoplanet Archive cumulative table to distinguish confirmed planets from false-positive signals and to prioritise still-unconfirmed candidate signals. The workflow includes data cleaning, exploratory analysis, preprocessing, feature engineering, multiple classification algorithms, ensemble learning, cross-validation, hyperparameter tuning, explainability, error analysis, model persistence and a Flask-powered web interface. The model provides estimates only and does not independently confirm astronomical discoveries.

### 2. Problem Statement
Kepler observations contain transit-like signals that may be caused by planets or false positives. Reviewing these signals requires careful analysis. ExoHunter explores whether measurable transit and stellar properties can support a reproducible classification and candidate-prioritisation workflow.

### 3. Objectives
- Analyse the NASA KOI dataset and its quality.
- Build a binary classifier using confirmed and false-positive examples.
- Compare at least four ML algorithms and multiple ensemble methods.
- Evaluate with multiple metrics and cross-validation.
- Tune hyperparameters without using the test set.
- Explain influential features and inspect incorrect predictions.
- Export the complete preprocessing/model pipeline.
- Integrate the saved model with a backend API and functional frontend.

### 4. Domain and Real-World Context
Domain: astronomy and space science. Potential users include students, educators and researchers exploring candidate prioritisation. The system is decision support only; scientific confirmation requires independent review and follow-up observations.

### 5. Dataset Source and Description
Source: NASA Exoplanet Archive, Kepler Objects of Interest Cumulative Table, DOI https://doi.org/10.26133/NEA4.
Download/access date: [INSERT DATE/TIME].
Rows: [INSERT]. Columns: [INSERT].
Target: `koi_disposition`.
Training labels: `CONFIRMED` and `FALSE POSITIVE`. Candidate rows are held aside for scoring.

### 6. Feature Description
List the features actually retained by the notebook and explain each in plain language. The project uses orbital period, transit timing/duration/depth, planet radius, equilibrium temperature, insolation, signal-to-noise and stellar properties where available. Derived features include duration/period ratio and log-transformed radius/depth.

### 7. Data Quality Analysis
Report missing values, duplicates, unusual values, class counts and rows before/after cleaning: [INSERT ACTUAL OUTPUTS]. Include the IQR outlier summary and explain why extreme astronomical measurements were not automatically deleted. All retained input predictors are numerical, so categorical encoding is not required; explain this decision.

### 8. EDA
Insert target distribution, feature histograms, feature-target boxplots, correlation heatmap and orbital period vs planet radius plot. Explain each important graph in your own words.

### 9. Preprocessing
Explain the train/validation/test split (60/20/20), fixed random state, median imputation, scaling, and why the preprocessing is fitted only on training data inside a pipeline.

### 10. Feature Engineering
Explain the derived features and transformations. Mention how invalid/non-positive values are handled.

### 11. Feature Selection
List retained features. Explain why identifiers, target, `koi_pdisposition`, `koi_score`, false-positive flags and text comments are excluded to prevent leakage or irrelevant learning.

### 12. Machine Learning Models
Describe Logistic Regression, Decision Tree, K-Nearest Neighbours and Random Forest. Explain one strength and limitation of each.

### 13. Model Comparison
Insert the validation comparison table containing accuracy, precision, recall, F1, ROC-AUC and PR-AUC. Discuss why no single metric is sufficient.

### 14. Cross-Validation
Insert the 5-fold stratified CV table, including the final candidate models where produced. Compare mean F1 and standard deviation with validation performance. Discuss stability/generalisation.

### 15. Hyperparameter Tuning
Describe GridSearchCV, parameter search space, best parameters, best CV score and validation result: [INSERT].

### 16. Ensemble Learning
Describe Random Forest, AdaBoost, Gradient Boosting and Soft Voting. Insert the comparison table and compare them with individual models.

### 17. Model Diversity
Insert the pairwise disagreement heatmap. Explain whether models make different predictions and why diversity can help an ensemble.

### 18. Explainability and Feature Importance
Insert permutation importance and, if successfully generated, SHAP summary plot. Explain top features in plain language. Importance indicates model reliance/association, not causation.

### 19. Error Analysis
Insert confusion matrix and classification report. Discuss false positives and false negatives, example error patterns and possible causes.

### 20. Final Model Selection
Selected model: [INSERT]. Justify using validation results, CV stability, interpretability, complexity and usefulness. Do not select based on test performance.

### 21. ML Pipeline and Model Persistence
Explain the preprocessing + estimator pipeline and `models/model_pipeline.joblib`. Include reload verification.

### 22. Backend API Architecture
Explain Flask, model loading at startup, `GET /health`, `POST /predict`, input validation, JSON response and error handling.

### 23. Frontend UI
Add screenshots of the running UI and describe the measurement form, prediction and probability display.

### 24. Frontend–Backend–ML Integration
Describe the full flow: user input → frontend → Flask API → saved pipeline → prediction → JSON response → frontend result. Include evidence of one successful prediction and one invalid-input test.

### 25. Deployment
Platform: [INSERT]. Frontend URL: [INSERT]. Backend URL: [INSERT]. If not deployed, explain local execution and the deployment steps attempted.

### 26. Results and Interpretation
Insert actual untouched test metrics and interpret them. State that probability is model confidence, not certainty or scientific confirmation.

### 27. Limitations
Discuss missing data, catalogue-label limitations, possible historical bias, changing catalogue information, class imbalance and the fact that candidate scoring is not confirmation.

### 28. Future Improvements
Consider later-release validation, light-curve time-series features, probability calibration, additional models and independent follow-up data.

### 29. Conclusion
Summarise the completed workflow, selected model, application integration and what was learned. Base all claims on actual outputs.

### 30. References
1. NASA Exoplanet Archive, Kepler Objects of Interest Cumulative Table, DOI: https://doi.org/10.26133/NEA4
2. NASA Exoplanet Archive KOI column definitions: https://exoplanetarchive.ipac.caltech.edu/docs/API_kepcandidate_columns.html
3. Scikit-learn documentation: https://scikit-learn.org/stable/
4. SHAP documentation: https://shap.readthedocs.io/
