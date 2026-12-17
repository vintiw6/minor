# Result plots

Synthetic data (1000 simulated participants) - not real participant results.

Regenerate with `python run.py plots`.

## 01_headline_metrics.png
Accuracy / precision / recall / F1: personalized models vs 4-feature baselines.

![01_headline_metrics.png](01_headline_metrics.png)

## 02_all_models.png
Macro-F1 and accuracy of all seven tuned models.

![02_all_models.png](02_all_models.png)

## 03_confusion_matrices.png
Row-normalized confusion matrices for the four core models.

![03_confusion_matrices.png](03_confusion_matrices.png)

## 04_cross_app_generalization.png
Leave-one-application-out accuracy.

![04_cross_app_generalization.png](04_cross_app_generalization.png)

## 05_per_application.png
Macro-F1 per application for the main models.

![05_per_application.png](05_per_application.png)

## 06_learning_curve.png
Accuracy vs number of participants (personalized vs baseline LR).

![06_learning_curve.png](06_learning_curve.png)

## 07_noise_robustness.png
Macro-F1 vs synthetic response noise.

![07_noise_robustness.png](07_noise_robustness.png)

## 08_personalization_study.png
Accuracy by feature set: action only, + calibration answers, + profile.

![08_personalization_study.png](08_personalization_study.png)

## 09_feature_importance.png
Decision-tree feature importance.

![09_feature_importance.png](09_feature_importance.png)

## 10_lr_coefficients.png
Standardized LR coefficients for the ASK_FIRST class.

![10_lr_coefficients.png](10_lr_coefficients.png)

## 11_policy_distribution.png
Share of each delegation policy, overall and per app.

![11_policy_distribution.png](11_policy_distribution.png)

## 12_profile_effect.png
ASK_FIRST rate by automation comfort, split by stakes.

![12_profile_effect.png](12_profile_effect.png)

## 13_simulation_experiment.png
Baseline experiment: preference match, unwanted auto-execution, time cost.

![13_simulation_experiment.png](13_simulation_experiment.png)

## 14_confidence_calibration.png
Reliability diagram of the calibrated models + safety threshold.

![14_confidence_calibration.png](14_confidence_calibration.png)
