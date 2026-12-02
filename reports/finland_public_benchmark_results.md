# Public measured-data benchmark — result notes

> This is an external benchmark on one Finnish secondary school. It is not Galgotias University data and cannot establish local performance.

## Dataset and attribution

Kuusisto, A., Latva, J., & Wilén, E. (2026). *Food waste dataset: secondary school in Finland 2024–2025*. Zenodo. https://doi.org/10.5281/zenodo.20825233. CC BY 4.0.

The source workbook contains 155 school-day records dated 2024-08-08 through 2025-04-11. Targets are diner count (`DINERS`), plate waste per diner (`PW/g/diner`), and kitchen/serving waste (`KSW kg`). The diner-count and plate-waste-per-diner columns are complete. One KSW value is missing in the training period; it is excluded from that target's training only, with no imputation. Validation and test KSW labels are complete.

## Experimental method

Rows were ordered by service date and split chronologically: training 108 records (2024-08-08–2025-01-29), validation 23 (2025-01-30–2025-03-10), and final test 24 (2025-03-11–2025-04-11). No random split was used.

Three regressors were trained: ordinary linear regression, random forest, and XGBoost. Historical-mean and last-seven-service-mean baselines were also reported. Features were limited to the known menu-cycle ID, weekday, month, and service order. No weather, holiday, attendance, or exam variables were invented. The model with the lowest validation MAE was selected per target; selected models were refit on training plus validation before final test scoring. The test set was not used for model selection. For each target, only rows with a measured label in that target were used.

Target-specific labeled observation counts (training / validation / test): Diners per school day: 108 / 23 / 24; Plate waste per diner: 108 / 23 / 24; Kitchen and serving waste: 107 / 23 / 24.

## Results

| Target | Model | Selected on validation | Validation MAE | Test MAE | Test RMSE | Test sMAPE (%) |
|---|---|:---:|---:|---:|---:|---:|
| DINERS | Historical mean baseline | No | 32.25 | 45.88 people | 55.52 people | 12.07 |
| DINERS | Last-7-service mean baseline | No | 30.48 | 43.58 people | 53.29 people | 11.50 |
| DINERS | Linear regression | Yes | 25.08 | 39.39 people | 50.15 people | 10.44 |
| DINERS | Random forest | No | 29.53 | 35.41 people | 45.27 people | 9.43 |
| DINERS | XGBoost | No | 28.81 | 31.47 people | 42.83 people | 8.42 |
| PW_g_per_diner | Historical mean baseline | No | 5.25 | 7.48 g per diner | 8.69 g per diner | 38.17 |
| PW_g_per_diner | Last-7-service mean baseline | No | 4.46 | 5.69 g per diner | 6.89 g per diner | 30.70 |
| PW_g_per_diner | Linear regression | No | 5.43 | 4.47 g per diner | 7.36 g per diner | 22.59 |
| PW_g_per_diner | Random forest | No | 3.84 | 4.78 g per diner | 6.75 g per diner | 26.38 |
| PW_g_per_diner | XGBoost | Yes | 3.42 | 5.22 g per diner | 7.35 g per diner | 27.99 |
| KSW_kg | Historical mean baseline | No | 4.72 | 6.13 kg | 6.34 kg | 97.21 |
| KSW_kg | Last-7-service mean baseline | No | 3.71 | 3.63 kg | 4.39 kg | 72.17 |
| KSW_kg | Linear regression | No | 3.56 | 5.33 kg | 7.00 kg | 80.50 |
| KSW_kg | Random forest | Yes | 2.76 | 4.20 kg | 5.14 kg | 75.35 |
| KSW_kg | XGBoost | No | 2.88 | 5.19 kg | 5.87 kg | 87.35 |

## Findings to phrase cautiously

- **Diners per school day:** Linear regression was selected by validation MAE (25.08). On the final test period, its MAE was 39.39 people versus 43.58 for the last-seven-service baseline (9.6% lower error). The lowest test MAE belonged to XGBoost (31.47); this test-only ranking is not used to select the model.
- **Plate waste per diner:** XGBoost was selected by validation MAE (3.42). On the final test period, its MAE was 5.22 g per diner versus 5.69 for the last-seven-service baseline (8.2% lower error). The lowest test MAE belonged to Linear regression (4.47); this test-only ranking is not used to select the model.
- **Kitchen and serving waste:** Random forest was selected by validation MAE (2.76). On the final test period, its MAE was 4.20 kg versus 3.63 for the last-seven-service baseline (15.7% higher error). The lowest test MAE belonged to Last-7-service mean baseline (3.63); this test-only ranking is not used to select the model.

## Draft discussion paragraph

On this public Finnish secondary-school dataset, validation-based model selection selected different regressors for diner count, plate waste per diner, and kitchen/serving waste. The selected diner-count and plate-waste models had lower test MAE than the last-seven-service baseline, while the selected kitchen/serving-waste model had higher test MAE than that baseline. The lowest test MAE did not always belong to the validation-selected model. These differences illustrate uncertainty on a short series. The benchmark is limited to 24 chronological test observations from one school and includes the dataset's intervention period in the final segment. It supports only dataset-specific forecasting findings; it does not establish system-wide waste reduction or redistribution performance.

## Limitations and reproducibility

The sample is short (155 observations), single-site, and includes a late intervention period: the dataset description identifies the last 20 days as intervention observations, all of which fall in this experiment's test interval. Menu and calendar features are limited; institutional attendance, weather, exam calendars, preparation quantities, and redistribution outcomes are unavailable. The three models use fixed, predeclared settings rather than broad hyperparameter search. Treat this as an external preliminary benchmark, not the project's final local evaluation.

Reproduce with `python src\public_benchmark.py`. Outputs: `data/finland_school_food_waste_clean.csv`, `data/finland_benchmark_results.csv`, and `data/finland_benchmark_test_predictions.csv`.
