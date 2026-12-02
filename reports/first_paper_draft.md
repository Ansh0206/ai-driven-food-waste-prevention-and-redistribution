# MessWise: A Modular Agent-Based Decision-Support Workflow for Food Preparation, Waste Monitoring, and Surplus Redistribution

**Working first draft — for review and completion**  
**Authors:** [Add author names]  
**Affiliation:** [Add department, institution, and course details]

## Abstract

Institutional food services must decide how much food to prepare before actual attendance and consumption are known. Over-preparation can create avoidable surplus, while under-preparation can result in unmet demand. This paper presents MessWise, a modular decision-support prototype connecting demand forecasting, preparation planning, waste recording, surplus assessment, recipient allocation, and orchestration. Three forecasting models were evaluated on a public measured dataset containing 155 school-day records from one Finnish secondary school, using a chronological 70/15/15 split and historical-mean and last-seven-service baselines. Validation-selected linear regression achieved a diner-count test MAE of 39.39 people versus 43.58 for the recent-mean baseline; selected XGBoost achieved a plate-waste test MAE of 5.22 g/diner versus 5.69. For kitchen/serving waste, selected random forest achieved a test MAE of 4.20 kg, higher than the 3.63 kg last-seven-service baseline. Additional public-data experiments used 401 paired tray records from an Italian canteen and a 500-request pickup scheduling test dataset. Course-specific pixel-to-mass calibration achieved 9.43 g test MAE per tray-course; a perishability-priority assignment matched 50 perishable requests to 50 volunteer trips in a simplified benchmark, compared with five under a distance-first assignment, at a higher distance proxy. These results are preliminary and dataset-specific. No result measures local food recovery or actual waste reduction.

**Keywords:** food waste prevention; demand forecasting; decision support; meal preparation; surplus allocation; modular system; school catering

## 1. Introduction

Food-service kitchens make production decisions before they know exactly how many diners will attend or how much food they will consume. Preparing too much can lead to serving surplus, while preparing too little can leave demand unmet. Better attendance and demand estimates can support meal planning, but forecasting alone does not record the resulting waste or determine how approved surplus might be allocated.

Prior empirical work has examined machine-learning models for short-term demand forecasting in catering operations. Rodrigues et al. compared forecasting approaches using data from three catering services and reported that model performance varied by service; their analysis estimated potential reductions in wasted meals and unmet demand when forecasts informed decisions [1]. In school catering, Malefors et al. evaluated interventions including guest forecasting and a plate-waste tracker across Swedish school canteens, reporting effects across serving and plate-waste measures [2]. A recent review organizes quantitative food-waste research into descriptive, predictive, and prescriptive approaches, and identifies opportunities to connect these functions [3].

This work develops MessWise as a modular workflow connecting these types of decision support. The system represents distinct software roles—demand forecasting, kitchen preparation, waste monitoring, surplus assessment, recipient allocation, and orchestration. The current implementation is a local Streamlit prototype; the roles are model- or rule-based components coordinated by the application, rather than independent autonomous agents.

The project has two evaluation strands. First, three forecasting models are compared on a measured public dataset from one Finnish secondary school. Second, the end-to-end application workflow is demonstrated with explicitly synthetic service data and simulated recipient records. The public benchmark evaluates forecasting accuracy only; the scenario demonstration shows how the software components pass information through the workflow. Neither strand measures a real-world reduction in food waste.

## 2. System design

### 2.1 Workflow overview

For a selected meal service, the workflow proceeds through six components:

1. **Demand Forecasting Agent:** estimates the expected number of diners from the selected model and the active service dataset.
2. **Mess Preparation Agent:** converts the forecast into a recommended preparation quantity using shortage and waste cost assumptions and the validation-error spread.
3. **Waste Monitoring Agent:** calculates the scenario surplus as prepared quantity minus consumed quantity.
4. **Surplus Assessment Agent:** applies configurable example screening rules to the food category and time inputs. A passing screen means the scenario can be reviewed; it does not certify food safety.
5. **Organization Supply Agent:** after staff approval, compares a max-min recipient-coverage allocation with a nearest-first baseline using recipient needs, capacities, and distances.
6. **Orchestration Agent:** combines the stage outputs into a final scenario summary and pauses the allocation stage when approval is missing.

The term *agent* describes the functional role of each component. The current prototype does not use independent language-model agents that communicate autonomously. Forecasting is model-based; preparation, screening, and allocation use explicit statistical rules, checks, or optimization; and the dashboard coordinates the sequence.

### 2.2 Demand and preparation components

The forecasting component provides the expected diner count for a selected date and meal. The preparation component uses a cost-sensitive critical ratio, calculated as \(C_u/(C_u+C_o)\), where \(C_u\) represents the assumed cost of shortage and \(C_o\) the assumed cost of surplus. The recommended quantity is adjusted from the point forecast using the corresponding normal quantile and the standard deviation of validation errors. These cost values and the normal-error assumption are configurable decision-support assumptions, not empirically established operational costs.

### 2.3 Waste, surplus, and allocation components

The waste-monitoring component derives the scenario surplus from the prepared and consumed quantities entered by the user. The surplus-assessment component applies example category and elapsed-time limits. It explicitly leaves the food-safety decision to responsible staff, consistent with FSSAI's surplus-food handling and distribution requirements [7]. Approval is recorded for the exact scenario; changing quantities or screening inputs invalidates that approval.

The organization-supply component first maximizes the least-covered share of each recipient's need, subject to available surplus and recipient capacity. It then allocates any remaining quantity by distance. The result is compared with a nearest-first greedy baseline. The default recipient records are simulated. The prototype does not contact organizations, schedule pickup, or dispatch vehicles.

### 2.4 Orchestration

The orchestration component presents the scenario forecast, preparation recommendation, entered quantities, screening status, staff-approval status, and allocation comparison in one view. It applies the approval gate before the allocation step and reports the status of each stage. The current prototype does not automatically learn from outcomes; future forecasting can be retrained when additional service observations are recorded and made available.

## 3. Data and methods

### 3.1 Public benchmark dataset

The forecasting experiment uses *Food waste dataset: secondary school in Finland 2024–2025* by Kuusisto, Latva, and Wilén [4]. The source workbook contains 155 school-day observations dated 8 August 2024 through 11 April 2025. The evaluated targets are diner count (`DINERS`), plate waste per diner (`PW/g/diner`), and kitchen/serving waste (`KSW kg`). The first two targets are complete. One KSW value is missing in the training period and is excluded for that target only, without imputation. The dataset is licensed under CC BY 4.0.

This is an external, single-school dataset. It is not local college-mess data. The last 20 observations are identified in the dataset description as an intervention period.

### 3.2 Chronological split and features

Observations were sorted by service date and divided chronologically into training (70%), validation (15%), and final test (15%) partitions. This produced 108 service dates in training (8 August 2024–29 January 2025), 23 in validation (30 January–10 March 2025), and 24 in the final test period (11 March–11 April 2025). For KSW, one missing training label was omitted, leaving 107 labeled training records; all targets had 23 validation and 24 test labels. No random shuffling was applied.

Features were menu-cycle identifier, weekday, month, and service-order index. Categorical variables were one-hot encoded; the service-order index was passed through numerically. Features not available in the source data, such as weather, attendance plans, holidays, and examination schedules, were not introduced.

### 3.3 Models, baselines, and selection

The three regressors were ordinary linear regression, random forest, and XGBoost. The random forest used 250 trees, minimum leaf size 4, maximum feature fraction 0.9, and random seed 42. XGBoost used 140 estimators, maximum depth 2, learning rate 0.04, minimum child weight 4, row and column subsampling 0.9, regularization \(\lambda=2\), and random seed 42. These were fixed settings rather than a broad hyperparameter search.

Two baselines were included: the mean target value in the training set and the mean of the final seven training services. Model selection was conducted separately for each target using validation MAE among the three trained regressors. The selected model was then refit on training plus validation observations and evaluated on the final test set. The test set was not used for model selection.

Performance was measured using mean absolute error (MAE), root mean squared error (RMSE), and symmetric mean absolute percentage error (sMAPE). Lower values indicate smaller prediction error.

### 3.4 Synthetic workflow demonstration

The application includes a deterministic synthetic service dataset of 1,095 rows (365 days across three meal periods) and four simulated recipient organizations. A fixed scenario is reproduced by `python -m src.agent_workflow_demo`; the script saves the component outputs and allocation comparison. These values demonstrate software behavior only. They are not observations from a real institution and are not included in the public benchmark metrics.

### 3.5 Public leftover-mass and scheduling benchmarks

A second measured dataset, FLIC [5], contains 401 paired full-tray and leftover-tray records from 22 collection days in a university canteen in Italy. For each tray-course, the public table includes measured mass and annotated pixel area before and after consumption for first course, second course, side dish, and bread. We reshape it into tray-course observations and evaluate remaining-mass estimation from leftover pixel count. Entire dates are assigned chronologically to 70% training, 15% validation, and 15% test partitions. We compare a zero-mass baseline, a pooled through-origin pixel calibration, and separate through-origin calibration slopes for each course. Validation MAE selects the method; the selected method is fit on training plus validation before final test scoring. This experiment estimates plate leftovers from provided image-derived pixel counts; it does not classify whether food is safe or suitable for donation.

The public FoodGo test dataset [6] contains 500 donation requests and 50 volunteer records, with order quantities, perishability flags, pickup/drop-off coordinates and time windows, volunteer capacity, start/end locations, and availability windows. To keep the experiment interpretable, each volunteer can receive at most one pickup-delivery run. Assignments must satisfy order capacity and pickup/drop-off windows. We compare a distance-first assignment with an assignment that prioritizes perishable requests before route-distance proxy. Estimated path length is straight-line distance from volunteer start to donor to recipient to volunteer end; a 25 km/h assumed speed is used to check return within the volunteer availability window. This is a simplified test-data scheduling experiment, not a road-route or live operational result.

## 4. Results

### 4.1 Public benchmark results

Table 1 reports validation selection and final test performance for all three targets. The held-out test partition contains 24 observations per target.

**Table 1. Validation and final-test performance by target and model.**

| Target | Model | Selected by validation | Validation MAE | Test MAE | Test RMSE | Test sMAPE |
|---|---|:---:|---:|---:|---:|---:|
| Diners (people) | Historical mean baseline | No | 32.25 | 45.88 | 55.52 | 12.07% |
| Diners (people) | Last-seven-service mean | No | 30.48 | 43.58 | 53.29 | 11.50% |
| Diners (people) | Linear regression | **Yes** | **25.08** | 39.39 | 50.15 | 10.44% |
| Diners (people) | Random forest | No | 29.53 | 35.41 | 45.27 | 9.43% |
| Diners (people) | XGBoost | No | 28.81 | **31.47** | **42.83** | **8.42%** |
| Plate waste (g/diner) | Historical mean baseline | No | 5.25 | 7.48 | 8.69 | 38.17% |
| Plate waste (g/diner) | Last-seven-service mean | No | 4.46 | 5.69 | 6.89 | 30.70% |
| Plate waste (g/diner) | Linear regression | No | 5.43 | **4.47** | 7.36 | **22.59%** |
| Plate waste (g/diner) | Random forest | No | 3.84 | 4.78 | **6.75** | 26.38% |
| Plate waste (g/diner) | XGBoost | **Yes** | **3.42** | 5.22 | 7.35 | 27.99% |
| Kitchen/serving waste (kg) | Historical mean baseline | No | 4.72 | 6.13 | 6.34 | 97.21% |
| Kitchen/serving waste (kg) | Last-seven-service mean | No | 3.71 | **3.63** | 4.39 | **72.17%** |
| Kitchen/serving waste (kg) | Linear regression | No | 3.56 | 5.33 | 7.00 | 80.50% |
| Kitchen/serving waste (kg) | Random forest | **Yes** | **2.76** | 4.20 | **5.14** | 75.35% |
| Kitchen/serving waste (kg) | XGBoost | No | 2.88 | 5.19 | 5.87 | 87.35% |

For diner count, the selected linear-regression model's test MAE was 9.6% lower than the last-seven-service baseline. For plate waste per diner, selected XGBoost was 8.2% lower than that baseline. For kitchen/serving waste, selected random forest had a test MAE 15.7% higher than the last-seven-service baseline. The lowest test MAE did not belong to the validation-selected model for any target: XGBoost ranked lowest for diner count (31.47 people), linear regression for plate waste (4.47 g/diner), and the last-seven-service baseline for kitchen/serving waste (3.63 kg). These test-only rankings are reported for comparison and were not used to select models.

### 4.2 End-to-end workflow demonstration

The fixed synthetic scenario uses 1 January 2026 lunch, a random-forest demand forecast, and weather inputs of 25 °C and 0 mm rainfall. The forecast was 556.45 diners. With illustrative shortage and waste costs of 5 and 2, the preparation component recommended 574 meals. The demonstration then used 574 prepared and 517 consumed meals, leaving 57 scenario surplus meals. The example hot-meal screen passed its configured checks, but still required the staff-approval action in the application. After that simulated approval gate, max-min allocation distributed the 57 meals as 17, 13, 15, and 12 across the four simulated recipients. The nearest-first baseline assigned all 57 to the closest recipient. Both methods allocated 57 meals; minimum recipient coverage was 18.6% under max-min allocation and 0% under nearest-first, while distance-weighted units were 153.9 and 68.4 respectively. This demonstrates a fairness-versus-distance trade-off using simulated inputs, not real food recovery. The run summary and allocation are downloadable from the app and reproducible with the demo script.

### 4.3 Public leftover-mass and pickup-scheduling results

In FLIC, course-specific pixel calibration was selected on validation MAE. On the final four collection days, it achieved a test MAE of 9.43 g per tray-course item, RMSE of 20.28 g, and WAPE of 94.9%. The pooled calibration had a test MAE of 11.31 g, and the zero baseline had a test MAE of 9.94 g. The chosen method therefore improved on the zero baseline by only 5.1% in test MAE, while aggregate-relative error remained high. The held-out period covers just four dates, so this is an initial mass-estimation demonstration rather than a robust generalization claim.

Across the full FLIC sample, side dishes had the largest leftover-to-served mass share (31.9%), followed by second courses (22.5%), bread (17.4%), and first courses (8.5%). These are measured plate-leftover patterns in this one canteen sample. They do not indicate that the food remained unserved or could be donated.

For FoodGo, both policies matched 50 pickup requests, one per volunteer, out of 500. The distance-first policy matched 101 food units, including 8 perishable units across 5 perishable requests, with a 682.0 km total straight-line trip-distance proxy. The perishable-first policy matched 104 food units, including 104 perishable units across 50 requests, with a 925.7 km proxy. Thus, the priority rule produced more perishable matches in this one-run test while increasing the distance proxy by 35.7%. This is a policy trade-off under simplified assumptions; the dataset and distance calculation do not describe local current availability, road travel, traffic, or multi-stop routing.

## 5. Discussion

The public benchmark shows that validation-based selection can yield different models for different operational targets, and that validation performance may not persist in the next period. The selected models were better than the last-seven-service baseline for diner count and plate waste per diner, but worse for kitchen/serving waste. No validation-selected model had the lowest test MAE for its target. With only 24 test observations, these results should be treated as preliminary and dataset-specific rather than evidence that one model is generally superior.

The benchmark supports including model comparison and a chronological evaluation in the prototype. It does not establish that the overall system prevents waste. The remaining components address different decision stages: a cost-sensitive preparation quantity, explicit recording of quantities, a human-review gate, and a max-min allocation policy. The fixed synthetic scenario shows the trade-off built into that allocation policy: broader recipient coverage required a larger distance-weighted allocation than nearest-first. This is a simulated decision comparison, not a real-world benefit estimate. Prior work has shown that forecasting and other interventions can affect different food-waste fractions [1, 2], but those studies used operational interventions and measured outcomes. Their observed impacts must not be attributed to this prototype.

The orchestration view makes component handoffs visible and communicates when human approval is needed. It is a deterministic coordination layer: the dashboard passes scenario values through the relevant functions and presents their outputs. This is a useful prototype architecture for demonstrating how the responsibilities may be separated, but it should not be described as a system of fully autonomous AI agents. Similarly, the example screening rules are placeholders and do not determine whether food is safe to redistribute.

## 6. Limitations and future work

The primary public benchmark is short and covers one Finnish secondary school. All 20 observations marked as intervention observations fall within the final 24-day test partition, so the test period may differ from earlier observations. The available features are limited to menu-cycle and calendar information plus service order. The FLIC mass experiment has only 22 collection days, with four dates in its test partition and high aggregate-relative error. Its tray leftovers are not kitchen surplus. The FoodGo experiment is constrained to one delivery run per volunteer, uses straight-line distances and an assumed travel speed, and omits road routing and multiple stops. Neither dataset provides local current kitchen quantities, verified recipient demand, or live driver availability needed to evaluate actual operations.

The synthetic service and recipient data support a reproducible demonstration but do not estimate real operating performance. The preparation recommendation assumes a normal error distribution and uses illustrative costs. Surplus screening limits are examples that must be replaced by locally approved procedures and reviewed by qualified staff. Allocation is a mathematical scenario comparison and omits food condition, packaging, transport timing, vehicle routing, recipient verification, and legal or operational constraints.

Future evaluation can extend the benchmark across more sites and longer periods; assess model calibration and performance under distribution shifts; and test the preparation policy against clearly defined costs for shortages and leftovers. The allocation component can be extended with time windows, transport constraints, and verified recipient data. Field evaluation would be required to measure changes in waste, service level, safety compliance, or successful redistribution. The app currently does not learn automatically from outcomes; that would require a defined feedback data pipeline and a separate evaluation protocol.

## 7. Conclusion

MessWise demonstrates a modular workflow connecting demand forecasting, kitchen preparation planning, waste measurement, staff-reviewed surplus assessment, recipient allocation, and orchestration. On a public dataset from one Finnish secondary school, validation-selected linear regression achieved a diner-count test MAE of 39.39 people, selected XGBoost achieved a plate-waste test MAE of 5.22 g/diner, and selected random forest achieved a kitchen/serving-waste test MAE of 4.20 kg. The first two were below their last-seven-service baselines; the kitchen/serving-waste result was above its baseline. Additional public-data experiments demonstrated course-level leftover-mass estimation on a short four-day test and a perishable-priority versus distance trade-off on a pickup-scheduling benchmark. The benchmark and synthetic workflow run provide separate evidence about forecasting, measurement, and decision logic. They do not establish local performance, real-world waste reduction, food safety, or actual redistribution.

## References

1. Rodrigues, M., Miguéis, V., Freitas, S., & Machado, T. (2024). Machine learning models for short-term demand forecasting in food catering services: A solution to reduce food waste. *Journal of Cleaner Production, 435*, 140265. https://doi.org/10.1016/j.jclepro.2023.140265
2. Malefors, C., Sundin, N., Tromp, M., & Eriksson, M. (2022). Testing interventions to reduce food waste in school catering. *Resources, Conservation and Recycling, 177*, 105997. https://doi.org/10.1016/j.resconrec.2021.105997
3. Rodrigues, M., & Miguéis, V. (2025). A literature review on the quantitative approaches to food waste: Descriptive, predictive, and prescriptive analyses. *Environmental Science and Pollution Research, 32*(36), 21301–21337. https://doi.org/10.1007/s11356-025-36937-9
4. Kuusisto, A., Latva, J., & Wilén, E. (2026). *Food waste dataset: Secondary school in Finland 2024–2025* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.20825233. Licensed under CC BY 4.0.
5. Piccoli, F., Callegaro, D., Marelli, D., Buzzelli, M., Franchini, C., Stella, L., Bianco, S., Ciocca, G., Schettini, R., & Scazzina, F. (2026). FLIC: A real-world dataset for visual estimation of food leftovers in canteens. *Applied Sciences, 16*(11), 5465. https://doi.org/10.3390/app16115465. Licensed under CC BY 4.0.
6. Rubinstein, Z. B. (2020). *Dynamic Management of Food Redistribution for 412 Food Rescue [supporting datasets]*. Mobility21, Carnegie Mellon University. https://doi.org/10.5281/zenodo.3801643. Licensed under CC BY 4.0.
7. Food Safety and Standards Authority of India. (2019). *Food Safety and Standards (Recovery and Distribution of Surplus Food) Regulations, 2019*. https://fssai.gov.in/upload/uploadfiles/files/Gazette_Notification_Surplus_Food_06_08_2019.pdf
