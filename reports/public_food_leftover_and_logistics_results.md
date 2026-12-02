# Public food-leftover and redistribution benchmarks

> **Scope:** These are reproducible public-dataset experiments, not live MessWise operations. FLIC measures food left on diners' trays; it does not identify safe kitchen surplus. FoodGo is a scheduling test dataset, not a live order feed. Recipient availability and safety still require real partner input and staff review.

## A. Measured food leftover mass from tray images

FLIC was collected in an operational university canteen in Italy. Its public release contains 401 paired tray records across 22 collection days. The CSV provides measured grams and pixel counts before and after consumption for first course, second course, side dish, and bread. This analysis uses pixel counts as image-derived predictors of remaining grams; it does not run a food-recognition model on raw images.

The split is chronological by collection day: train 15 days (2024-06-27–2024-07-17), validation 3 days (2024-07-18–2024-07-22), and final test 4 days (2024-07-23–2024-07-26). Records from a date stay together. Validation MAE selected **course-specific pixel calibration**. The model is then refit on train plus validation before final test scoring.

### Test performance for remaining-mass estimation

| Method | Selected on validation | Test MAE (g/item) | Test RMSE (g/item) | Test WAPE |
|---|:---:|---:|---:|---:|
| zero baseline | No | 9.94 | 29.61 | 100.0% |
| pooled pixel calibration | No | 11.31 | 25.52 | 113.8% |
| course-specific pixel calibration | Yes | 9.43 | 20.28 | 94.9% |

The selected method achieved test MAE **9.43 g per course item**, RMSE **20.28 g**, and WAPE **94.9%**. WAPE divides total absolute mass error by total measured leftover mass, so it is aggregate-relative rather than a per-item percentage. These metrics concern after-meal plate leftovers and should not be presented as donation eligibility or kitchen surplus.

### Observed leftovers by course category

| Course category | Measured leftover mass (g) | Served mass (g) | Leftover / served | Mean leftover (g/tray-course) |
|---|---:|---:|---:|---:|
| Bread | 2245 | 12900 | 17.4% | 5.6 |
| First course | 6915 | 81738 | 8.5% | 17.2 |
| Second course | 9473 | 42158 | 22.5% | 23.6 |
| Side dish | 6092 | 19068 | 31.9% | 15.2 |

Course-level mass identifies where this sample recorded more plate leftover. It cannot on its own establish why diners left food or whether an unserved batch is safe to donate.

## B. Pickup-to-delivery scheduling test

FoodGo (Carnegie Mellon / Mobility21, Zenodo 3801643) contains 500 donation-order examples and 50 volunteer records. The orders include quantity, perishability, coordinates, and pickup/drop-off time windows; volunteer records include vehicle capacity, start/end coordinates, and availability windows. This copy has 89 perishable requests, 1036 requested units, and 192 total units of driver capacity.

For a compact, reproducible comparison, each volunteer is assigned at most one pickup-delivery run. Candidate assignments must meet the order's quantity/capacity and pickup/drop-off windows. The route-distance proxy is a straight-line (haversine) estimate for volunteer start → donor → recipient → volunteer end, with an assumed average speed of 25 km/h to check shift completion. This does not use road routes, traffic, multiple stops per volunteer, or real-time driver tracking. The assignment optimizer compares a distance-first objective with an objective that prioritizes perishable requests before route distance.

| Assignment policy | Matched pickups | Food units matched | Perishable pickups | Perishable units matched | Total trip-distance proxy (km) | Mean proxy per trip (km) |
|---|---:|---:|---:|---:|---:|---:|
| Distance-first | 50 | 101 | 5 | 8 | 682.0 | 13.6 |
| Perishable-first | 50 | 104 | 50 | 104 | 925.7 | 18.5 |

This demonstrates how quantity, perishability, driver capacity, availability, and pickup windows can affect assignments. Since it is a single-run benchmark using a US test dataset and simplified distances, it is an algorithm demonstration, not a prediction of local donation performance.

## Food suitability and live-data boundary

The image benchmark estimates food remaining on plates; it does not judge edibility. In an operational system, categories should distinguish at least **unserved kitchen surplus**, **sealed packaged surplus**, **served/exposed food**, and **inedible scraps**. Only responsible food-safety staff can approve an item for donation using its preparation/collection time, temperature and handling log, packaging, and approved local procedure. FSSAI's surplus-food rules require safe food, suitable handling/storage/transport, timely distribution within shelf life, and labeling. The application should therefore show “candidate for staff assessment” rather than “safe to donate.”

For a local pilot, actual supply quantities and times must come from the kitchen; current demand, recipient capacity, storage, and pickup windows must come from verified organizations; and driver schedules/vehicle capacity must come from volunteers or a transport partner. The public FSSAI agency directory can seed outreach, but it is not a live demand feed. Road distance can later be replaced with a routing service once verified addresses are available.

## Reproducibility and sources

Run `python -m src.public_resource_benchmarks` to regenerate the results, assignment CSVs, and this report from the included source CSVs. The included FLIC source tables are from Piccoli et al. (2026), *Applied Sciences*, 16(11), 5465, CC BY 4.0: https://doi.org/10.3390/app16115465. FoodGo test data: Rubinstein (2020), Mobility21, Carnegie Mellon University, CC BY 4.0: https://doi.org/10.5281/zenodo.3801643. Indian food donation handling: FSSAI, Food Safety and Standards (Recovery and Distribution of Surplus Food) Regulations, 2019: https://fssai.gov.in/upload/uploadfiles/files/Gazette_Notification_Surplus_Food_06_08_2019.pdf. The FSSAI agency directory is at https://sharefood.eatrightindia.gov.in/agency-list.html.
