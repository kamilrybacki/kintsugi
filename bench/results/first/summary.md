<!-- Written by bench/report.py from the files next to it. -->

<!-- part: families -->
|  | Wrong | Wrong, tuned | Tables where Nemalite is better : worse | One answer | Size | Learning |
| --- | --- | --- | --- | --- | --- | --- |
| XGBoost | 13.8% | 13.3% | 7 : 22 | 1.2 µs | 55 KB | 105 ms |
| LightGBM | 13.9% | 14.3% | 12 : 17 | 4.1 µs | 170 KB | 134 ms |
| **Nemalite, `hidden = auto`** | 13.9% |  | 10 : 16 | 93 ns | 5.7 KB | 371 ms |
| CatBoost | 13.9% |  | 7 : 23 | 6.2 µs | 804 KB | 1.9 s |
| **Nemalite** | 14.1% |  |  | 94 ns | 5.3 KB | 155 ms |
| Network, 100 neurons | 14.4% |  | 19 : 10 | 288 ns | 12 KB | 905 ms |
| Random forest | 15.4% | 14.4% | 12 : 17 | 3.0 µs | 392 KB | 192 ms |
| Network, 16 neurons | 16.2% |  | 24 : 6 | 143 ns | 4.7 KB | 612 ms |
| Logistic regression | 19.3% | 19.1% | 21 : 8 | 14 ns | 1.0 KB | 11 ms |
| Decision tree | 19.4% | 20.1% | 24 : 5 | 4.1 ns | 4.9 KB | 6 ms |

<!-- part: tables -->
|  | Wrong | Loss | Mean rank | Nemalite better : worse | Gap to Nemalite, points | One answer | Size | Learning |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| XGBoost, tuned | 13.3% | 0.32 | 4.7 | 7 : 22 | -1.6 to -0.2 |  |  | 3.6 s |
| XGBoost | 13.8% | 0.40 | 6.9 | 12 : 17 | -1.1 to +0.4 | 1.2 µs | 55 KB | 105 ms |
| LightGBM | 13.9% | 0.41 | 6.0 | 12 : 17 | -1.2 to +0.7 | 4.1 µs | 170 KB | 134 ms |
| **Nemalite, `hidden = auto`** | 13.9% | 0.43 | 6.7 | 10 : 16 | -0.5 to -0.0 | 93 ns | 5.7 KB | 371 ms |
| CatBoost | 13.9% | 0.34 | 4.1 | 7 : 23 | -1.6 to +1.8 | 6.2 µs | 804 KB | 1.9 s |
| **Nemalite** | 14.1% | 0.45 | 7.4 |  |  | 94 ns | 5.3 KB | 155 ms |
| LightGBM, tuned | 14.3% | 0.33 | 4.5 | 8 : 21 | -1.3 to +2.6 |  |  | 2.7 s |
| Network, 100 neurons | 14.4% | 0.45 | 8.7 | 19 : 10 | -0.2 to +0.8 | 288 ns | 12 KB | 905 ms |
| Random forest, tuned | 14.4% | 0.35 | 6.3 | 12 : 17 | -1.1 to +2.3 |  |  | 8.0 s |
| Random forest | 15.4% | 0.40 | 7.6 | 15 : 12 | -0.7 to +4.3 | 3.0 µs | 392 KB | 192 ms |
| Network, 16 neurons | 16.2% | 0.41 | 10.1 | 24 : 6 | +0.3 to +5.1 | 143 ns | 4.7 KB | 612 ms |
| Logistic regression, tuned | 19.1% | 0.41 | 10.9 | 21 : 8 | +1.9 to +9.3 |  |  | 175 ms |
| Logistic regression | 19.3% | 0.42 | 11.3 | 22 : 7 | +2.1 to +9.6 | 14 ns | 1.0 KB | 11 ms |
| Decision tree | 19.4% | 2.65 | 12.1 | 24 : 5 | +3.2 to +7.9 | 4.1 ns | 4.9 KB | 6 ms |
| Decision tree, tuned | 20.1% | 0.48 | 12.7 | 26 : 3 | +3.1 to +10.2 |  |  | 82 ms |

<!-- part: every -->
| Table | Inputs | Classes | Always the most common | Nemalite | Nemalite, `hidden = auto` | Logistic regression | Decision tree, tuned | Random forest, tuned | LightGBM, tuned | XGBoost, tuned | CatBoost | Network, 100 neurons |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `GAMETES_Epistasis_2_Way_20atts_0.1H_EDM_1_1` | 60 | 2 | 50.0 | 41.2 | 38.3 | 52.8 | 51.1 | 40.3 | 38.4 | 38.0 | **35.1** | 42.7 |
| `adult` | 70 | 2 | 23.9 | 15.6 | 15.6 | 15.4 | 17.1 | 14.7 | **14.3** | **14.3** | **14.3** | 17.4 |
| `agaricus_lepiota` | 100 | 2 | 48.1 | **0.0** | **0.0** | **0.0** | **0.0** | **0.0** | **0.0** | **0.0** | **0.0** | **0.0** |
| `allbp` | 33 | 3 | 4.3 | 3.2 | 3.0 | 2.9 | 3.1 | 2.4 | 2.6 | 2.5 | **2.3** | 3.2 |
| `ann_thyroid` | 21 | 3 | 7.4 | 1.2 | 1.2 | 4.3 | 0.7 | **0.3** | **0.3** | 0.6 | 0.4 | 1.9 |
| `car_evaluation` | 6 | 4 | 30.0 | 1.3 | 1.0 | 17.2 | 4.4 | 2.2 | 0.8 | 1.2 | **0.7** | 4.0 |
| `chess` | 38 | 2 | 47.8 | 0.5 | 0.4 | 3.0 | 2.1 | 0.6 | 0.4 | 0.4 | **0.3** | 0.7 |
| `churn` | 31 | 2 | 14.1 | 4.8 | **3.8** | 14.7 | 8.3 | 5.6 | 5.3 | 4.9 | 4.8 | 8.0 |
| `connect_4` | 126 | 3 | 34.2 | 23.4 | 23.4 | 24.9 | 31.7 | 24.7 | 22.0 | 21.9 | **21.0** | 24.3 |
| `contraceptive_method` | 12 | 3 | 57.3 | **43.7** | 44.0 | 50.2 | 45.8 | 44.0 | 45.4 | 44.6 | 48.3 | 45.0 |
| `credit_approval_germany` | 52 | 2 | 30.0 | 29.7 | 28.1 | 25.3 | 33.8 | 24.8 | 24.1 | 24.1 | **23.9** | 26.8 |
| `fars` | 107 | 8 | 58.3 | 22.3 | 22.3 | 22.4 | 23.1 | 21.3 | **21.2** | 21.3 | 21.8 | 24.1 |
| `hypothyroid` | 27 | 2 | 4.8 | 2.1 | 2.1 | 4.5 | 2.8 | 2.1 | 2.0 | **1.9** | 2.1 | 2.9 |
| `magic` | 10 | 2 | 35.2 | 13.7 | 13.9 | 21.0 | 19.7 | 13.7 | 13.5 | 13.6 | **12.7** | 14.0 |
| `mfeat_morphological` | 19 | 10 | 90.0 | 26.2 | 26.6 | 26.2 | 32.5 | 28.7 | 28.3 | 28.4 | 29.6 | **25.9** |
| `mofn_3_7_10` | 10 | 2 | 22.0 | **0.0** | **0.0** | **0.0** | **0.0** | **0.0** | **0.0** | **0.0** | **0.0** | **0.0** |
| `nursery` | 26 | 4 | 66.7 | 0.2 | **0.0** | 7.4 | 7.6 | 2.6 | 0.3 | 0.5 | 0.6 | 0.4 |
| `page_blocks` | 10 | 5 | 10.2 | 2.9 | 3.0 | 4.0 | 4.7 | 3.0 | 3.0 | 3.1 | **2.7** | 2.9 |
| `parity5+5` | 10 | 2 | 49.6 | **0.0** | **0.0** | 58.9 | 58.7 | 25.4 | 31.6 | 2.0 | 23.3 | **0.0** |
| `pendigits` | 16 | 10 | 89.6 | 1.0 | 1.1 | 5.6 | 12.5 | 1.7 | 1.3 | 1.6 | 1.1 | **0.9** |
| `poker` | 10 | 10 | 49.9 | 45.5 | 45.7 | 49.7 | 49.7 | 45.4 | 45.8 | 45.3 | **44.2** | 48.1 |
| `ring` | 20 | 2 | 49.5 | 6.0 | 4.4 | 24.4 | 15.0 | 5.5 | **2.9** | 3.2 | 3.1 | 3.5 |
| `satimage` | 36 | 6 | 76.2 | 11.1 | 11.1 | 14.8 | 18.0 | 9.7 | **9.2** | 9.3 | 9.4 | 10.2 |
| `shuttle` | 9 | 7 | 21.4 | 0.4 | 0.3 | 4.0 | 0.5 | 0.4 | **0.2** | **0.2** | **0.2** | 0.4 |
| `sleep` | 21 | 5 | 50.2 | 27.0 | 27.1 | 27.5 | 32.4 | 26.8 | 26.6 | 26.5 | **26.4** | 28.4 |
| `spambase` | 57 | 2 | 39.4 | 6.8 | 6.7 | 7.6 | 9.8 | 5.4 | 5.2 | 5.1 | **4.7** | 5.8 |
| `splice` | 287 | 3 | 48.1 | 4.0 | 4.2 | 6.9 | 8.3 | 3.9 | **3.3** | 3.5 | **3.3** | 4.2 |
| `titanic` | 34 | 2 | 32.2 | 21.6 | 21.6 | 20.7 | 20.7 | **19.4** | 19.8 | 19.8 | 19.8 | 21.8 |
| `twonorm` | 20 | 2 | 50.0 | 3.5 | 3.0 | **2.3** | 22.8 | 3.1 | 2.9 | 3.0 | 2.8 | 2.7 |
| `wine_quality_red` | 11 | 6 | 57.4 | 41.1 | 41.4 | 40.7 | 44.1 | **32.4** | 36.0 | 33.8 | 33.4 | 38.8 |
| `yeast` | 8 | 9 | 68.7 | 38.0 | 37.8 | 39.6 | 42.5 | 37.5 | 37.9 | **37.0** | 39.9 | 37.9 |

<!-- part: labels -->
|  | 50 rows | 100 rows | 200 rows | 400 rows | 700 rows |
| --- | --- | --- | --- | --- | --- |
| **Nemalite** | 25.3% | 22.1% | 18.6% | 16.7% | 15.6% |
| CatBoost | 24.8% | 21.7% | 19.0% | 17.1% | 15.6% |
| LightGBM | 29.5% | 24.1% | 20.5% | 18.8% | 16.6% |
| Random forest | 25.3% | 22.2% | 20.0% | 18.3% | 17.1% |
| Logistic regression | 26.0% | 23.6% | 21.7% | 20.7% | 20.1% |

<!-- part: rows -->
|  | 1,000 rows | 3,000 rows | 10,000 rows | 30,000 rows |
| --- | --- | --- | --- | --- |
| Random forest | 24.0% | 22.6% | 20.9% | 19.7% |
| **Nemalite** | 24.2% | 22.5% | 21.4% | 20.3% |
| LightGBM | 24.3% | 21.9% | 20.7% | 20.4% |
| Logistic regression | 25.5% | 24.1% | 23.4% | 23.8% |

<!-- part: limits -->
|  | Broken on new rows | Missed | False alarms | Tables where it refuses |
| --- | --- | --- | --- | --- |
| **Nemalite** | 1% | 2.4% | 16.4% | 2 of 8 |
| Nemalite, on average | 7% | 2.8% | 14.5% | 2 of 8 |
| Random forest, as many as allowed | 22% | 4.1% | 9.7% | 0 of 8 |
| Random forest, same margin | 1% | 3.3% | 11.3% | 0 of 8 |
| LightGBM, as many as allowed | 26% | 4.2% | 9.6% | 0 of 8 |
| LightGBM, same margin | 6% | 3.3% | 11.2% | 0 of 8 |
| Logistic regression, as many as allowed | 35% | 4.6% | 29.4% | 0 of 8 |
| Logistic regression, same margin | 8% | 3.6% | 31.6% | 0 of 8 |

<!-- part: laws -->
|  | Models that break it | Inputs for which they do | Refused |
| --- | --- | --- | --- |
| Nemalite, with the law | 0% | 0.0% | 23 of 26 |
| LightGBM | 74% | 4.8% | 0 of 26 |
| LightGBM, tuned | 78% | 5.3% | 0 of 26 |
| XGBoost, tuned | 78% | 6.3% | 0 of 26 |
| Decision tree, tuned | 78% | 18.1% | 0 of 26 |
| XGBoost | 81% | 6.1% | 0 of 26 |
| Decision tree | 93% | 17.3% | 0 of 26 |
| Random forest, tuned | 93% | 7.9% | 0 of 26 |
| CatBoost | 96% | 7.7% | 0 of 26 |
| Random forest | 100% | 6.7% | 0 of 26 |
| Network, 100 neurons | 100% | 11.5% | 0 of 26 |
| **Nemalite** | 100% | 12.1% | 0 of 26 |
| Network, 16 neurons | 100% | 13.1% | 0 of 26 |
| Logistic regression, tuned | 100% | 13.3% | 0 of 26 |
| Logistic regression | 100% | 13.6% | 0 of 26 |
<!-- part: end -->
