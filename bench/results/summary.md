<!-- Written by bench/report.py from the files next to it. -->

<!-- part: third -->
|  | Wrong | Loss | Behind Nemalite, points | 19 times out of 20 | Nemalite better : worse | Learning |
| --- | --- | --- | --- | --- | --- | --- |
| **Nemalite** | 16.6% | 0.34 |  |  |  | 3.9 s |
| XGBoost, tuned | 17.2% | 0.35 | 0.56 | +0.32 to +0.79 | 168 : 77 | 503 ms |
| LightGBM, tuned | 17.5% | 0.36 | 0.84 | +0.61 to +1.08 | 165 : 69 | 365 ms |
| Random forest, tuned | 17.5% | 0.36 | 0.88 | +0.65 to +1.14 | 178 : 61 | 3.2 s |
| CatBoost | 17.8% | 0.38 | 1.17 | +0.89 to +1.47 | 173 : 67 | 518 ms |
| Nemalite, 16 neurons | 18.1% | 0.36 |  |  |  | 1.0 s |
| XGBoost | 18.4% | 0.48 | 1.76 | +1.42 to +2.13 | 203 : 52 | 17 ms |
| TabPFN | 18.5% | 0.37 | 1.82 | +1.26 to +2.45 | 168 : 76 | 16.2 s, with all answers |
| LightGBM | 18.5% | 0.43 | 1.86 | +1.48 to +2.29 | 196 : 46 | 16 ms |
| Random forest | 19.1% | 0.44 | 2.48 | +1.93 to +3.10 | 203 : 48 | 78 ms |
| Decision tree, tuned | 19.7% | 0.44 | 3.06 | +2.52 to +3.65 | 202 : 46 | 21 ms |
| Decision tree | 20.5% | 2.70 | 3.88 | +3.41 to +4.35 | 232 : 21 | 1 ms |
| Logistic regression, tuned | 20.7% | 0.42 | 4.12 | +3.20 to +5.10 | 200 : 51 | 52 ms |
| Logistic regression | 21.1% | 0.44 | 4.50 | +3.56 to +5.51 | 213 : 49 | 3 ms |
| Network, 100 neurons | 21.3% | 0.50 | 4.69 | +3.76 to +5.73 | 249 : 31 | 190 ms |
| Network, 16 neurons | 22.0% | 0.47 | 5.34 | +4.33 to +6.46 | 254 : 30 | 121 ms |

<!-- part: third-verdict -->
| What it takes | Came true | What came out |
| --- | --- | --- |
| Fewer wrong answers than each of the 14 others, by so much that it isn't luck | yes | 16.6%. Closest is XGBoost, tuned with 17.2%, and the gap is 0.32 to 0.79 points |
| Better than each of them on more tables than worse | yes | closest with XGBoost, tuned: better on 168, worse on 77 |

<!-- part: verdict -->
| What it takes | Came true | What came out |
| --- | --- | --- |
| Fewer wrong answers than everybody, on average | yes | 15.8%, and 16.5% for LightGBM, tuned, the next best |
| Better than each of them on more tables than worse | yes | closest with CatBoost: better on 33, worse on 16 |
| Faster and smaller than every forest and all boosting | yes | 139 ns and 14 KB, and 298 ns and 24 KB at best |
| Keeps the limit, never refuses, fewest false alarms | yes | broken in 2% of runs, refused 0 times, 25.3% false alarms, and 28.1% for LightGBM |
| Keeps every law and never refuses | yes | 62 of 62 |

<!-- part: families -->
|  | Wrong | Wrong, tuned | Tables where Nemalite is better : worse | One answer | Size | Learning |
| --- | --- | --- | --- | --- | --- | --- |
| **Nemalite** | 16.6% |  |  | 139 ns | 14 KB | 3.9 s |
| XGBoost | 18.4% | 17.2% | 168 : 77 | 298 ns | 24 KB | 17 ms |
| LightGBM | 18.5% | 17.5% | 165 : 69 | 977 ns | 50 KB | 16 ms |
| Random forest | 19.1% | 17.5% | 178 : 61 | 1.4 µs | 91 KB | 78 ms |
| CatBoost | 17.8% |  | 173 : 67 | 6.0 µs | 292 KB | 518 ms |
| Decision tree | 20.5% | 19.7% | 202 : 46 | 2.3 ns | 0.8 KB | 1 ms |
| Logistic regression | 21.1% | 20.7% | 200 : 51 | 5.0 ns | 0.4 KB | 3 ms |
| Network, 100 neurons | 21.3% |  | 249 : 31 | 210 ns | 7.6 KB | 190 ms |
| Network, 16 neurons | 22.0% |  | 254 : 30 | 87 ns | 3.6 KB | 121 ms |

<!-- part: tables -->
|  | Wrong | Loss | Mean rank | Nemalite better : worse | Gap to Nemalite, points | One answer | Size | Learning |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Nemalite** | 15.8% | 0.35 | 4.3 |  |  | 139 ns | 14 KB | 3.1 s |
| Nemalite, 16 neurons | 16.0% | 0.36 | 4.8 | 25 : 15 | -0.1 to +0.6 | 40 ns | 3.5 KB | 696 ms |
| LightGBM, tuned | 16.5% | 0.38 | 6.3 | 34 : 14 | +0.4 to +1.3 |  |  | 397 ms |
| XGBoost, tuned | 16.6% | 0.38 | 6.7 | 36 : 12 | +0.4 to +1.4 |  |  | 583 ms |
| CatBoost | 16.8% | 0.42 | 6.3 | 33 : 16 | +0.5 to +1.8 | 6.0 µs | 292 KB | 670 ms |
| Random forest, tuned | 17.0% | 0.39 | 7.0 | 31 : 12 | +0.5 to +2.1 |  |  | 3.1 s |
| LightGBM | 17.2% | 0.45 | 8.5 | 43 : 7 | +0.9 to +2.0 | 977 ns | 50 KB | 17 ms |
| Network, 100 neurons | 17.5% | 0.46 | 8.4 | 41 : 7 | +0.9 to +2.7 | 210 ns | 7.6 KB | 131 ms |
| XGBoost | 17.5% | 0.50 | 9.1 | 44 : 5 | +1.2 to +2.4 | 298 ns | 24 KB | 19 ms |
| Random forest | 17.6% | 0.48 | 7.9 | 37 : 11 | +1.0 to +2.9 | 1.4 µs | 91 KB | 74 ms |
| Network, 16 neurons | 18.2% | 0.44 | 9.1 | 41 : 8 | +1.5 to +3.5 | 87 ns | 3.6 KB | 91 ms |
| Logistic regression, tuned | 19.2% | 0.43 | 7.7 | 36 : 15 | +1.8 to +5.4 |  |  | 59 ms |
| Logistic regression | 19.4% | 0.47 | 8.3 | 35 : 14 | +2.0 to +5.6 | 5.0 ns | 0.4 KB | 3 ms |
| Decision tree | 21.4% | 2.71 | 13.1 | 49 : 2 | +4.5 to +6.8 | 2.3 ns | 0.8 KB | 1 ms |
| Decision tree, tuned | 21.9% | 0.61 | 12.5 | 45 : 5 | +4.5 to +8.1 |  |  | 19 ms |

<!-- part: every -->
| Table | Inputs | Classes | Always the most common | Nemalite | Nemalite, 16 neurons | Logistic regression | Decision tree, tuned | Random forest, tuned | LightGBM, tuned | XGBoost, tuned | CatBoost | Network, 100 neurons |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `1028_SWD` | 30 | 2 | 21.7 | **18.7** | 18.9 | **18.7** | 20.0 | 19.2 | 19.0 | 19.1 | 19.6 | 19.4 |
| `1029_LEV` | 20 | 2 | 22.4 | 14.7 | 14.7 | **14.1** | 18.4 | 14.7 | **14.1** | 14.4 | 14.9 | 15.2 |
| `1030_ERA` | 4 | 2 | 41.3 | 29.6 | 29.6 | **28.4** | 30.2 | 29.6 | 29.3 | 29.8 | 30.1 | 29.3 |
| `1191_BNG_pbc` | 23 | 2 | 50.0 | 27.6 | 27.7 | 29.7 | 31.6 | 27.9 | **27.5** | 27.9 | **27.5** | 31.3 |
| `197_cpu_act` | 21 | 2 | 46.7 | 8.3 | 8.6 | 10.1 | 13.5 | 8.9 | 8.4 | 8.3 | **8.1** | 9.1 |
| `201_pol` | 26 | 2 | 37.7 | **1.4** | 1.5 | 13.8 | 5.8 | 2.8 | 2.6 | 2.6 | 2.3 | 2.4 |
| `215_2dplanes` | 28 | 2 | 50.0 | 7.3 | 7.1 | 14.7 | 7.2 | 7.1 | **6.9** | 7.0 | 7.8 | 8.4 |
| `218_house_8L` | 8 | 2 | 49.8 | 15.2 | 15.5 | 20.6 | 20.4 | 15.9 | 15.5 | 15.8 | **14.9** | 16.5 |
| `225_puma8NH` | 8 | 2 | 50.0 | **16.3** | **16.3** | 17.4 | 18.5 | 16.6 | 16.8 | 17.2 | 16.9 | 16.8 |
| `344_mv` | 12 | 2 | 50.0 | **0.4** | **0.4** | 1.1 | 2.2 | 0.7 | 0.9 | 0.9 | 0.7 | 0.8 |
| `503_wind` | 14 | 2 | 49.8 | **13.8** | 13.9 | 15.0 | 17.9 | 14.5 | 14.0 | 14.1 | 14.2 | 14.7 |
| `529_pollen` | 4 | 2 | 50.0 | 15.8 | 15.8 | **15.7** | 22.0 | 17.1 | 16.6 | 15.8 | 16.2 | 16.0 |
| `537_houses` | 8 | 2 | 50.0 | 12.4 | 13.9 | 16.9 | 19.8 | 13.9 | 12.3 | 12.1 | **12.0** | 14.4 |
| `564_fried` | 10 | 2 | 50.0 | **6.7** | 6.9 | 16.1 | 19.9 | 11.0 | 7.9 | 8.8 | 7.4 | 7.4 |
| `analcatdata_dmft` | 20 | 6 | 80.5 | 80.1 | 79.6 | **79.4** | 80.8 | 80.7 | 80.1 | 80.0 | 81.6 | 81.1 |
| `analcatdata_germangss` | 13 | 4 | 75.0 | 64.3 | **62.5** | 65.0 | 64.2 | 62.9 | 62.7 | 64.6 | 75.2 | 80.8 |
| `analcatdata_lawsuit` | 4 | 2 | 7.2 | 2.8 | 2.9 | 3.9 | 2.8 | **1.5** | 2.5 | 2.5 | 3.0 | 4.0 |
| `auto_insurance_symboling` | 67 | 6 | 67.3 | 22.3 | 22.7 | 27.4 | 48.1 | 22.7 | 25.5 | 24.4 | **22.1** | 27.6 |
| `balance_scale` | 20 | 3 | 53.9 | 0.2 | **0.1** | 6.1 | 28.0 | 16.6 | 7.2 | 9.7 | 10.9 | 3.3 |
| `biomed` | 14 | 2 | 35.9 | 10.0 | 11.1 | 13.3 | 18.4 | **9.7** | 10.2 | 10.3 | 10.3 | 12.7 |
| `breast_cancer` | 31 | 2 | 29.7 | 28.6 | 28.5 | 28.6 | 29.3 | 28.6 | 29.2 | 28.0 | **26.2** | 30.1 |
| `breast_cancer_wisconsin_diagnostic` | 30 | 2 | 37.3 | 2.3 | **2.2** | 2.5 | 9.8 | 4.5 | 3.3 | 4.2 | 4.2 | 2.3 |
| `breast_cancer_wisconsin_original` | 10 | 2 | 34.5 | 3.9 | 3.8 | **3.4** | 8.0 | 3.9 | 4.2 | 3.6 | 3.6 | 3.7 |
| `bupa` | 5 | 2 | 49.0 | 41.7 | 41.4 | **37.3** | 45.7 | 41.7 | 42.6 | 42.8 | 41.4 | 41.2 |
| `calendarDOW` | 129 | 5 | 75.9 | 38.4 | 38.2 | 36.7 | 44.3 | 38.8 | 38.7 | 38.9 | 37.0 | **35.2** |
| `cars` | 12 | 3 | 37.5 | 4.3 | 11.6 | 21.9 | 21.5 | 7.9 | **3.8** | 4.1 | 6.3 | 20.3 |
| `congressional_voting_records` | 48 | 2 | 38.6 | **3.4** | **3.4** | 3.9 | 4.2 | 4.6 | 3.7 | 4.0 | 3.9 | 4.5 |
| `credit_approval_australia` | 44 | 2 | 44.5 | 12.5 | 12.9 | 14.4 | 14.5 | 13.2 | **12.4** | 12.5 | **12.4** | 16.0 |
| `dermatology` | 129 | 6 | 69.4 | 3.5 | 3.5 | 3.4 | 8.4 | 3.3 | 4.1 | 4.2 | **3.2** | 3.5 |
| `ecoli` | 6 | 5 | 56.3 | 10.2 | 10.3 | **9.7** | 21.0 | 10.9 | 11.5 | 11.9 | 9.8 | 10.5 |
| `feynman_III_10_19` | 4 | 2 | 50.0 | 0.6 | **0.5** | 4.4 | 7.8 | 3.0 | 1.6 | 2.0 | 1.4 | 0.7 |
| `haberman` | 3 | 2 | 26.5 | 27.9 | 26.7 | **25.9** | 26.1 | 26.4 | 27.1 | 26.4 | 30.8 | **25.9** |
| `heart_disease_cleveland` | 23 | 2 | 45.9 | 18.0 | **17.6** | 18.4 | 25.7 | 17.7 | 18.1 | 17.9 | 18.5 | 20.2 |
| `horse_colic_lesion_type` | 50 | 5 | 65.2 | **49.0** | 50.8 | 55.0 | 61.2 | 50.5 | 51.5 | 49.9 | 50.1 | 49.4 |
| `ionosphere` | 33 | 2 | 35.9 | 7.2 | 8.0 | 11.8 | 10.8 | 7.1 | 7.2 | 7.9 | **6.7** | 8.9 |
| `irish` | 5 | 2 | 44.4 | **0.0** | **0.0** | 24.7 | **0.0** | **0.0** | 0.3 | **0.0** | **0.0** | 2.8 |
| `monk1` | 15 | 2 | 50.0 | **0.0** | **0.0** | 25.4 | 16.1 | **0.0** | **0.0** | **0.0** | **0.0** | **0.0** |
| `new_thyroid` | 5 | 3 | 30.2 | **3.5** | 4.0 | 6.6 | 12.6 | 6.0 | 5.7 | 4.8 | 5.2 | 5.5 |
| `penguins` | 13 | 3 | 55.8 | 1.4 | **1.3** | **1.3** | 5.7 | 2.3 | 2.4 | 2.6 | 2.8 | 1.4 |
| `prnn_crabs` | 7 | 2 | 50.0 | **0.8** | **0.8** | 1.5 | 22.3 | 8.2 | 5.3 | 5.5 | 7.7 | 1.0 |
| `prnn_synth` | 2 | 2 | 50.0 | **14.7** | **14.7** | 16.1 | 17.5 | 16.3 | 17.3 | 16.4 | 16.7 | 16.5 |
| `profb` | 14 | 2 | 33.3 | 33.0 | 33.4 | 32.4 | 32.6 | **31.5** | 33.0 | 33.1 | 32.6 | 33.2 |
| `saheart` | 9 | 2 | 34.6 | 30.3 | 28.6 | **28.1** | 29.0 | 29.7 | 30.9 | 30.5 | 30.9 | 29.6 |
| `schizo` | 14 | 3 | 41.2 | 41.9 | 41.7 | **40.6** | 44.6 | 41.7 | 41.8 | 42.0 | 46.6 | 48.4 |
| `solar_flare` | 26 | 2 | 17.1 | **17.6** | **17.6** | **17.6** | 18.3 | **17.6** | 18.2 | 18.0 | 19.6 | 20.7 |
| `sonar` | 60 | 2 | 46.6 | 14.0 | 15.9 | 24.0 | 29.7 | 18.7 | 15.6 | 16.2 | **13.7** | 17.0 |
| `spect` | 22 | 2 | 20.6 | **16.2** | **16.2** | 18.4 | 21.6 | 16.5 | 17.0 | 16.8 | 17.0 | 17.9 |
| `threeOf9` | 9 | 2 | 46.5 | 0.2 | 0.2 | 18.9 | 4.3 | 1.0 | **0.0** | 0.2 | 0.3 | 2.7 |
| `tic_tac_toe` | 27 | 2 | 34.7 | 1.2 | 1.6 | 1.8 | 11.2 | 1.4 | **0.7** | 1.2 | 1.0 | 2.4 |
| `tokyo1` | 42 | 2 | 36.1 | 7.4 | 7.6 | 8.4 | 10.6 | **7.3** | **7.3** | 7.6 | 7.5 | 7.8 |
| `vehicle` | 18 | 4 | 74.2 | **17.8** | 17.9 | 22.1 | 34.9 | 27.4 | 25.1 | 25.0 | 23.4 | **17.8** |
| `xd6` | 9 | 2 | 33.1 | **0.0** | **0.0** | 18.7 | 1.7 | **0.0** | **0.0** | **0.0** | **0.0** | **0.0** |

<!-- part: labels -->
|  | 50 rows | 100 rows | 200 rows | 400 rows | 700 rows |
| --- | --- | --- | --- | --- | --- |
| **Nemalite** | 20.4% | 17.6% | 16.0% | 14.6% | 14.0% |
| CatBoost | 21.4% | 18.8% | 16.9% | 15.4% | 14.6% |
| LightGBM | 25.1% | 20.0% | 17.8% | 16.0% | 15.3% |
| Random forest | 22.3% | 19.7% | 17.8% | 16.5% | 15.7% |
| Logistic regression | 22.0% | 18.9% | 17.5% | 16.8% | 16.3% |

<!-- part: rows -->
|  | 1,000 rows | 3,000 rows | 10,000 rows |
| --- | --- | --- | --- |
| **Nemalite** | 10.3% | 9.1% | 8.2% |
| LightGBM | 11.8% | 9.9% | 8.6% |
| Random forest | 12.2% | 10.6% | 9.5% |
| Logistic regression | 15.2% | 14.7% | 14.3% |

<!-- part: limits -->
|  | Broken on new rows | Missed | False alarms | Tables where it refuses |
| --- | --- | --- | --- | --- |
| **Nemalite** | 2% | 3.0% | 25.3% | 0 of 12 |
| Nemalite, on average | 17% | 3.7% | 22.9% | 0 of 12 |
| Random forest, as many as allowed | 31% | 4.6% | 25.9% | 0 of 12 |
| Random forest, same margin | 4% | 3.8% | 28.6% | 0 of 12 |
| LightGBM, as many as allowed | 25% | 4.5% | 25.5% | 0 of 12 |
| LightGBM, same margin | 1% | 3.6% | 28.1% | 0 of 12 |
| Logistic regression, as many as allowed | 45% | 4.9% | 37.5% | 0 of 12 |
| Logistic regression, same margin | 6% | 4.0% | 41.4% | 0 of 12 |

<!-- part: laws -->
|  | Models that break it | Inputs for which they do | Refused |
| --- | --- | --- | --- |
| Nemalite, with the law | 0% | 0.0% | 0 of 62 |
| Decision tree, tuned | 29% | 7.9% | 0 of 62 |
| Random forest, tuned | 55% | 4.8% | 0 of 62 |
| XGBoost | 60% | 4.0% | 0 of 62 |
| LightGBM, tuned | 62% | 3.5% | 0 of 62 |
| LightGBM | 62% | 4.4% | 0 of 62 |
| XGBoost, tuned | 62% | 3.1% | 0 of 62 |
| CatBoost | 62% | 3.8% | 0 of 62 |
| Random forest | 64% | 3.9% | 0 of 62 |
| Decision tree | 65% | 10.5% | 0 of 62 |
| **Nemalite** | 74% | 4.7% | 0 of 62 |
| Network, 16 neurons | 83% | 8.4% | 0 of 62 |
| Logistic regression, tuned | 83% | 8.9% | 0 of 62 |
| Network, 100 neurons | 86% | 8.7% | 0 of 62 |
| Logistic regression | 90% | 8.4% | 0 of 62 |

<!-- part: pretrained -->
|  | Wrong | 34 small tables | 16 larger ones | Loss | Nemalite better : worse | Gap to Nemalite, points | Learning |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Nemalite** | 15.9% | 16.8% | 14.0% | 0.35 |  |  | 2.7 s |
| TabPFN | 16.1% | 16.9% | 14.2% | 0.36 | 27 : 20 | -0.4 to +0.8 | 6.5 s, with all answers |
| CatBoost | 17.1% | 18.3% | 14.6% | 0.42 | 35 : 12 | +0.6 to +2.0 | 595 ms |
| LightGBM | 17.5% | 18.5% | 15.3% | 0.46 | 43 : 5 | +1.1 to +2.2 | 16 ms |
| Random forest | 18.0% | 19.0% | 15.7% | 0.49 | 37 : 9 | +1.2 to +3.2 | 74 ms |
| Logistic regression | 19.6% | 21.1% | 16.3% | 0.46 | 35 : 13 | +2.0 to +5.6 | 3 ms |

<!-- part: limits-now -->
|  | Broken on new rows | Missed | False alarms | Tables where it refuses |
| --- | --- | --- | --- | --- |
| **Nemalite** | 3% | 3.0% | 25.1% | 0 of 12 |
| Random forest, as many as allowed | 31% | 4.6% | 25.9% | 0 of 12 |
| Random forest, same margin | 4% | 3.8% | 28.6% | 0 of 12 |
| LightGBM, as many as allowed | 25% | 4.5% | 25.5% | 0 of 12 |
| LightGBM, same margin | 1% | 3.6% | 28.1% | 0 of 12 |
| Logistic regression, as many as allowed | 45% | 4.9% | 37.5% | 0 of 12 |
| Logistic regression, same margin | 6% | 4.0% | 41.4% | 0 of 12 |

<!-- part: laws-now -->
|  | Models that break it | Inputs for which they do | Refused |
| --- | --- | --- | --- |
| Nemalite, with the law | 0% | 0.0% | 0 of 62 |
| Decision tree, tuned | 29% | 7.9% | 0 of 62 |
| Random forest, tuned | 55% | 4.8% | 0 of 62 |
| XGBoost | 60% | 4.0% | 0 of 62 |
| LightGBM, tuned | 62% | 3.5% | 0 of 62 |
| LightGBM | 62% | 4.4% | 0 of 62 |
| XGBoost, tuned | 62% | 3.1% | 0 of 62 |
| CatBoost | 62% | 3.8% | 0 of 62 |
| Random forest | 64% | 3.9% | 0 of 62 |
| Decision tree | 65% | 10.5% | 0 of 62 |
| **Nemalite** | 72% | 4.9% | 0 of 62 |
| Network, 16 neurons | 83% | 8.4% | 0 of 62 |
| Logistic regression, tuned | 83% | 8.9% | 0 of 62 |
| Network, 100 neurons | 86% | 8.7% | 0 of 62 |
| Logistic regression | 90% | 8.4% | 0 of 62 |

<!-- part: in-short -->
- 313 tables. On 115 of them nobody was better than Nemalite, and on 226 it was at most a point behind the best one.
- small, 142 tables: 17.9%, and 18.7% for XGBoost, tuned, the next best.
- large, 171 tables: 15.5%, and 16.0% for XGBoost, tuned, the next best.
- `experimentr-balcells`: 57.9%, and 45.8% for Network, 16 neurons.
- `Stat2Data-WordsWithFriends`: 51.0%, and 44.8% for Logistic regression, tuned.
- `fishdata-juvenile_metrics`: 46.3%, and 42.1% for Network, 16 neurons.
- `heplots-Iwasaki_Big_Five`: 42.1%, and 36.1% for Network, 100 neurons.
- `OncoDataSets-LungNodulesDetected_df`: 17.8%, and 16.4% for Logistic regression.
- `mlmRev-Mmmec`: 5.9%, and 4.7% for CatBoost.
<!-- part: end -->
