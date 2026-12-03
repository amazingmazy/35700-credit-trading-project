### Framework metrics: Core + dial + overlay (proposed) (all 1,699 days, warm-up included)

```
n_days                                1699
total_net_pnl                    2,362,630
annualized_net_pnl                 350,431
annualized_return                    3.50%
annualized_vol                       6.16%
sharpe                              0.5692
max_drawdown_usd                 1,458,683
max_drawdown_pct                    13.68%
warmup_days                            253
gross_sharpe                        0.6272
total_costs                        241,130
annualized_costs                    35,765
total_dividends                  3,697,725
avg_daily_turnover                  28.91%
avg_gmv                         33,340,884
max_gmv                         57,063,132
avg_gmv_utilisation                 55.57%
gmv_breach_days                          0
avg_dv01                             4,341
max_abs_dv01                        11,478
hit_rate                            54.29%
trading_days                           924
information_ratio                   0.4079
benchmark_sharpe                    0.1248
```

### Framework metrics: Core + full hedge + overlay (post hoc) (all 1,699 days, warm-up included)

```
n_days                                1699
total_net_pnl                    2,465,948
annualized_net_pnl                 365,756
annualized_return                    3.66%
annualized_vol                       5.89%
sharpe                              0.6207
max_drawdown_usd                   941,991
max_drawdown_pct                     8.62%
warmup_days                            253
gross_sharpe                        0.6833
total_costs                        248,888
annualized_costs                    36,916
total_dividends                  1,897,168
avg_daily_turnover                  28.67%
avg_gmv                         40,428,886
max_gmv                         57,138,265
avg_gmv_utilisation                 67.38%
gmv_breach_days                          0
avg_dv01                         -211.6583
max_abs_dv01                         7,318
hit_rate                            54.50%
trading_days                           980
information_ratio                   0.3057
benchmark_sharpe                    0.1248
```

### Building up the strategy (trading days 2021-01-05 onward)

|                                        |   net PnL $K | ann. return   | ann. vol   |   Sharpe |   Sharpe (excess, real fin.) |   max DD $K | max DD %   |   longest DD (days) |   costs $K/yr | turnover x cap/day   |   avg GMV $MM |   avg DV01 $K/bp |
|:---------------------------------------|-------------:|:--------------|:-----------|---------:|-----------------------------:|------------:|:-----------|--------------------:|--------------:|:---------------------|--------------:|-----------------:|
| Liquid-10 buy & hold ($20MM)           |      -349.57 | -0.61%        | 11.29%     |    -0.05 |                        -0.45 |     4043.62 | 39.23%     |                1272 |          0.11 | 0.14%                |         16.96 |            12.19 |
| Core, unhedged                         |      1909.91 | 3.33%         | 9.64%      |     0.35 |                        -0.22 |     3223.64 | 30.92%     |                 715 |          3.92 | 1.81%                |         20.1  |             9.93 |
| Core, fully hedged                     |      2001.46 | 3.49%         | 6.83%      |     0.51 |                         0.54 |      995.86 | 9.21%      |                 348 |          4.51 | 2.53%                |         40.85 |             0.05 |
| Core, fixed 50% hedge                  |      1922.53 | 3.35%         | 6.64%      |     0.5  |                         0.11 |     1834.65 | 17.43%     |                 521 |          4.2  | 2.16%                |         30.44 |             5.01 |
| Core + dial                            |      2014.73 | 3.51%         | 6.84%      |     0.51 |                         0.08 |     1671.97 | 15.83%     |                 520 |          4.61 | 2.71%                |         29.57 |             5.4  |
| Core + 50% hedge + overlay             |      2336.3  | 4.07%         | 6.47%      |     0.63 |                         0.23 |     1588.02 | 14.94%     |                 472 |         41.61 | 33.33%               |         39.94 |             4.63 |
| Core + dial + overlay (proposed)       |      2362.63 | 4.12%         | 6.67%      |     0.62 |                         0.19 |     1458.68 | 13.68%     |                 469 |         42.02 | 33.97%               |         39.17 |             5.1  |
| Core + full hedge + overlay (post hoc) |      2465.95 | 4.30%         | 6.39%      |     0.67 |                         0.7  |      941.99 | 8.62%      |                 336 |         43.37 | 33.68%               |         47.5  |            -0.25 |
| Overlay alone (stable hedge)           |       262.15 | 0.46%         | 1.77%      |     0.26 |                         0.2  |      313.67 | 3.09%      |                 361 |         35.3  | 30.97%               |         13.83 |             0.02 |

### Net PnL by year ($K)

|   date |   Liquid-10 buy & hold ($20MM) |   Core, unhedged |   Core, fully hedged |   Core, fixed 50% hedge |   Core + dial |   Core + 50% hedge + overlay |   Core + dial + overlay (proposed) |   Core + full hedge + overlay (post hoc) |   Overlay alone (stable hedge) |
|-------:|-------------------------------:|-----------------:|---------------------:|------------------------:|--------------:|-----------------------------:|-----------------------------------:|-----------------------------------------:|-------------------------------:|
|   2021 |                            102 |              290 |                  716 |                     489 |           520 |                          601 |                                634 |                                      716 |                             -7 |
|   2022 |                          -3067 |            -2145 |                  -65 |                   -1124 |          -937 |                         -940 |                               -793 |                                      121 |                             51 |
|   2023 |                           1159 |             1709 |                  817 |                    1263 |          1199 |                         1350 |                               1203 |                                      834 |                            138 |
|   2024 |                            376 |              903 |                  538 |                     719 |           566 |                          706 |                                575 |                                      657 |                            -55 |
|   2025 |                           1271 |             1304 |                 -151 |                     576 |           797 |                          610 |                                837 |                                      -90 |                            104 |
|   2026 |                           -191 |             -150 |                  146 |                      -2 |          -129 |                            9 |                                -93 |                                      227 |                             31 |

### PnL in stress windows ($K)

|                                        |   2021 Q1 (reflation) |   2022 (hiking cycle) |   Aug-Oct 2023 (long-end selloff) |   Mar 2023 (SVB) |   Apr 2025 (tariffs) |
|:---------------------------------------|----------------------:|----------------------:|----------------------------------:|-----------------:|---------------------:|
| Liquid-10 buy & hold ($20MM)           |                  -660 |                 -3566 |                              -877 |              465 |                    5 |
| Core, unhedged                         |                  -225 |                 -2809 |                              -569 |              255 |                  -23 |
| Core, fully hedged                     |                   233 |                  -383 |                               -95 |             -383 |                 -304 |
| Core, fixed 50% hedge                  |                    11 |                 -1615 |                              -332 |              -64 |                 -163 |
| Core + dial                            |                    68 |                 -1441 |                              -259 |             -162 |                 -115 |
| Core + 50% hedge + overlay             |                    23 |                 -1395 |                              -297 |              129 |                 -145 |
| Core + dial + overlay (proposed)       |                    81 |                 -1257 |                              -249 |                1 |                  -91 |
| Core + full hedge + overlay (post hoc) |                   245 |                  -180 |                               -53 |             -230 |                 -263 |
| Overlay alone (stable hedge)           |                    11 |                   167 |                                -6 |              154 |                   21 |

### Dial signals vs next-month excess return of long Treasuries

|       |   corr with next-month long-Tsy excess return |   t (approx) |   months |   hit rate (sign) |
|:------|----------------------------------------------:|-------------:|---------:|------------------:|
| trend |                                        -0.203 |       -1.706 |       70 |             0.577 |
| carry |                                        -0.006 |       -0.046 |       70 |             0.429 |
| value |                                         0.147 |        1.222 |       70 |             0.471 |
| dial  |                                         0.008 |        0.069 |       70 |             0.547 |

Dial value added vs fixed 50% hedge: $92K total, Sharpe of the difference 0.11, monthly hit rate 54%

### Overlay: effect of the stable hedge

|                                            |   net PnL $K | ann. return   | ann. vol   |   Sharpe |   Sharpe (excess, real fin.) |   max DD $K | max DD %   |   longest DD (days) |   costs $K/yr | turnover x cap/day   |   avg GMV $MM |   avg DV01 $K/bp |
|:-------------------------------------------|-------------:|:--------------|:-----------|---------:|-----------------------------:|------------:|:-----------|--------------------:|--------------:|:---------------------|--------------:|-----------------:|
| daily re-hedge (earlier walk-forward pick) |       401.35 | 0.70%         | 1.74%      |     0.4  |                         0.35 |      253.9  | 2.51%      |                 580 |         38.94 | 35.19%               |         13.77 |            -0    |
| stable hedge (tolerance 25%)               |       262.15 | 0.46%         | 1.77%      |     0.26 |                         0.2  |      313.67 | 3.09%      |                 361 |         35.3  | 30.97%               |         13.83 |             0.02 |

Overlay contribution inside the full book: $348K, correlation with core+dial daily PnL -0.22

### Core composition (monthly rebalances)

|                   |   mean |    min |    max |
|:------------------|-------:|-------:|-------:|
| n_names           |  43.1  |  26    |  58    |
| avg_own_spread_bp | 212.34 | 163.76 | 275.25 |
| avg_duration      |   4.96 |   4.31 |   5.54 |
