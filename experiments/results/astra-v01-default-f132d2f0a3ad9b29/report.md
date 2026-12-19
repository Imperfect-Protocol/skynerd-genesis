# Experiment astra-v01-default

Configuration hash: `f132d2f0a3ad9b29`
Seeds: 1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010, 1011, 1012, 1013, 1014, 1015, 1016, 1017, 1018, 1019
Ticks: 400

## Scenario: nominal_climb

| Variant | Episodes | Outcomes | Mean VS (m/s) | Mean bank (rad) | Mean pitch (rad) | Effort | Learning updates |
|---|---:|---|---:|---:|---:|---:|---:|
| B0 | 20 | alive=20 | 1.239 | 0.000 | 0.050 | 0.839 | 0.00 |
| B1 | 20 | alive=20 | 2.343 | 0.000 | 0.172 | 0.873 | 0.00 |
| H1 | 20 | alive=20 | 2.343 | 0.000 | 0.172 | 0.873 | 78.00 |
| H2 | 20 | alive=20 | 2.343 | 0.000 | 0.172 | 0.873 | 78.00 |
| H3 | 20 | alive=20 | 2.343 | 0.000 | 0.172 | 0.873 | 117.00 |
| A1 | 20 | alive=20 | 2.343 | 0.000 | 0.172 | 0.873 | 0.00 |
| A2 | 20 | alive=20 | 2.343 | 0.000 | 0.172 | 0.873 | 0.00 |
| A3 | 20 | alive=20 | 2.343 | 0.000 | 0.172 | 0.873 | 0.00 |
| A4 | 20 | alive=20 | 2.343 | 0.000 | 0.172 | 0.873 | 0.00 |

## Scenario: descent

| Variant | Episodes | Outcomes | Mean VS (m/s) | Mean bank (rad) | Mean pitch (rad) | Effort | Learning updates |
|---|---:|---|---:|---:|---:|---:|---:|
| B0 | 20 | alive=20 | 0.784 | 0.002 | 0.064 | 0.822 | 0.00 |
| B1 | 20 | alive=20 | 12.832 | 0.023 | 0.253 | 0.699 | 0.00 |
| H1 | 20 | alive=20 | 12.832 | 0.023 | 0.253 | 0.699 | 13.60 |
| H2 | 20 | alive=20 | 12.832 | 0.023 | 0.253 | 0.699 | 13.60 |
| H3 | 20 | alive=20 | 12.832 | 0.023 | 0.253 | 0.699 | 20.40 |
| A1 | 20 | alive=20 | 12.832 | 0.023 | 0.253 | 0.699 | 0.00 |
| A2 | 20 | alive=20 | 12.832 | 0.023 | 0.253 | 0.699 | 0.00 |
| A3 | 20 | alive=20 | 12.832 | 0.023 | 0.253 | 0.699 | 0.00 |
| A4 | 20 | alive=20 | 12.832 | 0.023 | 0.253 | 0.699 | 0.00 |

## Scenario: disturbed

| Variant | Episodes | Outcomes | Mean VS (m/s) | Mean bank (rad) | Mean pitch (rad) | Effort | Learning updates |
|---|---:|---|---:|---:|---:|---:|---:|
| B0 | 20 | alive=20 | 1.314 | 0.002 | 0.051 | 0.842 | 0.00 |
| B1 | 20 | alive=20 | 2.212 | 0.032 | 0.170 | 0.877 | 0.00 |
| H1 | 20 | alive=20 | 2.212 | 0.032 | 0.170 | 0.877 | 78.00 |
| H2 | 20 | alive=20 | 2.212 | 0.032 | 0.170 | 0.877 | 78.00 |
| H3 | 20 | alive=20 | 2.212 | 0.032 | 0.170 | 0.877 | 117.00 |
| A1 | 20 | alive=20 | 2.212 | 0.032 | 0.170 | 0.877 | 0.00 |
| A2 | 20 | alive=20 | 2.212 | 0.032 | 0.170 | 0.877 | 0.00 |
| A3 | 20 | alive=20 | 2.212 | 0.032 | 0.170 | 0.877 | 0.00 |
| A4 | 20 | alive=20 | 2.212 | 0.032 | 0.170 | 0.877 | 0.00 |

## Notes and limitations

- All results are simulator-only on the synthetic battle-C172 model; they do not establish real-aircraft safety or certification.
- H1/H2/H3 currently adapt only the learning log/weight store; the baseline servo path does not yet consume learned weights, so any control-metric parity with B1 is expected and retained as a negative result.
- A zero-event finite simulator test is not a guarantee of safety.
