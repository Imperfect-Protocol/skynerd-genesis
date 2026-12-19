# STDP timing and delay sweeps

Timing sweep hash: `9b1bee706626b235`
Delay robustness hash: `d08d9ccff9f82292`

## Timing sweep (intended lag 3 ticks)

| W+ / W- | tau | LTP ok | LTD ok | outside=0 | deltaT=0 | score |
|---|---:|---|---|---|---|---:|
| 4 | 2 | yes | yes | yes | yes | 5/5 |
| 4 | 5 | yes | yes | yes | yes | 5/5 |
| 4 | 10 | yes | yes | yes | yes | 5/5 |
| 10 | 2 | yes | yes | yes | yes | 5/5 |
| 10 | 5 | yes | yes | yes | yes | 5/5 |
| 10 | 10 | yes | yes | yes | yes | 5/5 |
| 20 | 2 | yes | yes | yes | yes | 5/5 |
| 20 | 5 | yes | yes | yes | yes | 5/5 |
| 20 | 10 | yes | yes | yes | yes | 5/5 |

Best grid point: W=4, tau=2, score=5/5

- Windows/taus are simulation ticks; no biological millisecond constants are copied into the flight model.
- All grid configs satisfy the canonical pair-rule sign checks for the scripted lag; the sweep records the trade-off surface.

## Delay robustness (intended lag 3 ticks)

| Delay (ticks) | Jitter (ticks) | Positive | Zero | Negative |
|---:|---:|---:|---:|---:|
| 0 | 0 | 1.000 | 0.000 | 0.000 |
| 0 | 1 | 1.000 | 0.000 | 0.000 |
| 0 | 2 | 1.000 | 0.000 | 0.000 |
| 2 | 0 | 1.000 | 0.000 | 0.000 |
| 2 | 1 | 0.775 | 0.225 | 0.000 |
| 2 | 2 | 0.700 | 0.250 | 0.050 |
| 5 | 0 | 0.000 | 0.000 | 1.000 |
| 5 | 1 | 0.000 | 0.000 | 1.000 |
| 5 | 2 | 0.000 | 0.125 | 0.875 |
| 10 | 0 | 0.000 | 0.000 | 1.000 |
| 10 | 1 | 0.000 | 0.000 | 1.000 |
| 10 | 2 | 0.000 | 0.000 | 1.000 |
| 20 | 0 | 0.000 | 1.000 | 0.000 |
| 20 | 1 | 0.000 | 1.000 | 0.000 |
| 20 | 2 | 0.000 | 1.000 | 0.000 |

- Latency beyond the configured LTP window yields zero pair updates (canonical rule), not automatic depression.
- Jitter reduces the positive-rate margin; windows should be chosen from measured simulator/actuator delays in a real experiment.
