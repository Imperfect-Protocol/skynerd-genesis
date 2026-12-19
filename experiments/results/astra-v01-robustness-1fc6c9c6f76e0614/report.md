# Robustness campaign

Hash: `1fc6c9c6f76e0614`
Seeds: 2000, 2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009
Ticks: 400

| Case | Episodes | Outcomes | Fallback rate | Mean bank | Mean pitch |
|---|---:|---|---:|---:|---:|
| nominal | 10 | alive=10 | 0.000 | 0.041 | 0.169 |
| sensor_noise | 10 | alive=10 | 0.000 | 0.023 | 0.182 |
| sensor_delay | 10 | alive=10 | 0.000 | 0.043 | 0.195 |
| sensor_dropout | 10 | alive=10 | 0.115 | 0.041 | 0.173 |
| sensor_bias | 10 | alive=10 | 0.000 | 0.035 | 0.141 |
| sensor_stuck | 10 | alive=10 | 0.000 | 0.060 | 0.709 |
| actuator_lag | 10 | alive=10 | 0.000 | 0.041 | 0.175 |
| actuator_saturation | 10 | alive=10 | 0.000 | 0.040 | 0.138 |
| actuator_stuck | 10 | crashed=10 | 1.000 | 0.034 | 0.115 |
| actuator_reversed | 10 | crashed=10 | 1.000 | 0.034 | 0.052 |
| compound | 10 | alive=10 | 0.000 | 0.026 | 0.202 |

Weight drift: maxAbs=2.059, meanAbs=0.591, saturated=0, updates=214, bounded=true
Forgetting probe: learned=0.100, unrelatedRetention=1.000, forgettingRatio=0.932

## Limitations

- Simulator-only synthetic battle-C172 model; no result is evidence of real-aircraft safety or certification.
- Simulator does not support mass/CG/environment variations; held-out mass/CG generalisation is unsupported and untested.
- Zero observed critical events in a finite campaign do not bound real-world failure probability.
