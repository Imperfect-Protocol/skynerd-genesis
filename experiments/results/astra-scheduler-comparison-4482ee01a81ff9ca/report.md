# Scheduler comparison (Appendix A.7)

Deterministic hash: `4482ee01a81ff9ca`
Recorded sequence: `aa77392e819508b2` (400 ticks, dt 0.02s)

| Mode | Events | Ordering | Missed | False assoc | Local jitter (ticks) | Max/tick | Bounded | Memory |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| legacy_tensor_scheduler | 69 | 1.000 | 0.000 | 0.000 | 4 | 3 | yes | 6 |
| per_neuron_traces | 6 | 1.000 | 0.000 | 0.000 | 0 | 1 | yes | 12 |
| per_neuron_plus_projection_delay | 6 | 1.000 | 0.000 | 0.000 | 0 | 1 | yes | 18 |
| per_synapse_delay | 6 | 1.000 | 0.000 | 0.000 | 0 | 1 | yes | 12 |
| temporal_history_axis | 6 | 1.000 | 0.000 | 0.000 | 0 | 6 | yes | 30 |
| ema_readout | 6 | 1.000 | 0.000 | 0.000 | 0 | 1 | yes | 12 |

## Notes

- Legacy baseline is the preserved ISRLU stun-sweep scheduler (ADR-001); no log-sigmoid function exists in this repository.
- All timing is simulation ticks; wall-clock profiling is reported separately by the experiment tool and never enters the hash.
- Per-neuron modes preserve local event order; the legacy tensor-wide delay varies with aggregate load and jitters fixed local pairs.

## Profiling

Total comparison wall-clock: 3 ms (profiling only; never neural simulation time).
