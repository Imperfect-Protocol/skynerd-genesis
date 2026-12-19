# ADR-001: Scheduler identity — ISRLU stun sweep is the legacy baseline

**Status:** Accepted (M0 finding, approved at M0 review)  
**Context:** The plan and Appendices A/B describe "the current tensor-wide
log-sigmoid scheduler" and its "log-sigmoid delay calculation". No
log-sigmoid function exists in this TypeScript repository. The actual
`TensorNetwork` dispatcher (`src/learning/servo-tensor.ts`) uses an
ISRLU-based `stunTimeout(reward)` in decision units; `Config.stunK` /
`stunMidpoint` are unreferenced Python-era knobs.

**Decision:** Treat the current `TensorNetwork` ISRLU stun-sweep dispatcher
as the plan's `legacy_tensor_scheduler` baseline. Preserve it unmodified.
The new `src/brain/` temporal model (`per_neuron_traces` etc.) is compared
against it on identical recorded episodes; neither replaces the other.

**Consequence:** All experiments and reports name the baseline honestly as
the ISRLU stun dispatcher. No log-sigmoid is invented.
