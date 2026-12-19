# ADR-006: Eligibility semantics — sim-time exponential traces, new module

**Status:** Accepted  
**Context:** The existing `ServoPolicy.reinforce()` decays eligibility by
0.7 per decision over the last 10 decisions (decision-indexed). The plan
and Appendix B require `e(t+dt) = exp(-dt/tau_e)*e(t) + increment` in
simulation time, with separate short/long taus and a later signed
modulator.

**Decision:** `src/brain/learning/eligibility-trace.ts` implements sparse
per-connection traces in simulation time with configurable tau. The
existing frozen path remains untouched as the legacy baseline. All new
learning (STDP, reward-modulated Hebbian, anti-Hebbian competition) lives
behind independent flags, with `learning_mode` defaulting to `off`.
