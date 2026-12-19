# ADR-005: EnergyTensor boundary — AoA-aware, honest unknown

**Status:** Accepted  
**Context:** The frozen `classifyEnergy` labels stall from ASI alone, which
the plan explicitly forbids for the new tensor. The simulator computes AoA,
sideslip and load truth internally (`AeroDiag`) but exposes no AoA sensor.

**Decision:** The new `src/brain/tensors/energy.ts` derives StallMargin from
AoA relative to the profile's synthetic critical AoA (alphaStall constant)
with airspeed/load/configuration context, and outputs explicit `unknown`
when AoA evidence is missing or invalid. The adapter exposes AoA only when
built with the clearly-labelled synthetic AoA sensor channel; default is
absent/invalid. Departure/authorotation labels require configured
directional evidence (sideslip/yaw/roll asymmetry) and otherwise stay
`unknown`. The frozen classifier stays untouched.

**Consequence:** Same IAS with different AoA/load yields different
StallMargin; missing AoA never yields a high-confidence stall.
