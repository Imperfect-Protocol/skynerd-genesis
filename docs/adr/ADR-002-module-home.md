# ADR-002: Module home — new `src/brain/**` beside frozen `src/learning/**`

**Status:** Accepted  
**Context:** Plan §7 suggests `src/brain/**`; the existing `src/learning/**`
is golden-frozen Python-parity code validated bit-exact by 236 checks and
must not be perturbed. The repo also has `src/physics`, `src/core`,
`src/pipeline`, `src/app`, `src/mission`.

**Decision:** Implement the Astra prototype in a new `src/brain/**` tree
(`core`, `config`, `tensors`, `arbitration`, `learning`, `evaluation`,
`adapters`, `logging`, `temporal`). Reuse `src/physics`, `src/core`, and
`src/learning/instruments` read-only where appropriate; never edit the
frozen modules. Tests live in `test/brain-*.test.ts`, registered in
`test/run.ts`.

**Consequence:** Existing golden tests stay bit-exact; the new stack is
additive and independently testable.
