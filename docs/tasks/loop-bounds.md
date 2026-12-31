# loop-bounds

## Goal

T36: give every variable-length physics/AI/collision/world/pretraining loop an explicit upper bound in its loop header, centralise the bounds in `src/core/loop-limits.ts`, document every constant and rationale, and add source/documentation checks.

## Implementation

- Added `src/core/loop-limits.ts` with all 26 named bounds.
- Replaced unbounded `for (;;)`, `while (true)`, condition-only `while` and `do...while` loops in physics/AI/collision/world/pretraining paths with guarded loops; kept fixed array-length loops as-is.
- Added **Loop bounds and safety limits** to `docs/documentation/02-flight-physics-of-skynerd.md` and cross-linked AI/tensor bounds from `04-artificial-intelligence.md` and `06-skynerd-brain-architecture.md`.
- Added `test/loop-bounds.test.ts` to scan target sources for unbounded loops and verify every `loop-limits.ts` constant is documented with value, use and explanation.

## Verification

- `npm test` and builds pass; docs check passes.
