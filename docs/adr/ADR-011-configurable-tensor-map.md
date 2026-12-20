# ADR-011: Configurable tensor map (JSON / configuration as code)

## Status

Accepted.

## Context

The brain's tensor organisation — which differences exist, each tensor's
rank/axes/dimensions, what it represents, and how tensors connect — should
be editable without rewriting code. The known interface is:

- inputs: instruments, tactile feedback, general goal / desired parameters,
  current phase (or parallel phases/steps);
- outputs: steering, rudder, throttle;
- all continuous inputs are differences (internal system deltas = how;
  goal deltas = what).

## Decision

- Canonical default map: `config/learning/tensor-map-default.json`.
- Validator/loader: `src/brain/tensors/tensor-map.ts` (`loadTensorMap`,
  `defineTensorMap`, `DEFAULT_TENSOR_MAP`), fail-closed with
  `TensorMapError`.
- The map declares channels (id/label/unit/scale/sensor/desired source),
  delta banks (`internal` and `goal`), tensors with explicit `rank` and
  `axes` (each axis sized by channels or delta-bank term count), and
  typed connections (`how` / `what` / `goal_delta` / `phase_gate` /
  `output`).
- `src/app/lesson-samples.ts` derives channel keys, labels, scales,
  delta banks and goal-value extraction from `DEFAULT_TENSOR_MAP`, so
  editing the JSON changes the actual feature construction.
- Configuration-as-code is supported through `defineTensorMap(config)`
  using the same validator.
- Fuzzing/evaluation lives in `src/app/tensor-map-fuzz.ts`
  (`fuzzTensorMaps`, `evaluateTensorMap`) and
  `tools/fuzz-tensor-map.mjs`: variants are generated as code configs,
  validated, trained on headless lesson samples and ranked by final
  servo-line alignment.

## Consequences

- Rank/axes/dimensions and wiring are inspectable and testable data.
- Invalid maps (rank/axis mismatch, unknown channel/bank/node, wrong bank
  group) are rejected before training.
- JSON is imported as a module (with `resolveJsonModule`), so both Node
  tests and the browser dev server consume the same config file.
