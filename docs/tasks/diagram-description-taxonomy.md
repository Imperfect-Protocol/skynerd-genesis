# diagram-description-taxonomy

## Goal

Give every pre-train architecture node honest, ordered description fields:

- `READINGS` — external instrument / `SensorFrame` inputs.
- `PARAMETERS` — configuration, specs, learned weights, mission/pattern parameters.
- `INPUTS` — inputs that come from actual tensors.
- `STORES` — what a relay/derived/lookup tensor stores when it has no tensor input.
- `OUTPUTS` — outputs.

Empty rows are omitted. The selection info panel and hover balloon render the
same ordered rows through `nodeFieldRows()`.

## Concrete behaviour

- `FuzzyNavigationTensor.encode()`: `READINGS: altitude, heading`,
  `PARAMETERS: AircraftProfile centres + SensorFrame`,
  `OUTPUTS: ReLU fuzzy classes: ALT, HEAD`; no `INPUTS`.
- `NavigationTensor`: only `STORES: ReLU fuzzy classes: ALT, HEAD`.
- Relay tensors (Inertial, Navigation, Controls) and derived/lookup tensors
  (Temporal, Manoeuvre, Skills) have no misleading `INPUTS` row.
- IntuitionTensor and ExecutiveTensor list their actual tensor inputs.
- PlanExecutor lists `NavigationTensor, IntuitionTensor urgency` as inputs and
  deterministic mission legs as parameters.
- Spec providers put `AircraftProfile configuration` under `PARAMETERS`.
- Descriptions trimmed to short accurate prose.

## Files

- `src/app/architecture-fields.ts` (new pure taxonomy + `nodeFieldRows`)
- `src/app/architecture-graph.ts`, `src/app/unified-tensor-view.ts`
- `src/app/boot-brain.ts` (`CubeSpot` fields; shared row rendering)
- `test/nexus-medium.test.ts`

## Verification

- Node and web TypeScript builds clean.
- Full suite passes 396 checks through `nexus-medium.test`; only the documented
  pre-existing `brain-control-chart.test` takeoff-tracking failure remains.
