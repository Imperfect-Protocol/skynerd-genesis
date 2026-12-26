# diagram-field-dimensions-and-training-status

## Goal

Complete the expanded T10 diagram description taxonomy:

- Add `PASS-THROUGH` and `TRAINING` rows after `OUTPUTS`.
- Every listed reading/parameter/input/store/output/pass-through item carries
  dimensions.
- Every node/tensor states deterministic vs learned/evolved/online-trained
  status and how weights change, including why deterministic nodes are
  deterministic.
- `IntuitionTensor` shows its stored per-manoeuvre weight bank
  `21×372 -> 21×1`, the explicit `372×1` input breakdown, `1×1` urgency output,
  and `PASS-THROUGH` resolution metadata (`parameters 66×1`,
  `manoeuvreIndex 1×1`, `phaseIndex 1×1 or null`, `headTo 1×1`).
- Learned tensors separate weights from deterministic safety logic/thresholds.

## Files

- `src/app/architecture-fields.ts` (`passThrough`, `training` ordered rows)
- `src/app/unified-tensor-view.ts` (expanded specs, Intuition bank axes)
- `src/app/architecture-graph.ts` (all node fields/dimensions/status/rationale)
- `src/app/boot-brain.ts` (`CubeSpot` carries pass-through and training rows)
- `test/nexus-medium.test.ts`

## Verification

- Node and web TypeScript builds clean.
- Suite passes 397 checks through `nexus-medium.test`; only the documented
  pre-existing `brain-control-chart.test` takeoff-tracking failure remains.
