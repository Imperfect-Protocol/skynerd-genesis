# tensor-actual-dimensions

## Goal

Show each pre-train 3D diagram tensor's audited actual stored dimensions:

- Relay vectors (Inertial, Navigation, Controls) show only their stored shape
  (`63×1`, `32×1`, `42×1`) with no `->` arrow.
- Table/feature vectors without a literal vector-input tensor show own shape
  only: Temporal `480×1`, Manoeuvre `21×67`, Skills `21×21`.
- Genuine vector-input/output tensors show `input -> output`:
  Interoceptive `596×1 -> 5×1`, Intuition `372×1 -> 1×1`,
  Executive `546×1 -> 4×1`.
- Exactly one dimensionality string per tensor, no duplicated `· dims` and no
  ASCII `x`.

## Files

- `src/app/unified-tensor-view.ts` (`formatTensorDimensions` handles empty
  input axes -> own shape only; audited axes per tensor)
- `test/nexus-medium.test.ts`, `test/brain-ux-monitor.test.ts`

## Verification

- Node and web builds clean.
- Suite passes 391 checks through `nexus-medium.test`, stopping only on the
  documented pre-existing `brain-control-chart.test` takeoff-tracking failure.
