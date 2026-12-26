# tensor-dimension-notation

## Goal

Tidy the pre-train 3D architecture diagram's tensor dimensionality notation:

- One canonical shape formatter: `×` between axes, `×1` for rank-1 vectors,
  and `input shape -> output shape` with `->` between input and output.
- Every tensor spec carries audited numeric input/output axes; `rank`,
  `dims`, `inputDims`, and `outputDims` derive from them.
- Tensor nodes display exactly one `input -> output` string — no duplicate
  `· <dims>` repeat in the info panel, hover balloon, or cube labels.
- Audited NavigationTensor input remains `2×1` (altitude + heading raw readings
  -> 32 fuzzy classes).

## Files

- `src/app/unified-tensor-view.ts` (`formatTensorShape`,
  `formatTensorDimensions`, audited axes per tensor)
- `src/app/architecture-graph.ts`, `src/app/boot-brain.ts`,
  `src/app/pretrain-boot-rows.ts`
- `test/nexus-medium.test.ts`, `test/brain-ux-monitor.test.ts`

## Verification

- Node and web TypeScript builds clean.
- Full suite passes 390 checks through `nexus-medium.test`, stopping only on
  the documented pre-existing `brain-control-chart.test` takeoff-tracking
  failure.
