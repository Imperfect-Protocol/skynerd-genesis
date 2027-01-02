# Skynerd brain architecture

> **Abstract:** Layered architecture matching ARCHITECTURE_NODES and ARCHITECTURE_EDGES: layers 0 to 7, data flow, synapse graph and diagram reading guide.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and advanced users.
>
> **Related:** [Documentation index](README.md) · [Component pages](07-tensors-and-fuzzy-components/README.md) · [Tensors vs fuzzy logic](05-tensors-vs-fuzzy-logic.md)

## Purpose and scope

This chapter describes the full architecture shown in the pre-training 3D diagram. The source of truth is `src/app/architecture-graph.ts` (`ARCHITECTURE_NODES`, `ARCHITECTURE_EDGES`) and `src/app/unified-tensor-view.ts` (`UNIFIED_TENSOR_SPECS`, `UNIFIED_TENSOR_SYNAPSES`). Every node id maps to a page in [Chapter 7](07-tensors-and-fuzzy-components/README.md) through `src/app/documentation.ts`.

## Layer map

| Layer | Contents | Examples |
| --- | --- | --- |
| 0 | Fuzzy centre specifications | `fuzzySpeedCentresMps`, `fuzzyAltitudeCentresFt`, `fuzzyHeadingSectors` |
| 1 | Remaining specs, thresholds, parameter layout | `sideslipCentresRad`, hazard thresholds, `ManoeuvreParameterSpace` |
| 2 | Fuzzy encoder balls | `FuzzyInertialTensor.encode()`, navigation, interoceptive and controls encoders |
| 3 | Perception tensors and deterministic plan | `InertialTensor`, `NavigationTensor`, `InteroceptiveTensor`, `ControlsTensor`, `PlanExecutor` |
| 4 | FuzzyFeatureBuilder providers | `encode()`, `current`, `temporalDelta`, `goalDelta`, `context`, `intuitionBase()` |
| 5 | Temporal and manoeuvre tensors | `TemporalTensor`, `ManoeuvreTensor` |
| 6 | Intuition and skills tensors | `IntuitionTensor`, `SkillsTensor` |
| 7 | Executive output tensor | `ExecutiveTensor` |

## Data flow diagram

```text
Specs (layers 0-1)
  -> Fuzzy encoders (layer 2)
    -> Perception tensors (layer 3)
      -> PlanExecutor -> ManoeuvreTensor
      -> FuzzyFeatureBuilder -> TemporalTensor
        -> IntuitionTensor -> SkillsTensor
        -> IntuitionTensor + TemporalTensor + SkillsTensor -> ExecutiveTensor
```

Caption: layered data flow from fixed profile specifications to lever demands. Edges are declared in `ARCHITECTURE_EDGES`.

## Synapse graph

Key tensor-to-tensor synapses (`UNIFIED_TENSOR_SYNAPSES`):

- `InertialTensor -> TemporalTensor`
- `NavigationTensor -> TemporalTensor`
- `InteroceptiveTensor -> TemporalTensor`
- `ControlsTensor -> TemporalTensor`
- `NavigationTensor -> ManoeuvreTensor` (via `PlanExecutor`)
- `TemporalTensor -> IntuitionTensor`
- `ManoeuvreTensor -> IntuitionTensor`
- `IntuitionTensor -> SkillsTensor`
- `IntuitionTensor -> ExecutiveTensor`
- `TemporalTensor -> ExecutiveTensor`
- `SkillsTensor -> ExecutiveTensor`

Component edges also wire specs to encoders/feature builders, encoders to perception tensors, `NavigationTensor`/`IntuitionTensor` to `PlanExecutor`, `PlanExecutor` to `ManoeuvreTensor`, and perception tensors to `FuzzyFeatureBuilder` providers. `ManoeuvreTensor` does not synapse directly to `SkillsTensor` or `ExecutiveTensor`; its parameters route through `IntuitionTensor` pass-through metadata.

## Diagram reading guide

- **Cubes:** tensors show name, stored dimensionality and live activity fill; learned tensors (`Interoceptive`, `Intuition`, `Executive`) emit sparkles.
- **Spheres:** fuzzy encoders, feature builders and `PlanExecutor`; spec providers use a separate muted colour.
- **Selection panel:** clicking a cube shows kind, role, title, description, one dimensionality string, T10 ordered field rows and `Read documentation →`.
- **Hover balloon:** shows the same title, role, dimensionality and ordered field rows without intercepting pointer events.
- **Header Documentation link:** opens this documentation index in a new tab.
- **Boot table:** group 0 lists the same nine tensors in diagram order; group 1 lists flight lessons with per-lesson accuracy and sample/iteration accounting.

## Bounded brain loops

The brain and learning loops are explicitly capped in their headers: `TensorNetwork.pump()` uses `MAX_TENSOR_PUMP_STEPS`, `PlanExecutor.step()` uses `MAX_PLAN_EXECUTOR_STEPS`, headless classroom/exam flights use `MAX_HEADLESS_FLIGHT_TICKS` / `MAX_SESSION_FLIGHTS` / `MAX_SESSION_FLIGHT_TICKS`, genetic breeding uses `MAX_GENETIC_CHUNK_STEPS` / `MAX_GENETIC_PARENT_RETRIES`, and shared RNG/GPU/pretraining loops use the remaining constants in `src/core/loop-limits.ts`. The complete value/loop/rationale table lives in [Loop bounds and safety limits](02-flight-physics-of-skynerd.md#loop-bounds-and-safety-limits).

## Implementation mapping

- `src/app/architecture-graph.ts` — `ArchitectureNodeSpec`, `specNode`, `fuzzyNode`, `tensorNodes`, `PlanExecutor`, `ARCHITECTURE_EDGES`.
- `src/app/unified-tensor-view.ts` — audited tensor axes, formatter and specs.
- `src/app/architecture-fields.ts` — T10 field rows and ordering.
- `src/app/boot-brain.ts` — 3D layout, labels, selection info, hover balloon and documentation link.
- `src/app/pretrain-boot-rows.ts` — boot table projection.
- `src/app/documentation.ts` — node-to-documentation mapping and GitHub URLs.

## Limitations and risks

- The diagram is a conceptual data-flow map; it does not show every internal tensor operation or safety guard.
- Layer positions and node order are visual choices; behavioural authority is the source code and tests.
- Activity fill is an exponential moving average diagnostic, not a calibrated probability.

## References

- [ADR-002 module home](../adr/ADR-002-module-home.md)
- [ADR-007 CPU tensor compute](../adr/ADR-007-cpu-tensor-compute.md)
- [ADR-009 deltifying tensor architecture](../adr/ADR-009-deltifying-tensor-architecture.md)
- [ADR-011 configurable tensor map](../adr/ADR-011-configurable-tensor-map.md)
- [Unified tensor architecture paper](../papers/unified-tensor-architecture.md)

## Related pages

- [Component index](07-tensors-and-fuzzy-components/README.md)
- [Tensors vs fuzzy logic](05-tensors-vs-fuzzy-logic.md)
- [Machine learning](08-machine-learning/README.md)
