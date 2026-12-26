# Tensors vs fuzzy logic

> **Abstract:** Crisp comparison of tensors and fuzzy logic in Skynerd, dimension notation, deterministic relays versus learned weight banks and the T10 taxonomy.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and advanced users.
>
> **Related:** [Documentation index](README.md) · [Brain architecture](06-skynerd-brain-architecture.md) · [Component pages](07-tensors-and-fuzzy-components/README.md)

## Purpose and scope

This chapter defines what the words tensor and fuzzy logic mean in this repository, how dimensions are written, and how deterministic components differ from learned weight banks. It is the reference for reading the 3D diagram and all component pages.

## What a tensor is here

A tensor here is a named numeric vector, matrix or weight bank with explicit audited dimensions. Examples:

- `InertialTensor` stores a `63×1` class vector.
- `ManoeuvreTensor` is a `21×67` plan table.
- `IntuitionTensor` stores a `21×372` per-manoeuvre weight bank plus `21×1` biases.
- `ExecutiveTensor` maps a `546×1` input to a `4×1` output per active bank.

Tensors may be deterministic relays, derived feature vectors, lookup tables or learned parameter banks. Being called a tensor does not imply it has learned weights.

## What fuzzy logic is here

Fuzzy logic here is piecewise-linear ReLU membership between class centres (`reluFuzzy`) or cyclic sectors (`reluFuzzyCyclic`) in `src/brain/tensors/fuzzy.ts`. Between adjacent centres two classes are linear complements; outside the range the edge class is `1`. A valid reading produces class activations summing to `1`. This yields sparse, interpretable class vectors rather than exact physical values.

## Relays and encoders versus learned weight banks

| Kind | Example | Weights? | Why deterministic or learned |
| --- | --- | --- | --- |
| Fuzzy relay tensor | `InertialTensor`, `NavigationTensor`, `ControlsTensor` | None | Fixed membership encoding of raw readings; identical readings must produce identical interpretable classes; a relay has nothing to learn. |
| Fuzzy encoder ball | `FuzzyNavigationTensor.encode()` | None | Fixed `AircraftProfile` centres/sectors and ReLU maths; learning happens only downstream. |
| Derived feature vector | `TemporalTensor` | None | Fixed assembly preserves causality, reproducibility and a stable feature basis. |
| Deterministic plan/table | `PlanExecutor`, `ManoeuvreParameterSpace` | None | Explicit mission state machine and fuzzy parameter layout must remain verifiable and cannot be trained away. |
| GA-evolved bank | `InteroceptiveTensor`, `IntuitionTensor`, `SkillsTensor`, `ManoeuvreTensor` stored bank | Yes | Whole-model GA between generations; deterministic gates/lookups sit alongside. |
| Online SGD plus GA | `ExecutiveTensor` | Yes | `learnExecutive`/`learnFromInstructor` update sparse banks online; GA also evolves them. |

## Dimension notation

- `×` separates axes. `A×B` means rows × columns.
- `->` separates a genuine input shape from output shape.
- Rank-1 vectors keep `×1`: `63×1`, `32×1`, `5×1`.
- Relay vectors and stored tables without a literal vector input show only stored shape: `32×1`, `21×67`, `21×21`.
- Genuine vector mappings show input -> output: `596×1 -> 5×1` (interoceptive), `21×372 -> 21×1` (intuition bank; active row maps `372×1 -> 1×1`), `546×1 -> 4×1` (executive).
- `1×1` denotes a scalar or boolean item.
- Every tensor label carries exactly one dimensionality string; no duplicate `· dims` suffix and no ASCII `x`.

The pure formatter is `formatTensorDimensions(inputAxes, outputAxes)` and `formatTensorShape(axes)` in `src/app/unified-tensor-view.ts`.

## T10 field taxonomy

The diagram info panel and hover balloon render these rows in order, omitting empty rows:

1. `READINGS` — external instrument or `SensorFrame` readings not shown as tensor nodes.
2. `PARAMETERS` — configuration, profile centres, thresholds, learned weights, goals or mission parameters.
3. `INPUTS` — inputs from actual named tensors.
4. `STORES` — what a relay, derived or lookup tensor stores when it has no tensor input.
5. `OUTPUTS` — computed outputs.
6. `PASS-THROUGH` — metadata routed unchanged, such as intuition resolution fields.
7. `TRAINING` — deterministic, GA-evolved, online SGD or mixed status, plus fixed safety guards.

Every listed reading, parameter, input, store, output and pass-through item carries dimensions. The helper is `nodeFieldRows()` in `src/app/architecture-fields.ts`.

## Worked example: NavigationTensor

`FuzzyNavigationTensor.encode()` reads `altitude (1×1)` and `heading (1×1)` using `AircraftProfile centres + SensorFrame` and outputs `ReLU fuzzy classes: ALT, HEAD (32×1 = 8 altitude + 24 heading)`. The `NavigationTensor` cube shows only `STORES: ReLU fuzzy classes: ALT, HEAD (32×1)` and its deterministic rationale. It has no `INPUTS` or `OUTPUTS` rows because it is a relay, not a learned mapping.

## Limitations and risks

- Class centres and thresholds are synthetic-model constants; fuzzy labels are interpretable but not calibrated probabilities.
- Dimensions depend on the active profile; changing the profile changes shapes and requires compatible checkpoints.
- Deterministic relays cannot learn sensor biases; learning is confined to downstream weight banks and fixed guards remain.

## Related pages

- [Glossary and notation](glossary.md)
- [Brain architecture](06-skynerd-brain-architecture.md)
- [Component index](07-tensors-and-fuzzy-components/README.md)
