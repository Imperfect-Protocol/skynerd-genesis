# Tensors and fuzzy components

> **Abstract:** Index and reading guide for every tensor, fuzzy encoder, feature builder, plan component and specification provider shown in the pretraining 3D architecture diagram.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and advanced users of the Skynerd flight-school brain.
>
> **Related:** [Documentation index](../README.md) · [Brain architecture](../06-skynerd-brain-architecture.md) · [Machine learning](../08-machine-learning/README.md)

## Reading guide

Start with [Tensors vs fuzzy logic](../05-tensors-vs-fuzzy-logic.md) for the notation and taxonomy, then read the component pages in data-flow order. Each page mirrors the T10 fields shown in the in-app diagram panel and lists exact dimensions, deterministic or learned status, code references and failure modes.

## Tensor pages

- [InertialTensor](inertial-tensor.md) — `63×1`
- [NavigationTensor](navigation-tensor.md) — `32×1`
- [InteroceptiveTensor](interoceptive-tensor.md) — `596×1 -> 5×1`
- [ControlsTensor](controls-tensor.md) — `42×1`
- [TemporalTensor](temporal-tensor.md) — `480×1`
- [ManoeuvreTensor](manoeuvre-tensor.md) — `21×67`
- [IntuitionTensor](intuition-tensor.md) — `21×372 -> 21×1`
- [SkillsTensor](skills-tensor.md) — `21×21`
- [ExecutiveTensor](executive-tensor.md) — `546×1 -> 4×1`

## Fuzzy encoders and feature builders

- [FuzzyInertialTensor.encode()](fuzzy-inertial-encoder.md)
- [FuzzyNavigationTensor.encode()](fuzzy-navigation-encoder.md)
- [FuzzyInteroceptiveTensor.encode()](fuzzy-interoceptive-encoder.md)
- [FuzzyControlsTensor.encode()](fuzzy-controls-encoder.md)
- [FuzzyFeatureBuilder.encode()](fuzzy-feature-builder-encode.md)
- [FuzzyFeatureBuilder.current](fuzzy-feature-builder-current.md)
- [FuzzyFeatureBuilder.temporalDelta](fuzzy-feature-builder-temporal-delta.md)
- [FuzzyFeatureBuilder.goalDelta](fuzzy-feature-builder-goal-delta.md)
- [FuzzyFeatureBuilder.context](fuzzy-feature-builder-context.md)
- [FuzzyFeatureBuilder.intuitionBase()](fuzzy-feature-builder-intuition-base.md)
- [PlanExecutor](plan-executor.md)

## Plan and parameter layout

- [PlanExecutor](plan-executor.md)
- [ManoeuvreParameterSpace](manoeuvre-parameter-space.md)

## Specification providers

- [AircraftProfile specification providers](spec-providers.md) — anchored sections for every fixed profile constant.

## Related pages

- [Documentation index](../README.md)
- [Brain architecture](../06-skynerd-brain-architecture.md)
- [Machine learning pages](../08-machine-learning/README.md)
- [Glossary](../glossary.md)
