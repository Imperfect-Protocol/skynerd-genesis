# AircraftProfile specification providers

> **Abstract:** Reference for every fixed AircraftProfile constant shown as a specification cube in the pretraining architecture diagram.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and advanced users of the Skynerd flight-school brain.
>
> **Related:** [Component index](README.md) · [Brain architecture](../06-skynerd-brain-architecture.md) · [Glossary](../glossary.md)

## Purpose and scope

These nodes are fixed configuration values from `src/brain/config/profile.ts` (`AircraftProfile`, `DEFAULT_PROFILE`, `DEFAULT_PROFILE_VERSION = "battle-c172-synthetic-v1"`). They are deterministic specification providers: they define fuzzy class centres, sector counts and hazard thresholds. They are never trained and are not real-aircraft POH limits. Changing the profile changes tensor dimensions and requires a compatible checkpoint.

## Shared taxonomy

- **PARAMETERS:** `AircraftProfile configuration (fixed class-centre tables + 1×1 thresholds)`.
- **TRAINING:** deterministic fixed configuration; no weights or learning.
- **Code:** `src/brain/config/profile.ts`, `src/app/architecture-graph.ts` (`specNode`).

## fuzzySpeedCentresMps

**Diagram dimensionality marker:** `11×1`.

- **PARAMETERS:** AircraftProfile configuration (fixed class-centre tables + 1×1 thresholds)
- **OUTPUTS:** speed fuzzy class centres (11×1)
- **TRAINING:** Deterministic — fixed AircraftProfile configuration constants; no weights or learning.

**Description:** Fixed AircraftProfile specification provider for speed fuzzy class centres (11×1). Deterministic because these constants define explainable fuzzy class centres/thresholds and are never trained.

**Failure modes and limits:** fixed constant; invalid profile values are rejected by profile validation; changing the value changes dependent fuzzy dimensions and must not be treated as a real-aircraft limit.

**Related:** [ManoeuvreParameterSpace](manoeuvre-parameter-space.md), [Component index](README.md).

## fuzzyVerticalSpeedCentresMps

**Diagram dimensionality marker:** `13×1`.

- **PARAMETERS:** AircraftProfile configuration (fixed class-centre tables + 1×1 thresholds)
- **OUTPUTS:** vertical-speed fuzzy class centres (13×1)
- **TRAINING:** Deterministic — fixed AircraftProfile configuration constants; no weights or learning.

**Description:** Fixed AircraftProfile specification provider for vertical-speed fuzzy class centres (13×1). Deterministic because these constants define explainable fuzzy class centres/thresholds and are never trained.

**Failure modes and limits:** fixed constant; invalid profile values are rejected by profile validation; changing the value changes dependent fuzzy dimensions and must not be treated as a real-aircraft limit.

**Related:** [ManoeuvreParameterSpace](manoeuvre-parameter-space.md), [Component index](README.md).

## fuzzyPitchCentresRad

**Diagram dimensionality marker:** `13×1`.

- **PARAMETERS:** AircraftProfile configuration (fixed class-centre tables + 1×1 thresholds)
- **OUTPUTS:** pitch fuzzy class centres (13×1)
- **TRAINING:** Deterministic — fixed AircraftProfile configuration constants; no weights or learning.

**Description:** Fixed AircraftProfile specification provider for pitch fuzzy class centres (13×1). Deterministic because these constants define explainable fuzzy class centres/thresholds and are never trained.

**Failure modes and limits:** fixed constant; invalid profile values are rejected by profile validation; changing the value changes dependent fuzzy dimensions and must not be treated as a real-aircraft limit.

**Related:** [ManoeuvreParameterSpace](manoeuvre-parameter-space.md), [Component index](README.md).

## fuzzyBankCentresRad

**Diagram dimensionality marker:** `17×1`.

- **PARAMETERS:** AircraftProfile configuration (fixed class-centre tables + 1×1 thresholds)
- **OUTPUTS:** bank fuzzy class centres (17×1)
- **TRAINING:** Deterministic — fixed AircraftProfile configuration constants; no weights or learning.

**Description:** Fixed AircraftProfile specification provider for bank fuzzy class centres (17×1). Deterministic because these constants define explainable fuzzy class centres/thresholds and are never trained.

**Failure modes and limits:** fixed constant; invalid profile values are rejected by profile validation; changing the value changes dependent fuzzy dimensions and must not be treated as a real-aircraft limit.

**Related:** [ManoeuvreParameterSpace](manoeuvre-parameter-space.md), [Component index](README.md).

## fuzzyTurnCentresStdRate

**Diagram dimensionality marker:** `9×1`.

- **PARAMETERS:** AircraftProfile configuration (fixed class-centre tables + 1×1 thresholds)
- **OUTPUTS:** turn-coordinator fuzzy class centres (9×1)
- **TRAINING:** Deterministic — fixed AircraftProfile configuration constants; no weights or learning.

**Description:** Fixed AircraftProfile specification provider for turn-coordinator fuzzy class centres (9×1). Deterministic because these constants define explainable fuzzy class centres/thresholds and are never trained.

**Failure modes and limits:** fixed constant; invalid profile values are rejected by profile validation; changing the value changes dependent fuzzy dimensions and must not be treated as a real-aircraft limit.

**Related:** [ManoeuvreParameterSpace](manoeuvre-parameter-space.md), [Component index](README.md).

## fuzzyAltitudeCentresFt

**Diagram dimensionality marker:** `8×1`.

- **PARAMETERS:** AircraftProfile configuration (fixed class-centre tables + 1×1 thresholds)
- **OUTPUTS:** altitude fuzzy class centres (8×1)
- **TRAINING:** Deterministic — fixed AircraftProfile configuration constants; no weights or learning.

**Description:** Fixed AircraftProfile specification provider for altitude fuzzy class centres (8×1). Deterministic because these constants define explainable fuzzy class centres/thresholds and are never trained.

**Failure modes and limits:** fixed constant; invalid profile values are rejected by profile validation; changing the value changes dependent fuzzy dimensions and must not be treated as a real-aircraft limit.

**Related:** [ManoeuvreParameterSpace](manoeuvre-parameter-space.md), [Component index](README.md).

## fuzzyHeadingSectors

**Diagram dimensionality marker:** `1×1`.

- **PARAMETERS:** AircraftProfile configuration (fixed class-centre tables + 1×1 thresholds)
- **OUTPUTS:** number of cyclic heading sectors (1×1)
- **TRAINING:** Deterministic — fixed AircraftProfile configuration constants; no weights or learning.

**Description:** Fixed AircraftProfile specification provider for number of cyclic heading sectors (1×1). Deterministic because these constants define explainable fuzzy class centres/thresholds and are never trained.

**Failure modes and limits:** fixed constant; invalid profile values are rejected by profile validation; changing the value changes dependent fuzzy dimensions and must not be treated as a real-aircraft limit.

**Related:** [ManoeuvreParameterSpace](manoeuvre-parameter-space.md), [Component index](README.md).

## fuzzyControlSurfaceCentres

**Diagram dimensionality marker:** `11×1`.

- **PARAMETERS:** AircraftProfile configuration (fixed class-centre tables + 1×1 thresholds)
- **OUTPUTS:** control-surface fuzzy class centres (11×1)
- **TRAINING:** Deterministic — fixed AircraftProfile configuration constants; no weights or learning.

**Description:** Fixed AircraftProfile specification provider for control-surface fuzzy class centres (11×1). Deterministic because these constants define explainable fuzzy class centres/thresholds and are never trained.

**Failure modes and limits:** fixed constant; invalid profile values are rejected by profile validation; changing the value changes dependent fuzzy dimensions and must not be treated as a real-aircraft limit.

**Related:** [ManoeuvreParameterSpace](manoeuvre-parameter-space.md), [Component index](README.md).

## fuzzyThrottleCentres

**Diagram dimensionality marker:** `9×1`.

- **PARAMETERS:** AircraftProfile configuration (fixed class-centre tables + 1×1 thresholds)
- **OUTPUTS:** throttle fuzzy class centres (9×1)
- **TRAINING:** Deterministic — fixed AircraftProfile configuration constants; no weights or learning.

**Description:** Fixed AircraftProfile specification provider for throttle fuzzy class centres (9×1). Deterministic because these constants define explainable fuzzy class centres/thresholds and are never trained.

**Failure modes and limits:** fixed constant; invalid profile values are rejected by profile validation; changing the value changes dependent fuzzy dimensions and must not be treated as a real-aircraft limit.

**Related:** [ManoeuvreParameterSpace](manoeuvre-parameter-space.md), [Component index](README.md).

## sideslipCentresRad

**Diagram dimensionality marker:** `5×1`.

- **PARAMETERS:** AircraftProfile configuration (fixed class-centre tables + 1×1 thresholds)
- **OUTPUTS:** slip/skid fuzzy class centres (5×1)
- **TRAINING:** Deterministic — fixed AircraftProfile configuration constants; no weights or learning.

**Description:** Fixed AircraftProfile specification provider for slip/skid fuzzy class centres (5×1). Deterministic because these constants define explainable fuzzy class centres/thresholds and are never trained.

**Failure modes and limits:** fixed constant; invalid profile values are rejected by profile validation; changing the value changes dependent fuzzy dimensions and must not be treated as a real-aircraft limit.

**Related:** [ManoeuvreParameterSpace](manoeuvre-parameter-space.md), [Component index](README.md).

## fuzzyRateCentresRadS

**Diagram dimensionality marker:** `9×1`.

- **PARAMETERS:** AircraftProfile configuration (fixed class-centre tables + 1×1 thresholds)
- **OUTPUTS:** angular-rate context fuzzy class centres (9×1)
- **TRAINING:** Deterministic — fixed AircraftProfile configuration constants; no weights or learning.

**Description:** Fixed AircraftProfile specification provider for angular-rate context fuzzy class centres (9×1). Deterministic because these constants define explainable fuzzy class centres/thresholds and are never trained.

**Failure modes and limits:** fixed constant; invalid profile values are rejected by profile validation; changing the value changes dependent fuzzy dimensions and must not be treated as a real-aircraft limit.

**Related:** [ManoeuvreParameterSpace](manoeuvre-parameter-space.md), [Component index](README.md).

## fuzzyErrorCentresRad

**Diagram dimensionality marker:** `9×1`.

- **PARAMETERS:** AircraftProfile configuration (fixed class-centre tables + 1×1 thresholds)
- **OUTPUTS:** attitude/heading error fuzzy class centres (9×1)
- **TRAINING:** Deterministic — fixed AircraftProfile configuration constants; no weights or learning.

**Description:** Fixed AircraftProfile specification provider for attitude/heading error fuzzy class centres (9×1). Deterministic because these constants define explainable fuzzy class centres/thresholds and are never trained.

**Failure modes and limits:** fixed constant; invalid profile values are rejected by profile validation; changing the value changes dependent fuzzy dimensions and must not be treated as a real-aircraft limit.

**Related:** [ManoeuvreParameterSpace](manoeuvre-parameter-space.md), [Component index](README.md).

## fuzzySpeedErrorCentresMps

**Diagram dimensionality marker:** `9×1`.

- **PARAMETERS:** AircraftProfile configuration (fixed class-centre tables + 1×1 thresholds)
- **OUTPUTS:** speed-error fuzzy class centres (9×1)
- **TRAINING:** Deterministic — fixed AircraftProfile configuration constants; no weights or learning.

**Description:** Fixed AircraftProfile specification provider for speed-error fuzzy class centres (9×1). Deterministic because these constants define explainable fuzzy class centres/thresholds and are never trained.

**Failure modes and limits:** fixed constant; invalid profile values are rejected by profile validation; changing the value changes dependent fuzzy dimensions and must not be treated as a real-aircraft limit.

**Related:** [ManoeuvreParameterSpace](manoeuvre-parameter-space.md), [Component index](README.md).

## fuzzyVsErrorCentresMps

**Diagram dimensionality marker:** `9×1`.

- **PARAMETERS:** AircraftProfile configuration (fixed class-centre tables + 1×1 thresholds)
- **OUTPUTS:** vertical-speed-error fuzzy class centres (9×1)
- **TRAINING:** Deterministic — fixed AircraftProfile configuration constants; no weights or learning.

**Description:** Fixed AircraftProfile specification provider for vertical-speed-error fuzzy class centres (9×1). Deterministic because these constants define explainable fuzzy class centres/thresholds and are never trained.

**Failure modes and limits:** fixed constant; invalid profile values are rejected by profile validation; changing the value changes dependent fuzzy dimensions and must not be treated as a real-aircraft limit.

**Related:** [ManoeuvreParameterSpace](manoeuvre-parameter-space.md), [Component index](README.md).

## fuzzyIntegralCentres

**Diagram dimensionality marker:** `9×1`.

- **PARAMETERS:** AircraftProfile configuration (fixed class-centre tables + 1×1 thresholds)
- **OUTPUTS:** pitch-integral fuzzy class centres (9×1)
- **TRAINING:** Deterministic — fixed AircraftProfile configuration constants; no weights or learning.

**Description:** Fixed AircraftProfile specification provider for pitch-integral fuzzy class centres (9×1). Deterministic because these constants define explainable fuzzy class centres/thresholds and are never trained.

**Failure modes and limits:** fixed constant; invalid profile values are rejected by profile validation; changing the value changes dependent fuzzy dimensions and must not be treated as a real-aircraft limit.

**Related:** [ManoeuvreParameterSpace](manoeuvre-parameter-space.md), [Component index](README.md).

## interoceptiveIncipientThreshold

**Diagram dimensionality marker:** `1×1`.

- **PARAMETERS:** AircraftProfile configuration (fixed class-centre tables + 1×1 thresholds)
- **OUTPUTS:** incipient hazard threshold (1×1)
- **TRAINING:** Deterministic — fixed AircraftProfile configuration constants; no weights or learning.

**Description:** Fixed AircraftProfile specification provider for incipient hazard threshold (1×1). Deterministic because these constants define explainable fuzzy class centres/thresholds and are never trained.

**Failure modes and limits:** fixed constant; invalid profile values are rejected by profile validation; changing the value changes dependent fuzzy dimensions and must not be treated as a real-aircraft limit.

**Related:** [ManoeuvreParameterSpace](manoeuvre-parameter-space.md), [Component index](README.md).

## interoceptiveDevelopedThreshold

**Diagram dimensionality marker:** `1×1`.

- **PARAMETERS:** AircraftProfile configuration (fixed class-centre tables + 1×1 thresholds)
- **OUTPUTS:** developed hazard override threshold (1×1)
- **TRAINING:** Deterministic — fixed AircraftProfile configuration constants; no weights or learning.

**Description:** Fixed AircraftProfile specification provider for developed hazard override threshold (1×1). Deterministic because these constants define explainable fuzzy class centres/thresholds and are never trained.

**Failure modes and limits:** fixed constant; invalid profile values are rejected by profile validation; changing the value changes dependent fuzzy dimensions and must not be treated as a real-aircraft limit.

**Related:** [ManoeuvreParameterSpace](manoeuvre-parameter-space.md), [Component index](README.md).
