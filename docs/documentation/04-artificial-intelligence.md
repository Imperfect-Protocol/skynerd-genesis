# Artificial intelligence

> **Abstract:** Overview of the Skynerd learning architecture: perception to tensors, intuition, skills and executive control, plus online and offline learning roles.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and researchers.
>
> **Related:** [Documentation index](README.md) · [Brain architecture](06-skynerd-brain-architecture.md) · [Machine learning](08-machine-learning/README.md)

## Purpose and scope

This chapter gives the conceptual overview of the Skynerd brain. Exact node fields, dimensions and code references live in [Chapter 7](07-tensors-and-fuzzy-components/README.md); training details live in [Chapter 8](08-machine-learning/README.md).

## Perception to control pipeline

```mermaid
flowchart LR
  R[Raw SensorFrame readings] --> FI[Fuzzy inertial encoder]
  R --> FN[Fuzzy navigation encoder]
  R --> FC[Fuzzy controls encoder]
  R --> FINT[Fuzzy interoceptive encoder]
  FI --> IT[InertialTensor 63x1]
  FN --> NT[NavigationTensor 32x1]
  FC --> CT[ControlsTensor 42x1]
  FINT --> INT[InteroceptiveTensor 5x1]
  IT --> FB[FuzzyFeatureBuilder 480x1]
  NT --> FB
  CT --> FB
  INT --> FB
  NT --> PE[PlanExecutor]
  FB --> TT[TemporalTensor]
  PE --> MT[ManoeuvreTensor 21x67]
  FB --> ITU[IntuitionTensor 21x372]
  MT --> ITU
  ITU --> SK[SkillsTensor 21x21]
  TT --> EX[ExecutiveTensor 546x1 -> 4x1]
  MT --> EX
  SK --> EX
  EX --> L[Lever demands]
```

Caption: perception and control data flow through the unified tensor network. Dimensions follow the audited notation in [Chapter 5](05-tensors-vs-fuzzy-logic.md).

1. **Perception tensors:** deterministic fuzzy relays encode inertial readings, navigation, controls and learned interoceptive classes.
2. **TemporalTensor:** `FuzzyFeatureBuilder` assembles current classes, temporal deltas, goal deltas and context into a `480×1` vector.
3. **ManoeuvreTensor:** deterministic `PlanExecutor` emits a `21×67` table with a one-hot manoeuvre selector and `66×1` fuzzy parameter classes.
4. **IntuitionTensor:** a per-manoeuvre `21×372` weight bank plus `21×1` biases produces a `1×1` urgency scalar; deterministic hazard gate and emergency latch sit alongside it.
5. **SkillsTensor:** per-manoeuvre/phase lookup provides normal element weights, expected anomaly and emergency weights.
6. **ExecutiveTensor:** maps the `546×1` Temporal plus Manoeuvre input to `4×1` normalized lever demands; gentle guard and impulse servo enforce fixed limits.

### Checkpoint size

The canonical `weights/unified-tensor-network.csv` checkpoint contains **214,932 trainable scalar parameters** — **214,538 weights + 394 biases** — across the Interoceptive, Manoeuvre, Skills, Intuition and Executive banks. The ExecutiveTensor is the bulk of the model: 200,928 weights + 368 biases in 92 active sparse manoeuvre/element banks (out of 441 possible slots). See [Machine learning: checkpoint parameter count](08-machine-learning/README.md#checkpoint-parameter-count) for the full breakdown.

## Online versus offline learning

- **Online SGD:** `UnifiedManoeuvreBrain.learnFromInstructor` calls `UnifiedTensorNetwork.learnExecutive`, updating sparse executive banks from instructor targets with default learning rate `0.02`.
- **GA between generations:** whole-model crossover and mutation evolve interoceptive, intuition, skills, manoeuvre and executive banks; `PRETRAIN_ELITES = 2` survive.
- **Deterministic blocks:** fuzzy encoders, feature builder, plan executor, safety gates and table lookups have no trainable weights.
- **Legacy Hebbian paths:** separate legacy tensor/pattern paths exist; see [Chapter 10](10-hebbian-learning.md) for the audit.

## Roles: PIC and Second Seat

`src/app/seating.ts` implements the selection law:

- **PIC** is the sole controller selector: `Player`, `Instructor`, `AI` or `Student 1..4`. PIC determines the control mode (`player`, `instructor` or `ai`); no `both-*` mode is produced.
- **Second Seat** options are `None`, `Instructor`, `Player`, `AI` and `Student 1..4`.
  - `None`: no orange trace and no learning.
  - `Instructor`: deterministic instructor hand plotted as comparison.
  - `Player`: bounded keyboard corrections overlaid on PIC's base levers (trim/flaps/brakes included); never learns and never double-applies when PIC is also Player. Corrections and all Student whole-model snapshots download together as one multi-run CSV (`skynerd-corrections-<timestamp>.csv`): run metadata and fixed row columns flattened across runs, with `studentSnapshots`, `aiSnapshot` and `pretraining` JSON columns on the first data row.
  - `AI`: pristine instance zero proposals for comparison only; never learns.
  - `Student i`: learns continuously from PIC's actual lever commands and persists in `students[i - 1]` without taking the levers.
- **PIC = AI** always flies pristine instance zero. **PIC = Student i** flies student copy `i`.

## AI-pristine and student copies

`getAiBaselineSnapshot()` returns a fresh deep clone of the loaded CSV model. Instance zero (`AI`) remains bit-equal to the CSV baseline after pre-training, GA and live flights. Students are independent deep copies; `cloneUnifiedSnapshot` copies every bank so mutation cannot alias another instance.

## AI and tensor loop bounds

The AI/tensor paths use explicit bounded loops so malformed plans, cascades, learning retries or headless exams cannot spin forever. The constants are defined in `src/core/loop-limits.ts`: `MAX_TENSOR_PUMP_STEPS` (tensor cascade sweep), `MAX_PLAN_EXECUTOR_STEPS` (mission plan legs), `MAX_HEADLESS_FLIGHT_TICKS`, `MAX_SESSION_FLIGHTS` and `MAX_SESSION_FLIGHT_TICKS` (headless school/exam flights), `MAX_GENETIC_CHUNK_STEPS` and `MAX_GENETIC_PARENT_RETRIES` (genetic classroom), plus the shared RNG/GPU and pretraining limits. See [Loop bounds and safety limits](02-flight-physics-of-skynerd.md#loop-bounds-and-safety-limits) for every constant's value, loop site and rationale.

## Implementation mapping

- `src/app/unified-brain.ts` (`UnifiedManoeuvreBrain`, `makeUnifiedBrainFromSnapshot`).
- `src/brain/learning/unified-network.ts` (`UnifiedTensorNetwork`, `FuzzyFeatureBuilder`, snapshot banks).
- `src/app/seating.ts` (`resolveSeating`, `resolveSecondSeat`).
- `src/app/school-show.ts`, `src/app/waves-show.ts` (canonical five instances and Drone Attack copies).

## Limitations and risks

- Learned policies are synthetic-model research artefacts, not certified control laws.
- Safety guards and servo limits intentionally bound learned outputs.
- The unified network currently updates only executive weights online; other banks evolve only through GA.

## Related pages

- [Tensors vs fuzzy logic](05-tensors-vs-fuzzy-logic.md)
- [Brain architecture](06-skynerd-brain-architecture.md)
- [Genetic algorithm](09-genetic-algorithm.md)
- [Hebbian learning](10-hebbian-learning.md)
