# Machine learning in Skynerd

> **Abstract:** Overview of the pretraining pipeline, checkpoint format, reproducibility rules, and per-tensor learning pages.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and researchers working on Skynerd learning.
>
> **Related:** [Documentation index](../README.md) · [AI overview](../04-artificial-intelligence.md) · [Genetic algorithm](../09-genetic-algorithm.md) · [Hebbian learning](../10-hebbian-learning.md)

## Pipeline overview

The unified brain is a whole-model `UnifiedNetworkSnapshot` loaded from `weights/unified-tensor-network.csv`. `PretrainOrchestrator` owns a pool of `PRETRAIN_STUDENTS = 4` students plus the pristine `AI` instance (total `N + 1 = 5`). Each generation has every student fly the whole curriculum in `StudentSession` with a fixed per-lesson sample target (`PRETRAIN_LESSON_SAMPLES = 60,000` default). Early flight termination restarts the same lesson; the student advances only after completing the fixed sample target. A generation barrier ensures all students finish before GA breeding.

## Checkpoint and model shape

The CSV checkpoint stores metadata and banks for 21 manoeuvres and 21 elements: `interoceptiveWeights` (5×596), `interoceptiveBiases` (5×1), `manoeuvreWeights` (21×21), `skillsElements` (88 phase rows × 21 elements), `skillsExpectedAnomaly` (88 phase rows), `skillsEmergency` (21×21), `intuitionWeights` (21×372), `intuitionBiases` (21×1), and sparse `executiveWeights`/`executiveBiases` (`4×546` and `4×1` per present manoeuvre/element). `parseUnifiedNetworkCsv` validates non-finite values and bounds. The file itself is canonical and is not modified by training in this repository; copies are fine-tuned in memory.

### Checkpoint parameter count

The canonical `weights/unified-tensor-network.csv` checkpoint (about 7.7 MB) contains **214,932 trainable scalar parameters**: **214,538 weights + 394 biases**.

| Bank | Stored shape | Weights | Biases |
| --- | --- | ---: | ---: |
| `interoceptiveWeights` / `interoceptiveBiases` | 5×596 / 5×1 | 2,980 | 5 |
| `manoeuvreWeights` | 21×21 | 441 | 0 |
| `skillsElements` | 88 phase rows × 21 elements | 1,848 | 0 |
| `skillsExpectedAnomaly` | 88 phase rows | 88 | 0 |
| `skillsEmergency` | 21×21 | 441 | 0 |
| `intuitionWeights` / `intuitionBiases` | 21×372 / 21×1 | 7,812 | 21 |
| `executiveWeights` / `executiveBiases` | 92 active banks × 4×546 / 92×4 | 200,928 | 368 |
| **Total** | | **214,538** | **394** |

The ExecutiveTensor dominates the checkpoint: 92 of the 441 possible manoeuvre/element banks are present (`92×4×546 = 200,928` weights, `92×4 = 368` biases); the other 349 slots are empty. The four Student runtime models are deep copies of this checkpoint, not additional checkpoint parameters — the live classroom holds five instances (AI + Student 1..4), each with 214,932 scalar parameters. `weights/instructor-phase-ticks.json` is demonstration phase metadata, not a learned weight file.

## Online versus offline updates

- Online SGD in live/pre-training flight updates `executiveWeights` and `executiveBiases` through `UnifiedTensorNetwork.learnExecutive` via `UnifiedManoeuvreBrain.learnFromInstructor`.
- GA between generations evolves all learned banks through `weaveUnifiedSnapshots` and `mutateUnifiedSnapshot`; elites survive unchanged.
- Deterministic relays and feature builders have no weights.
- Fixed safety logic (hazard gate, emergency latch, gentle guard, servo limits) is not trained.

## Per-tensor learning pages

- [ExecutiveTensor](executive-tensor.md) — Online SGD plus GA executive controller
- [InteroceptiveTensor](interoceptive-tensor.md) — GA-evolved interoceptive classifier
- [IntuitionTensor](intuition-tensor.md) — GA-evolved urgency bank with deterministic safety gate
- [SkillsTensor](skills-tensor.md) — GA-evolved skill weight tables with deterministic lookup
- [ManoeuvreTensor](manoeuvre-tensor.md) — GA-evolved manoeuvre bank with deterministic plan table
- [InertialTensor](inertial-tensor.md) — Deterministic inertial fuzzy relay
- [NavigationTensor](navigation-tensor.md) — Deterministic navigation fuzzy relay
- [ControlsTensor](controls-tensor.md) — Deterministic controls fuzzy relay
- [TemporalTensor](temporal-tensor.md) — Deterministic derived feature vector

## Reproducibility and AI-pristine rules

- Seeds: `RNG0_STATE`, `RNG0_INC`; per-student `NumpyPcg64` streams persist across generations.
- Instance zero (`AI`) is loaded once and remains bit-equal to the CSV baseline across pre-training, GA and live flights. `Second Seat = AI` is comparison-only and never learns.
- Student copies are independent deep clones; mutating one never aliases another or the CSV cache.
- `Second Seat = Student i` learns from the PIC's actual lever commands and persists in student instance `i` without taking the controls.

## Related pages

- [AI overview](../04-artificial-intelligence.md)
- [Genetic algorithm](../09-genetic-algorithm.md)
- [Hebbian learning](../10-hebbian-learning.md)
- [Tensors and fuzzy components](../07-tensors-and-fuzzy-components/README.md)
