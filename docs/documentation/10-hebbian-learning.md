# Hebbian learning

> **Abstract:** Audit of Hebbian and anti-Hebbian learning paths in Skynerd: legacy TensorNetwork reinforcement, gradient-modulated PatternPolicy and the unified tensor network.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** Engineers, reviewers and researchers.
>
> **Related:** [Documentation index](README.md) · [Machine learning](08-machine-learning/README.md) · [ADR-008](../adr/ADR-008-hybrid-control-perception-pretraining.md)

## Purpose and scope

This chapter answers where Hebbian and anti-Hebbian learning is actually applied in the current code, when it runs, and how it relates to the unified tensor network. It avoids claiming Hebbian updates in paths that do not use them.

## Legacy TensorNetwork reinforcement

- `src/learning/servo-tensor.ts` defines the legacy eight-tensor `TensorNetwork` and `ServoPolicy.reinforce`. It keeps eligibility over the last 10 decisions with decay `0.7` (`ELIGIBILITY_DECISIONS = 10`, `ELIGIBILITY_DECAY = 0.7`) and credits fired traces across all eight legacy tensors.
- `src/learning/ai-pilot.ts` (`AiPilot`) wraps that network. `credit`/`settle` call `policy.reinforce(recent, reward, epoch)`: a good outcome strengthens what fired (Hebbian promote) and a bad outcome weakens it (anti-Hebbian cancel). `HEBBIAN_CREDIT = 0.5` scales in-flight instructor-match credit.
- `src/learning/school.ts` `ShadowFlight` contains a legacy branch: when no pattern brain is attached, `network.teach` computes the error wave and `policy.reinforce(recentTraces, 0.5 * (1 - 2 * error), epoch)` applies per-observation Hebbian credit.

## PatternPolicy gradient-modulated Hebbian

- `src/brain/learning/pattern-policy.ts` implements `PatternPolicy`, an element-gated linear bank trained with backprop plus a local gradient-modulated Hebbian term, as decided in ADR-008:

```text
descent = -g
weight_delta = learning_rate * descent * x
             + hebbian_rate * descent * x * y
```

where `g` is the output gradient, `x` pre-synaptic activity, `y` post-synaptic activity and `hebbian_rate` a configurable coefficient. Mistake-gated punishment adds anti-Hebbian depression on high-error samples. `PatternTrainConfig` and `PatternTrainMistakeConfig` expose these rates.
- This rule is used by legacy lesson regressor training and interoceptive training helpers (`src/brain/learning/interoceptive-training.ts` imports `PatternPolicy`); it is not a separate Stage B reward-modulated STDP implementation.

## Unified tensor network path

- `src/brain/learning/unified-network.ts` (`UnifiedTensorNetwork`) implements no Hebbian rule. Its online update is `learnExecutive` (one least-squares SGD step on executive banks). `learnFromInstructor` in `src/app/unified-brain.ts` calls `learnExecutive`.
- Pre-training `StudentSession` constructs `UnifiedManoeuvreBrain` and passes it to `ShadowFlight` as the pattern brain. In `ShadowFlight.step`, when `patternBrain !== null`, the code runs `patternBrain.predict` and `patternBrain.learnFromInstructor`; the legacy `TensorNetwork.teach` plus `policy.reinforce` branch is bypassed. Therefore the current pre-training pipeline does not apply Hebbian updates to unified network banks.
- `src/app/pretrain-worker.ts` retains legacy wording about error-wave and Hebbian credit in its header comment, but the active student path is the whole-model `UnifiedManoeuvreBrain` online SGD plus GA between generations.
- `src/learning/genetic-classroom.ts` is legacy and excluded from current changes; it is not the pre-training path.

## Where to change learning behaviour

- To alter unified online learning, update `learnExecutive` and `unifiedExecutiveTarget`.
- To alter GA evolution, update `weaveUnifiedSnapshots` and `mutateUnifiedSnapshot`.
- To alter legacy Hebbian research paths, update `servo-tensor.ts` / `ai-pilot.ts` or `pattern-policy.ts` and their tests, without assuming they affect `UnifiedTensorNetwork`.

## References

- [ADR-006 eligibility semantics](../adr/ADR-006-eligibility-semantics.md)
- [ADR-008 hybrid control/perception pretraining](../adr/ADR-008-hybrid-control-perception-pretraining.md)
- [Mixed backprop Hebbian learning task](../tasks/mixed-backprop-hebbian-learning.md)
- [Hebbian flight control research design](../HEBBIAN_FLIGHT_CONTROL_AGENT_PLAN.md)
- [Deltifying tensor architecture paper](../papers/deltifying-tensor-architecture.md)

## Related pages

- [Machine learning](08-machine-learning/README.md)
- [Genetic algorithm](09-genetic-algorithm.md)
- [AI overview](04-artificial-intelligence.md)
