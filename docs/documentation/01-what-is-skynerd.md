# What is Skynerd

> **Abstract:** Mission, product context and scope of Skynerd Genesis as a browser-native deterministic flight-school simulator and tensor-network research platform.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** New users, engineers and reviewers.
>
> **Related:** [Documentation index](README.md) · [Flight physics](02-flight-physics-of-skynerd.md)

## Purpose and scope

Skynerd Genesis is a browser-native TypeScript and WebGPU flight-school simulator with a deterministic aircraft model, a tensor-network learning architecture and a peer-to-peer inspired multi-brain classroom. It demonstrates how perception tensors, fuzzy logic, learned weight banks and genetic selection can fly a simulated aircraft and be inspected live.

## What Skynerd is

- **A flight-school simulator:** scripted lessons cover takeoff, level cruise, climbs, descents, turns, steep turns, stalls, spins and a Free Flight mission. The aircraft is simulated at 100 Hz with deterministic seeded randomness.
- **A brain research platform:** the unified tensor network maps fuzzy instrument perception through `InertialTensor`, `NavigationTensor`, `InteroceptiveTensor` and `ControlsTensor` into `TemporalTensor`, `ManoeuvreTensor`, `IntuitionTensor`, `SkillsTensor` and `ExecutiveTensor`.
- **A multi-brain classroom:** `N = 4` student copies plus one pristine `AI` instance are pre-trained in the boot dialog; `PIC` and `Second Seat` select who flies and who learns; Drone Attack and Free Flight provide live scenarios.
- **An inspectable architecture:** the pre-training 3D diagram shows every node, its dimensions, T10 taxonomy fields, training status and a documentation link.

## What Skynerd is not

- It is not a certified flight-training device or a real-aircraft autopilot. The default `battle-c172-synthetic-v1` model is a synthetic battle-C172 approximation, not a manufacturer POH.
- It is not a cloud service or remote-simulator backend; the runtime is frontend-only and deterministic in-browser with headless Node tests.
- It is not a claim that Hebbian learning drives the unified tensor network; see [Chapter 10](10-hebbian-learning.md) for the exact code audit.

## Product map

- `src/app/` — UI integration, boot diagram, pre-training orchestration, seating, scenarios and documentation links.
- `src/brain/` — profile configuration, fuzzy encoders, tensor layout, unified network, plan executor, safety guards and GPU/CPU engine.
- `src/physics/` — lifting-surface aerodynamics, rigid-body/distributed-points dynamics, actuators, flaps, wheel brakes and gusts.
- `src/learning/` — flight-school lessons, instruments, instructor, legacy tensor/pattern paths, missions and drones.
- `weights/unified-tensor-network.csv` — canonical whole-model checkpoint loaded by `src/app/weights-store.ts`; it contains **214,932 trainable scalar parameters** (214,538 weights + 394 biases), dominated by the sparse ExecutiveTensor banks.

## Audience and reading path

New readers should continue to [Chapter 2](02-flight-physics-of-skynerd.md) and then [Chapter 11](11-summary.md). Engineers should read [Chapter 5](05-tensors-vs-fuzzy-logic.md) and [Chapter 6](06-skynerd-brain-architecture.md) before component pages.

## Related pages

- [Documentation index](README.md)
- [Flight physics](02-flight-physics-of-skynerd.md)
- [Artificial intelligence](04-artificial-intelligence.md)
- [Summary](11-summary.md)
