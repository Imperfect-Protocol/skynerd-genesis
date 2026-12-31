# Glossary and notation

> **Abstract:** Definitions for terms, symbols, units and dimension notation used across Skynerd documentation.
>
> **Status:** Stable · **Version:** 1.0 · **Last reviewed:** 2026-12-26
>
> **Audience:** All readers.
>
> **Related:** [Documentation index](README.md) · [Tensors vs fuzzy logic](05-tensors-vs-fuzzy-logic.md)

## Core terms

- **AI instance (instance 0):** the pristine whole-model `UnifiedNetworkSnapshot` loaded from `weights/unified-tensor-network.csv`. It never learns in pre-training, GA or live flight.
- **AircraftProfile:** fixed synthetic-model configuration in `src/brain/config/profile.ts`; default version `battle-c172-synthetic-v1`. It supplies fuzzy class centres, sector counts and thresholds.
- **battle-C172:** the synthetic Cessna-172-like simulator model used for experiments. It is not a real-aircraft POH or certified flight model.
- **Fuzzy encoder:** deterministic membership map from physical readings to sparse class vectors using `reluFuzzy` or `reluFuzzyCyclic`.
- **Fuzzy logic here:** piecewise-linear ReLU membership between class centres, producing interpretable class activations and deltas.
- **Tensor here:** a named numeric vector, matrix or weight bank with explicit audited dimensions; it may be a deterministic relay, a derived feature vector or a learned weight bank.
- **Relay vector:** a deterministic stored class vector with no literal tensor input; displayed with stored shape only, for example `32×1`.
- **Weight bank:** a learned matrix or tensor of parameters, such as `21×372` intuition weights.
- **PIC:** Pilot In Command; the sole controller selector (`Player`, `Instructor`, `AI` or `Student 1..4`).
- **Second Seat:** comparison, correction or learning seat (`None`, `Instructor`, `Player`, `AI` or `Student 1..4`). It never replaces PIC as base controller. `Player` overlays bounded keyboard corrections on PIC's levers and records them; it updates no weights.
- **Student i:** independent deep copy of the AI baseline stored in student pool index `i`; the only seat that learns in live flight when selected as Second Seat.
- **GA:** genetic algorithm; whole-model crossover (`weaveUnifiedSnapshots`) and mutation (`mutateUnifiedSnapshot`) between generations.
- **Elite:** survivor student kept unchanged across a GA generation; `PRETRAIN_ELITES = 2`.
- **Generation barrier:** rule that no GA breeding starts until every student finishes the whole curriculum for the current generation.
- **ShadowFlight:** headless lesson flight used by pre-training students with an instructor twin beside them.
- **UnifiedManoeuvreBrain:** live brain adapter around `UnifiedTensorNetwork` used by PIC/Second Seat and pre-training students.

## Symbols and units

| Symbol | Meaning | Unit |
| --- | --- | --- |
| `x, y, z` | World axes; `x` east along runway, `y` north/left, `z` up. | m |
| `p, q, r` | Body roll, pitch and yaw rates in right-handed FLU. | rad/s |
| `α` (alpha) | Angle of attack relative to local airflow and chord. | rad or degrees |
| `β` (beta) | Sideslip angle. | rad or degrees |
| `V` | Airspeed or air-relative speed. | m/s |
| `ρ` | Air density at sea level default `1.225`. | kg/m³ |
| `g` | Gravity default `-9.81` along `z`. | m/s² |
| `δ` | Control-surface deflection. | rad |
| `Δt` | Simulation tick step; 100 Hz physics tick uses `0.01 s`. | s |
| `u_t` | Lever position vector `[aileron, elevator, rudder, throttle]`. | normalized |
| `f_t` | Force demand vector integrated by `ImpulseServo`. | normalized |
| `η` | Learning rate (for example default `0.02` for executive SGD). | dimensionless |
| `21×372` | Tensor shape notation: rows × columns. | dimensionless |

## Dimension and taxonomy notation

- `×` separates axes; `->` separates a genuine input shape from an output shape.
- Rank-1 vectors keep `×1`: `63×1`, `32×1`, `5×1`.
- Relays and stored tables without a literal vector input show only their stored shape: `32×1`, `21×67`, `21×21`.
- Genuine mappings show both: `596×1 -> 5×1`, `372×1 -> 1×1` per active intuition row, `546×1 -> 4×1`.
- T10 field order: `READINGS`, `PARAMETERS`, `INPUTS`, `STORES`, `OUTPUTS`, `PASS-THROUGH`, `TRAINING`.
- Every listed reading, parameter, input, store, output and pass-through item carries dimensions.
- `TRAINING` states deterministic, GA-evolved, online SGD or mixed status and explains fixed safety guards.

## Abbreviations

- **ASI:** airspeed indicator.
- **VSI:** vertical speed indicator.
- **AoA:** angle of attack.
- **FLU:** forward-left-up body frame.
- **SGD:** stochastic gradient descent.
- **CSV:** comma-separated values checkpoint format.
- **POH:** pilot operating handbook.
