# TemporalTensor, Feature Provenance, and Trained Weights

**SKYNERD Genesis — implementation reference**

This note documents where the `TemporalTensor` values come from, who
produces each block, and where the trained weights live.

---

## 1. Tensor feature ownership

The unified network uses nine displayed tensors:

- Perception inputs: `InertialTensor`, `NavigationTensor`,
  `InteroceptiveTensor`, `ControlsTensor`
- Derived temporal features: `TemporalTensor`
- Executive layers: `ManoeuvreTensor`, `IntuitionTensor`, `SkillsTensor`,
  `ExecutiveTensor`

### 1.1 Deterministic fuzzy encoders

The perception tensor encoders are deterministic fuzzy classifiers in
`src/brain/tensors/fuzzy.ts`:

- `FuzzyInertialTensor.encode(frame)`
- `FuzzyNavigationTensor.encode(frame)`
- `FuzzyInteroceptiveTensor.encode(frame)`
- `FuzzyControlsTensor.encode(frame)`

They convert `SensorFrame` readings into ReLU fuzzy class vectors using
the class centres configured on `AircraftProfile`
(`src/brain/config/profile.ts`).

`InteroceptiveTensor` additionally uses learned weights (see section 4);
its output is five classes: `CLIMB`, `DESCEND`, `STALL`, `SPINLEFT`,
`SPINRIGHT`.

### 1.2 `TemporalTensor` has no weights

`TemporalTensor` is **not** a stored weight tensor and does not have its
own CSV section. It is the derived feature vector produced every tick by
`FuzzyFeatureBuilder.encode(frame, pattern)` in
`src/brain/learning/unified-network.ts`.

`FuzzyFeatureBuilder` is stateful only for the previous-frame comparison;
`reset()` clears that state.

---

## 2. TemporalTensor: 142×1 -> 480×1

The default `AircraftProfile` gives the following class counts:

| Profile spec | Default centres / classes | Count |
|---|---|---:|
| `fuzzySpeedCentresMps` | `[18, 22, 26, 30, 34, 38, 42, 46, 50, 58, 66]` | 11 |
| `fuzzyVerticalSpeedCentresMps` | `[minVsi, -8, -6, -4, -2, -1, 0, 1, 2, 4, 6, 8, maxVsi]` | 13 |
| `fuzzyPitchCentresRad` | 13 centres from `-1.5` to `+1.5` rad | 13 |
| `fuzzyBankCentresRad` | 17 centres from `-π` to `+π` | 17 |
| `fuzzyTurnCentresStdRate` | `[-3, -2.25, -1.5, -0.75, 0, 0.75, 1.5, 2.25, 3]` | 9 |
| `fuzzyAltitudeCentresFt` | `[0, 500, 1000, 2000, 3000, 4000, 5000, 6000]` | 8 |
| `fuzzyHeadingSectors` | 24 cyclic sectors | 24 |
| `fuzzyControlSurfaceCentres` | 11 centres from `-0.35` to `+0.35` | 11 × 3 = 33 |
| `fuzzyThrottleCentres` | 9 centres from `0` to `1` | 9 |

Therefore:

- `InertialTensor` = 11 + 13 + 13 + 17 + 9 = **63**
- `NavigationTensor` = 8 + 24 = **32**
- `InteroceptiveTensor` = **5**
- `ControlsTensor` = 33 + 9 = **42**
- Current perception block = 63 + 32 + 5 + 42 = **142**

`TemporalTensor` output is the concatenation of four blocks:

| Block | Producer | Size |
|---|---|---:|
| Current classes | `FuzzyInertialTensor`, `FuzzyNavigationTensor`, `FuzzyInteroceptiveTensor`, `FuzzyControlsTensor` | **142** |
| Temporal delta | `current − previousFrameCurrent`; first frame uses zero as previous | **142** |
| Goal delta | target fuzzy classes minus current classes from `ElementPattern` | **87** |
| Context | fuzzy classes of rates/errors/integral/latches from `ElementPattern` | **109** |

Total: **142 + 142 + 87 + 109 = 480**.

### 2.1 Goal delta (87)

`FuzzyFeatureBuilder.encode(frame, pattern)` computes target classes for:

- speed: 11
- vertical speed: 13
- heading: 24
- pitch: 13
- bank: 17
- throttle: 9

Total: **87**.

Targets come from `ElementPattern` (`speedError`, `vsError`,
`headingError`, `pitchError`, `bankError`, `throttleBase`) or the current
reading when no target exists.

### 2.2 Context (109)

`ElementPattern` is produced by
`cursor.current.pattern(readings, cursor)` in
`src/learning/school.ts`, where `readings` come from
`PhaseCursor.readings(body)`.

Context contains fuzzy classes of:

- `rateP`, `rateQ`, `rateR`: 9 × 3 = 27
- `bankError`, `pitchError`, `headingError`, `turnRemaining`, `turned`,
  `alpha − pitch`: 9 × 6 = 54
- `speedError`: 9
- `vsError`: 9
- `pitchIntegral`: 9
- `captureDone` latch: 1

Total: **27 + 54 + 9 + 9 + 9 + 1 = 109**.

### 2.3 Callers

`FuzzyFeatureBuilder.encode()` is called by:

- `UnifiedManoeuvreBrain.predict()` and `learnFromInstructor()` in
  `src/app/unified-brain.ts`
- `AstraMonitor.sampleSeries()` and `update()` in
  `src/app/astra-monitor.ts`
- `tools/unified-network-record.mjs` for offline training

`UnifiedTensorNetwork.intuitionFeatures()` and `executiveInput()` consume
the 480-length `TemporalTensor` vector.

---

## 3. Other tensor dimensions

With `manoeuvreParameterWidth = 66` (24 heading/waypoint classes + 17
bank + 11 speed + 9 throttle + 5 expected interoceptive classes):

- `ManoeuvreTensor`: 21 manoeuvres × (1 selector + 66 parameter classes)
  = **21×67**
- `IntuitionTensor` input:
  - perception current + deltas: 284
  - skills element weights: 21
  - expected anomaly scalar: 1
  - manoeuvre parameters: 66
  - total **372×1**
- `ExecutiveTensor` input: Temporal 480 + manoeuvre parameters 66 =
  **546×1**, output **4×1** (X, Y, R, T)

---

## 4. Trained weights and checkpoint layout

All unified-network weights live in one checkpoint:

**`weights/unified-tensor-network.csv`**

`src/app/weights-store.ts` loads it into a `UnifiedNetworkSnapshot`.
`src/brain/learning/unified-network.ts` implements CSV
serialization/parsing.

| CSV section | Contents | How produced |
|---|---|---|
| `interoceptive_weight` / `interoceptive_bias` | `InteroceptiveTensor`: 5 × 596 | Trained least-squares in `src/brain/learning/interoceptive-training.ts` |
| `intuition_weight` / `intuition_bias` | `IntuitionTensor`: 21 × 372 | Fitted by `tools/unified-network-record.mjs` |
| `executive_weight` / `executive_bias` | `ExecutiveTensor`: per manoeuvre/element bank, 4 × 546 | Fitted offline by `tools/unified-network-record.mjs`; online updates via `UnifiedTensorNetwork.learnExecutive()` |
| `skills_element`, `skills_anomaly`, `skills_emergency` | Skills lookup per manoeuvre/phase/element | Derived from curriculum and emergency mapping |
| `manoeuvre` | One-hot selector matrix (21×21) | Constructed |

### 4.1 Training and online learning

- `tools/unified-network-record.mjs` collects instructor demonstrations,
  fits Executive banks with `PatternPolicy.fitLeastSquares`, fits
  Intuition, calibrates the urgency bias, and writes the CSV.
- `UnifiedBootPretrainer` runs practice lessons in the pretraining page.
  Its `learnFromInstructor()` calls update Executive weights online via
  `UnifiedTensorNetwork.learnExecutive()` (SGD).
- `FlightSchoolShow` / `SoloFlight` use `UnifiedManoeuvreBrain` in live
  flight; Pair modes also call `learnFromInstructor()` to update the
  loaded snapshot's Executive banks.
- `InteroceptiveTensor` weights are trained by
  `trainInteroceptiveWeights(profile)` and written either by the offline
  recorder or `tools/weights-tool.mjs interoceptive`.

### 4.2 What is not trained

- `InertialTensor`, `NavigationTensor`, `ControlsTensor`: deterministic
  fuzzy encoders.
- `TemporalTensor`: deterministic feature construction.
- `ManoeuvreTensor`: deterministic plan/parameter encoding (weights are
  not learned; the one-hot selector matrix is stored for checkpoint
  structure).
- `SkillsTensor` lookup tables: derived from curriculum phase sequences
  and emergency element mapping.

---

## 5. Pretraining architecture graph

The full-screen pretraining page displays the complete architecture as
layered cubes on the Y=0 plane:

1. Spec providers (one cube per `AircraftProfile` fuzzy centre array /
   threshold / parameter space)
2. Fuzzy logic encoders (`Fuzzy*Tensor.encode()`)
3. Perception tensors + `PlanExecutor`
4. `FuzzyFeatureBuilder` providers (`encode()`, `current`,
   `temporalDelta`, `goalDelta`, `context`, `intuitionBase()`)
5. `TemporalTensor` + `ManoeuvreTensor`
6. `IntuitionTensor` + `SkillsTensor`
7. `ExecutiveTensor`

Tensor cube labels use the shape notation
`all-input-dims->all-output-dims`; component cubes are labelled by their
provider name. The camera looks at the perspective-adjusted centre of the
whole layered graph. Mouse controls: wheel zooms, drag pans, Ctrl+drag
orbits, and double-click resets the view.
