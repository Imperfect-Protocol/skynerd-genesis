# Unified Tensor Architecture for SKYNERD Genesis

**White Paper — SKYNERD Genesis**  
**Date:** 21 December 2026

## Abstract

This paper specifies the unified tensor architecture implemented in
`skynerd_genesis`. The architecture replaces separate per-lesson or
rule-coded classifiers with one shared tensor machine:

$$
\text{SensorFrame}
\longrightarrow
\{\text{Inertial},\text{Navigation},\text{Interoceptive},\text{Controls}\}
\longrightarrow
\text{Temporal}
\longrightarrow
\text{Manoeuvre}
\longrightarrow
\text{Intuition}
\longrightarrow
\text{Skills}
\longrightarrow
\text{Executive}.
$$

All nine tensors use ReLU fuzzy class encodings. The InteroceptiveTensor is a
learned five-class tensor whose inputs are the fuzzy classes of airspeed
(ASI), vertical speed (VSI), bank, and both axes of the turn coordinator:
turn rate (`turn_coordinator`) and slip/skid ball (`sideslip`). Its
outputs are `CLIMB`, `DESCEND`, `STALL`, `SPINLEFT`, and `SPINRIGHT`.
No stall, climb, descend, or spin rule is coded into the runtime inference
path; the rules exist only as teacher supervision for training the stored
weights.

The same learning machine is used in three contexts:

- **OFFLINE:** the student studies the instructor demonstrations at the
  whiteboard and trains on the simulator at home
  (`tools/unified-network-record.mjs`).
- **PRETRAIN:** the student practices lessons with the instructor in the
  boot dialog (`UnifiedBootPretrainer`).
- **INFLIGHT:** the student polishes skills in the classroom, including
  `Pair: Instructor` and `Pair: AI` modes (`UnifiedManoeuvreBrain`).

The three contexts share the same fuzzy input encoding, the same learned
InteroceptiveTensor weights, the same TemporalTensor feature construction,
the same deterministic plan/manoeuvre/skills/executive/intuition structure,
the same executive target normalisation, and the same instructor
supervision rules.

---

## 1. Motivation

A flight student should not have one brain for the classroom, another for
the boot dialog, and a third for in-flight practice. The problem is the
same — map sensed flight state and instructor intention to control
demands — so the learning machine should also be the same.

Earlier implementations used separate deterministic or legacy paths:

- fuzzy input tensors computed by hand-written formulas;
- legacy boot MLPs and pattern policies;
- an in-flight `ServoPolicy` with its own hard-coded energy classes.

That produced three different definitions of "what the aircraft is doing".
The unified architecture makes the nine tensors the single vocabulary and
makes their weights the single learned memory.

---

## 2. Fuzzy ReLU Class Algebra

### 2.1 ReLU fuzzy classification

For a scalar reading $x$ and ordered class centres
$c_0 < c_1 < \dots < c_{m-1}$, the fuzzy class vector is

$$
\phi_j(x)=
\begin{cases}
1, & x \le c_0,\ j=0,\\
1, & x \ge c_{m-1},\ j=m-1,\\
\max(0,1-t), & c_j \le x \le c_{j+1},\ j=\text{lower},\\
\max(0,t), & c_j \le x \le c_{j+1},\ j=\text{upper},\\
0, & \text{otherwise},
\end{cases}
\qquad
t=\frac{x-c_j}{c_{j+1}-c_j}.
$$

For heading, the same construction is cyclic over the configured number
of sectors:

$$
\phi_j^{\circlearrowleft}(\theta)=\operatorname{ReLUFuzzyCyclic}
(\theta, N_{\text{heading}}).
$$

Every fuzzy channel is therefore sparse (at most two adjacent classes
active), non-negative, and sums to one for a valid reading. Missing or
invalid sensor readings produce the zero vector rather than a fabricated
class.

### 2.2 Fuzzy tensors

A tensor is a named collection of fuzzy channels plus an ordered vector
consumed by the network:

$$
T=\left(\{\,T_a\,\}_{a\in\mathcal{A}(T)},\;
\operatorname{vec}(T)\right).
$$

The nine tensors in this paper are the complete public vocabulary shown
in the boot dialog and the live AI State table.

---

## 3. The Nine Unified Tensors

### 3.1 Input tensors

#### InertialTensor

Inputs are measured flight-instrument channels:

$$
x_{\text{flight}} =
(\text{airspeed},\text{vertical\_speed},\text{heading},
\text{pitch},\text{bank},\text{turn\_coordinator}).
$$

Outputs are the ReLU fuzzy class channels

$$
\begin{aligned}
&\text{ASI},\ \text{VSI},\ \text{HEAD},\ \text{PITCH},\ \text{BANK},\
\text{TURNCOORDINATOR}.
\end{aligned}
$$

The turn-coordinator rate axis is scaled by three standard-rate units
before classification, matching the simulator's normalised rate.

#### NavigationTensor

Inputs are altitude and heading:

$$
x_{\text{location}}=(\text{altitude},\text{heading}),
$$

with outputs

$$
\text{ALT},\ \text{HEAD}.
$$

#### InteroceptiveTensor

The InteroceptiveTensor is the learned aerodynamic/energy state tensor. Its four
sensor groups are

$$
x_{\text{energy}} =
(\text{ASI},\ \text{VSI},\ \text{BANK},\
\text{TURNCOORD}_{\text{rate}},\ \text{SLIP/SKID}).
$$

The turn coordinator contributes **two axes**:

1. `turn_coordinator` — the miniature-airplane rate-of-turn axis;
2. `sideslip` — the inclinometer ball / slip-skid axis.

Both are fuzzy-classified and both enter the learned tensor.

The five outputs are ordered as

$$
\mathbf{y}_{\text{energy}} =
(\text{CLIMB},\ \text{DESCEND},\ \text{STALL},\
\text{SPINLEFT},\ \text{SPINRIGHT}).
$$

The fuzzy input feature vector is the concatenation of the four sensor
class blocks plus interaction blocks:

$$
\begin{aligned}
\mathbf{z}_{\text{energy}} =
[&\phi(\text{ASI}),\ \phi(\text{VSI}),\ \phi(\text{BANK}),\
\phi(\text{TURN}),\ \phi(\text{SLIP}),\\
&\phi(\text{ASI})\otimes\phi(\text{BANK}),\
\phi(\text{ASI})\otimes\phi(\text{TURN}),\\
&\phi(\text{BANK})\otimes\phi(\text{TURN}),\
\phi(\text{ASI})\otimes\phi(\text{SLIP}),\\
&\phi(\text{TURN})\otimes\phi(\text{SLIP}),\
\tanh(\text{VSI}/s_v),\
\tanh(-\text{VSI}/s_v)].
\end{aligned}
$$

where $s_v=\texttt{fuzzyVerticalSignScaleMps}=0.25\ \mathrm{m/s}$ is the
profile's vertical-sign feature scale. With the default C172 synthetic
profile this is

$$
|\mathbf{z}_{\text{energy}}|
= 11+11+17+9+5+187+99+153+55+45+2
= 594.
$$

The tensor applies one learned linear map per output class:

$$
y_k = \operatorname{clip}_{[0,1]}
\left(
b_k + \sum_{i=0}^{593} w_{k,i} z_i
\right),
\qquad k\in\{0,\dots,4\}.
$$

The weights $\{w_{k,i}\}$ and biases $\{b_k\}$ are stored in
`weights/unified-tensor-network.csv` under the sections
`interoceptive_weight` and `interoceptive_bias`. Runtime inference contains **no
deterministic stall, climb, descend, or spin rule**.

#### ControlsTensor

Inputs are measured control-surface and throttle positions:

$$
x_{\text{controls}} =
(\text{aileron},\text{elevator},\text{rudder},\text{throttle}).
$$

Outputs are the ReLU fuzzy class channels

$$
\text{STEER X},\ \text{STEER Y},\ \text{RUDDER},\ \text{THROTTLE}.
$$

### 3.2 TemporalTensor

TemporalTensor is not a stored object; it is the feature vector produced by
`FuzzyFeatureBuilder.encode(frame, pattern)`.

Let the concatenated current input classes be

$$
\mathbf{c}(t) =
[\operatorname{vec}(\text{Flight}),\operatorname{vec}(\text{Location}),
\operatorname{vec}(\text{Energy}),\operatorname{vec}(\text{Controls})].
$$

The four Delta blocks are

$$
\begin{aligned}
\mathbf{d}_{\text{current}}(t) &= \mathbf{c}(t),\\
\mathbf{d}_{\text{temporal}}(t) &= \mathbf{c}(t)-\mathbf{c}(t-1),\\
\mathbf{d}_{\text{goal}}(t) &= \mathbf{c}^{\star}(t)-\mathbf{c}(t),\\
\mathbf{d}_{\text{context}}(t) &= \text{fuzzy flight-context classes}.
\end{aligned}
$$

The goal block uses the lesson element's target errors and throttle base
to classify target speed, vertical speed, heading, pitch, bank, and
throttle. The context block encodes rates, bank/pitch/speed/vertical-speed/
heading errors, turn remaining, turned, pitch integral,
$\alpha-\text{pitch}$, and the capture-done flag.

The full Delta vector is

$$
\mathbf{d}(t) =
[\mathbf{d}_{\text{current}},\mathbf{d}_{\text{temporal}},
\mathbf{d}_{\text{goal}},\mathbf{d}_{\text{context}}].
$$

With the default profile and five InteroceptiveTensor outputs:

$$
|\mathbf{d}| = 164+164+85+109 = 522.
$$

### 3.3 ManoeuvreTensor

ManoeuvreTensor is the deterministic plan's output. A mission is a
sequence of manoeuvre legs (`takeoff`, turn to heading A, continue to
waypoint B, ...). A deterministic `PlanExecutor` monitors only the live
NavigationTensor channels (`navigation.head` and `navigation.alt`),
advances the leg when its navigation trigger fires, and emits:

$$
\mathbf{M}\in\mathbb{R}^{K\times(1+N)},
$$

where row $i$ corresponds to manoeuvre/skill $i$, column 0 is the
one-hot selector, and columns $1\ldots N$ are fuzzy parameter classes
$P[i][j]$. $N$ is the maximum parameter-class width across all skills
in the SkillsTensor; each manoeuvre owns its own parameter kinds and
pads the remaining slots with zeros. For example, a turn manoeuvre's
heading-delta parameter uses the same 24 cyclic classes as the
NavigationTensor HEAD channel, so 180°, 135°, 90°, and 30° are distinct
class patterns. ManoeuvreTensor selects the manoeuvre rows/banks of
Skills, Intuition, and Executive, and its parameter classes are appended
to the ExecutiveTensor feature vector.

### 3.4 SkillsTensor

SkillsTensor maps a mission and phase index to an element selection:

$$
(\mathbf{w}_{\text{normal}},\ a_{\text{expected}},
\mathbf{w}_{\text{emergency}})
=
\operatorname{Lookup}(\text{mission},\text{phase}).
$$

Here $\mathbf{w}_{\text{normal}}\in\mathbb{R}^{21}$ selects the normal
element bank over the 21-element vocabulary, $a_{\text{expected}}\in[0,1]$
is the expected-anomaly scalar for that phase, and
$\mathbf{w}_{\text{emergency}}\in\mathbb{R}^{21}$ is the emergency bank.

### 3.5 IntuitionTensor

IntuitionTensor is the always-active survival gate. Its input is

$$
\mathbf{z}_{\text{intuition}} =
[
\mathbf{c}_{\text{Inertial/Interoceptive/Controls}}(t),
\Delta\mathbf{c}_{\text{Inertial/Interoceptive/Controls}}(t),
\mathbf{w}_{\text{normal}},
a_{\text{expected}}
],
$$

where the mission selects the mission-specific intuition weight row. With
the default profile,

$$
|\mathbf{z}_{\text{intuition}}| = 264 + 21 + 1 = 286.
$$

The output is the urgency gate

$$
u=\operatorname{clip}_{[0,1]}
\left(b_{\text{intuition}}+
\mathbf{w}_{\text{intuition}}^{\top}\mathbf{z}_{\text{intuition}}\right).
$$

The gate blends the normal and emergency skills banks:

$$
\mathbf{w}_{\text{blended}}
=
(1-u)\,\mathbf{w}_{\text{normal}}
+
u\,\mathbf{w}_{\text{emergency}}.
$$

### 3.6 ExecutiveTensor

ExecutiveTensor maps the full Delta feature vector, the selected
ManoeuvreTensor parameter classes, and the blended element weights to
four normalised control demands:

$$
\mathbf{a}=
\operatorname{Executive}(\mathbf{d},\mathbf{p},\mathbf{w}_{\text{blended}})
=
\sum_{e=0}^{20} w_{\text{blended},e}\,
W_{\text{manoeuvre},e}\,[\mathbf{d},\mathbf{p}]+
\sum_{e=0}^{20} w_{\text{blended},e}\,
\mathbf{b}_{\text{manoeuvre},e}.
$$

Its output is

$$
\mathbf{a}=(X,Y,R,T),
$$

where $X$ is roll/steer X, $Y$ is pitch/steer Y, $R$ is rudder, and $T$
is throttle. The live brain maps these normalised demands to physical
surface limits and passes them through the rate-limiting `ImpulseServo`
before the aircraft receives them.

---

## 4. InteroceptiveTensor: Learned Weights, Not Hard-Coded Rules

### 4.1 Teacher supervision

The teacher labels used by the shared training module
(`src/brain/learning/interoceptive-training.ts`) are:

$$
\begin{aligned}
\text{CLIMB} &= \mathbb{1}[\text{VSI}>0],\\
\text{DESCEND} &= \mathbb{1}[\text{VSI}<0],\\
\text{STALL} &= \mathbb{1}\left[\text{ASI}<V_{\text{stall}}(\text{BANK})\right],\\
\text{SPINLEFT} &= \text{STALL}\land\mathbb{1}[\text{TURNCOORD}<0],\\
\text{SPINRIGHT} &= \text{STALL}\land\mathbb{1}[\text{TURNCOORD}>0].
\end{aligned}
$$

The bank-dependent stall speed uses the standard load-factor relation

$$
n=\frac{1}{\cos(\text{bank})},
\qquad
V_{\text{stall}}(\text{bank})
=
V_{\text{stall}}(1g)\sqrt{n},
$$

with the synthetic C172 1 g clean stall value
$V_{\text{stall}}(1g)\approx 22.37\ \mathrm{m/s}$ (~50 mph), derived from
the model constants `clMax = 2.2`, mass $1111\ \mathrm{kg}$, wing area
$16.17\ \mathrm{m}^2$. The implementation clamps the cosine at
`fuzzyStallMinCosBank = 0.2` so a bank beyond 90 degrees does not produce
a negative load factor.

These formulas are **supervision only**. They are evaluated while
building the training grid in `energyTrainingSamples()`. They are not
evaluated by `FuzzyInteroceptiveTensor.encode()`. At runtime the tensor computes
only the fuzzy feature vector and the learned linear map.

### 4.2 Training grid and fit

The shared training grid spans ASI, VSI, bank, turn-rate, and slip/skid
values, evaluates the teacher targets, and fits the five output rows by
ridge-regularised least squares:

$$
\min_{W_k,b_k}
\sum_{s=1}^{N}
\left(
W_k^{\top}\mathbf{z}_s+b_k-y_{k,s}
\right)^2
+
\lambda\|W_k\|_2^2,
\qquad \lambda=10^{-4}.
$$

The fit uses `PatternPolicy.fitLeastSquares` with a fixed seed and a fixed
grid, so the offline trainer, pretrain dialog, and in-flight practice all
share the same target definitions and feature ordering.

The resulting weights are serialised in the single combined checkpoint
`weights/unified-tensor-network.csv` as `interoceptive_weight` and `interoceptive_bias`
rows, alongside the mission, skills, intuition, and execution weights.

### 4.3 Why interaction terms are included

The stall boundary
$\text{ASI}<V_{\text{stall}}(\text{BANK})$ is not separable in ASI and
BANK alone. The product blocks
$\phi(\text{ASI})\otimes\phi(\text{BANK})$,
$\phi(\text{ASI})\otimes\phi(\text{TURN})$, and
$\phi(\text{BANK})\otimes\phi(\text{TURN})$ give the linear tensor the
cross-terms needed to represent the diagonal bank-dependent stall
boundary and the conjunction "stalled and turning left/right". The
slip/skid block and its interactions with ASI and turn-rate make both
turn-coordinator axes available to the learned classifier.

---

## 5. One Learning Machine in Three Contexts

### 5.1 OFFLINE — whiteboard lessons and home simulator

`tools/unified-network-record.mjs` runs the instructor demonstrations for
all 20 scenarios, pools samples by mission and element, fits the
ExecutiveTensor banks, derives the mission/skills/anomaly/emergency
tables, and fits the IntuitionTensor gate. It also calls the shared
`trainInteroceptiveWeights(profile)` to fit the InteroceptiveTensor. The result is one
combined CSV:

$$
\texttt{weights/unified-tensor-network.csv}.
$$

The offline recorder uses:

- `FuzzyFeatureBuilder` for the exact TemporalTensor features;
- the shared InteroceptiveTensor weights and teacher labels;
- `unifiedExecutionTarget(raw, missionName)` for target normalisation;
- `PatternPolicy.fitLeastSquares` for the linear banks.

### 5.2 PRETRAIN — practice lessons with the instructor

The boot dialog now uses `UnifiedBootPretrainer`
(`src/app/unified-boot-pretrainer.ts`). It creates a `FlightSchool` and
one `UnifiedManoeuvreBrain` per lesson, then runs instructor practice
flights. Each practice tick:

1. observes the instructor's twin aircraft and lesson cursor;
2. obtains the instructor's raw lever targets;
3. calls `UnifiedManoeuvreBrain.learnFromInstructor(...)`.

That method uses the same `FuzzyFeatureBuilder`, the same InteroceptiveTensor
weights, the same mission/element bank, and the same
`unifiedExecutionTarget` scaling as the offline recorder. It updates the
selected ExecutiveTensor bank with an online least-squares (SGD) step:

$$
W_{k,i}\leftarrow W_{k,i}
+\eta\left(y_k-\hat y_k\right)z_i,
\qquad
b_k\leftarrow b_k+\eta\left(y_k-\hat y_k\right).
$$

The boot dialog therefore practices the same tensor machine that was
trained offline; it does not train a separate MLP or legacy servo policy.

### 5.3 INFLIGHT — Pair: Instructor and Pair: AI

The classroom's `FlightSchoolShow` creates the unified
`UnifiedManoeuvreBrain` through `makeLessonPatternBrain`. The brain's
prediction drives the AI line and, when the AI has the controls, the
aircraft. In the two Pair modes:

- **Pair: Instructor** — the instructor's hand flies the aircraft, while
  the unified student observes the same instructor targets and updates
  its ExecutiveTensor bank through `learnFromInstructor`;
- **Pair: AI** — the AI flies with the unified brain; the instructor's
  twin still supplies the same practice targets, so the student polishes
  the same banks with the same rules.

`SoloFlight.step` calls `patternBrain.learnFromInstructor(...)` in both
`both-suggest` and `both-guarded` modes using `InstructorTwin.rawTargets`.
Because `UnifiedTensorNetwork.learnExecution` mutates the shared snapshot
banks in place, the improvement persists across attempts and is visible
to the live monitor.

Thus:

$$
\text{OFFLINE}
\;\xrightarrow{\text{same features, labels, targets}}\;
\text{PRETRAIN}
\;\xrightarrow{\text{same online update}}\;
\text{INFLIGHT}.
$$

---

## 6. External State and Memory

The nine tensors are views and learned mappings; the following state lives
outside them.

### 6.1 Feature-builder temporal memory

`FuzzyFeatureBuilder.previous` stores the previous current fuzzy vector
$\mathbf{c}(t-1)$. It is the memory that makes temporal deltas possible.
`reset()` clears it at the start of an attempt.

### 6.2 Lesson cursor and ElementPattern

The flight-school phase cursor supplies:

- bank, pitch, speed, vertical-speed, and heading target errors;
- `turnRemaining`, `pitchIntegral`, `turned`, `turnDirection`;
- `captureDone` and `throttleBase`;
- body-rate and angle-of-attack readings.

These are not stored in tensors. They are the source of the goal and
context fuzzy classes in TemporalTensor.

### 6.3 Learned checkpoint

`weights/unified-tensor-network.csv` is long-term memory. It stores:

- InteroceptiveTensor weights and biases;
- mission weights;
- skills normal/anomaly/emergency tables;
- ExecutiveTensor weights and biases per mission/element;
- IntuitionTensor weights and biases per mission.

`weights-store` loads this snapshot; the browser preloads it before the
boot dialog and Flight School start.

### 6.4 Mission and phase selection

Mission choice is external: the lesson name in the classroom or the
scenario dropdown in the monitor. Phase choice is external: the lesson
cursor index in flight or `phaseIndex` in the monitor.

### 6.5 Aircraft, World, and SensorFrame

The simulator owns the aircraft attitude, rates, actuator positions,
throttle, terrain, and physics. `observeAircraft()` converts that state
into a `SensorFrame`. Tensors only see fuzzy classes derived from that
frame.

### 6.6 ImpulseServo

`ImpulseServo` remembers the actual applied actuator positions and applies
surface/throttle rate limits. It turns ExecutiveTensor demands into
physical control movements.

### 6.7 Monitor and boot UI state

`AstraMonitor` is a read-only display path with its own cached snapshot,
decision counter, and display-only `FuzzyFeatureBuilder`. The boot
dialog's `bootActivity` EMA is visual smoothing only.

---

## 7. Implementation Map

| Responsibility | File |
|---|---|
| Fuzzy input tensors and learned InteroceptiveTensor | `src/brain/tensors/fuzzy.ts` |
| Shared InteroceptiveTensor teacher labels/training | `src/brain/learning/interoceptive-training.ts` |
| Shared execution target normalisation | `src/brain/learning/unified-training-rules.ts` |
| `FuzzyFeatureBuilder`, `UnifiedTensorNetwork`, CSV I/O | `src/brain/learning/unified-network.ts` |
| Live unified mission brain and online practice | `src/app/unified-brain.ts` |
| Boot practice trainer | `src/app/unified-boot-pretrainer.ts` |
| In-flight Pair learning hook | `src/learning/school.ts` (`SoloFlight.step`) |
| Offline recorder / all-scenario trainer | `tools/unified-network-record.mjs` |
| Live read-only monitor | `src/app/astra-monitor.ts` |
| Tensor metadata/tooltips | `src/app/unified-tensor-view.ts` |
| Boot brain WebGPU view and hover balloons | `src/app/boot-brain.ts` |
| Combined learned checkpoint | `weights/unified-tensor-network.csv` |

---

## 8. Review Questions

- Is the InteroceptiveTensor input basis (ASI, VSI, BANK, TURNCOORD rate, slip/skid
  ball, plus interactions) the right level of representation?
- Should slip/skid enter the spin teacher labels directly, or remain an
  input that the learner may weight as evidence?
- Should the pretrain/inflight online update use recursive least squares
  rather than fixed-step SGD so it matches offline batch least squares
  even more closely?
- Should mission/phase selection remain external, or become explicit
  tensor inputs?
- Should the monitor share the live feature-builder state instead of
  maintaining a display-only builder?
- Should the legacy `BootPretrainer`/`ServoPolicy` test paths be removed
  once the unified trainer is fully adopted?
