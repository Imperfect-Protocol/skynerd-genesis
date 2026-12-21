# Deltifying Tensor Architecture for SKYNERD Genesis

**White Paper — SKYNERD Genesis**  
**Date:** 20 December 2026

## Abstract

This paper specifies the deltifying tensor architecture implemented in
SKYNERD Genesis. The central claim is that the learned flight brain should
operate on **differences**, not on absolute instrument constants. Every
learned input is a term of the form

$$
\Delta_{A,B,\ell}(t) = x_A(t) - x_B(t-\ell),
$$

where $A$ and $B$ are channel names and $\ell \in \mathbb{N}_0$ is a lag in
simulation ticks. The three relational forms are:

1. **same-time cross-channel delta** ($\ell = 0$): $A(t) - B(t)$;
2. **same-channel temporal delta**: $A(t) - A(t-\ell)$;
3. **cross-time different-channel delta**: $A(t) - B(t-\ell)$.

A thresholded rule is the implication

$$
\Delta_{A,B,\ell}(t) > C \;\Longrightarrow\; \text{output } K,
$$

where $C$ is a threshold constant and $K$ is an output class or action.
This architecture is realised as a reusable deltifying layer
(`src/brain/tensors/delta.ts`) and is wired into the Stage A lesson
training pipeline (`src/app/lesson-samples.ts`,
`src/app/boot-curriculum.ts`). The lesson pattern policy and the causal
dynamics regressor now receive only delta features and relational
reference errors. On the comprehensive-flight acceptance test the
architecture achieves $99.38\%$–$99.81\%$ control accuracy and
$99.26\%$–$99.81\%$ instrument accuracy at the real boot defaults.

---

## 1. Motivation

The previous Stage A lesson models consumed absolute normalised readings:
altitude, heading, airspeed, vertical speed, pitch, bank, RPM, tactile
forces, and absolute lever positions. That representation entangles a
control law with the operating point: a constant offset in a sensor
changes every weight that sees it. The desired behaviour is relational:
the aircraft should learn statements such as

$$
\text{when } A - B > C \text{ then output } K,
$$

where $A-B$ can be:

- a difference between two instrument readings,
- a difference between an instrument reading and tactile feedback,
- a change in one reading between two time moments,
- a difference between two different readings at two time moments,
- a difference between a reading and a commanded reference.

Because many such pairs exist, they are organised into tensors rather than
treated as a hand-written list of conditionals. The tensors carry named
delta axes, validity, and confidence.

---

## 2. Delta Algebra and the Deltifier

### 2.1 Channel snapshots

At simulation tick $t$, let a channel snapshot be a map

$$
X(t) = \{ x_1(t), \dots, x_n(t) \},
\qquad x_i(t) \in \mathbb{R} \cup \{\varnothing\},
$$

where $\varnothing$ denotes missing or invalid evidence. The implementation
uses normalised channel values (for example, perception channels are
clipped to $[-1,1]$ by fixed physical scales) and preserves invalidity
explicitly.

### 2.2 Delta terms

A delta term is a tuple

$$
\tau = (A, B, \ell),
$$

with value

$$
\Delta_\tau(t) =
\begin{cases}
x_A(t) - x_B(t-\ell), & \text{if both sides are finite and } t-\ell
\text{ was observed}, \\
\varnothing, & \text{otherwise}.
\end{cases}
$$

The `Deltifier` keeps a short history of at most
$\ell_{\max} + 1$ ticks. A repeated observation at the same tick replaces
the stored frame rather than duplicating it. A missing tick makes every
temporal term that requires that tick explicitly unknown; it is never
silently replaced by zero. `DeltaObservation.vector` maps unknown values
to $0$ for dense numerical consumption while `has(term)` and `fires(rule)`
retain explicit validity.

### 2.3 Translation invariance

If a constant $c$ is added to every channel in a snapshot, then

$$
\begin{aligned}
(x_A(t)+c) - (x_B(t)+c) &= x_A(t) - x_B(t), \\
(x_A(t)+c) - (x_A(t-\ell)+c) &= x_A(t) - x_A(t-\ell), \\
(x_A(t)+c) - (x_B(t-\ell)+c) &= x_A(t) - x_B(t-\ell).
\end{aligned}
$$

Thus all cross-channel and temporal deltas are invariant to constant sensor
bias. The network never receives an absolute reading as a feature; the
only place an absolute value re-enters is as the physical base of the
residual skip connection in the dynamics model (Section 5).

### 2.4 What exactly are the differences?

Let the normalised channel universe be:

- instruments $\mathcal{I} = \{\mathrm{asi},\mathrm{vsi},\mathrm{alt},
  \mathrm{head},\mathrm{pitch},\mathrm{bank},\mathrm{rpm}\}$;
- tactile feedback $\mathcal{T} = \{\mathrm{tactile\_x},
  \mathrm{tactile\_y},\mathrm{tactile\_r}\}$;
- control feedback $\mathcal{U} = \{\mathrm{control\_x},
  \mathrm{control\_y},\mathrm{control\_rudder},\mathrm{control\_throttle}\}$;
- desired parameters $\mathcal{G} = \{\mathrm{goal\_asi},
  \mathrm{goal\_vsi},\mathrm{goal\_head},\mathrm{goal\_pitch},
  \mathrm{goal\_bank},\mathrm{goal\_throttle}\}$;
- phase/step context $\mathcal{P}$: a categorical element/phase id
  (possibly several parallel phases/steps), used as a gate/context, not
  as an absolute numeric reading.

The brain acts only on these difference families:

1. **Internal cross-channel** — same moment, two system channels:
   $$
   \Delta^{\mathrm{int}}_{ij}(t) = x_i(t) - x_j(t),
   \qquad i < j \in \mathcal{I}\cup\mathcal{T}\cup\mathcal{U}.
   $$
   Examples: `pitch - bank`, `asi - vsi`, `tactile_y - control_y`.

2. **Internal temporal** — same channel, two moments:
   $$
   \Delta^{\mathrm{int}}_{i,\ell}(t) = x_i(t) - x_i(t-\ell),
   \qquad i \in \mathcal{I}\cup\mathcal{T}\cup\mathcal{U}.
   $$
   Examples: `pitch(t)-pitch(t-1)`, `control_throttle(t)-control_throttle(t-1)`.

3. **Internal cross-time cross-channel** — two channels, two moments:
   $$
   \Delta^{\mathrm{int}}_{i,j,\ell}(t) = x_i(t) - x_j(t-\ell).
   $$
   Example: current perception minus previous control.

4. **Goal delta** — actual minus desired parameter:
   $$
   \Delta^{\mathrm{goal}}_{A}(t) = x_A(t) - g_A(t),
   \qquad (x_A,g_A) \in \{(\mathrm{asi},\mathrm{goal\_asi}),
   (\mathrm{vsi},\mathrm{goal\_vsi}),(\mathrm{head},\mathrm{goal\_head}),
   (\mathrm{pitch},\mathrm{goal\_pitch}),(\mathrm{bank},\mathrm{goal\_bank}),
   (\mathrm{control\_throttle},\mathrm{goal\_throttle})\}.
   $$

5. **Goal temporal** — change of the desired parameter itself:
   $$
   \Delta^{\mathrm{goal}}_{g,\ell}(t) = g(t) - g(t-\ell).
   $$

No absolute instrument value is ever a feature. The only non-difference
input is the categorical phase/step context, which selects the active
policy bank and gates the "what next" rules; phase transitions themselves
are driven by goal deltas crossing thresholds (for example, airspeed
goal delta crossing zero ends the takeoff roll and enters rotate).

The configurable tensor map (`config/learning/tensor-map-default.json`)
declares this channel universe, the delta banks, each tensor's rank and
axes, and the connections: `GoalDeltaTensor` ("what") and
`InternalDeltaTensor` ("how") both feed `ServoPolicyTensor`
(rank 2, `outputs x input_deltas`), whose outputs are Steering X,
Steering Y, Rudder and Throttle. Because the map is data
(`loadTensorMap` / `defineTensorMap`), configurations can be fuzzed:
`src/app/tensor-map-fuzz.ts` mutates channel subsets, delta families,
goal pairs and what/how wiring, validates each map, trains on a headless
lesson simulation, and ranks variants by final AI-vs-instructor servo
line alignment.

### 2.5 Goal deltas: what vs how

Internal system deltas are not the only differences that matter. The
brain also needs differences from **desired parameters** (the goal):

$$
\Delta^{\mathrm{goal}}_{A,g}(t) = x_A(t) - g_A(t),
$$

and temporal changes of the desired parameters themselves:

$$
\Delta^{\mathrm{goal\text{-}temp}}_{g,\ell}(t)
= g(t) - g(t-\ell).
$$

The two delta groups have distinct jobs:

- **Internal deltas** — cross-channel and temporal differences among
  measured readings, tactile feedback and control positions — describe
  **how** the system is moving.
- **Goal deltas** — actual minus desired pitch, bank, airspeed, vertical
  speed, heading and throttle — describe **what** still needs to happen
  next. Thresholded goal deltas are the natural inputs to the
  intention/element rules (`when desired - actual > C then choose K`),
  while internal deltas shape the execution/servo response.

In the lesson feature bank the desired channels are normalised to the
same units as their actual counterparts and derived from the instructor's
reference errors (`desired = current + error`): `goal_asi`, `goal_vsi`,
`goal_head`, `goal_pitch`, `goal_bank`, `goal_throttle`. Each delta term
carries a `group` tag (`"goal"` or internal/undefined) so consumers can
route goal deltas to the "what" path and internal deltas to the "how"
path. Goal deltas are appended to both the pattern and dynamics delta
banks, giving $69 + 12 = 81$ delta terms (plus 12 context terms) for the
policy and $145 + 12 = 157$ delta terms for dynamics.

### 2.6 Delta rule tensors

A rule is specified by

$$
r = (\mathrm{id}, \tau, C, K, \sigma),
$$

where $\tau$ is a delta term, $C$ is the threshold, $K$ is the output
label, and $\sigma$ is an optional softness. The hard rule is

$$
\mathrm{fire}_r(t) =
\begin{cases}
\text{true}, & \Delta_\tau(t) > C, \\
\text{false}, & \Delta_\tau(t) \le C, \\
\text{unknown}, & \Delta_\tau(t) = \varnothing.
\end{cases}
$$

`DeltaObservation.output()` returns the output $K$ of the first firing
rule, or `null` if none fires or evidence is missing.

`DeltaRuleTensor` converts a bank of rules into a regular named-axis
`TensorFrame`. Its output axis `DeltaRules` is a multi-label axis with one
slot per rule; the activation of rule $r$ is the smooth threshold

$$
a_r(t) =
\begin{cases}
\mathrm{sigmoid}\!\left(\dfrac{\Delta_\tau(t) - C_r}{\sigma_r}\right),
& \Delta_\tau(t) \neq \varnothing, \\
0, & \Delta_\tau(t) = \varnothing,
\end{cases}
\qquad
\mathrm{sigmoid}(z) = \frac{1}{1+e^{-z}}.
$$

The tensor's confidence slot is $3$ (high) when all rule deltas are known,
$2$ (medium) when at least half are known, $1$ (low) when fewer than half
are known, and $0$ (unavailable) when none are known. The `TensorSpec`
declares input axes as `SensorFrame.<channel>` references and output axes
`DeltaRules` plus `Confidence`, preserving the project's
`A x B -> C x D` notation.

---

## 3. Stage A Lesson Data

### 3.1 Sampling clock

The school/learning physics clock is fixed at

$$
\Delta t = \frac{1}{200}\ \mathrm{s} = 5\ \mathrm{ms}.
$$

Each lesson sample is one 5 ms transition. The exported constant
`SAMPLE_INTERVAL_MS = 5` documents this. The decision window remains
0.2 s (40 ticks at 200 Hz), while every instrument/control sample is
recorded at 5 ms so the deltified policy sees the servo transients that
were aliased at 20 ms.

### 3.2 Channel sets

The ten normalised perception channels are

$$
\mathcal{P} = \{
\mathrm{asi}, \mathrm{vsi}, \mathrm{alt}, \mathrm{head},
\mathrm{pitch}, \mathrm{bank}, \mathrm{rpm},
\mathrm{tactile\_x}, \mathrm{tactile\_y}, \mathrm{tactile\_r}
\},
$$

and the four normalised lever channels are

$$
\mathcal{U} = \{
\mathrm{control\_x}, \mathrm{control\_y},
\mathrm{control\_rudder}, \mathrm{control\_throttle}
\}.
$$

The full delta channel set is $\mathcal{C} = \mathcal{P} \cup \mathcal{U}$
with $|\mathcal{C}| = 14$.

For a physical lever command $c_m$, normalisation is

$$
u_m = \operatorname{clip}\!\left(
\frac{2(c_m - L_m)}{H_m - L_m} - 1,\,-1,\,1
\right),
$$

where $[L_m, H_m]$ are the mechanical limits
($[-0.35, 0.35]$ for the three surfaces and $[0,1]$ for throttle).
Perception channels are clipped to $[-1,1]$ by fixed physical scales.
We distinguish two normalised lever snapshots: $c_m(t)$ is the lever
position held before transition $t$ (equivalently the command applied on
the previous tick), and $u_m(t)$ is the command applied during transition
$t \to t+1$.

### 3.3 Pattern-policy features

The pattern feature vector has three blocks.

**Block A — same-time cross-channel deltas.** For all unordered pairs of
the ten perception channels:

$$
\phi^{(A)}_{ij}(t) = \frac{1}{2}\bigl(p_i(t) - p_j(t)\bigr),
\qquad 1 \le i < j \le 10,
$$

giving $\binom{10}{2} = 45$ features.

**Block B — temporal same-channel deltas.** For each perception channel
and each lever channel:

$$
\phi^{(B)}_i(t) = \frac{1}{2}\bigl(p_i(t) - p_i(t-1)\bigr),
\qquad i \in \mathcal{P},
$$

$$
\phi^{(B)}_m(t) = \frac{1}{2}\bigl(c_m(t) - c_m(t-1)\bigr),
\qquad m \in \mathcal{U},
$$

giving $10 + 4 = 14$ features. Here the control snapshot at tick $t$ is
the lever position held before the transition, $c_m(t)$.

**Block C — cross-time different-reading deltas.** Ten explicit pairs:

$$
\begin{aligned}
&(\mathrm{pitch},\mathrm{bank}),\quad
(\mathrm{bank},\mathrm{pitch}),\quad
(\mathrm{alt},\mathrm{vsi}),\quad
(\mathrm{vsi},\mathrm{alt}),\\
&(\mathrm{asi},\mathrm{pitch}),\quad
(\mathrm{pitch},\mathrm{asi}),\quad
(\mathrm{head},\mathrm{bank}),\quad
(\mathrm{bank},\mathrm{head}),\\
&(\mathrm{rpm},\mathrm{asi}),\quad
(\mathrm{asi},\mathrm{rpm}),
\end{aligned}
$$

each contributing

$$
\phi^{(C)}_{AB}(t) = \frac{1}{2}\bigl(p_A(t) - p_B(t-1)\bigr).
$$

**Block D — relational context.** Twelve terms, all differences or
accumulated differences, each bounded to $[-1,1]$:

$$
\operatorname{bnd}(v, s) = \operatorname{clip}(v/s, -1, 1),
$$

$$
\begin{aligned}
\phi^{(D)}(t) = \bigl(&
\operatorname{bnd}(e_{\mathrm{bank}}, 0.7),\ 
\operatorname{bnd}(e_{\mathrm{pitch}}, 0.35),\\
&\operatorname{bnd}(e_{\mathrm{speed}}, 40),\ 
\operatorname{bnd}(e_{\mathrm{vs}}, 8),\\
&\operatorname{bnd}(e_{\mathrm{head}}, \pi),\ 
\operatorname{bnd}(e_{\mathrm{turnRemaining}}, \pi),\\
&\operatorname{bnd}(I_{\mathrm{pitch}}, 0.15),\ 
\operatorname{bnd}(\psi_{\mathrm{turned}}, \pi),\\
&\operatorname{bnd}(p_{\mathrm{rate}}, 2),\ 
\operatorname{bnd}(q_{\mathrm{rate}}, 2),\
\operatorname{bnd}(r_{\mathrm{rate}}, 2),\\
&\operatorname{bnd}(\alpha - \theta, 0.35)
\bigr),
\end{aligned}
$$

where $e_{\mathrm{bank}} = \mathrm{bank}_{\mathrm{target}} -
\mathrm{bank}$, $e_{\mathrm{pitch}} = \mathrm{pitch}_{\mathrm{target}} -
\mathrm{pitch}$, $e_{\mathrm{speed}} = \mathrm{speed}_{\mathrm{target}} -
\mathrm{airspeed}$, $e_{\mathrm{vs}} = \mathrm{vs}_{\mathrm{target}} -
\mathrm{vs}$, $e_{\mathrm{head}} = \mathrm{wrap}(\mathrm{heading}_{\mathrm{target}}
- \mathrm{heading})$, $I_{\mathrm{pitch}}$ is the instructor's slow pitch
integral, $\psi_{\mathrm{turned}}$ is accumulated heading change, and
$\alpha - \theta$ is angle of attack minus pitch attitude.

The scale factor $\tfrac12$ maps deltas of normalised channels (range
$[-2,2]$) back into $[-1,1]$. The complete pattern input is

$$
\phi_p(t) \in \mathbb{R}^{81},
\qquad
81 = 45 + 14 + 10 + 12.
$$

No absolute reading or constant flag appears in $\phi_p$.

### 3.4 Dynamics features

For the dynamics model the snapshot at tick $t$ is

$$
X(t) = \bigl(p(t),\, u(t)\bigr),
$$

where $u(t)$ is the lever command applied during the transition
$t \to t+1$. The dynamics input has three blocks:

**Block A — same-time cross-channel deltas over all 14 channels:**

$$
\phi^{(A)}_{ab}(t) = \frac{1}{2}\bigl(X_a(t) - X_b(t)\bigr),
\qquad a < b,
$$

giving $\binom{14}{2} = 91$ features.

**Block B — temporal same-channel deltas over all 14 channels:**

$$
\phi^{(B)}_a(t) = \frac{1}{2}\bigl(X_a(t) - X_a(t-1)\bigr),
\qquad a \in \mathcal{C},
$$

giving $14$ features.

**Block C — cross-time perception-minus-control deltas:**

$$
\phi^{(C)}_{im}(t) = \frac{1}{2}\bigl(p_i(t) - u_m(t-1)\bigr),
\qquad i \in \mathcal{P},\ m \in \mathcal{U},
$$

giving $10 \times 4 = 40$ features.

The complete dynamics input is

$$
\phi_d(t) \in \mathbb{R}^{145},
\qquad
145 = 91 + 14 + 40.
$$

The dynamics target is **not** the next absolute perception frame. It is
the perception delta

$$
y^*(t) = p(t+1) - p(t) \in \mathbb{R}^{10}.
$$

---

## 4. Pattern Policy

For each maneuver element $e \in \{0,\dots,24\}$ (the 25-element
vocabulary), the pattern policy owns a linear bank

$$
\hat{u}_c(t) = \sum_{i=1}^{81} W^{(e)}_{c,i}\,\phi_{p,i}(t) + b^{(e)}_c,
\qquad c = 1,\dots,4.
$$

The prediction is an absolute lever command in normalised units; the
*input* is purely relational. The bank is trained by batch Adam plus a
gradient-modulated local Hebbian term. For a sample with target
$u_c(t)$ and downstream constraint gradient $g^{\mathrm{sec}}_c(t)$, the
per-sample gradient used by the policy is

$$
g_c(t) =
w_{\mathrm{ctrl}}\bigl(\hat{u}_c(t) - u_c(t)\bigr)
+ g^{\mathrm{sec}}_c(t),
$$

with default $w_{\mathrm{ctrl}} = 4.0$. For element $e$ with $N_e$
samples in the batch, the batch gradient is

$$
G^{(e)}_{c,i} = \frac{1}{N_e}\sum_{t \in \mathcal{D}_e}
g_c(t)\,\phi_{p,i}(t),
\qquad
G^{(e)}_{b,c} = \frac{1}{N_e}\sum_{t \in \mathcal{D}_e} g_c(t).
$$

Adam uses $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$ and
learning rate $\eta = 0.02$ (default), with bias correction

$$
m^{(k)} = \beta_1 m^{(k-1)} + (1-\beta_1)G^{(k)},\qquad
v^{(k)} = \beta_2 v^{(k-1)} + (1-\beta_2)\bigl(G^{(k)}\bigr)^2,
$$

$$
\hat{m}^{(k)} = \frac{m^{(k)}}{1-\beta_1^k},\qquad
\hat{v}^{(k)} = \frac{v^{(k)}}{1-\beta_2^k},
$$

$$
W^{(k)} = W^{(k-1)} - \eta\,\frac{\hat{m}^{(k)}}{\sqrt{\hat{v}^{(k)}}+\epsilon}
\;-\; \eta_H\,\overline{g\,\phi\,\hat{u}},
$$

where the final term is the local gradient-modulated Hebbian descent term
with $\eta_H = 0.001$ and $\overline{(\cdot)}$ is the batch mean. All
weights and biases are clamped to $[-8,8]$. Biases receive only the Adam
term; the Hebbian term applies to the weight matrices. The local term is

$$
\Delta W^{\mathrm{Hebb}}_{c,i} = -\eta_H\,g_c\,\phi_i\,\hat{u}_c,
$$

so it reinforces the same error-correcting pathway as backpropagation
rather than drifting on unmodulated co-activity.

---

## 5. Dynamics Model and Residual Delta

The dynamics model is a one-hidden-layer MLP with $H = 10$ tanh hidden
units and a **linear** output layer:

$$
z_h(t) = \tanh\!\left(\sum_{j=1}^{145} W^{(1)}_{h,j}\,\phi_{d,j}(t)
+ b^{(1)}_h\right),
\qquad h = 1,\dots,10,
$$

$$
\Delta \hat{p}_k(t) = \sum_{h=1}^{10} W^{(2)}_{k,h}\,z_h(t) + b^{(2)}_k,
\qquad k = 1,\dots,10.
$$

The predicted next perception frame is the residual sum

$$
\hat{p}(t+1) = p(t) + \Delta \hat{p}(t).
$$

The learned network therefore predicts only the **delta**; the skip
connection supplies the physical operating point for reconstruction. The
output layer is initialised to zero ($W^{(2)} = 0$, $b^{(2)} = 0$), so
the model starts from the identity predictor $\hat{p}(t+1) = p(t)$.

The dynamics model is fitted to all ten perception axes, including the
three tactile axes:

$$
\mathcal{L}_{\mathrm{dyn}}(t)
= \frac{1}{2}\sum_{k=1}^{10}
\bigl(\hat{p}_k(t+1) - p_k(t+1)\bigr)^2.
$$

The code uses the derivative without the factor $2$, i.e.

$$
e_k(t) = \hat{p}_k(t+1) - p_k(t+1),
\qquad k = 1,\dots,10.
$$

When the same error is used as the policy's secondary constraint, the
seven instrument axes (ASI, VSI, ALT, HEAD, PITCH, BANK, RPM) are kept
and the three tactile axes are zeroed; see Section 6. The hidden
pre-activation gradient is

$$
\delta_h(t) = \left(\sum_{k=1}^{10} e_k(t)\,W^{(2)}_{k,h}\right)
\bigl(1 - z_h(t)^2\bigr).
$$

The dynamics model is fitted to the instructor's **actual** controls,
using the same hybrid rule (batch Adam with $\eta = 0.01$ plus Hebbian
term $\eta_H = 0.001$):

$$
\Delta W^{(2)}_{k,h} = -\eta\,\mathrm{Adam}\!\left(e_k z_h\right)
- \eta_H\,e_k z_h \Delta\hat{p}_k,
$$

$$
\Delta W^{(1)}_{h,j} = -\eta\,\mathrm{Adam}\!\left(\delta_h \phi_{d,j}\right)
- \eta_H\,\delta_h \phi_{d,j} z_h.
$$

Weights are clamped to $[-8,8]$.

### 5.1 Force-input servo semantics and tactile correction

The brain's outputs are **force/impulse demands**, not absolute lever
positions. The servo integrates a bounded force into the yoke/rudder/
throttle position:

$$
u_t = \operatorname{clip}\!\left(
u_{t-1} + \operatorname{clip}(f_t, -1, 1) \odot r \odot \Delta t,\;
L,\; H
\right),
$$

where $f_t$ is the brain's four-channel force demand, $r$ contains the
surface and throttle rates, and $[L,H]$ are the mechanical limits.
Consequences:

- **Zero force holds**: $f_t = 0 \Rightarrow u_t = u_{t-1}$. No difference
  means no new impulse; the yoke does not spring back to neutral.
- **Pull/push are impulses**: a pull demand moves the lever up at the
  bounded rate and it stays pulled until an opposite push demand arrives.
- **Tactile disturbances are differences**: if wind moves the yoke by
  $\delta_{\text{wind}}$, the lever changes externally
  ($u'_t = u_t + \delta_{\text{wind}}$) and the temporal tactile delta
  $\Delta_{\text{tactile}}(t) = \mathrm{tactile}(t) -
  \mathrm{tactile}(t-1)$ becomes non-zero. The brain responds with a
  corrective pull force.

The tensor map records this in its `actuator` block:
`outputSemantics: "force"`, `integration: "rate_limited"`,
`holdOnZero: true`, `tactileFeedback: "delta"`. The implementation is
`src/brain/learning/impulse-servo.ts` (`ImpulseServo`).

### 5.2 Takeoff design trials

We compared candidate output/feature designs on the instructor takeoff
trajectory (4038 ticks, normalized accuracy = $1 - \text{MAE}/2$):

| Design | Steering X | Steering Y | Rudder | Throttle |
|---|---:|---:|---:|---:|
| A: absolute policy, current deltas | 99.9845% | 99.7471% | 99.9482% | 99.7469% |
| B: direct impulse target + linear policy + integration | 91.3883% | 88.5838% | 98.4647% | 89.2545% |
| D: raw target demand + force-integrated servo, prev controls feature | 99.9631% | 99.8531% | 99.9779% | 99.9004% |
| E: raw target demand + force-integrated servo, pattern only | 99.9846% | 99.7642% | 99.9482% | 99.8887% |
| F: direct impulse target, pattern only | 97.9126% | 78.1975% | 85.6011% | 88.2002% |

Findings:

1. Directly training a linear policy on the clipped impulse target fails
   because the instructor hand output is piecewise-saturated; the linear
   map averages opposite saturated steps and integration accumulates the
   error.
2. Predicting a **raw desired demand** and letting a rate-limited force
   servo integrate it is the best current design (D), and it naturally
   provides hold-on-zero and tactile correction.
3. The remaining Steering Y miss is concentrated at element transitions
   and the nonlinear level-off capture branch; the next redesign step is
   to separate the "what" (goal-delta mode selection) from the "how"
   (internal-delta force shaping) and include the current servo/lever
   state as a difference from the desired/neutral reference.

---

## 6. Secondary Perception Gradient Through Deltas

The policy is additionally constrained by the dynamics model: its
predicted controls must produce a predicted next perception that matches
the instructor's next perception. Let

$$
\tilde{e}_k(t) =
\begin{cases}
\hat{p}_k(t+1) - p_k(t+1), & k \le 7, \\
0, & k > 7.
\end{cases}
$$

Propagating $\tilde{e}$ back through the dynamics network gives the
gradient with respect to the delta feature vector:

$$
g_{\phi_d,j}(t)
= \frac{\partial \mathcal{L}_{\mathrm{dyn}}}{\partial \phi_{d,j}(t)}
= \sum_{h=1}^{10} \delta_h(t)\,W^{(1)}_{h,j}.
$$

Because each delta feature is linear in the controls, the gradient with
respect to the four current control channels is obtained by the chain
rule

$$
\frac{\partial \phi_{d,j}}{\partial u_m}
= \frac{1}{2}\bigl(
\mathbf{1}[\text{left}_j = u_m]
- \mathbf{1}[\ell_j = 0 \wedge \text{right}_j = u_m]
\bigr),
$$

where the factor $\tfrac12$ is `DELTA_FEATURE_SCALE` and the second term
only applies to lag-zero terms (for a lag-one term the right-hand channel
is a previous control and is not differentiated with respect to the
current action). Thus

$$
g^{\mathrm{sec}}_m(t)
= \frac{w_{\mathrm{sec}}}{7}
\sum_{j=1}^{145} g_{\phi_d,j}(t)\,
\frac{\partial \phi_{d,j}}{\partial u_m},
\qquad w_{\mathrm{sec}} = 2.0.
$$

This is exactly `dynamicsControlGradient` in
`src/app/lesson-samples.ts`. The resulting $g^{\mathrm{sec}}_m$ is added
to the primary control error in Section 4, so both objectives update the
same policy weights. Note that the chain rule is evaluated on the
delta-feature coordinates; there is no hidden absolute-reading pathway.

---

## 7. Evaluation Metrics

### 7.1 Control accuracy

For each control channel, the normalised absolute error is divided by the
full-range span of the $[-1,1]$ representation:

$$
\bar{e}_c = \frac{1}{N}\sum_{t=1}^{N}
\frac{\lvert \hat{u}_c(t) - u_c(t) \rvert}{2}.
$$

The reported accuracy is

$$
A_c = \max(0, 1 - \bar{e}_c),
$$

with acceptance tolerance $0.01$ and target $A_c \ge 0.99$.

### 7.2 Instrument accuracy

For non-circular instruments,

$$
\bar{e}_k = \frac{1}{N}\sum_{t=1}^{N}
\lvert \hat{p}_k(t+1) - p_k(t+1) \rvert.
$$

Heading ($k=4$) and bank ($k=6$) use circular normalised error:

$$
\bar{e}_k = \frac{1}{N}\sum_{t=1}^{N}
\frac{\left\lvert
\operatorname{atan2}\!\bigl(\sin(r_k), \cos(r_k)\bigr)
\right\rvert}{s_k},
\qquad
r_k = \bigl(\hat{p}_k(t+1) - p_k(t+1)\bigr)s_k,
$$

with $s_k = \pi$ for heading and $s_k = 0.7$ for bank. The reported
accuracy is $A_k = \max(0, 1 - \bar{e}_k)$ with tolerance $0.05$ and
target $A_k \ge 0.95$.

---

## 8. Comprehensive-Flight Results

The comprehensive-flight e2e test runs the real boot defaults over the
complete instructor trajectory ($N = 24{,}031$ samples) for twelve
deterministic batch passes. Defaults: hidden width $10$, pattern epochs
$20$, pattern learning rate $0.02$, dynamics learning rate $0.01$,
$w_{\mathrm{ctrl}} = 4.0$, $w_{\mathrm{sec}} = 2.0$, $\eta_H = 0.001$.

| Control | Accuracy | Required |
|---|---:|---:|
| Steering X | 99.723% | 99% |
| Steering Y | 99.695% | 99% |
| Rudder | 99.807% | 99% |
| Throttle | 99.379% | 99% |

| Instrument | Accuracy | Required |
|---|---:|---:|
| ASI | 99.744% | 95% |
| VSI | 99.329% | 95% |
| ALT | 99.256% | 95% |
| HEAD | 99.435% | 95% |
| PITCH | 99.660% | 95% |
| BANK | 99.700% | 95% |
| RPM | 99.808% | 95% |

All four controls meet the 99% target and all seven instruments meet the
95% target. The full test suite reports **763 checks passed, 0 failed**.

---

## 9. Reproducibility and Scope

The implementation lives in:

- `src/brain/tensors/delta.ts` — delta terms, history, rules, and
  `DeltaRuleTensor`.
- `src/app/lesson-samples.ts` — delta channel sets, feature construction,
  chain-rule gradient, and lesson dataset recording.
- `src/app/boot-curriculum.ts` — policy/dynamics training and evaluation.
- `test/brain-delta.test.ts` — translation invariance, unknown gaps, rule
  firing, and tensor frame tests.
- `test/brain-comprehensive-e2e.test.ts` — full-flight acceptance gate.

The ten live Astra perception tensors keep their existing absolute
classification axes (for example `PitchClass` and `AltitudeBand`). The
deltifying architecture is the learned Stage A lesson path and the
reusable `DeltaRuleTensor` surface; wiring additional live tensors to
delta rule banks is a separate integration step.

### Clock note

The simulator physics clock is the golden-frozen 50 Hz ($20$ ms) clock.
All deltas in this paper use lag $\ell$ in simulation ticks; a 2 ms
sampling cadence would require changing the physics clock and re-freezing
the golden baseline. The delta architecture itself is clock-agnostic: at
500 Hz, lag $\ell = 1$ would be 2 ms.
