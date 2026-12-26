/**
 * AiPilot — the encapsulated tensor brain at the controls. Every tensor
 * lives inside; the outside world sees only flight, learning, opaque
 * brain tokens, and diagnostics.
 */
import type { NumpyPcg64 } from "../core/rng.js";
import {
  ServoPolicy, TensorNetwork, TensorContext, ELEMENT_FREE_FLIGHT,
  type NetworkDecision, type TensorStateView, type BrainSnapshot,
  type FiredTrace,
} from "./servo-tensor.js";
import type { PulseNeuron } from "./neurons.js";
import type { SenseReading } from "./instruments.js";
import type { Pilot, PilotSighting } from "./pilot-contracts.js";

/** The AI's own cadence when a caller does not say: 5 Hz, the frozen
 *  protocol's decision clock (school.ts's DECISION_EVERY is 20 ticks
 *  at 100 Hz — the same number; pilot.ts cannot import the school). */
const DEFAULT_DECISION_EVERY = 20;

/** THE HEBBIAN HALF'S AMPLITUDE — the in-flight credit's scale: a
 *  perfect match with the instructor teaches +0.5 across all eight
 *  tensors, a worst-case miss teaches −0.5 (the anti-Hebbian
 *  cancellation), everything between scales linearly. Half the error
 *  wave's own ±1 pump: the promote/cancel shapes the memory around
 *  what fired; the negated difference still owns the correction. */
const HEBBIAN_CREDIT = 0.5;

/**
 * THE BRAIN'S TOKEN — an opaque snapshot of everything the AI has
 * learned. Outside code passes it around (the boot trainer's
 * transplant, the classroom's graduate, the swarm's newborn) but never
 * looks inside: whatever tensors the brain holds, the token is what
 * travels. When the tensors inside change, this alias changes with
 * them — silently.
 */
export type AiBrainState = BrainSnapshot;

/** What an AiPilot is constructed from: its dice, its decision
 *  cadence, its hands-off reflex, and its starting intention. */
export interface AiPilotOptions {
  /** The AI's own dice — the network's per-tensor streams and the
   *  exploration draw all come from here, deterministically. */
  readonly seedRng: NumpyPcg64;
  /** Decision windows per decision (20 ticks at 100 Hz = the frozen
   *  5 Hz protocol). */
  readonly decisionEvery?: number;
  /** The hands-off reflex between windows (the stick springs toward
   *  neutral). */
  readonly spring: (commands: Float64Array, dt: number) => Float64Array;
  /** The intention the brain starts holding. */
  readonly startElementId?: number;
  /** The exploration rate (defaults to the policy's own). */
  readonly epsilon?: number;
}

/** The AI's per-tensor live key counts — the boot dialog's cube fills.
 *  A DIAGNOSTIC view, not the tensors: names follow the brain's
 *  layout and change with it, inside this file. */
export interface AiBrainCounts {
  readonly location: number;
  readonly energy: number;
  readonly flight: number;
  readonly controls: number;
  readonly leftSkill: number;
  readonly rightSkill: number;
  readonly goal: number;
  readonly servo: number;
}

/** The last decision's summary — what the outside world may know of
 *  what the AI decided: the element it claims, and whether it acted.
 *  Never the observation key, never the cells. */
export interface AiIntent {
  readonly elementId: number;
  readonly acted: boolean;
}

/**
 * THE AI — THE TENSOR BRAIN AT THE CONTROLS, FULLY ENCAPSULATED.
 *
 * Every tensor lives INSIDE: the memory (the policy), the pulsating
 * network, the error neurons — nothing outside ever sees one. The
 * pilot reads the machine's signals (the sighting's sensed panels —
 * the instruments' and the controls' own state), decides one window
 * at a time, and operates the controls through the single method
 * call (the commands it returns reach the machine's own input
 * method). The outside world knows four things about it:
 *
 *  - IT FLIES: step / relax (the Pilot contract), decide / applyTo
 *    (the pair controllers' suggestion path);
 *  - IT LEARNS: learnFromInstructor (the error wave), observeDemo /
 *    observeTransition (the classroom's demonstration stamps),
 *    credit / settle (its own decisions' reinforcement);
 *  - ITS BRAIN TRAVELS AS A TOKEN: inherit / extract / weaveWith /
 *    blendFrom (and the lifecycle: installPriors, consolidate,
 *    prune, setExploration);
 *  - IT REPORTS: stateView (the AI state log), choices (the panel's
 *    direction grid), lastIntent (the claimed element), counts (the boot
 *    dialog's cubes).
 *
 * Because the tensors are inside, WHATEVER tensors the brain should
 * hold can be swapped in — one file changes, nothing outside does.
 */
export class AiPilot implements Pilot {
  /** THE MEMORY AND THE NETWORK — private: the tensors are this
   *  class's own business, and nobody else's. */
  private readonly policy = new ServoPolicy();
  private readonly network: TensorNetwork;
  /** The demonstration's own recurrent context — the demo stamps
   *  observe with (its previous codes, its skill bins), separate
   *  from the flight runtime below. */
  private readonly demoContext = new TensorContext(ELEMENT_FREE_FLIGHT);
  private readonly rng: NumpyPcg64;
  private readonly decisionEvery: number;
  private readonly spring: (commands: Float64Array,
                             dt: number) => Float64Array;
  private lastDecision: NetworkDecision | null = null;
  private lastChoices: Int32Array | null = null;
  /** The AI's own proposed levers, held between its 5 Hz decisions —
   *  the AI line of the 10 ms control trace. */
  private commanded: Float64Array | null = null;
  /** Whether the AI's own hands are on the levers — the pair
   *  controllers tell it (the instructor's hands mean the AI's
   *  suggestion earns no flight credit). */
  private handsOn = true;
  /** The AI's own recent decisions, awaiting their flight's reward:
   *  each entry is WHAT FIRED that window (the Hebbian rule's
   *  observation), not just the servo's key. */
  private readonly recent: FiredTrace[] = [];

  constructor(options: AiPilotOptions) {
    this.rng = options.seedRng;
    this.decisionEvery = options.decisionEvery ?? DEFAULT_DECISION_EVERY;
    this.spring = options.spring;
    this.network = new TensorNetwork(this.policy,
      options.startElementId ?? ELEMENT_FREE_FLIGHT, this.rng);
    if (options.epsilon !== undefined) {
      this.policy.epsilon = options.epsilon;
    }
  }

  /** A fresh brain jar — the boot graduate, the classroom's
   *  beginner, the singularity's vessel: constructed, never flown by
   *  its own step, inherited from and blended into. */
  static fresh(seedRng: NumpyPcg64): AiPilot {
    return new AiPilot({ seedRng, spring: (commands) => commands });
  }

  // --- FLYING (the Pilot contract) ---------------------------------------

  /** Whether the decision window opens this tick. */
  windowOpen(tick: number): boolean {
    return tick % this.decisionEvery === 0;
  }

  /**
   * ONE DECISION WINDOW: sense, decide — the suggestion. The AI
   * always decides when the window opens (its own learning and the
   * state log live on it, whoever's hands fly); when its own hands
   * are on the levers the decision joins its reinforcement's recent
   * window. Between windows a no-op.
   */
  decide(sighting: PilotSighting): void {
    if (!this.windowOpen(sighting.tick)) {
      return;
    }
    this.lastDecision = this.network.decide(sighting.goalId,
      sighting.sense, sighting.candidates, this.rng);
    this.lastChoices = this.lastDecision.actions;
    // A suggestion-only decision still has its own lever targets; keep
    // them advancing even though they do not reach the aircraft.
    if (!this.handsOn) {
      this.commanded = this.policy.commandFrom(
        this.commanded ?? new Float64Array(4), this.lastChoices);
    }
    // Every window with its own hands on the levers joins the
    // reinforcement's eligibility — holds included (the sensors', the
    // goal's and the panels' co-active cells teach on hold windows
    // too; the servo's part of the trace skips its null command).
    if (this.handsOn) {
      this.recent.push(this.lastDecision.trace);
      if (this.recent.length > 10) {
        this.recent.shift();
      }
    }
  }

  /** The AI's hands: drive the levers toward the decision's stops. */
  applyTo(commands: Float64Array): Float64Array {
    const decision = this.lastDecision;
    if (decision !== null && decision.acted) {
      const applied = this.policy.commandFrom(commands, decision.actions);
      this.commanded = Float64Array.from(applied);
      return applied;
    }
    return commands;
  }

  step(sighting: PilotSighting, commands: Float64Array): Float64Array {
    // One decision, one lever step per window — never per tick.
    if (!this.windowOpen(sighting.tick)) {
      return commands;
    }
    this.decide(sighting);
    // THE MIXED LEARNING, EVERY SOLO WINDOW: the twin instructor's
    // shadow lesson rides in the sighting (the pair controllers teach
    // through learnFromInstructor instead). The error wave — the
    // backpropagation half — teaches the CORRECT cells upstream; its
    // returned error size is the Hebbian half's credit: matching the
    // instructor promotes what fired (all eight tensors), deviating
    // from it cancels the noise.
    if (sighting.teaching !== null) {
      const error = this.network.teach(sighting.teaching.elementId,
        sighting.teaching.actions, sighting.epoch);
      this.credit(HEBBIAN_CREDIT * (1.0 - 2.0 * error), sighting.epoch);
    }
    return this.applyTo(commands);
  }

  relax(commands: Float64Array, dt: number): Float64Array {
    return this.spring(commands, dt);
  }

  get heldByInstructor(): boolean {
    return false;
  }

  // --- LEARNING ------------------------------------------------------------

  /** The guided modes' learning: the instructor's element and levers
   *  against the AI's own decision — the error wave, every window. */
  learnFromInstructor(sighting: PilotSighting): void {
    if (!this.windowOpen(sighting.tick) || sighting.teaching === null) {
      return;
    }
    this.network.teach(sighting.teaching.elementId,
                       sighting.teaching.actions, sighting.epoch);
  }

  /** Credit the AI's own recent decisions with the flight's earned
   *  reward (decaying eligibility). A no-op with no own decisions. */
  credit(reward: number, epoch: number): void {
    if (this.recent.length === 0) {
      return;
    }
    this.policy.reinforce(this.recent, reward, epoch);
  }

  /** The flight's epilogue: the final reinforcement of its own recent
   *  decisions, once. A crash or a stall teaches −2; reaching the
   *  horizon still flying teaches +0.5; anything else ends neutral. */
  settle(outcome: string | null, epoch: number): void {
    if (outcome === "crashed" || outcome === "stalled") {
      this.policy.reinforce(this.recent, -2.0, epoch);
    } else if (outcome === null) {
      this.policy.reinforce(this.recent, 0.5, epoch);
    }
  }

  /** THE CLASSROOM'S DEMONSTRATION STAMP: the instructor's lesson,
   *  watched and remembered — the sensors' classes under the
   *  demonstration's own recurrence, the goal's transition, the
   *  decided levers. Returns the situation bus state it landed at. */
  observeDemo(goalId: number, elementId: number, sense: SenseReading,
              actions: ArrayLike<number>, epoch: number,
              amount = 1.0): number {
    return this.policy.imprint(goalId, elementId, sense, actions,
                               this.demoContext, amount, epoch);
  }

  /** The goal tensor's TRANSITION stamp: the demonstration moved from
   *  (element, situation) to the next element. */
  observeTransition(goalId: number, fromElementId: number, situation: number,
                    toGoalId: number, toElementId: number, epoch: number,
                    amount = 1.0): void {
    this.policy.stampTransition(goalId, fromElementId, situation,
                                toGoalId, toElementId, amount, epoch);
  }

  // --- THE BRAIN'S LIFECYCLE (opaque tokens in, opaque tokens out) ---------

  /** A fresh flight over the same memory: the runtime resets (the
   *  recurrence starts clean), the memory persists untouched. The
   *  flights call this as they take the brain up. */
  beginFlight(startElementId: number): void {
    this.network.beginFlight(startElementId);
    this.lastDecision = null;
    this.lastChoices = null;
    this.recent.length = 0;
  }

  /** The exploration rate (epsilon-greedy over its own options). */
  get exploration(): number {
    return this.policy.epsilon;
  }

  setExploration(rate: number): void {
    this.policy.epsilon = rate;
  }

  /** Overwrite the brain with a token (the boot transplant, the
   *  classroom's graduate, a parent's weave). */
  inherit(state: AiBrainState): void {
    this.policy.restore(state);
  }

  /** Copy the whole brain out as a token. */
  extract(): AiBrainState {
    return this.policy.snapshot();
  }

  /**
   * GENETIC CROSS-OVER: a child's brain woven from this brain and
   *  another's — each memory cell from either parent, the dice
   *  deciding, the error-neuron signs inherited the same way. A
   *  clone when both parents are one. The weaving is the brain's own
   *  business; the boot trainer only asks.
   */
  weaveWith(other: AiPilot, rng: NumpyPcg64): AiBrainState {
    return weaveBrains(this.policy.snapshot(), other.policy.snapshot(), rng);
  }
  /**
   * THE SWARM'S MEMORY PRIMITIVE: blend a random subset of a donor's
   * memory into this brain at the given rate — the flock's births
   * and death screams, the singularity's rounds. One law, one
   * implementation, and it lives inside the brain.
   */
  blendFrom(donor: AiPilot, rng: NumpyPcg64, rate: number,
            share: number): void {
    const pairs: Array<[PulseNeuron, PulseNeuron]> = [
      [this.policy.locationTensor, donor.policy.locationTensor],
      [this.policy.energyTensor, donor.policy.energyTensor],
      [this.policy.flightTensor, donor.policy.flightTensor],
      [this.policy.controlsTensor, donor.policy.controlsTensor],
      [this.policy.leftSkillTensor, donor.policy.leftSkillTensor],
      [this.policy.rightSkillTensor, donor.policy.rightSkillTensor],
      [this.policy.goalTensor, donor.policy.goalTensor],
      [this.policy.servoTensor, donor.policy.servoTensor],
    ];
    for (const [mine, theirs] of pairs) {
      // Insertion order, like the Python dict.
      const keys = [...theirs.values.keys()];
      if (keys.length === 0) {
        continue;
      }
      const count = Math.max(1, Math.trunc(keys.length * share));
      const chosen = rng.choice(keys.length, count);
      for (const index of chosen) {
        AiPilot.mergeKey(mine, theirs, keys[index], rate);
      }
    }
  }

  /** Newest-layer merge of one key, the station law without the
   *  station: the recipient's freshest slot blends toward the donor's
   *  newest layer, two-way, exactly the flock's Python law. */
  private static mergeKey(recipient: PulseNeuron, donor: PulseNeuron,
                          keyIndex: number, rate: number): void {
    const donorEpochs = donor.epochs.get(keyIndex)!;
    let newest = 0;
    for (let layer = 1; layer < donorEpochs.length; layer++) {
      if (donorEpochs[layer] > donorEpochs[newest]) {
        newest = layer;
      }
    }
    const recipientLayers = recipient.values.get(keyIndex);
    if (recipientLayers !== undefined) {
      const donorLayers = donor.values.get(keyIndex)!;
      // float32 semantics exactly like NumPy scalar math:
      // diff is float32; rate * diff is float64; the store rounds to float32.
      const diff = Math.fround(donorLayers[newest] - recipientLayers[0]);
      recipientLayers[0] = Math.fround(recipientLayers[0] + rate * diff);
      recipient.epochs.get(keyIndex)![0] = 0;
      return;
    }
    recipient.values.set(keyIndex, Float32Array.from(donor.values.get(keyIndex)!));
    recipient.epochs.set(keyIndex, Int32Array.from(donorEpochs));
  }

  /** The brain's own prior wiring (the pre-training's sensible
   *  companies), imposed as floors with this brain's own jitter. */
  installPriors(epoch: number, rng: NumpyPcg64): void {
    this.policy.installPriors(epoch, rng);
  }

  /** The post-repetition signal-processing pass (noise → Gaussian →
   *  Haar → threshold → de-Haar) over what the training fired. */
  consolidate(epoch: number, rng: NumpyPcg64): void {
    this.policy.consolidate(epoch, rng);
  }

  /** Forget: memory cells nobody has re-fired within the span die. */
  prune(beforeEpoch: number): number {
    return this.policy.prune(beforeEpoch);
  }

  // --- REPORTING (the UI and the flights' questions) ------------------------

  /** THE AI STATE LOG's subject: the brain's live snapshot. */
  get stateView(): TensorStateView {
    return this.network.stateView();
  }

  /** The AI's last per-channel choices (the panel's direction grid). */
  get choices(): Int32Array | null {
    return this.lastChoices;
  }

  /** The AI's own proposed lever targets, for the 10 ms trace. A copy:
   *  the AI's state stays its own business. */
  get commandedControls(): Float64Array {
    return this.commanded === null
      ? new Float64Array(4) : Float64Array.from(this.commanded);
  }

  /** The last decision's summary: the element the AI claims, and
   *  whether it acted. Never the key, never the cells. */
  get lastIntent(): AiIntent | null {
    const decision = this.lastDecision;
    return decision === null ? null
      : { elementId: decision.elementId, acted: decision.acted };
  }

  /** The brain's live key counts, per tensor (the boot dialog's
   *  cubes). A diagnostic view, honestly named for what the brain
   *  holds today. */
  counts(): AiBrainCounts {
    return {
      location: this.policy.locationTensor.storedCombinations,
      energy: this.policy.energyTensor.storedCombinations,
      flight: this.policy.flightTensor.storedCombinations,
      controls: this.policy.controlsTensor.storedCombinations,
      leftSkill: this.policy.leftSkillTensor.storedCombinations,
      rightSkill: this.policy.rightSkillTensor.storedCombinations,
      goal: this.policy.goalTensor.storedCombinations,
      servo: this.policy.servoTensor.storedCombinations,
    };
  }

  /** The brain's total stored key count. */
  get storedCombinations(): number {
    return this.policy.storedCombinations;
  }

  /** The hands truth — the pair controllers set it (whose hands fly
   *  decides whose decisions earn flight credit). */
  markHands(on: boolean): void {
    this.handsOn = on;
  }
}

/** The brain tensors the genetic operators walk (snapshot key order). */
const BRAIN_TENSORS = ["location", "energy", "flight", "controls",
  "leftSkill", "rightSkill", "goal", "servo"] as const;

/**
 * GENETIC CROSS-OVER over brain tokens: each memory cell from either
 * parent, the dice deciding; error-neuron signs inherit the same way.
 * A clone when both parents are one token. This is the one crossover
 * law — `AiPilot.weaveWith` and the genetic classroom both ask it.
 */
export function weaveBrains(snapA: AiBrainState, snapB: AiBrainState,
                            rng: NumpyPcg64): AiBrainState {
  const merged: Record<string, { values: Map<number, Float32Array>;
                                 epochs: Map<number, Int32Array> }> = {};
  for (const tensor of BRAIN_TENSORS) {
    const a = snapA[tensor], b = snapB[tensor];
    const values = new Map<number, Float32Array>();
    const epochs = new Map<number, Int32Array>();
    for (const [key, layers] of a.values) {
      const fromB = rng.uniform() < 0.5 && b.values.has(key);
      values.set(key, Float32Array.from(
        fromB ? b.values.get(key)! : layers));
      epochs.set(key, Int32Array.from(
        fromB ? b.epochs.get(key)! : a.epochs.get(key)!));
    }
    for (const [key, layers] of b.values) {
      if (!values.has(key) && rng.uniform() < 0.5) {
        values.set(key, Float32Array.from(layers));
        epochs.set(key, Int32Array.from(b.epochs.get(key)!));
      }
    }
    merged[tensor] = { values, epochs };
  }
  return {
    location: merged.location!, energy: merged.energy!,
    flight: merged.flight!, controls: merged.controls!,
    leftSkill: merged.leftSkill!, rightSkill: merged.rightSkill!,
    goal: merged.goal!, servo: merged.servo!,
    errorSigns: snapA.errorSigns.map((sign, i) =>
      rng.uniform() < 0.5 ? sign : snapB.errorSigns[i]),
  };
}

/** The genetic mutation's reach: fraction of learned weights jittered. */
export const MUTATION_RATE = 0.05;
/** Multiplicative jitter half-width (a weight moves within ±10%). */
export const MUTATION_JITTER = 0.10;
/** PulseNeuron weight range (all eight tensors share it). */
const WEIGHT_MIN = 0.0;
const WEIGHT_MAX = 5.0;

/**
 * THE GA's MUTATION: a small multiplicative jitter on a random fraction
 * of the learned weights, clamped to the neurons' weight range. Runs on
 * a copy — the parents' tokens are never touched.
 */
export function mutateBrain(state: AiBrainState, rng: NumpyPcg64,
                            rate: number = MUTATION_RATE,
                            jitter: number = MUTATION_JITTER): AiBrainState {
  const mutated: Record<string, { values: Map<number, Float32Array>;
                                  epochs: Map<number, Int32Array> }> = {};
  for (const tensor of BRAIN_TENSORS) {
    const snap = state[tensor];
    const values = new Map<number, Float32Array>();
    for (const [key, layers] of snap.values) {
      const copy = Float32Array.from(layers);
      for (let i = 0; i < copy.length; i++) {
        if (rng.uniform() < rate) {
          const factor = 1.0 + (rng.uniform() * 2.0 - 1.0) * jitter;
          copy[i] = Math.min(WEIGHT_MAX,
            Math.max(WEIGHT_MIN, copy[i] * factor));
        }
      }
      values.set(key, copy);
    }
    mutated[tensor] = { values, epochs: snap.epochs };
  }
  return {
    location: mutated.location!, energy: mutated.energy!,
    flight: mutated.flight!, controls: mutated.controls!,
    leftSkill: mutated.leftSkill!, rightSkill: mutated.rightSkill!,
    goal: mutated.goal!, servo: mutated.servo!,
    errorSigns: [...state.errorSigns],
  };
}
