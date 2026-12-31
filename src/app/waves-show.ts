/**
 * The drone attack, LIVE: the swarm's sortie as a conveyor of PAIRS.
 *
 * Drones do NOT appear from nowhere: every PAIR LIFTS OFF FROM THE
 * RUNWAY — both drones ON the lane, the runway's width split into two
 * halves, each seat at the centre of its own half — and the next pair
 * rolls five seconds behind it from the same threshold, pair after
 * pair, forever, no waves. Each drone flies the
 * attack mission (learning/mission.ts): the instructor's own
 * departure (roll, rotate, the straight climb out of ground effect),
 * the split ON THE CLIMB onto HSI ±45° (the left seat the left
 * flank, the right seat the right flank), the climb-out in the flank
 * to 3000 ft, the level moment in the flank, the ATTACK —
 * the converging steep descending turns down to 500 ft onto the tank
 * below — the rally's climbing turns up to 1500 ft, the spin own side
 * and recover, and then THE WILL DECIDES: the drone's own brain takes
 * the controls in free flight for whatever its tensor memory wants
 * next. The repetition of the scenario is the conveyor itself.
 *
 * The flock has a SINGULARITY BRAIN: besides each drone's own
 * tensors, the swarm maintains one shared SINGULARITY TENSOR
 * (learning/singularity.ts), updated every round from every drone any
 * other drone can reach within two hops of the live mesh, and shared
 * back — and its SUPER-GOAL (the mission leg the plurality flies)
 * keeps the whole carpet in formation: a drone that falls behind is
 * pulled forward onto the formation's leg at the next safe boundary.
 * When one dies its memory shard leaves the flock and it screams its
 * tensor to whoever is still connected enough to hear.
 *
 * Every drone flies the ONE Aircraft class (physics/aircraft.ts) — the
 * same machine the flight school flies. The scene holds every drone
 * alive right now plus the fresh crash sites; the aircraft dropdown
 * lists them all and the panel shows the selected one.
 */
import { NumpyPcg64 } from "../core/rng.js";
import { Vec3 } from "../core/vec.js";
import { deriveGustSeed } from "../physics/gusts.js";
import { Flock } from "../learning/flock.js";
import { FlightInstruments, EpisodeOutcome } from "../learning/instruments.js";
import { TRIM_SPEED } from "../learning/flight.js";
import {
  MissionFlight, MISSION_AREA_M, DRONE_ATTACK_MISSION, type MissionToken,
} from "../learning/mission.js";
import { SingularityTensor, type SingularityMember } from "../learning/singularity.js";
import { SYLLABUS } from "../learning/school.js";
import type { TensorStateView } from "../learning/servo-tensor.js";
import {
  cloneUnifiedSnapshot, type UnifiedNetworkSnapshot,
} from "../brain/learning/unified-network.js";
import type { AiPilot } from "../learning/pilot.js";
import { Scene, type SceneAircraft } from "./scene.js";
import type { Aircraft } from "../physics/aircraft.js";
import {
  hudDelta, readoutOf, meanReadoutOf, type HudDelta,
} from "./hud-delta.js";
import type { ControlMode } from "../learning/guardian.js";
import { RUNWAY } from "./land.js";
import { ControlTrace, surfaceAoAsFromDiag } from "./control-trace.js";
import { AstraMonitor } from "./astra-monitor.js";
import { DEFAULT_PROFILE } from "../brain/config/profile.js";
import { LandscapeCollision } from "./landscape-collision.js";
import { resolveSeating, studentValue } from "./seating.js";

/** The sky holds at most this many living drones: a new pair lifts off
 * only when the sky has room for both of its seats (40 alive —
 * nothing lifts off; 39 — the pair waits for a drone to die). */
export const DRONE_CAP = 40;
export const PAIR_EPSILON = 0.05;
/** THE RUNWAY SEATS: both drones of a pair start ON the runway — the
 *  lane's width is split into two halves and each seat sits at the
 *  CENTRE of its half (the left seat the left half's centre, the
 *  right seat the right half's). land.ts's RUNWAY is the one source
 *  of truth for the lane's geometry: the seats follow whatever the
 *  runway is. */
export const PAIR_SEAT_Y = 0.5;
/** Every pair starts at the SAME threshold — the five-second launch
 *  interval IS the trail (real runway ops: the pair before is rolling
 *  or flying by the time the next one lines up). */
const LAUNCH_X = RUNWAY.near + 50.0;
/** The pair launch cadence, seconds — the first pair lifts off at
 *  once, the next rolls five seconds behind it, pair after pair. */
export const PAIR_LAUNCH_EVERY = 5.0;
/** The SingularityTensor's update round, ticks (1 s): the swarm speaks
 *  into the shared vessel, the vessel shares back, and the super-goal
 *  pulls whoever fell behind. */
const SINGULARITY_ROUND_TICKS = 100;
/** Drones connect to every other drone within this range, metres —
 *  the swarm's mesh, every nearby pair. */
export const LINK_RANGE = 180.0;
const TRAIL_CAP = 1200;
const DT = 1.0 / 100.0;

/** One drone of the conveyor: its pair, seat, brain, machine, life. */
interface ConveyorDrone {
  readonly pair: number;
  readonly pilot: AiPilot;
  readonly flight: MissionFlight;
  readonly entry: SceneAircraft;
  /** The seated model source (canonical for pairs 0..2, clone after). */
  readonly modelSnapshot: UnifiedNetworkSnapshot | null;
  /** This drone's own working whole-model copy. */
  workingModel: UnifiedNetworkSnapshot | null;
  /** Sticky PIC / Second Seat dropdown choices for this drone. */
  picChoice: string;
  secondSeatChoice: string;
}

/** The swarm's connections right now: every live pair within range. */
export interface SwarmLink {
  a: SceneAircraft;
  b: SceneAircraft;
}

/** One seat's default pilot model for the pair conveyor. */
export type DroneSeatPilot = "instructor" | "ai" | "student";

export interface DroneSeat {
  readonly pilot: DroneSeatPilot;
  readonly studentNumber: number | null;
  readonly label: string;
  readonly controlsMode: ControlMode;
}

/** The pair/seat seating rule: pair 0 = Instructor (left) + AI (right);
 *  later pairs seat (Student 1, Student 2), (Student 3, Student 4), …
 *  wrapping forever. Pure so Node tests can verify the sequence. */
export function droneSeatFor(pair: number, flankSign: number,
                             studentCount: number): DroneSeat {
  const left = flankSign < 0.0;
  if (pair === 0) {
    return left
      ? { pilot: "instructor", studentNumber: null,
          label: "Instructor", controlsMode: "instructor" }
      : { pilot: "ai", studentNumber: null,
          label: "AI", controlsMode: "ai" };
  }
  if (studentCount <= 0) {
    return left
      ? { pilot: "ai", studentNumber: null,
          label: "AI", controlsMode: "ai" }
      : { pilot: "ai", studentNumber: null,
          label: "AI", controlsMode: "ai" };
  }
  const pairCount = Math.max(1, Math.ceil(studentCount / 2));
  const pairIndex = (pair - 1) % pairCount;
  let number = pairIndex * 2 + (left ? 1 : 2);
  if (number > studentCount) {
    number = 1;   // odd pool: the unpaired seat wraps to Student 1
  }
  return {
    pilot: "student", studentNumber: number,
    label: `Student ${number}`, controlsMode: "ai",
  };
}

/** The drone attack, live — see the file header. */
export class WavesShow {
  readonly scene = new Scene();
  private readonly collision = new LandscapeCollision();
  private readonly flock = new Flock();
  private readonly instruments = new FlightInstruments(TRIM_SPEED);
  /** The swarm's master dice: flock inheritance, and each new drone's
   *  own stream drawn from it at spawn. */
  private readonly rng: NumpyPcg64;
  /** Whole-model instances: AI (0) and Student 1..N, snapshotted at
   *  construction. First 3 pairs seat the stored originals; later pairs
   *  receive fresh cloneUnifiedSnapshot() copies. */
  private readonly aiSnapshot: UnifiedNetworkSnapshot | null;
  private readonly studentSnapshots: readonly UnifiedNetworkSnapshot[];
  private simTime = 0.0;
  private nextPairAt = 0.0;
  /** The next pair's number (0-based; the first pair is 0). */
  private nextPair = 0;
  private readonly drones: ConveyorDrone[] = [];
  /** The selected drone's 10 ms control trace for the plots panel. */
  readonly controlTrace = new ControlTrace();
  private traceDrone: ConveyorDrone | null = null;
  private readonly tensorMonitor: AstraMonitor;
  /** THE SINGULARITY BRAIN — the one shared tensor the flock maintains
   *  together, and its super-goal over the formation. */
  private readonly singularity = new SingularityTensor();
  private roundTick = 0;
  /** Fallback control mode for a seat without its own default — the
   *  scenario's PIC default is Player, while each seated role sets its
   *  own mode (Instructor/AI/Student). */
  readonly defaultControlsMode: ControlMode = "player";

  constructor(seed: { state: string; inc: string },
              aiBrain?: UnifiedNetworkSnapshot | null,
              studentBrains: readonly UnifiedNetworkSnapshot[] = []) {
    this.rng = new NumpyPcg64(BigInt(seed.state), BigInt(seed.inc));
    this.aiSnapshot = aiBrain == null ? null : cloneUnifiedSnapshot(aiBrain);
    this.tensorMonitor = new AstraMonitor(DEFAULT_PROFILE, undefined,
      undefined, aiBrain ?? null);
    this.studentSnapshots = studentBrains.map((snapshot) =>
      cloneUnifiedSnapshot(snapshot));
    this.launchPair();
    this.nextPairAt = PAIR_LAUNCH_EVERY;
  }

  /** The 5 stored model copies (AI + Student 1..N). */
  get modelSnapshots(): readonly (UnifiedNetworkSnapshot | null)[] {
    return [this.aiSnapshot, ...this.studentSnapshots];
  }

  /** The selected drone's seated model snapshot (for AstraMonitor). */
  get selectedModelSnapshot(): UnifiedNetworkSnapshot | null {
    const current = this.scene.current;
    if (current === null) return null;
    const drone = this.drones.find((d) => d.entry === current
      && d.flight.episodeOutcome === null);
    return drone?.workingModel ?? null;
  }

  /** How many pairs have lifted off so far. */
  get pairCount(): number {
    return this.nextPair;
  }

  get simSeconds(): number {
    return this.simTime;
  }

  /** Drones still flying right now. */
  get aliveCount(): number {
    return this.drones.filter((d) => d.flight.episodeOutcome === null).length;
  }

  /** The living flock — the swarm's distributed brain. */
  get flockSize(): number {
    return this.flock.size;
  }

  get births(): number {
    return this.flock.births;
  }
  get obituaries(): number {
    return this.flock.obituariesHeard;
  }

  /** THE SUPER-GOAL — the mission leg the formation's plurality flies
   *  (the singularity's shared intent, the UI's status line). */
  get singularityGoal(): MissionToken {
    return this.singularity.superGoal;
  }

  /** The singularity's completed update rounds. */
  get singularityRounds(): number {
    return this.singularity.rounds;
  }

  /** THE AI STATE LOG's subject: the selected drone's tensor network
   *  view (whichever aircraft the panel shows; null while none fly). */
  get selectedStateView(): TensorStateView | null {
    const current = this.scene.current;
    if (current === null) {
      return null;
    }
    const drone = this.drones.find((d) => d.entry === current
                                    && d.flight.episodeOutcome === null);
    return drone === undefined ? null : drone.flight.stateView();
  }

  /** The Astra monitor's read-only subject for the selected flying drone. */
  get selectedMonitorSubject(): {
    aircraft: Aircraft; tick: number;
    missionName: string; phaseIndex: number;
  } | null {
    const current = this.scene.current;
    if (current === null) {
      return null;
    }
    const drone = this.drones.find((d) => d.entry === current
                                    && d.flight.episodeOutcome === null);
    return drone === undefined ? null : {
      aircraft: drone.entry.aircraft,
      tick: drone.flight.tick,
      missionName: DRONE_ATTACK_MISSION,
      phaseIndex: drone.flight.phaseIndex,
    };
  }

  private selectedLiveDrone(): ConveyorDrone | null {
    const current = this.scene.current;
    if (current === null) {
      return null;
    }
    return this.drones.find((d) => d.entry === current
      && d.flight.episodeOutcome === null) ?? null;
  }

  /** The PIC / Second Seat dropdowns for the SELECTED drone. Both are
   *  STICKY per drone: switching aircraft leaves each drone flying with
   *  the seats chosen for it, and its own seats show when selected again. */
  setSeating(pic: string, secondSeat: string): void {
    const drone = this.selectedLiveDrone();
    if (drone === null) {
      return;
    }
    const resolved = resolveSeating(pic, secondSeat);
    drone.picChoice = pic;
    drone.secondSeatChoice = secondSeat;
    drone.flight.setSeating(resolved.mode, resolved.secondSeatKind);
  }

  /** The selected drone's sticky seating (null when not a flying drone). */
  get selectedSeating(): { pic: string; secondSeat: string } | null {
    const drone = this.selectedLiveDrone();
    return drone === null ? null
      : { pic: drone.picChoice, secondSeat: drone.secondSeatChoice };
  }

  /** Legacy controls-mode facade: maps onto the two-seat selection. */
  setControlsMode(mode: ControlMode): void {
    const drone = this.selectedLiveDrone();
    if (drone === null) {
      return;
    }
    if (mode === "both-player") {
      this.setSeating("ai", "player");
    } else if (mode === "both-suggest") {
      this.setSeating("instructor", "none");
    } else if (mode === "both-guarded") {
      this.setSeating("ai", "none");
    } else {
      this.setSeating(mode, drone.secondSeatChoice);
    }
  }

  /** The selected drone's controls mode (null when it is not a flying
   *  drone — the dropdown shows nothing to change). */
  get selectedControlsMode(): ControlMode | null {
    const drone = this.selectedLiveDrone();
    return drone === null ? null : drone.flight.controlsMode;
  }

  /** Whether the instructor's hand is on the selected drone's levers
   *  right now (a guarded takeover included) — the status line. */
  get selectedInstructorAtControls(): boolean {
    const current = this.scene.current;
    if (current === null) {
      return false;
    }
    const drone = this.drones.find((d) => d.entry === current
                                    && d.flight.episodeOutcome === null);
    return drone !== undefined && drone.flight.instructorAtControls;
  }

  /** The AI log's delta column: the selected drone against the MEAN of
   *  the drone carpet (the swarm's centre of mass, in pilot's units;
   *  empty when the selected aircraft is not a flying drone). */
  get carpetDelta(): HudDelta | null {
    const current = this.scene.current;
    if (current === null) {
      return null;
    }
    const drone = this.drones.find((d) => d.entry === current
                                    && d.flight.episodeOutcome === null);
    if (drone === undefined || this.aliveCount < 2) {
      return null;
    }
    const carpet = meanReadoutOf(this.drones
      .filter((d) => d.flight.episodeOutcome === null)
      .map((d) => d.entry.aircraft));
    if (carpet === null) {
      return null;
    }
    return hudDelta(readoutOf(drone.entry.aircraft), carpet);
  }

  /** The wiki tab's scenario description (the waves). */
  get wiki(): {
    title: string; goal: string;
    elements: readonly string[]; goals: readonly string[];
  } {
    return {
      title: "drone attack waves",
      goal: "pairs lift off from the runway five seconds apart, fly " +
            "the attack mission — the split onto the flanks, the level " +
            "moment at 3000 ft, the converging steep descending attack " +
            "turns down to 500 ft, the rally's climbing turns up to " +
            "1500 ft, the spin own side and recover — and then the " +
            "will decides: the drone's own brain takes the controls in " +
            "free flight, in formation with the flock's " +
            "SingularityTensor: the one shared brain, updated from " +
            "every neighbour and every neighbour's neighbour",
      elements: ["roll", "rotate", "climb", "level off",
                "roll in", "turn (the split onto the flank)",
                "cruise (the level moment in the flank)",
                "roll in", "descending turn (the attack)",
                "descend (down to 500 ft)",
                "climbing turn (the rally)", "climb (to 1500 ft)",
                "stall entry", "drop wing", "spin",
                "opposite rudder", "dive",
                "cruise (level, then the will decides)"],
      goals: ["take off from the runway in pairs, five seconds apart",
              "climb out of ground effect, wings level",
              "split on the climb: the left column onto HSI-45, the " +
              "right onto HSI+45",
              "climb out in the flank to 3000 ft and level off",
              "fly level at 3000 ft — the moment in the flank",
              "attack: the left flank's steep descending turn right, " +
              "the right flank's steep descending turn left, down to " +
              "500 ft",
              "rally: the climbing turns onto HSI ±45 up to 1500 ft",
              "spin own side and recover",
              "fly level, and let the will decide the next steps",
              "act in formation with the singularity's super-goal",
              "keep the swarm's memory alive (the obituaries heard)"],
    };
  }

  /** The swarm's mesh: every live pair within LINK_RANGE. */
  links(): SwarmLink[] {
    const links: SwarmLink[] = [];
    for (let i = 0; i < this.drones.length; i++) {
      const a = this.drones[i];
      if (a.flight.episodeOutcome !== null) {
        continue;
      }
      for (let j = i + 1; j < this.drones.length; j++) {
        const b = this.drones[j];
        if (b.flight.episodeOutcome !== null) {
          continue;
        }
        if (withinRange(a.entry.aircraft.body.position,
                        b.entry.aircraft.body.position, LINK_RANGE)) {
          links.push({ a: a.entry, b: b.entry });
        }
      }
    }
    return links;
  }

  /**
   * Advance the swarm by one 100 Hz tick: every drone's life steps at
   * once, the dead scream once, and the next pair rolls onto the
   * runway five seconds behind the last — the conveyor never stops.
   */
  step(): void {
    this.simTime += DT;
    for (const drone of this.drones) {
      if (drone.flight.episodeOutcome !== null) {
        continue;                          // already ended: a crash site
      }
      if (drone.flight.step()) {
        this.sampleDrone(drone);
      } else {
        this.droneDied(drone);
      }
    }
    this.sampleSelectedTrace();
    this.pruneOldCrashSites();
    // THE SINGULARITY'S ROUND: the flock speaks into the shared tensor,
    // the shared tensor answers, and the super-goal pulls whoever has
    // fallen behind onto the formation's leg.
    this.roundTick += 1;
    if (this.roundTick >= SINGULARITY_ROUND_TICKS) {
      this.roundTick = 0;
      this.runSingularityRound();
    }
    // The cap: a pair lifts off only while the sky has room for BOTH
    // of its seats — 40 alive means nothing new rolls; the moment two
    // drones die, room opens and the next pair launches.
    if (this.simTime >= this.nextPairAt && this.aliveCount + 2 <= DRONE_CAP) {
      this.launchPair();
      this.nextPairAt += PAIR_LAUNCH_EVERY;
    }
  }

  /**
   * ONE SINGULARITY ROUND: the live members and their mesh go in, the
   * shared vessel is maintained from everyone another member can reach
   * within two hops, and the super-goal that comes out is conformed to
   * by every drone of the formation.
   */
  private runSingularityRound(): void {
    const live = this.drones
      .filter((d) => d.flight.episodeOutcome === null);
    if (live.length === 0) {
      return;
    }
    const mesh: Array<[number, number]> = [];
    for (let i = 0; i < live.length; i++) {
      for (let j = i + 1; j < live.length; j++) {
        if (withinRange(live[i].flight.aircraft.body.position,
                        live[j].flight.aircraft.body.position,
                        LINK_RANGE)) {
          mesh.push([i, j]);
        }
      }
    }
    const members: SingularityMember[] = live
      .map((d) => ({ pilot: d.pilot, token: d.flight.missionToken }));
    this.singularity.updateRound(members, mesh, this.rng);
    for (const drone of live) {
      drone.flight.conform(this.singularity.superGoal);
    }
  }

  /**
   * ONE PAIR LIFTS OFF FROM THE RUNWAY: two drones abreast — the left
   * seat the left flank's column, the right seat the right flank's —
   * in trail behind the pair before, assembled as mosaics of what the
   * living still remember, and each one flying the attack mission from
   * its own takeoff roll. The conveyor never stops: pair after pair,
   * five seconds apart, as long as the sky has room for both seats.
   */
  private launchPair(): void {
    const pair = this.nextPair++;
    for (const flankSign of [-1.0, 1.0]) {
      // The drone's own dice, drawn from the swarm's master stream: its
      // brain and its exploration are its own, deterministic and
      // replayable.
      const state = this.rng.draw64();
      const inc = this.rng.draw64();
      const pilot = MissionFlight.pilot(new NumpyPcg64(state, inc));
      const seat = droneSeatFor(pair, flankSign,
        this.studentSnapshots.length);
      const picChoice = seat.pilot === "instructor" ? "instructor"
        : seat.pilot === "student" && seat.studentNumber !== null
          ? studentValue(seat.studentNumber) : "ai";
      const secondSeatChoice = "none";
      const resolved = resolveSeating(picChoice, secondSeatChoice);
      const storedSource = seat.pilot === "ai" ? this.aiSnapshot
        : seat.pilot === "student"
          ? this.studentSnapshots[(seat.studentNumber ?? 1) - 1]
            ?? this.aiSnapshot
          : null;
      // First 3 pairs seat the stored original model; from the 4th pair
      // onward every drone gets a fresh clone of that stored original.
      const modelSnapshot = storedSource === null ? null
        : pair <= 2 ? storedSource : cloneUnifiedSnapshot(storedSource);
      const workingModel = modelSnapshot === null ? null
        : cloneUnifiedSnapshot(modelSnapshot);
      // Whole-model contract for the drone pilot: extract/inherit operate
      // on this drone's own independent working copy (never the stored
      // model snapshot, source model, or another drone).
      const baseInherit = pilot.inherit.bind(pilot);
      if (workingModel !== null) {
        (pilot as unknown as {
          extract: () => UnifiedNetworkSnapshot;
          inherit: (snapshot: UnifiedNetworkSnapshot | unknown) => void;
        }).extract = () => cloneUnifiedSnapshot(workingModel);
        (pilot as unknown as {
          inherit: (snapshot: UnifiedNetworkSnapshot | unknown) => void;
        }).inherit = (snapshot: unknown) => {
          if (snapshot !== null && typeof snapshot === "object"
              && "executiveWeights" in snapshot) {
            const replacement = cloneUnifiedSnapshot(
              snapshot as UnifiedNetworkSnapshot);
            Object.assign(workingModel, replacement);
          } else {
            baseInherit(snapshot as never);
          }
        };
      }
      this.flock.seedNewborn(pilot, this.rng);
      this.flock.enroll(pilot);
      // THE PAIR SEAT: both drones ON the runway — the lane split into
      // two halves, each seat at the centre of its own half, both at
      // the same threshold (the launch interval is the trail).
      // Right-handed FLU: +Y is left, so the left seat (−1) lies at +Y.
      const position = new Vec3(LAUNCH_X,
        -flankSign * RUNWAY.half * PAIR_SEAT_Y, SYLLABUS.runwayM);
      const flight = new MissionFlight(pilot, this.instruments, pair, {
        flankSign,
        startPosition: position,
        epsilonOverride: PAIR_EPSILON,
        mode: resolved.mode,
        secondSeatKind: resolved.secondSeatKind,
        worldHalfExtent: MISSION_AREA_M,
        collision: this.collision,
        gustSeed: deriveGustSeed(pair + 1,
          flankSign < 0 ? "drone-left" : "drone-right"),
      });
      const entry = this.scene.add({
        label: `Pair ${pair + 1} \u00b7 ${flankSign < 0.0 ? "left" : "right"}`
          + ` \u00b7 ${seat.label}`,
        aircraft: flight.aircraft,
        hand: { choices: null, fresh: false },
        trail: [{ x: position.x, y: position.y, z: position.z }],
        flying: true,
        dead: false,
      });
      this.drones.push({
        pair, pilot, flight, entry, modelSnapshot, workingModel,
        picChoice, secondSeatChoice,
      });
    }
  }

  /** A drone's life ended: its shard leaves the brain and it screams
   *  its tensor to whoever is still connected to hear it. */
  private droneDied(drone: ConveyorDrone): void {
    const outcome = drone.flight.episodeOutcome;
    drone.entry.flying = false;
    drone.entry.dead = outcome !== null && died(outcome);
    drone.entry.sunk = outcome === EpisodeOutcome.SUNK;
    drone.entry.outOfBounds = outcome === EpisodeOutcome.OUT_OF_BOUNDS;
    if (drone.entry.dead) {
      this.flock.reap(drone.pilot);
      this.flock.broadcastObituary(drone.pilot, this.rng);
    }
  }

  /** Keep the sky honest: drones whose life ended (crashed or flew out
   *  of the area) leave the scene once their pair is a few pairs behind
   *  the newest — the living fly on, and the scene shows the world as
   *  it is now. Their memory shard lives on in the flock, whatever it
   *  was. */
  private pruneOldCrashSites(): void {
    const oldestKept = this.nextPair - 6;
    for (let i = this.drones.length - 1; i >= 0; i--) {
      const drone = this.drones[i];
      if (drone.pair < oldestKept && drone.flight.episodeOutcome !== null) {
        this.scene.remove(drone.entry);
        this.drones.splice(i, 1);
      }
    }
  }
  /** Record one 10 ms frame of the selected drone's instructor/AI trace. */
  private sampleSelectedTrace(): void {
    const current = this.scene.current;
    const drone = current === null ? undefined
      : this.drones.find((d) => d.entry === current
          && d.flight.episodeOutcome === null);
    if (drone === undefined) {
      return;
    }
    if (drone !== this.traceDrone) {
      this.traceDrone = drone;
      this.controlTrace.clear();
      this.tensorMonitor.resetChartState();
    }
    const flight = drone.flight;
    const outputs = this.tensorMonitor.sampleSeries(
      drone.entry.aircraft, flight.tick, DRONE_ATTACK_MISSION,
      flight.phaseIndex);
    this.controlTrace.sample(flight.tick, flight.picControls,
      flight.studentControls, outputs,
      surfaceAoAsFromDiag(drone.entry.aircraft.body.lastDiag));
  }

  /** The flying drone's truth onto its scene entry. */
  private sampleDrone(drone: ConveyorDrone): void {
    drone.entry.hand = drone.flight.handInputs;
    const position = drone.entry.aircraft.body.position;
    drone.entry.trail.push({ x: position.x, y: position.y, z: position.z });
    if (drone.entry.trail.length > TRAIL_CAP) {
      drone.entry.trail.shift();
    }
  }
}

/** The outcomes that end a drone dead: physical contact/water/bog only.
 *  Out-of-bounds is a bounded mission end, not a crash. */
function died(outcome: string): boolean {
  return outcome === EpisodeOutcome.CRASHED
    || outcome === EpisodeOutcome.SUNK;
}

/** Two drones are connected when they sit within the range. */
function withinRange(a: Vec3, b: Vec3, range: number): boolean {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const dz = a.z - b.z;
  return dx * dx + dy * dy + dz * dz <= range * range;
}
