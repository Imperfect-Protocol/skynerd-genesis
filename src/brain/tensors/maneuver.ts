/**
 * ManeuverTensor (M4): temporal manoeuvre / departure pattern from the
 * perception states over three configurable sim-time windows (short,
 * medium, long). Windows are sim seconds from the profile, never frame
 * counts. Pattern changes pass through a hysteresis/debounce gate so
 * labels do not flicker; the phase state machine tracks entry through
 * peak and exit to completion. Missing evidence stays unknown.
 */
import { AxisSpec, AxisActivation } from "../core/axis.js";
import { TensorSpec, AxisRef, TensorFrame } from "../core/tensor.js";
import {
  type AxisId, type FrameId, axisId, frameId, tensorId, modelVersion,
  TENSOR_IDS,
} from "../core/ids.js";
import { type SensorFrame } from "../adapters/sensor-frame.js";
import { type AircraftProfile } from "../config/profile.js";
import { oneHot } from "./encoding.js";
import {
  assembleFrame, confidenceSpec, confidenceActivation, unknownActivation,
} from "./common.js";
import { wrapPi } from "../adapters/units.js";

export const VERTICAL_MODE_LABELS = ["descend", "level", "climb"] as const;
export const TURN_DIRECTION_LABELS = ["left", "straight", "right"] as const;
export const TURN_SEVERITY_LABELS = [
  "none", "shallow", "moderate", "steep",
] as const;
export const ATTITUDE_REGIME_LABELS = [
  "upright", "unusual", "inverted",
] as const;
export const MANEUVER_PATTERN_LABELS = [
  "straight", "climb", "descent", "level turn", "climbing turn",
  "descending turn", "steep turn", "spiral", "loop", "roll", "upset",
  "departure",
] as const;
export const PATTERN_PHASE_LABELS = [
  "entry", "developing", "peak", "exit", "completed",
] as const;

interface Sample {
  readonly tick: number;
  readonly bank: number;
  readonly pitch: number;
  readonly heading: number;
  readonly turn: number;       // turn coordinator * 3 (std-rate multiples)
  readonly vs: number;
}

const BASE_PATTERNS = new Set<number>([0, 1, 2]);   // straight/climb/descent

export class ManeuverTensor {
  readonly spec: TensorSpec;
  readonly verticalMode: AxisSpec;
  readonly turnDirection: AxisSpec;
  readonly turnSeverity: AxisSpec;
  readonly attitudeRegime: AxisSpec;
  readonly maneuverPattern: AxisSpec;
  readonly patternPhase: AxisSpec;
  readonly confidence: AxisSpec;
  private readonly history: Sample[] = [];
  private activePattern: number | null = null;
  private pendingPattern: number | null = null;
  private pendingSinceTick: number | null = null;
  private patternSinceTick = 0;
  private phase: number = 0;
  private phaseSinceTick = 0;

  constructor(readonly profile: AircraftProfile) {
    this.verticalMode = new AxisSpec(axisId("VerticalMode"),
      VERTICAL_MODE_LABELS, "Categorical", "ValidityMask");
    this.turnDirection = new AxisSpec(axisId("TurnDirection"),
      TURN_DIRECTION_LABELS, "Categorical", "ValidityMask");
    this.turnSeverity = new AxisSpec(axisId("TurnSeverity"),
      TURN_SEVERITY_LABELS, "Categorical", "ValidityMask");
    this.attitudeRegime = new AxisSpec(axisId("AttitudeRegime"),
      ATTITUDE_REGIME_LABELS, "Categorical", "ValidityMask");
    this.maneuverPattern = new AxisSpec(axisId("ManeuverPattern"),
      MANEUVER_PATTERN_LABELS, "Categorical", "ValidityMask");
    this.patternPhase = new AxisSpec(axisId("PatternPhase"),
      PATTERN_PHASE_LABELS, "Categorical", "ValidityMask");
    this.confidence = confidenceSpec(axisId("Confidence"));
    this.spec = new TensorSpec(TENSOR_IDS.maneuver, [
      new AxisRef(TENSOR_IDS.location, axisId("AltitudeBand")),
      new AxisRef(TENSOR_IDS.flight, axisId("BankClass")),
      new AxisRef(TENSOR_IDS.energy, axisId("EnergyTrend")),
    ], [
      this.verticalMode, this.turnDirection, this.turnSeverity,
      this.attitudeRegime, this.maneuverPattern, this.patternPhase,
      this.confidence,
    ], "Encoder", modelVersion("maneuver-v1"), this.profile.version);
  }

  observe(frame: SensorFrame, id: FrameId,
          departure: boolean = false): TensorFrame {
    const tick = frame.tick;
    const dt = frame.dt;
    const activations = new Map<AxisId, AxisActivation>();
    const bank = frame.get("bank");
    const pitch = frame.get("pitch");
    const heading = frame.get("heading");
    const turn = frame.get("turn_coordinator");
    const vs = frame.get("vertical_speed");
    const haveAll = bank?.valid && pitch?.valid && heading?.valid
      && turn?.valid && vs?.valid;

    if (haveAll) {
      this.history.push({
        tick, bank: bank!.value, pitch: pitch!.value,
        heading: heading!.value, turn: turn!.value * 3.0, vs: vs!.value,
      });
    }
    const longWindow = this.profile.maneuverWindowsS[2];
    while (this.history.length > 0
           && (tick - this.history[0].tick) * dt > longWindow) {
      this.history.shift();
    }

    // Short-window averages (sim-time window, not frame count).
    const shortWindow = this.profile.maneuverWindowsS[0];
    const recent = this.history.filter((sample) =>
      (tick - sample.tick) * dt <= shortWindow);
    const average = (pick: (sample: Sample) => number): number | null => {
      if (recent.length === 0) {
        return null;
      }
      let sum = 0.0;
      for (const sample of recent) {
        sum += pick(sample);
      }
      return sum / recent.length;
    };

    // Attitude regime from the current attitude.
    if (bank?.valid && pitch?.valid) {
      const absBank = Math.abs(bank.value);
      const absPitch = Math.abs(pitch.value);
      const inverted = absBank >= this.profile.invertedBankRad
        || absPitch >= Math.PI / 2.0;
      const unusual = absBank > this.profile.attitudeRegimeBankRad
        || absPitch > this.profile.attitudeRegimePitchRad;
      const cls = inverted ? 2 : unusual ? 1 : 0;
      activations.set(this.attitudeRegime.id, AxisActivation.create(
        this.attitudeRegime, oneHot(cls, 3),
        { observedAtTick: tick, sourceIds: ["sim:attitude"] }));
    } else {
      activations.set(this.attitudeRegime.id,
        unknownActivation(this.attitudeRegime, tick, "attitude-missing"));
    }

    const avgTurn = average((sample) => sample.turn);
    const avgVs = average((sample) => sample.vs);
    const edges = this.profile.turnSeverityStdRateEdges;

    if (avgTurn === null) {
      activations.set(this.turnDirection.id,
        unknownActivation(this.turnDirection, tick, "turn-missing"));
      activations.set(this.turnSeverity.id,
        unknownActivation(this.turnSeverity, tick, "turn-missing"));
    } else {
      const direction = avgTurn > edges[0] ? 2 : avgTurn < -edges[0] ? 0 : 1;
      const magnitude = Math.abs(avgTurn);
      const severity = magnitude < edges[0] ? 0 : magnitude < edges[1] ? 1
        : magnitude < edges[2] ? 2 : 3;
      activations.set(this.turnDirection.id, AxisActivation.create(
        this.turnDirection, oneHot(direction, 3),
        { observedAtTick: tick, sourceIds: ["derived:turn-rate"] }));
      activations.set(this.turnSeverity.id, AxisActivation.create(
        this.turnSeverity, oneHot(severity, 4),
        { observedAtTick: tick, sourceIds: ["derived:turn-rate"] }));
    }

    const vsEdges = this.profile.verticalModeEdgesMps;
    let vertical = 1;
    if (avgVs === null) {
      activations.set(this.verticalMode.id,
        unknownActivation(this.verticalMode, tick, "vs-missing"));
    } else {
      vertical = avgVs < vsEdges[0] ? 0 : avgVs > vsEdges[1] ? 2 : 1;
      activations.set(this.verticalMode.id, AxisActivation.create(
        this.verticalMode, oneHot(vertical, 3),
        { observedAtTick: tick, sourceIds: ["derived:vertical-speed"] }));
    }

    // Pattern classification from the windowed state.
    if (avgTurn === null || avgVs === null || !bank?.valid
        || !pitch?.valid) {
      activations.set(this.maneuverPattern.id,
        unknownActivation(this.maneuverPattern, tick, "pattern-inputs"));
      activations.set(this.patternPhase.id,
        unknownActivation(this.patternPhase, tick, "pattern-inputs"));
    } else {
      const direction = activations.get(this.turnDirection.id)!.dominant;
      const severity = activations.get(this.turnSeverity.id)!.dominant;
      const regime = activations.get(this.attitudeRegime.id)!.dominant;
      const pattern = this.classifyPattern({
        direction, severity, vertical, regime, departure,
        bank: bank.value, pitch: pitch.value, tick, dt,
      });
      this.updatePatternState(pattern, tick, dt);
      activations.set(this.maneuverPattern.id, AxisActivation.create(
        this.maneuverPattern, oneHot(this.activePattern!, 12),
        { observedAtTick: tick, sourceIds: ["derived:maneuver-sequence"] }));
      activations.set(this.patternPhase.id, AxisActivation.create(
        this.patternPhase, oneHot(this.phase, 5),
        { observedAtTick: tick, sourceIds: ["derived:maneuver-sequence"] }));
    }

    const core = ["pitch", "bank", "heading", "turn_coordinator",
      "vertical_speed"];
    const validCore = core.filter((name) => frame.isValid(name)).length;
    activations.set(this.confidence.id,
      confidenceActivation(this.confidence, validCore, core.length, tick,
        ["sim:maneuver-inputs"]));

    return assembleFrame(this.spec, frameId(`${id}:maneuver`), tick,
      activations);
  }

  private classifyPattern(input: {
    direction: number; severity: number; vertical: number;
    regime: number; departure: boolean; bank: number; pitch: number;
    tick: number; dt: number;
  }): number {
    if (input.departure) {
      return 11;                        // departure
    }
    if (input.regime === 2) {
      return 10;                        // upset (inverted)
    }
    // Roll / loop sequence detection over the medium window.
    const mediumWindow = this.profile.maneuverWindowsS[1];
    const medium = this.history.filter((sample) =>
      (input.tick - sample.tick) * input.dt <= mediumWindow);
    if (medium.length >= 2) {
      const first = medium[0];
      const bankSweep = Math.abs(wrapPi(input.bank - first.bank));
      const pitchSweep = Math.abs(input.pitch - first.pitch);
      if (pitchSweep > 0.6 && bankSweep < 0.5) {
        return 8;                       // loop
      }
      if (bankSweep > 0.8 && Math.abs(input.pitch) < 0.35) {
        return 9;                       // roll
      }
    }
    const turning = input.direction !== 1;
    if (input.severity === 3) {
      return input.vertical === 0 ? 7 : 6;   // spiral or steep turn
    }
    if (turning) {
      return input.vertical === 2 ? 4 : input.vertical === 0 ? 5 : 3;
    }
    return input.vertical === 2 ? 1 : input.vertical === 0 ? 2 : 0;
  }

  private updatePatternState(pattern: number, tick: number, dt: number): void {
    const hysteresisTicks = Math.round(
      this.profile.maneuverHysteresisS / dt);
    if (this.activePattern === null) {
      this.activePattern = pattern;
      this.patternSinceTick = tick;
      this.phase = 0;
      this.phaseSinceTick = tick;
      return;
    }
    if (pattern === this.activePattern) {
      this.pendingPattern = null;
      this.pendingSinceTick = null;
      this.advancePhase(tick, dt);
      return;
    }
    if (this.pendingPattern !== pattern) {
      this.pendingPattern = pattern;
      this.pendingSinceTick = tick;
      return;
    }
    if (tick - this.pendingSinceTick! >= hysteresisTicks) {
      const previous = this.activePattern;
      this.activePattern = pattern;
      this.pendingPattern = null;
      this.pendingSinceTick = null;
      this.patternSinceTick = tick;
      this.phaseSinceTick = tick;
      // Leaving a maneuver for straight-and-level-ish flight is an exit.
      this.phase = !BASE_PATTERNS.has(previous) && BASE_PATTERNS.has(pattern)
        ? 3 : 0;
    } else {
      this.advancePhase(tick, dt);
    }
  }

  private advancePhase(tick: number, dt: number): void {
    const [shortWindow, mediumWindow] =
      this.profile.maneuverWindowsS;
    const elapsed = (tick - this.patternSinceTick) * dt;
    if (this.phase === 0 && elapsed >= shortWindow) {
      this.phase = 1;                     // developing
      this.phaseSinceTick = tick;
    } else if (this.phase === 1 && elapsed >= mediumWindow) {
      this.phase = 2;                     // peak
      this.phaseSinceTick = tick;
    } else if (this.phase === 3
               && (tick - this.phaseSinceTick) * dt >= shortWindow) {
      this.phase = 4;                     // completed
      this.phaseSinceTick = tick;
    }
  }

  reset(): void {
    this.history.length = 0;
    this.activePattern = null;
    this.pendingPattern = null;
    this.pendingSinceTick = null;
    this.patternSinceTick = 0;
    this.phase = 0;
    this.phaseSinceTick = 0;
  }
}
