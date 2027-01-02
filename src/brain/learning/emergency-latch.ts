/**
 * IntuitionTensor emergency latch.
 *
 * Once Intuition engages emergency (urgency >= 0.5), it must stay engaged
 * until level flight is restored — ALT constant, trimmed steady pitch,
 * BANK 0, ASI 80 mph, VSI 0, TURN 0 — for the full 10 simulated seconds.
 * The latch is deterministic and frame-tick based, so it works both in
 * the live 100 Hz brain and in the 5 Hz monitor snapshots.
 */
import { type SensorFrame } from "../adapters/sensor-frame.js";
import {
  LEVEL_FLIGHT_SPEED_MPS, LEVEL_FLIGHT_TOLERANCES, levelAttitudeRad,
} from "../../learning/school.js";

/** The emergency latch has its own 10 s level-flight recovery window;
 *  lesson waypoint holds are 3 s and must not shorten it. */
const LEVEL_HOLD_SECONDS = 10.0;

function reading(frame: SensorFrame, name: string): number | null {
  const value = frame.get(name);
  return value !== undefined && value.valid && Number.isFinite(value.value)
    ? value.value : null;
}

export class EmergencyLatch {
  private engaged = false;
  private levelSeconds = 0;
  private anchorAltitudeM: number | null = null;
  private lastTick: number | null = null;

  get active(): boolean {
    return this.engaged;
  }

  reset(): void {
    this.engaged = false;
    this.levelSeconds = 0;
    this.anchorAltitudeM = null;
    this.lastTick = null;
  }

  /** Feed raw Intuition urgency and the current frame; returns the
   *  latched urgency (1 while emergency is latched). */
  update(rawUrgency: number, frame: SensorFrame): number {
    let elapsed = frame.dt;
    if (this.lastTick !== null && frame.tick > this.lastTick) {
      elapsed = (frame.tick - this.lastTick) * frame.dt;
    }
    this.lastTick = frame.tick;

    const airspeed = reading(frame, "airspeed");
    const vsi = reading(frame, "vertical_speed");
    const bank = reading(frame, "bank");
    const pitch = reading(frame, "pitch");
    const rateQ = reading(frame, "pitch_rate");
    const turn = reading(frame, "turn_coordinator");
    const altitude = reading(frame, "altitude");
    let levelNow = false;
    if (airspeed !== null && vsi !== null && bank !== null
        && pitch !== null && rateQ !== null && turn !== null
        && altitude !== null) {
      const levelPitch = levelAttitudeRad(airspeed, bank, altitude);
      const attitudeLevel =
        Math.abs(pitch - levelPitch) <= LEVEL_FLIGHT_TOLERANCES.pitchRad
        && Math.abs(rateQ) <= LEVEL_FLIGHT_TOLERANCES.pitchRateRadS
        && Math.abs(bank) <= LEVEL_FLIGHT_TOLERANCES.bankRad
        && Math.abs(airspeed - LEVEL_FLIGHT_SPEED_MPS)
          <= LEVEL_FLIGHT_TOLERANCES.speedMps
        && Math.abs(vsi) <= LEVEL_FLIGHT_TOLERANCES.vsMps
        && Math.abs(turn) <= LEVEL_FLIGHT_TOLERANCES.turn;
      if (attitudeLevel) {
        if (this.anchorAltitudeM === null) {
          this.anchorAltitudeM = altitude;
        }
        if (Math.abs(altitude - this.anchorAltitudeM)
            <= LEVEL_FLIGHT_TOLERANCES.altitudeM) {
          levelNow = true;
        } else {
          this.anchorAltitudeM = altitude;
        }
      }
    }
    if (levelNow) {
      this.levelSeconds += elapsed;
    } else {
      this.levelSeconds = 0;
      this.anchorAltitudeM = null;
    }

    const levelRestored = this.levelSeconds >= LEVEL_HOLD_SECONDS - 1e-9;
    if (!this.engaged && rawUrgency >= 0.5) {
      this.engaged = true;
    }
    if (this.engaged && levelRestored) {
      this.engaged = false;
    }
    return this.engaged ? 1.0 : rawUrgency;
  }
}
