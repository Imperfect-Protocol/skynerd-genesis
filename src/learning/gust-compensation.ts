/** Deterministic gust/wind disturbance estimate and feedforward law shared
 *  by the instructor's control elements. Pure and Node-testable. */
import { Vec3 } from "../core/vec.js";
import type { RigidBody } from "../physics/rigid-body.js";

export interface GustDisturbance {
  /** Wind component along body +Y (left), m/s. */
  readonly lateral: number;
  /** Wind component along body +Z (up), m/s. */
  readonly vertical: number;
  /** Wind component along body +X (forward), m/s. */
  readonly longitudinal: number;
  /** Left-minus-right local wing vertical gust, m/s (roll disturbance). */
  readonly wingRoll: number;
  /** Left-minus-right surface AoA gust bias, rad. */
  readonly wingAlphaRoll: number;
}

export interface GustCompensation {
  readonly aileron: number;
  readonly elevator: number;
  readonly rudder: number;
}

export function gustDisturbanceOf(body: RigidBody): GustDisturbance {
  const sample = body.gustSample();
  const wind = sample.wind;
  const [forward, left, up] = body.bodyAxes;
  const gusts = body.gusts;
  let wingRoll = 0.0;
  let wingAlphaRoll = 0.0;
  if (gusts !== null) {
    const wingPos = (side: number): Vec3 =>
      body.position
        .add(left.scale(side * 2.4))
        .add(up.scale(0.1));
    const leftAir = gusts.localAir(wingPos(1), body.simulationTime,
      "left_wing", body.lastAgl);
    const rightAir = gusts.localAir(wingPos(-1), body.simulationTime,
      "right_wing", body.lastAgl);
    wingRoll = leftAir.wind.dot(up) - rightAir.wind.dot(up);
    wingAlphaRoll = leftAir.alphaBias - rightAir.alphaBias;
  }
  return {
    lateral: wind.dot(left),
    vertical: wind.dot(up),
    longitudinal: wind.dot(forward),
    wingRoll,
    wingAlphaRoll,
  };
}

/** Feedforward trims that counter the deterministic gust sample:
 *  lateral wind asks for a crab/steer correction, vertical wind asks for
 *  nose-down lift trim, and asymmetric wing lift asks for roll trim. */
export function gustCompensationOf(disturbance: GustDisturbance):
  GustCompensation {
  const clamp = (value: number, limit: number): number =>
    Math.max(-limit, Math.min(limit, value));
  return {
    aileron: clamp(-0.030 * disturbance.wingRoll
      - 0.20 * disturbance.wingAlphaRoll, 0.06),
    elevator: clamp(-0.025 * disturbance.vertical, 0.08),
    rudder: clamp(-0.040 * disturbance.lateral, 0.12),
  };
}
