/**
 * The pilot contracts: the sighting a pilot reads and the Pilot
 * interface every controller composes.
 */
import type { RigidBody } from "../physics/rigid-body.js";
import type { SenseReading } from "./instruments.js";
import type { PhaseCursor } from "./school.js";

/** One pilot's read of the machine it flies, this tick. Everything a
 *  pilot may know: the machine's sealed state, its TRUE element
 *  cursor, the AI's sensed panels, the teaching observation beside
 *  it, and the classroom clocks. */
export interface PilotSighting {
  readonly dt: number;
  readonly tick: number;
  readonly body: RigidBody;
  /** The terrain's height under the machine, m (the stabilizer's
   *  clearance floor — the ground is the pilot's business). */
  readonly groundM: number;
  /** The machine's TRUE element cursor — the classroom's phase chain.
   *  Null in free flight: the swarm has no lesson. */
  readonly cursor: PhaseCursor | null;
  /** The AI's sensed panels this tick (the instruments' and the
   *  controls' own state, binned — the brain's only input). */
  readonly sense: SenseReading;
  /** The instructor's observation beside the machine — the error
   *  wave's teaching source; null when nobody teaches. */
  readonly teaching: { elementId: number; actions: Int32Array } | null;
  /** The classroom epoch (the teach pulses' clock). */
  readonly epoch: number;
  /** The goal being realized (the lesson's, or free flight's own). */
  readonly goalId: number;
  /** The maneuver's taught elements (the transition candidates). */
  readonly candidates: readonly number[] | null;
}

/** A pilot: the producer of one machine's control inputs. */
export interface Pilot {
  /** The control inputs for this tick — the ONLY thing that reaches
   *  the machine's levers (the flight feeds them to the machine's
   *  own input method). */
  step(sighting: PilotSighting, commands: Float64Array): Float64Array;
  /** The hands-off reflex after the physics tick: the instructor's
   *  hand holds its positions; the AI's stick springs. */
  relax(commands: Float64Array, dt: number): Float64Array;
  /** The instructor's hand is physically on the levers right now. */
  readonly heldByInstructor: boolean;
}
