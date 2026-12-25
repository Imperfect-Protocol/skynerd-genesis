/**
 * InstructorPilot — the demonstration hand: the phase law's targets
 * eased at the student's hand speed, or the free-flight stabilizer.
 */
import type { RigidBody } from "../physics/rigid-body.js";
import { stabilizeTargets } from "./guardian.js";
import { levelOf } from "./instruments.js";
import { ELEMENT_FREE_FLIGHT } from "./servo-tensor.js";
import type { PhaseCursor } from "./school.js";
import { InstructorHand } from "./instructor-hand.js";
import type { Pilot, PilotSighting } from "./pilot-contracts.js";

/**
 * THE INSTRUCTOR — the demonstration hand. Flies the machine's TRUE
 * element: the phase law of the element the machine is actually in
 * (the classroom — never a speculative intent), eased at the
 * student's hand speed; in free flight, the stabilizer holds the
 * captured altitude, wings level, and steers home before the world's
 * edge.
 */
export class InstructorPilot implements Pilot {
  private hand: InstructorHand;
  private readonly freeFlight: boolean;
  private capturedAltM = 0.0;

  constructor(startCommands: ArrayLike<number>, freeFlight: boolean) {
    this.hand = new InstructorHand(startCommands,
      freeFlight ? InstructorHand.firm() : undefined);
    this.freeFlight = freeFlight;
  }

  /** Takeover-ready: the hand re-seats from the machine's CURRENT
   *  lever targets, and the free-flight stabilizer captures the
   *  altitude where the machine is now. */
  reseat(commands: ArrayLike<number>, body: RigidBody): void {
    this.hand = new InstructorHand(commands,
      this.freeFlight ? InstructorHand.firm() : undefined);
    if (this.freeFlight) {
      this.capturedAltM = body.position.z;
    }
  }

  /** The instructor's raw targets this tick. */
  private targets(body: RigidBody, cursor: PhaseCursor | null,
                  groundM: number): Float64Array {
    return cursor !== null
      ? cursor.phaseTargets(body)
      : stabilizeTargets(
          Math.max(this.capturedAltM, groundM + InstructorPilot.CLEARANCE_M),
          body);
  }

  /** The free-flight clearance: the stabilizer never chases its
   *  captured altitude below this many metres over the terrain. */
  private static readonly CLEARANCE_M = 30.0;   // ~100 ft AGL

  step(sighting: PilotSighting, _commands: Float64Array): Float64Array {
    return Float64Array.from(
      this.hand.easeToward(
        this.targets(sighting.body, sighting.cursor, sighting.groundM),
        sighting.dt));
  }

  relax(commands: Float64Array, _dt: number): Float64Array {
    return commands;              // the hand holds its own positions
  }

  get heldByInstructor(): boolean {
    return true;
  }

  /** The instructor's eased lever positions (for the control trace). */
  get commands(): Float64Array {
    return Float64Array.from(this.hand.commands);
  }

  /** The swarm's teaching observation: the stabilizer's own targets
   *  as lever levels (the error wave's source in free flight). Null
   *  in the classroom — the twin observes there. */
  stabilizerTeaching(body: RigidBody, groundM: number): {
      elementId: number; actions: Int32Array } | null {
    if (!this.freeFlight) {
      return null;
    }
    const targets = stabilizeTargets(
      Math.max(this.capturedAltM, groundM + InstructorPilot.CLEARANCE_M),
      body);
    return {
      elementId: ELEMENT_FREE_FLIGHT,
      actions: new Int32Array([levelOf(0, targets[0]),
        levelOf(1, targets[1]), levelOf(2, targets[2]),
        levelOf(3, targets[3])]),
    };
  }
}

// ===========================================================================
// THE AI PILOT — THE ENCAPSULATED TENSOR BRAIN
// ===========================================================================
