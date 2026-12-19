/**
 * Per-neuron temporal instrumentation (M9 / Appendix A). A tensor is a
 * POPULATION of feature units; each unit owns its own activation,
 * refractory state, last event tick and decaying traces. Events carry
 * exact simulation ticks; a deterministic delivery queue enforces tick
 * barriers (an event emitted at tick t is never processed inside tick t;
 * a zero-delay connection arrives at the next update boundary). Overflow
 * and stale events fail visibly and deterministically.
 */
export type SimTick = number;

export interface NeuralEvent {
  readonly tick: SimTick;
  readonly tensorId: string;
  readonly neuronId: number;
  readonly kind: "activation-rise" | "spike";
  readonly amplitude: number;
  readonly sequence: number;
}

export interface NeuronTemporalState {
  activation: number;
  membraneOrAccumulator: number;
  rateTrace: number;
  preTrace: number;
  postTrace: number;
  lastEventTick: SimTick | null;
  refractoryUntilTick: SimTick;
}

export interface TemporalOptions {
  readonly onThreshold: number;
  readonly offThreshold: number;
  readonly refractoryTicks: number;
  readonly tauReadoutS: number;
  readonly tauTraceS: number;
  readonly maxEventsPerTick: number;
}

export class TemporalError extends Error {
  constructor(message: string) {
    super(`temporal: ${message}`);
  }
}

export class TemporalOverflowError extends TemporalError {}
export class StaleEventError extends TemporalError {}

interface PendingDelivery {
  readonly deliverAt: SimTick;
  readonly event: NeuralEvent;
}

export class TemporalPopulation {
  readonly neurons: NeuronTemporalState[];
  readonly events: NeuralEvent[] = [];
  private readonly armed: boolean[];
  private readonly pending: PendingDelivery[] = [];
  private sequence = 0;
  private lastTick = -1;
  private lastDeliveredTick = -1;

  constructor(readonly tensorId: string, readonly size: number,
              readonly dt: number, readonly options: TemporalOptions) {
    if (size < 1) {
      throw new TemporalError("population needs at least one neuron");
    }
    if (!(options.onThreshold > options.offThreshold)) {
      throw new TemporalError("onThreshold must exceed offThreshold");
    }
    if (!(options.tauReadoutS > 0) || !(options.tauTraceS > 0)) {
      throw new TemporalError("time constants must be positive");
    }
    this.neurons = Array.from({ length: size }, () => ({
      activation: 0.0, membraneOrAccumulator: 0.0, rateTrace: 0.0,
      preTrace: 0.0, postTrace: 0.0, lastEventTick: null,
      refractoryUntilTick: 0,
    }));
    this.armed = new Array<boolean>(size).fill(true);
  }

  /**
   * One two-phase tick: integrate external activations, detect events
   * from the resulting state, update the EMA readout, and return the
   * emitted events. Emitted events are NOT recursively processed.
   */
  step(tick: SimTick, activations: ArrayLike<number>): NeuralEvent[] {
    if (!Number.isSafeInteger(tick) || tick < 0) {
      throw new TemporalError(`invalid tick ${tick}`);
    }
    if (tick <= this.lastTick) {
      throw new StaleEventError(`stale or duplicate tick ${tick} after `
        + `${this.lastTick}`);
    }
    if (activations.length !== this.size) {
      throw new TemporalError(`expected ${this.size} activations, got `
        + `${activations.length}`);
    }
    const emitted: NeuralEvent[] = [];
    const beta = Math.exp(-this.dt / this.options.tauReadoutS);
    const traceDecay = Math.exp(-this.dt / this.options.tauTraceS);
    for (let j = 0; j < this.size; j++) {
      const value = activations[j];
      if (!Number.isFinite(value)) {
        throw new TemporalError(`non-finite activation at neuron ${j}`);
      }
      const neuron = this.neurons[j];
      neuron.preTrace *= traceDecay;
      neuron.postTrace *= traceDecay;
      neuron.activation = value;
      neuron.membraneOrAccumulator = value;
      // EMA readout channel (separate from exact event timestamps).
      neuron.rateTrace = beta * neuron.rateTrace + (1.0 - beta) * value;
      if (this.armed[j] && value >= this.options.onThreshold
          && tick >= neuron.refractoryUntilTick) {
        this.armed[j] = false;
        neuron.lastEventTick = tick;
        neuron.refractoryUntilTick = tick + this.options.refractoryTicks;
        neuron.postTrace += 1.0;
        emitted.push({
          tick, tensorId: this.tensorId, neuronId: j,
          kind: "activation-rise", amplitude: value,
          sequence: this.sequence,
        });
        this.sequence += 1;
      } else if (!this.armed[j] && value <= this.options.offThreshold) {
        this.armed[j] = true;
      }
    }
    if (emitted.length > this.options.maxEventsPerTick) {
      throw new TemporalOverflowError(`tick ${tick} emitted `
        + `${emitted.length} events > cap ${this.options.maxEventsPerTick}`);
    }
    this.events.push(...emitted);
    this.lastTick = tick;
    return emitted;
  }

  /** Schedule an emitted event for arrival after `delayTicks`. */
  scheduleDelivery(event: NeuralEvent, delayTicks: number = 0): SimTick {
    if (!Number.isSafeInteger(delayTicks) || delayTicks < 0) {
      throw new TemporalError(`invalid delayTicks ${delayTicks}`);
    }
    if (event.tick > this.lastTick) {
      throw new StaleEventError("event from the future cannot be scheduled");
    }
    const deliverAt = event.tick + delayTicks;
    this.pending.push({ deliverAt, event });
    this.pending.sort((a, b) =>
      a.deliverAt !== b.deliverAt ? a.deliverAt - b.deliverAt
        : a.event.sequence - b.event.sequence);
    return deliverAt;
  }

  /**
   * Deliver events due at `tick`. Tick barrier: an event emitted at tick
   * t can never be delivered at t — even with zero delay it arrives at
   * the next update boundary.
   */
  deliverDue(tick: SimTick): NeuralEvent[] {
    if (!Number.isSafeInteger(tick) || tick < 0) {
      throw new TemporalError(`invalid tick ${tick}`);
    }
    if (tick < this.lastDeliveredTick) {
      throw new StaleEventError(`delivery tick ${tick} went backwards`);
    }
    this.lastDeliveredTick = tick;
    const delivered: NeuralEvent[] = [];
    const remaining: PendingDelivery[] = [];
    for (const entry of this.pending) {
      if (entry.deliverAt <= tick && tick > entry.event.tick) {
        delivered.push(entry.event);
      } else {
        remaining.push(entry);
      }
    }
    this.pending.length = 0;
    this.pending.push(...remaining);
    return delivered;
  }

  get pendingCount(): number {
    return this.pending.length;
  }

  /** EMA readout of a neuron (persistence channel, not event timing). */
  readout(neuronId: number): number {
    return this.neurons[neuronId].rateTrace;
  }

  /** Distinct event timestamps of one neuron (exact tick history). */
  eventTicksOf(neuronId: number): SimTick[] {
    return this.events.filter((event) => event.neuronId === neuronId)
      .map((event) => event.tick);
  }
}

/**
 * Trace helper: analytic exponential decay for pre/post traces at the
 * connection's arrival time (tested against closed form).
 */
export function decayedTrace(initial: number, elapsedTicks: number,
                             dt: number, tauSeconds: number): number {
  return initial * Math.exp(-(elapsedTicks * dt) / tauSeconds);
}
