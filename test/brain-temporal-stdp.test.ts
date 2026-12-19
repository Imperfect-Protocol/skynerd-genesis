/**
 * M9 / Appendix A + B tests: per-neuron temporal instrumentation (tick
 * barriers, delays, traces, EMA readout, overflow/stale failures) and
 * the pair-based STDP reference rule (windows, arrival-time delays,
 * bounds, reward modulation, independent flags).
 */
import { check, section, finish } from "./harness.js";
import {
  TemporalPopulation, TemporalOverflowError, StaleEventError,
  TemporalError, decayedTrace,
} from "../src/brain/temporal/temporal.js";
import {
  StdpBank, EventEncoder, pairStdpDelta, DEFAULT_STDP_CONFIG,
  type StdpConfig,
} from "../src/brain/learning/stdp.js";
import { ActionArbiter } from "../src/brain/arbitration/action-arbiter.js";
import { DEFAULT_PROFILE } from "../src/brain/config/profile.js";
import { episodeId, frameId, sensorId, decisionId }
  from "../src/brain/core/ids.js";

const dt = 0.02;
const options = {
  onThreshold: 0.6, offThreshold: 0.3, refractoryTicks: 2,
  tauReadoutS: 0.5, tauTraceS: 0.5, maxEventsPerTick: 4,
};

function population(size = 2, overrides: Partial<typeof options> = {}):
  TemporalPopulation {
  return new TemporalPopulation("TestTensor", size, dt,
    { ...options, ...overrides });
}

section("Appendix A: per-neuron event timing and determinism");
{
  const pop = population(2);
  const e1 = pop.step(0, [0.9, 0.0]);
  const e2 = pop.step(1, [0.9, 0.0]);
  const e3 = pop.step(2, [0.0, 0.9]);
  check("two neurons in one tensor emit at distinct ticks",
    e1.length === 1 && e1[0].neuronId === 0 && e1[0].tick === 0
    && e3.length === 1 && e3[0].neuronId === 1 && e3[0].tick === 2
    && e2.length === 0);
  check("distinct event timestamps retained per neuron",
    JSON.stringify(pop.eventTicksOf(0)) === "[0]"
    && JSON.stringify(pop.eventTicksOf(1)) === "[2]");
  // Hysteresis: staying high does not re-fire; falling below off re-arms.
  const pop2 = population(1);
  pop2.step(0, [0.9]);
  pop2.step(1, [0.9]);
  pop2.step(2, [0.9]);
  check("staying above threshold does not fire every tick",
    pop2.events.length === 1);
  pop2.step(3, [0.1]);
  pop2.step(4, [0.9]);
  check("re-arms after falling below offThreshold", pop2.events.length === 2);

  const a = population(2);
  const b = population(2);
  const seq = [[0.9, 0], [0.9, 0.4], [0, 0.9], [0.1, 0.9], [0.9, 0.9]];
  for (let tick = 0; tick < seq.length; tick++) {
    a.step(tick, seq[tick]);
    b.step(tick, seq[tick]);
  }
  check("equal inputs reproduce equal event order",
    JSON.stringify(a.events) === JSON.stringify(b.events));
}

section("Appendix A: delivery delays and tick barriers");
{
  const pop = population(1);
  const emitted = pop.step(5, [0.9]);
  const arrival = pop.scheduleDelivery(emitted[0], 4);
  check("connection delay shifts arrival exactly by delayTicks",
    arrival === 9);
  check("delivered event cannot be processed before its delivery tick",
    pop.deliverDue(8).length === 0);
  const due = pop.deliverDue(9);
  check("event delivered at its arrival tick",
    due.length === 1 && due[0].tick === 5);

  const popZero = population(1);
  const e = popZero.step(0, [0.9]);
  popZero.scheduleDelivery(e[0], 0);
  check("zero-delay event arrives at the next update boundary, not same tick",
    popZero.deliverDue(0).length === 0
    && popZero.deliverDue(1).length === 1);

  // Newly emitted events cannot recursively run the network same tick.
  const loop = population(2, { maxEventsPerTick: 4 });
  const fired = loop.step(0, [0.9, 0.0]);
  for (const event of fired) {
    loop.scheduleDelivery(event, 0);
  }
  const sameTick = loop.deliverDue(0);
  check("newly emitted events are not processed in the same tick",
    fired.length === 1 && sameTick.length === 0);
}

section("Appendix A: traces and EMA readout");
{
  check("trace decay matches analytic exponential within tolerance",
    Math.abs(decayedTrace(1.0, 25, dt, 0.5)
      - Math.exp(-(25 * dt) / 0.5)) < 1e-12);
  const pop = population(1);
  let previous = 0.0;
  let increased = true;
  for (let tick = 0; tick < 10; tick++) {
    pop.step(tick, [0.9]);
    const now = pop.readout(0);
    if (tick > 0 && now <= previous) increased = false;
    previous = now;
  }
  check("EMA readout increases under repeated events", increased);
  const peak = pop.readout(0);
  for (let tick = 10; tick < 100; tick++) {
    pop.step(tick, [0.0]);
  }
  check("EMA readout decays under silence",
    pop.readout(0) < peak * 0.5);
  const firstTickBefore = pop.eventTicksOf(0)[0];
  for (let tick = 100; tick < 120; tick++) {
    pop.step(tick, [0.9]);
  }
  check("EMA readout does not alter stored exact event timestamps",
    firstTickBefore === 0
    && pop.eventTicksOf(0)[0] === 0
    && pop.eventTicksOf(0)[1] === 100);
}

section("Appendix A: load independence, bounded loops, failures");
{
  // High aggregate load on neuron 1 must not change neuron 0's timing.
  const quiet = population(2, { maxEventsPerTick: 8 });
  const busy = population(2, { maxEventsPerTick: 8 });
  for (let tick = 0; tick < 20; tick++) {
    quiet.step(tick, [tick === 5 || tick === 15 ? 0.9 : 0.0, 0.0]);
    busy.step(tick, [tick === 5 || tick === 15 ? 0.9 : 0.0,
      tick % 2 === 0 ? 0.9 : 0.0]);
  }
  check("aggregate tensor load does not alter local event timing",
    JSON.stringify(quiet.eventTicksOf(0))
    === JSON.stringify(busy.eventTicksOf(0))
    && busy.events.length > quiet.events.length);

  // Bounded recurrent loop: events feed back after a delay with
  // refractory limits — no runaway inside configured caps.
  const loop = population(1, { maxEventsPerTick: 1, refractoryTicks: 3 });
  let events = 0;
  for (let tick = 0; tick < 100; tick++) {
    const input = tick % 10 === 0 ? 0.9 : 0.0;
    const fired = loop.step(tick, [input]);
    events += fired.length;
    for (const event of fired) {
      loop.scheduleDelivery(event, 2);
    }
    loop.deliverDue(tick);
  }
  check("delayed feedback loop stays bounded under limits",
    events <= 20 && loop.events.length === events);

  // Overflow fails closed and deterministically.
  const tiny = population(4, { maxEventsPerTick: 1 });
  let overflow = false;
  try {
    tiny.step(0, [0.9, 0.9, 0.9, 0.9]);
  } catch (error) {
    overflow = error instanceof TemporalOverflowError;
  }
  check("event overflow fails visibly", overflow);
  let stale = false;
  const fresh = population(1);
  fresh.step(5, [0.0]);
  try {
    fresh.step(4, [0.0]);
  } catch (error) {
    stale = error instanceof StaleEventError;
  }
  check("stale/duplicate tick fails visibly", stale);
  let invalid = false;
  try {
    tiny.step(-1, [0, 0, 0, 0]);
  } catch (error) {
    invalid = error instanceof TemporalError;
  }
  check("invalid tick fails visibly", invalid);
  let nonFinite = false;
  try {
    population(1).step(0, [Number.NaN]);
  } catch (error) {
    nonFinite = error instanceof TemporalError;
  }
  check("non-finite activation fails visibly", nonFinite);
}

section("Appendix B: canonical pair STDP");
{
  const config = DEFAULT_STDP_CONFIG;
  check("pre-before-post inside LTP window potentiates",
    pairStdpDelta(3, config) > 0);
  check("post-before-pre inside LTD window depresses",
    pairStdpDelta(-3, config) < 0);
  check("simultaneous events (deltaT == 0) produce no pair update",
    pairStdpDelta(0, config) === 0);
  check("outside both windows produces no update",
    pairStdpDelta(config.potentiationWindowTicks + 1, config) === 0
    && pairStdpDelta(-(config.depressionWindowTicks + 1), config) === 0);

  const bank = new StdpBank(config);
  const ltp = bank.recordPair("P.a", "Q.b", 10, 14);
  check("arrival tick equals emission tick without delay",
    ltp.record.preArrivalTick === 10 && ltp.record.deltaTicks === 4
    && ltp.synapse.eligibility > 0 && ltp.record.window === "LTP");
  const ltd = bank.recordPair("P.a", "Q.b", 20, 17);
  check("post-before-pre accumulates negative eligibility",
    ltd.record.deltaTicks === -3 && ltd.record.window === "LTD"
    && ltd.record.increment < 0);
  const coincidence = bank.recordPair("P.a", "Q.b", 30, 30);
  check("coincident events leave eligibility unchanged",
    coincidence.record.increment === 0);

  // Delay shifts effective deltaT using the ARRIVAL tick.
  const delayed = new StdpBank(config);
  delayed.synapse("P.a", "Q.b", 6);
  const rec = delayed.recordPair("P.a", "Q.b", 10, 18);
  check("connection delay changes effective deltaT via arrival tick",
    rec.record.preArrivalTick === 16 && rec.record.deltaTicks === 2
    && rec.record.increment > 0);
  const reversedDelay = delayed.recordPair("P.a", "Q.b", 10, 12);
  check("same emission pair with delay is now post-before-pre",
    reversedDelay.record.deltaTicks === -4
    && reversedDelay.record.increment < 0);

  // Repeated pairings: net strengthening vs mixed reversal.
  const strengthen = new StdpBank(config);
  for (let i = 0; i < 5; i++) {
    strengthen.recordPair("P.a", "Q.b", i * 20, i * 20 + 3);
  }
  check("repeated pre-before-post pairings produce net positive eligibility",
    strengthen.get("P.a", "Q.b")!.eligibility > 0);
  const mixed = new StdpBank(config);
  mixed.recordPair("P.a", "Q.b", 0, 3);
  mixed.recordPair("P.a", "Q.b", 20, 17);
  const expected = pairStdpDelta(3, config) + pairStdpDelta(-3, config);
  check("mixed pairings follow the mathematically expected net update",
    Math.abs(mixed.get("P.a", "Q.b")!.eligibility - expected) < 1e-12);
}

section("Appendix B: directed sparse updates, modulation, bounds");
{
  // Multidimensional P (a,b) -> Q (c,d): only paired edges exist.
  const bank = new StdpBank({ ...DEFAULT_STDP_CONFIG,
    unsupervisedStdp: true });
  bank.recordPair("P.a", "Q.c", 0, 2);
  bank.recordPair("P.b", "Q.d", 0, 2);
  check("only directed paired connections are created/updated",
    bank.get("P.a", "Q.c")!.weight > 0
    && bank.get("P.b", "Q.d")!.weight > 0
    && bank.get("P.a", "Q.d") === undefined
    && bank.get("P.b", "Q.c") === undefined);

  // Reward modulation applies only to eligible attributed synapses.
  const mod = new StdpBank(DEFAULT_STDP_CONFIG);
  mod.recordPair("P.a", "Q.c", 0, 2);
  mod.recordPair("P.b", "Q.d", 0, 2);
  const before = mod.get("P.b", "Q.d")!.weight;
  mod.applyModulator(1.0, 5);
  check("positive outcome reinforces eligible connections",
    mod.get("P.a", "Q.c")!.weight > 0
    && mod.get("P.b", "Q.d")!.weight > before);
  const neg = new StdpBank(DEFAULT_STDP_CONFIG);
  neg.recordPair("P.a", "Q.c", 0, 2);
  neg.applyModulator(-1.0, 5);
  check("negative outcome depresses eligible connections",
    neg.get("P.a", "Q.c")!.weight < 0);
  check("weights stay within configured bounds under repeated updates",
    (() => {
      const bounded = new StdpBank({ ...DEFAULT_STDP_CONFIG,
        unsupervisedStdp: true });
      for (let i = 0; i < 500; i++) {
        bounded.recordPair("P.a", "Q.c", 0, 1);
      }
      return Math.abs(bounded.get("P.a", "Q.c")!.weight)
        <= DEFAULT_STDP_CONFIG.maxAbsWeight;
    })());

  // Unpaired timeout LTD is a separate flag, off by default.
  const timeout = new StdpBank(DEFAULT_STDP_CONFIG);
  check("unpaired timeout LTD disabled by default",
    timeout.recordUnpairedTimeout("P.a", "Q.c", 5) === 0);
  const timeoutOn = new StdpBank({ ...DEFAULT_STDP_CONFIG,
    unpairedTimeoutLtdEnabled: true });
  check("unpaired timeout LTD works only when explicitly enabled",
    timeoutOn.recordUnpairedTimeout("P.a", "Q.c", 5) < 0);

  // Event encoder: hysteresis, not per-frame firing.
  const encoder = new EventEncoder(0.7, 0.4);
  let fires = 0;
  for (let tick = 0; tick < 20; tick++) {
    if (encoder.observe(0.8, tick)) fires += 1;
  }
  check("event encoder fires once on sustained high activation", fires === 1);
  encoder.observe(0.2, 20);
  check("event encoder re-arms below offThreshold",
    encoder.observe(0.8, 21) === true && encoder.events.length === 2);
}

section("Appendix B: replay determinism and safety isolation");
{
  const make = (): StdpBank => {
    const bank = new StdpBank(DEFAULT_STDP_CONFIG);
    bank.recordPair("P.a", "Q.c", 0, 2);
    bank.applyModulator(0.5, 5);
    return bank;
  };
  check("replay reproduces identical learning updates",
    JSON.stringify(make().weightUpdates) === JSON.stringify(make().weightUpdates));

  const popA = population(2);
  const popB = population(2);
  for (let tick = 0; tick < 30; tick++) {
    const values = [tick % 5 === 0 ? 0.9 : 0.1, tick % 7 === 0 ? 0.9 : 0.1];
    popA.step(tick, values);
    popB.step(tick, values);
  }
  check("replay reproduces identical event order",
    JSON.stringify(popA.events) === JSON.stringify(popB.events));

  // Learning updates never alter deterministic safety logic: the arbiter
  // has no weight input and yields identical decisions after updates.
  const arbiter = new ActionArbiter(DEFAULT_PROFILE);
  const input = {
    simTick: 10,
    mission: {
      proposalId: "p@10", requestId: "r", simTick: 10, valid: true,
      mode: "navigate" as const, desiredTrackRad: 0,
      desiredAltitudeDeltaM: 100, desiredSpeedRegime: 3,
      routePhase: "enroute" as const, priority: "normal" as const,
      confidenceClass: 3, frame: null as never,
    },
    intuition: {
      proposalId: "i@10", simTick: 10, valid: true,
      hazardClass: "nominal" as const, severity: "none" as const,
      recoveryProfile: null, urgency: "monitor" as const,
      confidenceClass: 3, authorityRequest: "none" as const,
      reason: "nominal", frame: null as never,
    },
    safety: {
      sensorsValid: true, sensorConfidenceClass: 3, sensorsDisagree: false,
      criticalInputStale: false, actuatorFault: false,
      actuatorSaturated: false,
    },
  };
  const beforeDecision = JSON.stringify(arbiter.decide(input));
  make();
  const afterDecision = JSON.stringify(arbiter.decide(input));
  check("online weight updates cannot change arbitration",
    beforeDecision === afterDecision);
  void episodeId; void frameId; void sensorId; void decisionId;
}

finish("brain-temporal-stdp.test");
