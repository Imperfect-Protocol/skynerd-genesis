/**
 * Separate SharedArrayBuffer ring for the 600-frame (6 s @ 100 Hz) control
 * trace. The worker writes one frame per physics tick; the main-thread chart
 * reads the ring through SharedControlTraceView (which exposes the same
 * `frames` / `seconds` surface as ControlTrace).
 */
import {
  AOA_SURFACES, TRACE_SECONDS_PER_TICK, type ControlFrame,
  type TensorSeriesOutputs,
} from "./control-trace.js";
import { UNIFIED_TENSOR_IDS } from "./unified-tensor-view.js";
import type { AstraSeriesValue } from "./astra-monitor.js";

export const CONTROL_TRACE_RING_CAPACITY = 600;
const BASE_FRAME_FLOATS = 21;
const OUTPUT_SERIES = 33;
const TRACE_FRAME_FLOATS = BASE_FRAME_FLOATS + OUTPUT_SERIES * 2;

/** Fixed series labels per unified tensor (matching AstraMonitor.sampleSeries). */
export const TENSOR_SERIES_LABELS: Readonly<Record<string, readonly string[]>> = {
  InertialTensor: ["ASI", "VSI", "PITCH", "BANK", "TURN"],
  NavigationTensor: ["ALT", "HEAD"],
  InteroceptiveTensor: ["CLIMB", "DESCEND", "STALL", "SPINLEFT", "SPINRIGHT"],
  ControlsTensor: ["STEER X", "STEER Y", "RUDDER", "THROTTLE"],
  TemporalTensor: ["CURRENT", "TEMPORAL", "GOAL", "CONTEXT"],
  ManoeuvreTensor: ["LEG", "SELECT", "PARAM"],
  SkillsTensor: ["NORMAL", "ANOMALY", "EMERGENCY"],
  IntuitionTensor: ["URGENCY", "EXPECTED", "GATE"],
  ExecutiveTensor: ["X", "Y", "R", "T"],
};
const TRACE_PAYLOAD_BYTES = TRACE_FRAME_FLOATS * 8;
const TRACE_HEADER_BYTES = 64;
const TRACE_SLOT_METADATA_BYTES = 16;
const TRACE_SLOT_BYTES = TRACE_SLOT_METADATA_BYTES + TRACE_PAYLOAD_BYTES;
const TRACE_VERSION = 1;

const H_WRITE_SEQ = 0;
const H_CAPACITY = 1;
const H_SLOT_BYTES = 2;
const H_HEADER_BYTES = 3;
const H_PAYLOAD_BYTES = 4;
const H_VERSION = 5;
const H_GENERATION = 6;

export interface SharedControlFrameInput {
  readonly tick: number;
  readonly pic: ArrayLike<number>;
  readonly student: ArrayLike<number> | null;
  readonly surfaceAoA: Readonly<Record<string, number>>;
  readonly outputs?: TensorSeriesOutputs;
}

export class SharedControlTraceRing {
  readonly sab: SharedArrayBuffer;
  readonly capacity: number;
  private readonly i32: Int32Array;
  private readonly f64: Float64Array;
  private readonly u8: Uint8Array;

  static create(capacity: number = CONTROL_TRACE_RING_CAPACITY):
      SharedControlTraceRing {
    if (!Number.isInteger(capacity) || capacity <= 0) {
      throw new Error(`SharedControlTraceRing: invalid capacity ${capacity}`);
    }
    const sab = new SharedArrayBuffer(
      TRACE_HEADER_BYTES + capacity * TRACE_SLOT_BYTES);
    const header = new Int32Array(sab, 0, 16);
    header[H_CAPACITY] = capacity;
    header[H_SLOT_BYTES] = TRACE_SLOT_BYTES;
    header[H_HEADER_BYTES] = TRACE_HEADER_BYTES;
    header[H_PAYLOAD_BYTES] = TRACE_PAYLOAD_BYTES;
    header[H_VERSION] = TRACE_VERSION;
    header[H_GENERATION] = 0;
    Atomics.store(header, H_WRITE_SEQ, 0);
    return new SharedControlTraceRing(sab);
  }

  constructor(sab: SharedArrayBuffer) {
    const header = new Int32Array(sab, 0, 16);
    if (Atomics.load(header, H_VERSION) !== TRACE_VERSION) {
      throw new Error("SharedControlTraceRing: unsupported SAB version");
    }
    const capacity = Atomics.load(header, H_CAPACITY);
    const slotBytes = Atomics.load(header, H_SLOT_BYTES);
    const headerBytes = Atomics.load(header, H_HEADER_BYTES);
    const payloadBytes = Atomics.load(header, H_PAYLOAD_BYTES);
    if (capacity <= 0 || slotBytes !== TRACE_SLOT_BYTES
        || headerBytes !== TRACE_HEADER_BYTES
        || payloadBytes !== TRACE_PAYLOAD_BYTES
        || sab.byteLength < headerBytes + capacity * slotBytes) {
      throw new Error("SharedControlTraceRing: malformed SAB header");
    }
    this.sab = sab;
    this.capacity = capacity;
    this.i32 = new Int32Array(sab);
    this.f64 = new Float64Array(sab);
    this.u8 = new Uint8Array(sab);
  }

  get writeSeq(): number {
    return Atomics.load(this.i32, H_WRITE_SEQ);
  }

  get generation(): number {
    return Atomics.load(this.i32, H_GENERATION);
  }

  /** Clear every slot and reset the write sequence to its initial value. */
  reset(): void {
    for (let slot = 0; slot < this.capacity; slot++) {
      const base = TRACE_HEADER_BYTES + slot * TRACE_SLOT_BYTES;
      Atomics.store(this.i32, base / 4, 0);
      this.u8.fill(0, base + TRACE_SLOT_METADATA_BYTES,
        base + TRACE_SLOT_BYTES);
    }
    Atomics.store(this.i32, H_WRITE_SEQ, 0);
    Atomics.store(this.i32, H_GENERATION, this.generation + 1);
  }

  publish(frame: SharedControlFrameInput): number {
    const seq = Atomics.load(this.i32, H_WRITE_SEQ) + 1;
    const slot = (seq - 1) % this.capacity;
    const base = TRACE_HEADER_BYTES + slot * TRACE_SLOT_BYTES;
    Atomics.store(this.i32, base / 4, 0);
    const f0 = (base + TRACE_SLOT_METADATA_BYTES) / 8;
    this.f64[f0] = frame.tick;
    this.f64[f0 + 1] = frame.student === null ? 0 : 1;
    for (let i = 0; i < 4; i++) {
      this.f64[f0 + 2 + i] = frame.pic[i] ?? 0;
      this.f64[f0 + 6 + i] = frame.student?.[i] ?? 0;
    }
    for (let i = 0; i < AOA_SURFACES.length; i++) {
      this.f64[f0 + 10 + i] = frame.surfaceAoA[AOA_SURFACES[i]!.name] ?? 0;
    }
    let seriesIndex = 0;
    for (const id of UNIFIED_TENSOR_IDS) {
      const labels = TENSOR_SERIES_LABELS[id] ?? [];
      const values = frame.outputs?.[id] ?? [];
      for (let i = 0; i < labels.length; i++) {
        const sample = values[i];
        const offset = BASE_FRAME_FLOATS + seriesIndex * 2;
        this.f64[f0 + offset] = sample?.value ?? 0;
        this.f64[f0 + offset + 1] = sample?.classFraction ?? -1;
        seriesIndex += 1;
      }
    }
    Atomics.store(this.i32, base / 4, seq);
    Atomics.store(this.i32, H_WRITE_SEQ, seq);
    return seq;
  }

  /** Read the newest up-to-capacity frames in chronological order. */
  readFrames(): ControlFrame[] {
    const writeSeq = Atomics.load(this.i32, H_WRITE_SEQ);
    if (writeSeq <= 0) {
      return [];
    }
    const first = Math.max(1, writeSeq - this.capacity + 1);
    const out: ControlFrame[] = [];
    const scratch = new Float64Array(TRACE_FRAME_FLOATS);
    for (let seq = first; seq <= writeSeq; seq++) {
      const slot = (seq - 1) % this.capacity;
      const base = TRACE_HEADER_BYTES + slot * TRACE_SLOT_BYTES;
      const seqOffset = base / 4;
      const f0 = (base + TRACE_SLOT_METADATA_BYTES) / 8;
      const before = Atomics.load(this.i32, seqOffset);
      if (before !== seq) {
        continue;
      }
      for (let i = 0; i < TRACE_FRAME_FLOATS; i++) {
        scratch[i] = this.f64[f0 + i]!;
      }
      const after = Atomics.load(this.i32, seqOffset);
      if (after !== seq) {
        continue;
      }
      const pic = [scratch[2]!, scratch[3]!, scratch[4]!, scratch[5]!];
      const hasStudent = scratch[1]! >= 0.5;
      const student = hasStudent
        ? [scratch[6]!, scratch[7]!, scratch[8]!, scratch[9]!]
        : null;
      const surfaceAoA: Record<string, number> = {};
      for (let i = 0; i < AOA_SURFACES.length; i++) {
        surfaceAoA[AOA_SURFACES[i]!.name] = scratch[10 + i]!;
      }
      const outputs: Record<string, readonly AstraSeriesValue[]> = {};
      let seriesIndex = 0;
      for (const id of UNIFIED_TENSOR_IDS) {
        const labels = TENSOR_SERIES_LABELS[id] ?? [];
        const series: AstraSeriesValue[] = [];
        for (let i = 0; i < labels.length; i++) {
          const offset = BASE_FRAME_FLOATS + seriesIndex * 2;
          const value = scratch[offset] ?? 0;
          const fraction = scratch[offset + 1] ?? -1;
          series.push(fraction >= 0
            ? { label: labels[i]!, value, classFraction: fraction }
            : { label: labels[i]!, value });
          seriesIndex += 1;
        }
        outputs[id] = series;
      }
      out.push({
        tick: scratch[0]!,
        pic,
        student,
        instructor: pic,
        ai: student ?? [],
        surfaceAoA,
        outputs,
      });
    }
    return out;
  }
}

/** Main-thread read-only ControlTrace facade over the shared SAB ring. */
export class SharedControlTraceView {
  private readonly ring: SharedControlTraceRing;
  private cachedWriteSeq = -1;
  private cachedGeneration = -1;
  private cachedFrames: ControlFrame[] = [];

  constructor(sab: SharedArrayBuffer) {
    this.ring = new SharedControlTraceRing(sab);
  }

  get frames(): readonly ControlFrame[] {
    const writeSeq = this.ring.writeSeq;
    const generation = this.ring.generation;
    if (writeSeq !== this.cachedWriteSeq
        || generation !== this.cachedGeneration) {
      this.cachedWriteSeq = writeSeq;
      this.cachedGeneration = generation;
      this.cachedFrames = this.ring.readFrames();
    }
    return this.cachedFrames;
  }

  get seconds(): number {
    return this.frames.length * TRACE_SECONDS_PER_TICK;
  }
}
