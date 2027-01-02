/**
 * Flare Renderer Worker ring buffer: a separate SharedArrayBuffer ring.
 * The worker publishes half-float flare component records + sun centre
 * metadata; the main thread picks the next record set for GPU rendering.
 * The producer overwrites the oldest slot when full and never waits.
 */
import { FLARE_COMPONENT_PAYLOAD_BYTES } from "./flare-components.js";

export const FLARE_RING_VERSION = 1;
export const FLARE_RING_HEADER_BYTES = 64;
export const FLARE_RING_SLOT_METADATA_BYTES = 32;
export const FLARE_RING_CAPACITY = 16;
/** Flare Renderer Worker default frame limiter (at least 100 Hz). */
export const FLARE_WORKER_FPS = 100;

const H_WRITE_SEQ = 0;
const H_READ_SEQ = 1;
const H_CAPACITY = 2;
const H_PAYLOAD_BYTES = 3;
const H_SLOT_BYTES = 4;
const H_HEADER_BYTES = 5;
const H_VERSION = 6;
const H_PUMP_US = 7;

export interface FlareComponentsReadResult {
  readonly found: boolean;
  readonly seq: number;
  readonly timeMs: number;
  readonly sunX: number;
  readonly sunY: number;
  readonly count: number;
  readonly bytes: Uint8Array;
}

export class SharedFlareRing {
  readonly sab: SharedArrayBuffer;
  readonly capacity: number;
  readonly payloadBytes: number;
  readonly slotBytes: number;
  readonly headerBytes: number;
  readonly output: Uint8Array;
  private readonly i32: Int32Array;
  private readonly f64: Float64Array;
  private readonly f32: Float32Array;
  private readonly u8: Uint8Array;
  private readonly payloadOffsets: Int32Array;
  private readonly slotMetaOffsets: Int32Array;
  private readonly scratch: Uint8Array;

  static create(capacity: number = FLARE_RING_CAPACITY): SharedFlareRing {
    const slotBytes = FLARE_RING_SLOT_BYTES;
    const sab = new SharedArrayBuffer(
      FLARE_RING_HEADER_BYTES + capacity * slotBytes);
    const header = new Int32Array(sab, 0, 16);
    header[H_CAPACITY] = capacity;
    header[H_PAYLOAD_BYTES] = FLARE_COMPONENT_PAYLOAD_BYTES;
    header[H_SLOT_BYTES] = slotBytes;
    header[H_HEADER_BYTES] = FLARE_RING_HEADER_BYTES;
    header[H_VERSION] = FLARE_RING_VERSION;
    Atomics.store(header, H_WRITE_SEQ, 0);
    Atomics.store(header, H_READ_SEQ, 1);
    return new SharedFlareRing(sab);
  }

  constructor(sab: SharedArrayBuffer) {
    const header = new Int32Array(sab, 0, 16);
    const version = Atomics.load(header, H_VERSION);
    if (version !== FLARE_RING_VERSION) {
      throw new Error(`SharedFlareRing: unsupported version ${version}`);
    }
    const capacity = Atomics.load(header, H_CAPACITY);
    const payloadBytes = Atomics.load(header, H_PAYLOAD_BYTES);
    const slotBytes = Atomics.load(header, H_SLOT_BYTES);
    const headerBytes = Atomics.load(header, H_HEADER_BYTES);
    if (capacity <= 0 || payloadBytes !== FLARE_COMPONENT_PAYLOAD_BYTES
        || slotBytes !== FLARE_RING_SLOT_METADATA_BYTES + payloadBytes
        || headerBytes !== FLARE_RING_HEADER_BYTES
        || sab.byteLength < headerBytes + capacity * slotBytes) {
      throw new Error("SharedFlareRing: malformed SAB header");
    }
    this.sab = sab;
    this.capacity = capacity;
    this.payloadBytes = payloadBytes;
    this.slotBytes = slotBytes;
    this.headerBytes = headerBytes;
    this.i32 = new Int32Array(sab);
    this.f64 = new Float64Array(sab);
    this.f32 = new Float32Array(sab);
    this.u8 = new Uint8Array(sab);
    this.payloadOffsets = new Int32Array(capacity);
    this.slotMetaOffsets = new Int32Array(capacity);
    for (let slot = 0; slot < capacity; slot++) {
      const base = headerBytes + slot * slotBytes;
      this.slotMetaOffsets[slot] = base;
      this.payloadOffsets[slot] = base + FLARE_RING_SLOT_METADATA_BYTES;
    }
    this.scratch = new Uint8Array(payloadBytes);
    this.output = new Uint8Array(payloadBytes);
  }

  get writeSeq(): number {
    return Atomics.load(this.i32, H_WRITE_SEQ);
  }

  get readSeq(): number {
    return Atomics.load(this.i32, H_READ_SEQ);
  }

  /** Producer: record last flare CPU pass duration (milliseconds). */
  publishPumpMs(ms: number): void {
    const us = Number.isFinite(ms) ? Math.max(0, Math.round(ms * 1000)) : 0;
    Atomics.store(this.i32, H_PUMP_US, Math.min(0x7fffffff, us));
  }

  get pumpMs(): number {
    return Atomics.load(this.i32, H_PUMP_US) / 1000;
  }

  /** Producer: write the next half-float component payload + sun meta. */
  publish(timeMs: number, sunX: number, sunY: number, count: number,
          write: (bytes: Uint8Array) => void): number {
    const seq = Atomics.load(this.i32, H_WRITE_SEQ) + 1;
    const slot = (seq - 1) % this.capacity;
    const metaBase = this.slotMetaOffsets[slot]!;
    const metaIndex = metaBase / 4;
    Atomics.store(this.i32, metaIndex, 0);
    this.i32[metaIndex + 1] = seq;
    this.f64[(metaBase + 8) / 8] = timeMs;
    this.f32[(metaBase + 16) / 4] = sunX;
    this.f32[(metaBase + 20) / 4] = sunY;
    this.i32[(metaBase + 24) / 4] = count;
    const payloadOffset = this.payloadOffsets[slot]!;
    const bytes = this.u8.subarray(payloadOffset,
      payloadOffset + this.payloadBytes);
    write(bytes);
    Atomics.store(this.i32, metaIndex, seq);
    Atomics.store(this.i32, H_WRITE_SEQ, seq);
    return seq;
  }

  /** Consumer: pick the next unread component set in ring order. */
  readNext(): FlareComponentsReadResult {
    const writeSeq = Atomics.load(this.i32, H_WRITE_SEQ);
    if (writeSeq <= 0) {
      return this.emptyResult();
    }
    let readSeq = Atomics.load(this.i32, H_READ_SEQ);
    const firstAvailable = Math.max(1, writeSeq - this.capacity + 1);
    if (readSeq < firstAvailable) {
      readSeq = firstAvailable;
    }
    if (readSeq > writeSeq) {
      Atomics.store(this.i32, H_READ_SEQ, readSeq);
      return this.emptyResult();
    }
    const seq = readSeq;
    const slot = (seq - 1) % this.capacity;
    const metaBase = this.slotMetaOffsets[slot]!;
    const metaIndex = metaBase / 4;
    if (Atomics.load(this.i32, metaIndex) !== seq) {
      Atomics.store(this.i32, H_READ_SEQ, seq + 1);
      return this.emptyResult();
    }
    const payloadOffset = this.payloadOffsets[slot]!;
    const source = this.u8.subarray(payloadOffset,
      payloadOffset + this.payloadBytes);
    this.scratch.set(source);
    if (Atomics.load(this.i32, metaIndex) !== seq) {
      Atomics.store(this.i32, H_READ_SEQ, seq + 1);
      return this.emptyResult();
    }
    this.output.set(this.scratch);
    Atomics.store(this.i32, H_READ_SEQ, seq + 1);
    return {
      found: true,
      seq,
      timeMs: this.f64[(metaBase + 8) / 8]!,
      sunX: this.f32[(metaBase + 16) / 4]!,
      sunY: this.f32[(metaBase + 20) / 4]!,
      count: this.i32[(metaBase + 24) / 4]!,
      bytes: this.output,
    };
  }

  private emptyResult(): FlareComponentsReadResult {
    return {
      found: false, seq: 0, timeMs: 0, sunX: 0, sunY: 0, count: 0,
      bytes: this.output,
    };
  }

  reset(): void {
    for (let slot = 0; slot < this.capacity; slot++) {
      const metaBase = this.slotMetaOffsets[slot]!;
      const metaIndex = metaBase / 4;
      Atomics.store(this.i32, metaIndex, 0);
      this.i32[metaIndex + 1] = 0;
      this.f64[(metaBase + 8) / 8] = 0;
      this.f32[(metaBase + 16) / 4] = 0;
      this.f32[(metaBase + 20) / 4] = 0;
      this.i32[(metaBase + 24) / 4] = 0;
      const payloadOffset = this.payloadOffsets[slot]!;
      this.u8.fill(0, payloadOffset, payloadOffset + this.payloadBytes);
    }
    Atomics.store(this.i32, H_WRITE_SEQ, 0);
    Atomics.store(this.i32, H_READ_SEQ, 1);
    Atomics.store(this.i32, H_PUMP_US, 0);
  }
}

const FLARE_RING_SLOT_BYTES = FLARE_RING_SLOT_METADATA_BYTES
  + FLARE_COMPONENT_PAYLOAD_BYTES;
