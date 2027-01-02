/**
 * T45 Water CFD Thread ring buffer: a separate SharedArrayBuffer ring from
 * the physics snapshot/trace rings. The Water CFD worker publishes the next
 * water heightmap (header + one f32 height per water tile cell); the main
 * thread picks the next published map sequentially and uploads it to GPU.
 *
 * Layout (all little-endian views over one SAB):
 *   header (64 bytes, Int32):
 *     [0] writeSeq, [1] readSeq, [2] capacity, [3] payloadBytes,
 *     [4] slotBytes, [5] headerBytes, [6] version
 *   slots: 16-byte metadata + fixed payload
 *     seq Int32 at +0 (published last), tick Int32 at +4, timeMs Float64 at +8
 *     payload at +16
 *
 * Payload f32 layout:
 *   [0] originTileX, [1] originTileY, [2] cols (0 = no active water),
 *   [3] rows,
 *   [4 + tileIndex * WATER_TILE_CELLS + cellIndex] = wave height (m)
 */
import {
  WATER_MAP_PAYLOAD_BYTES, WATER_MAP_PAYLOAD_FLOATS, WATER_MAP_RING_CAPACITY,
  WATER_TILE_CELLS,
} from "../../imperfect-graphics/src/kernels/water-tiles.js";

export const WATER_RING_VERSION = 1;
export const WATER_RING_HEADER_BYTES = 64;
export const WATER_RING_SLOT_METADATA_BYTES = 16;

const H_WRITE_SEQ = 0;
const H_READ_SEQ = 1;
const H_CAPACITY = 2;
const H_PAYLOAD_BYTES = 3;
const H_SLOT_BYTES = 4;
const H_HEADER_BYTES = 5;
const H_VERSION = 6;
const H_PUMP_US = 7;

export interface WaterMapReadResult {
  readonly found: boolean;
  readonly seq: number;
  readonly timeMs: number;
  readonly originX: number;
  readonly originY: number;
  readonly cols: number;
  readonly rows: number;
  readonly map: Float32Array;
}

export class SharedWaterMapRing {
  readonly sab: SharedArrayBuffer;
  readonly capacity: number;
  readonly payloadBytes: number;
  readonly slotBytes: number;
  readonly headerBytes: number;
  readonly output: Float32Array;
  private readonly i32: Int32Array;
  private readonly f64: Float64Array;
  private readonly u8: Uint8Array;
  private readonly payloadOffsets: Int32Array;
  private readonly slotMetaOffsets: Int32Array;
  private readonly scratch: Uint8Array;
  private readonly outputBytes: Uint8Array;

  static create(capacity: number = WATER_MAP_RING_CAPACITY):
    SharedWaterMapRing {
    const slotBytes = WATER_RING_SLOT_METADATA_BYTES
      + WATER_MAP_PAYLOAD_BYTES;
    const sab = new SharedArrayBuffer(
      WATER_RING_HEADER_BYTES + capacity * slotBytes);
    const header = new Int32Array(sab, 0, 16);
    header[H_CAPACITY] = capacity;
    header[H_PAYLOAD_BYTES] = WATER_MAP_PAYLOAD_BYTES;
    header[H_SLOT_BYTES] = slotBytes;
    header[H_HEADER_BYTES] = WATER_RING_HEADER_BYTES;
    header[H_VERSION] = WATER_RING_VERSION;
    Atomics.store(header, H_WRITE_SEQ, 0);
    Atomics.store(header, H_READ_SEQ, 1);
    return new SharedWaterMapRing(sab);
  }

  constructor(sab: SharedArrayBuffer) {
    const header = new Int32Array(sab, 0, 16);
    const version = Atomics.load(header, H_VERSION);
    if (version !== WATER_RING_VERSION) {
      throw new Error(`SharedWaterMapRing: unsupported version ${version}`);
    }
    const capacity = Atomics.load(header, H_CAPACITY);
    const payloadBytes = Atomics.load(header, H_PAYLOAD_BYTES);
    const slotBytes = Atomics.load(header, H_SLOT_BYTES);
    const headerBytes = Atomics.load(header, H_HEADER_BYTES);
    if (capacity <= 0 || payloadBytes <= 0
        || slotBytes !== WATER_RING_SLOT_METADATA_BYTES + payloadBytes
        || headerBytes !== WATER_RING_HEADER_BYTES
        || sab.byteLength < headerBytes + capacity * slotBytes) {
      throw new Error("SharedWaterMapRing: malformed SAB header");
    }
    this.sab = sab;
    this.capacity = capacity;
    this.payloadBytes = payloadBytes;
    this.slotBytes = slotBytes;
    this.headerBytes = headerBytes;
    this.i32 = new Int32Array(sab);
    this.f64 = new Float64Array(sab);
    this.u8 = new Uint8Array(sab);
    this.payloadOffsets = new Int32Array(capacity);
    this.slotMetaOffsets = new Int32Array(capacity);
    for (let slot = 0; slot < capacity; slot++) {
      const base = headerBytes + slot * slotBytes;
      this.slotMetaOffsets[slot] = base;
      this.payloadOffsets[slot] = base + WATER_RING_SLOT_METADATA_BYTES;
    }
    this.scratch = new Uint8Array(payloadBytes);
    this.output = new Float32Array(WATER_MAP_PAYLOAD_FLOATS);
    this.outputBytes = new Uint8Array(this.output.buffer);
  }

  get writeSeq(): number {
    return Atomics.load(this.i32, H_WRITE_SEQ);
  }

  get readSeq(): number {
    return Atomics.load(this.i32, H_READ_SEQ);
  }

  /** Producer: record the last Water CFD pump duration (milliseconds). */
  publishPumpMs(ms: number): void {
    const us = Number.isFinite(ms) ? Math.max(0, Math.round(ms * 1000)) : 0;
    Atomics.store(this.i32, H_PUMP_US, Math.min(0x7fffffff, us));
  }

  /** Consumer: last recorded Water CFD pump duration, milliseconds. */
  get pumpMs(): number {
    return Atomics.load(this.i32, H_PUMP_US) / 1000;
  }

  /** Producer: write the next map payload and publish it; overwrites oldest
   *  slot when full and never waits for the consumer. */
  publishMap(timeMs: number,
             write: (payload: Float32Array) => void): number {
    const seq = Atomics.load(this.i32, H_WRITE_SEQ) + 1;
    const slot = (seq - 1) % this.capacity;
    const metaBase = this.slotMetaOffsets[slot]!;
    const metaIndex = metaBase / 4;
    Atomics.store(this.i32, metaIndex, 0);
    this.i32[metaIndex + 1] = seq;
    this.f64[(metaBase + 8) / 8] = timeMs;
    const payloadOffset = this.payloadOffsets[slot]!;
    const f32 = new Float32Array(this.sab, payloadOffset,
      this.payloadBytes / 4);
    write(f32);
    Atomics.store(this.i32, metaIndex, seq);
    Atomics.store(this.i32, H_WRITE_SEQ, seq);
    return seq;
  }

  /** Consumer: pick the next unread published map in ring order. */
  readNext(): WaterMapReadResult {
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
    this.outputBytes.set(this.scratch);
    Atomics.store(this.i32, H_READ_SEQ, seq + 1);
    return {
      found: true,
      seq,
      timeMs: this.f64[(metaBase + 8) / 8]!,
      originX: this.output[0]!,
      originY: this.output[1]!,
      cols: this.output[2]!,
      rows: this.output[3]!,
      map: this.output,
    };
  }

  private emptyResult(): WaterMapReadResult {
    return {
      found: false, seq: 0, timeMs: 0,
      originX: 0, originY: 0, cols: 0, rows: 0, map: this.output,
    };
  }

  reset(): void {
    for (let slot = 0; slot < this.capacity; slot++) {
      const metaBase = this.slotMetaOffsets[slot]!;
      const metaIndex = metaBase / 4;
      Atomics.store(this.i32, metaIndex, 0);
      this.i32[metaIndex + 1] = 0;
      this.f64[(metaBase + 8) / 8] = 0;
      const payloadOffset = this.payloadOffsets[slot]!;
      this.u8.fill(0, payloadOffset, payloadOffset + this.payloadBytes);
    }
    Atomics.store(this.i32, H_WRITE_SEQ, 0);
    Atomics.store(this.i32, H_READ_SEQ, 1);
    Atomics.store(this.i32, H_PUMP_US, 0);
  }
}

export { WATER_TILE_CELLS };
