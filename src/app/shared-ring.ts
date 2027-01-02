/**
 * Lock-free SharedArrayBuffer snapshot ring (T35).
 *
 * Layout (all little-endian views over one SAB):
 *   header (64 bytes, Int32 header):
 *     [0] writeSeq   — last snapshot sequence published by producer (0 = none)
 *     [1] readSeq    — next sequence the consumer will consider (starts at 1)
 *     [2] capacity
 *     [3] payloadBytes
 *     [4] slotBytes
 *     [5] headerBytes
 *     [6] version
 *   slots: each slot = 16-byte metadata + fixed payload bytes
 *     seq   Int32  at +0   (published last; torn-read guard)
 *     tick  Int32  at +4
 *     timeMs Float64 at +8
 *     payload bytes at +16 (8-byte aligned)
 *
 * Producer writes payload, then Atomics.store(slot.seq, seq), then
 * Atomics.store(writeSeq, seq). Consumer copies payload into a scratch
 * buffer, re-checks slot.seq, and only then copies it to its output. No
 * Atomics.wait / locks / blocking anywhere.
 */

export const RING_VERSION = 1;
export const RING_HEADER_BYTES = 64;
export const RING_SLOT_METADATA_BYTES = 16;
export const RING_DEFAULT_CAPACITY = 256;
export const RING_DEFAULT_LAG_MS = 16;

const H_WRITE_SEQ = 0;
const H_READ_SEQ = 1;
const H_CAPACITY = 2;
const H_PAYLOAD_BYTES = 3;
const H_SLOT_BYTES = 4;
const H_HEADER_BYTES = 5;
const H_VERSION = 6;

export interface RingReadResult {
  readonly found: boolean;
  readonly seq: number;
  readonly tick: number;
  readonly timeMs: number;
}

/** Common wall-clock timebase usable from both main and worker threads. */
export function commonNowMs(): number {
  return Date.now();
}

export class SharedSnapshotRing {
  readonly sab: SharedArrayBuffer;
  readonly capacity: number;
  readonly payloadBytes: number;
  readonly slotBytes: number;
  readonly headerBytes: number;
  private readonly i32: Int32Array;
  private readonly f64: Float64Array;
  private readonly u8: Uint8Array;
  private readonly payloadOffsets: Int32Array;
  private readonly scratch: Uint8Array;
  private readonly slotSeqs: Int32Array;

  static create(capacity: number = RING_DEFAULT_CAPACITY,
                payloadBytes: number = 1024): SharedSnapshotRing {
    if (!Number.isInteger(capacity) || capacity <= 0) {
      throw new Error(`SharedSnapshotRing: invalid capacity ${capacity}`);
    }
    if (!Number.isInteger(payloadBytes) || payloadBytes <= 0
        || payloadBytes % 8 !== 0) {
      throw new Error(`SharedSnapshotRing: invalid payloadBytes ${payloadBytes}`);
    }
    const slotBytes = RING_SLOT_METADATA_BYTES + payloadBytes;
    const headerBytes = RING_HEADER_BYTES;
    const sab = new SharedArrayBuffer(
      headerBytes + capacity * slotBytes);
    const header = new Int32Array(sab, 0, 16);
    header[H_CAPACITY] = capacity;
    header[H_PAYLOAD_BYTES] = payloadBytes;
    header[H_SLOT_BYTES] = slotBytes;
    header[H_HEADER_BYTES] = headerBytes;
    header[H_VERSION] = RING_VERSION;
    Atomics.store(header, H_WRITE_SEQ, 0);
    Atomics.store(header, H_READ_SEQ, 1);
    return new SharedSnapshotRing(sab);
  }

  constructor(sab: SharedArrayBuffer) {
    if (sab.byteLength < RING_HEADER_BYTES) {
      throw new Error("SharedSnapshotRing: SAB too small for header");
    }
    const header = new Int32Array(sab, 0, 16);
    const version = Atomics.load(header, H_VERSION);
    if (version !== RING_VERSION) {
      throw new Error(
        `SharedSnapshotRing: unsupported SAB version ${version}`);
    }
    const capacity = Atomics.load(header, H_CAPACITY);
    const payloadBytes = Atomics.load(header, H_PAYLOAD_BYTES);
    const slotBytes = Atomics.load(header, H_SLOT_BYTES);
    const headerBytes = Atomics.load(header, H_HEADER_BYTES);
    if (capacity <= 0 || payloadBytes <= 0
        || slotBytes !== RING_SLOT_METADATA_BYTES + payloadBytes
        || headerBytes !== RING_HEADER_BYTES
        || sab.byteLength < headerBytes + capacity * slotBytes) {
      throw new Error("SharedSnapshotRing: malformed SAB header");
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
    this.slotSeqs = new Int32Array(capacity);
    for (let slot = 0; slot < capacity; slot++) {
      const base = headerBytes + slot * slotBytes;
      this.payloadOffsets[slot] = base + RING_SLOT_METADATA_BYTES;
      this.slotSeqs[slot] = base;
    }
    this.scratch = new Uint8Array(payloadBytes);
  }

  get writeSeq(): number {
    return Atomics.load(this.i32, H_WRITE_SEQ);
  }

  get readSeq(): number {
    return Atomics.load(this.i32, H_READ_SEQ);
  }

  /** Producer: reserve the next slot (overwrites oldest when full). */
  beginWrite(tick: number, timeMs: number): {
    slot: number; seq: number; f64: Float64Array; i32: Int32Array;
    bytes: Uint8Array;
  } {
    const seq = Atomics.load(this.i32, H_WRITE_SEQ) + 1;
    const slot = (seq - 1) % this.capacity;
    const metaBase = this.slotSeqs[slot]!;
    // Invalidate the old slot sequence before overwriting its payload so a
    // concurrent consumer rejects a torn read.
    Atomics.store(this.i32, metaBase / 4, 0);
    this.i32[metaBase / 4 + 1] = tick;
    this.f64[(metaBase + 8) / 8] = timeMs;
    const payloadOffset = this.payloadOffsets[slot]!;
    return {
      slot, seq,
      f64: new Float64Array(this.sab, payloadOffset,
        this.payloadBytes / 8),
      i32: new Int32Array(this.sab, payloadOffset,
        this.payloadBytes / 4),
      bytes: new Uint8Array(this.sab, payloadOffset, this.payloadBytes),
    };
  }

  /** Producer: release-order publish of the slot then writeSeq. */
  publish(slot: number, seq: number): void {
    const metaBase = this.slotSeqs[slot]!;
    Atomics.store(this.i32, metaBase / 4, seq);
    Atomics.store(this.i32, H_WRITE_SEQ, seq);
  }

  /** Convenience producer call: write payload then publish. */
  publishPayload(tick: number, timeMs: number,
                 write: (payload: {
                   f64: Float64Array; i32: Int32Array; bytes: Uint8Array;
                 }) => void): number {
    const pending = this.beginWrite(tick, timeMs);
    write({ f64: pending.f64, i32: pending.i32, bytes: pending.bytes });
    this.publish(pending.slot, pending.seq);
    return pending.seq;
  }

  /** Consumer: copy the newest snapshot with timeMs <= nowMs - lagMs into
   *  `outputBytes`. Torn slots are skipped; newer slots stay for later.
   *  Returns found=false when nothing eligible exists (reuse last snapshot). */
  readNewestEligible(nowMs: number, lagMs: number,
                     outputBytes: Uint8Array): RingReadResult {
    const cutoff = nowMs - lagMs;
    const writeSeq = Atomics.load(this.i32, H_WRITE_SEQ);
    let readSeq = Atomics.load(this.i32, H_READ_SEQ);
    if (writeSeq <= 0) {
      return { found: false, seq: 0, tick: 0, timeMs: 0 };
    }
    const firstAvailable = Math.max(1, writeSeq - this.capacity + 1);
    if (readSeq < firstAvailable || readSeq > writeSeq + 1) {
      // Clamp both directions: a reset while the consumer held an old
      // sequence must not leave readSeq ahead of the fresh ring forever.
      readSeq = firstAvailable;
    }
    let newRead = readSeq;
    let best: RingReadResult = { found: false, seq: 0, tick: 0, timeMs: 0 };
    for (let seq = readSeq; seq <= writeSeq; seq++) {
      const slot = (seq - 1) % this.capacity;
      const metaBase = this.slotSeqs[slot]!;
      const seqOffset = metaBase / 4;
      const timeMs = this.f64[(metaBase + 8) / 8]!;
      if (timeMs > cutoff) {
        newRead = seq;
        break;
      }
      const before = Atomics.load(this.i32, seqOffset);
      if (before !== seq) {
        newRead = seq + 1;
        continue;
      }
      const payloadOffset = this.payloadOffsets[slot]!;
      const source = this.u8.subarray(payloadOffset,
        payloadOffset + this.payloadBytes);
      this.scratch.set(source);
      const after = Atomics.load(this.i32, seqOffset);
      if (after !== seq) {
        newRead = seq + 1;
        continue;                 // overwritten mid-read: skip torn slot
      }
      outputBytes.set(this.scratch);
      const tick = this.i32[metaBase / 4 + 1]!;
      best = { found: true, seq, tick, timeMs };
      newRead = seq + 1;
    }
    Atomics.store(this.i32, H_READ_SEQ, newRead);
    return best;
  }

  /** Clear every slot and reset sequence indices to initial values. */
  reset(): void {
    for (let slot = 0; slot < this.capacity; slot++) {
      const metaBase = this.slotSeqs[slot]!;
      Atomics.store(this.i32, metaBase / 4, 0);
      this.i32[metaBase / 4 + 1] = 0;
      this.f64[(metaBase + 8) / 8] = 0;
      const payloadOffset = this.payloadOffsets[slot]!;
      this.u8.fill(0, payloadOffset, payloadOffset + this.payloadBytes);
    }
    Atomics.store(this.i32, H_WRITE_SEQ, 0);
    Atomics.store(this.i32, H_READ_SEQ, 1);
  }
}
