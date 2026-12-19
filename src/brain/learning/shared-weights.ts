/**
 * Shared Stage A tensor weights. One buffer, four model views, seven
 * group workers. There are no locks, no Atomics and no ownership
 * handoff: every worker writes the same Float64Array cells whenever its
 * own loop reaches a backprop step. The resulting race is intentional.
 */
import { type MlpWeightViews } from "./pretraining.js";

export interface SharedModelSpec {
  readonly inputSize: number;
  readonly hiddenSize: number;
  readonly outputSize: number;
}

interface WeightRegion {
  readonly w1: number;
  readonly b1: number;
  readonly w2: number;
  readonly b2: number;
}

export class SharedBrainWeights {
  readonly buffer: SharedArrayBuffer;
  private readonly regions: readonly WeightRegion[];

  constructor(specs: readonly SharedModelSpec[],
              buffer?: SharedArrayBuffer) {
    let floats = 0;
    const regions: WeightRegion[] = [];
    for (const spec of specs) {
      const w1 = floats;
      floats += spec.hiddenSize * spec.inputSize;
      const b1 = floats;
      floats += spec.hiddenSize;
      const w2 = floats;
      floats += spec.outputSize * spec.hiddenSize;
      const b2 = floats;
      floats += spec.outputSize;
      regions.push({ w1, b1, w2, b2 });
    }
    this.regions = regions;
    this.buffer = buffer ?? new SharedArrayBuffer(
      floats * Float64Array.BYTES_PER_ELEMENT);
  }

  view(index: number, spec: SharedModelSpec): MlpWeightViews {
    const region = this.regions[index];
    if (region === undefined) {
      throw new Error(`shared-weights: bad model ${index}`);
    }
    const floats = new Float64Array(this.buffer);
    return {
      w1: floats.subarray(region.w1,
        region.w1 + spec.hiddenSize * spec.inputSize),
      b1: floats.subarray(region.b1, region.b1 + spec.hiddenSize),
      w2: floats.subarray(region.w2,
        region.w2 + spec.outputSize * spec.hiddenSize),
      b2: floats.subarray(region.b2, region.b2 + spec.outputSize),
    };
  }

}
