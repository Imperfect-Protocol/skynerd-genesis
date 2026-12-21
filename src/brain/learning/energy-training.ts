/**
 * Shared EnergyTensor teacher labels and training rules.
 *
 * The deterministic conditions below are SUPERVISION ONLY. The runtime
 * EnergyTensor is a tensor whose weights are trained from these labels;
 * no rule is coded into its inference path.
 *
 * Inputs: ASI, VSI, BANK, TURNCOORD rate + slip/skid ball.
 * Outputs: CLIMB, DESCEND, STALL, SPINLEFT, SPINRIGHT.
 */
import { type AircraftProfile } from "../config/profile.js";
import { PatternPolicy } from "./pattern-policy.js";
import {
  energyInputFeatures, type EnergyTensorWeights,
} from "../tensors/fuzzy.js";

export const ENERGY_TRAINING_OUTPUTS = 5;

export interface EnergyTeacherSample {
  readonly asi: number;
  readonly vsi: number;
  readonly bank: number;
  readonly turnCoord: number;
  readonly slipSkid: number;
  readonly features: readonly number[];
  readonly target: readonly number[];
}

/** Teacher targets for one frame: CLIMB, DESCEND, STALL, SPINLEFT, SPINRIGHT.
 *  CLIMB scales linearly from 0 at VSI 0 to 1 at +MAX_VSI; DESCEND
 *  scales from 0 at VSI 0 to 1 at MIN_VSI (the C172 VSI full-scale).
 *  SPINLEFT/SPINRIGHT scale the same way with the turn coordinator
 *  toward MIN_TURN/MAX_TURN. */
export function energyTeacherTargets(
  profile: AircraftProfile,
  asi: number,
  vsi: number,
  bank: number,
  turnCoord: number,
  _slipSkid: number,
): readonly [number, number, number, number, number] {
  const loadFactor = 1.0 / Math.max(
    profile.fuzzyStallMinCosBank, Math.cos(Math.abs(bank)));
  const vStallBank = profile.fuzzyStallSpeed1gMps * Math.sqrt(loadFactor);
  const stall = asi < vStallBank;
  const climb = Math.max(0.0, Math.min(1.0, vsi / profile.maxVsiMps));
  const descend = Math.max(0.0, Math.min(1.0, vsi / profile.minVsiMps));
  const spinLeft = Math.max(0.0,
    Math.min(1.0, turnCoord / profile.minTurnCoord));
  const spinRight = Math.max(0.0,
    Math.min(1.0, turnCoord / profile.maxTurnCoord));
  return [
    climb,
    descend,
    stall ? 1.0 : 0.0,
    spinLeft,
    spinRight,
  ];
}

/** The shared EnergyTensor training set. Same grid for offline, pretrain,
 *  and inflight learning. */
export function energyTrainingSamples(
  profile: AircraftProfile,
): readonly EnergyTeacherSample[] {
  const speeds = [
    0, 12, 18, 20, 22, 24, 26, 28, 30, 34, 42, 52, 66,
  ];
  const banks = [...profile.fuzzyBankCentresRad];
  const vsis = [...profile.fuzzyVerticalSpeedCentresMps,
    -profile.maxVsiMps * 0.5, profile.maxVsiMps * 0.5];
  const turns = profile.fuzzyTurnCentresStdRate.map((v) => v / 3.0);
  const slips = [-0.15, 0, 0.15];
  const entries: EnergyTeacherSample[] = [];
  for (const asi of speeds) {
    for (const vsi of vsis) {
      for (const bank of banks) {
        for (const turnCoord of turns) {
          for (const slipSkid of slips) {
            entries.push({
              asi, vsi, bank, turnCoord, slipSkid,
              features: energyInputFeatures(
                profile, asi, vsi, bank, turnCoord, slipSkid),
              target: energyTeacherTargets(
                profile, asi, vsi, bank, turnCoord, slipSkid),
            });
          }
        }
      }
    }
  }
  return entries;
}

/** Train the EnergyTensor weights with the same least-squares rule used
 *  by the offline unified-network trainer. */
export function trainEnergyWeights(
  profile: AircraftProfile,
  ridge: number = 1e-4,
): EnergyTensorWeights {
  const entries = energyTrainingSamples(profile);
  const inputSize = entries[0]?.features.length ?? 0;
  const policy = new PatternPolicy(
    inputSize, ENERGY_TRAINING_OUTPUTS, 1, 7717);
  policy.fitLeastSquares(entries.map((entry) => ({
    features: entry.features,
    elementId: 0,
    target: entry.target,
  })), ridge);
  const snap = policy.snapshot();
  const weights = Array.from({ length: ENERGY_TRAINING_OUTPUTS }, (_, output) =>
    Array.from(snap.weights[0].slice(output * inputSize,
      (output + 1) * inputSize)));
  const biases = Array.from(snap.biases[0]);
  return {
    inputSize,
    outputCount: ENERGY_TRAINING_OUTPUTS,
    weights,
    biases,
  };
}
