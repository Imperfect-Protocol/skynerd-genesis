/**
 * Aircraft/simulator profile (M3, ADR-004): every physical class centre,
 * threshold, envelope bound and temporal window the brain uses. Values
 * default to the synthetic 1111 kg battle-C172 model constants used by
 * the frozen simulator — these are SIMULATOR-MODEL constants, never
 * aircraft POH limits or real-aircraft procedures. Override per
 * experiment; the profile's version string keys reproducibility.
 *
 * Generic tensor code must never hard-code physical thresholds: it reads
 * them from here.
 */
export const DEFAULT_PROFILE_VERSION = "battle-c172-synthetic-v1";

export class ProfileError extends Error {
  constructor(message: string) {
    super(`profile: ${message}`);
  }
}

export interface ProfileInput {
  readonly version?: string;
  // Flight class centres (SI units unless noted).
  readonly pitchCentresRad?: readonly number[];
  readonly bankCentresRad?: readonly number[];
  readonly turnCentresStdRate?: readonly number[];
  readonly verticalSpeedCentresMps?: readonly number[];
  readonly speedCentresMps?: readonly number[];
  readonly sideslipCentresRad?: readonly number[];
  readonly loadFactorCentresG?: readonly number[];
  // Location.
  readonly altitudeBandEdgesFt?: readonly number[];
  readonly routeRelationCentresRad?: readonly number[];
  // Controls forces (newtons; pilot frame pull-positive, right-positive).
  readonly pitchForceCentresN?: readonly number[];
  readonly rollForceCentresN?: readonly number[];
  readonly rudderForceCentresN?: readonly number[];
  readonly forceRateCentresNs?: readonly number[];
  // Energy (M4).
  readonly criticalAoaRad?: number;
  readonly stallMarginAoaCentresRad?: readonly number[];
  readonly kineticSpeedCentresMps?: readonly number[];
  readonly potentialAltitudeCentresM?: readonly number[];
  readonly energyTrendCentresMps?: readonly number[];
  readonly propulsivePowerCentres?: readonly number[];
  readonly asymmetrySideslipEdgesRad?: readonly number[];
  readonly departureYawRateRadS?: number;
  readonly departureRollRateRadS?: number;
  readonly departureSustainS?: number;
  // Temporal windows (sim seconds) for ManeuverTensor.
  readonly maneuverWindowsS?: readonly number[];
  readonly maneuverHysteresisS?: number;
  readonly turnSeverityStdRateEdges?: readonly number[];
  readonly verticalModeEdgesMps?: readonly number[];
  readonly attitudeRegimeBankRad?: number;
  readonly attitudeRegimePitchRad?: number;
  readonly invertedBankRad?: number;
  readonly missionAltitudeDeltaCentresM?: readonly number[];
  // Unified ReLU fuzzy tensor class centres.
  readonly fuzzySpeedCentresMps?: readonly number[];
  readonly fuzzyVerticalSpeedCentresMps?: readonly number[];
  readonly fuzzyPitchCentresRad?: readonly number[];
  readonly fuzzyBankCentresRad?: readonly number[];
  readonly fuzzyTurnCentresStdRate?: readonly number[];
  readonly fuzzyAltitudeCentresFt?: readonly number[];
  readonly fuzzyControlSurfaceCentres?: readonly number[];
  readonly fuzzyThrottleCentres?: readonly number[];
  readonly fuzzyHeadingSectors?: number;
  readonly fuzzyRateCentresRadS?: readonly number[];
  readonly fuzzyErrorCentresRad?: readonly number[];
  readonly fuzzySpeedErrorCentresMps?: readonly number[];
  readonly fuzzyVsErrorCentresMps?: readonly number[];
  readonly fuzzyIntegralCentres?: readonly number[];
  // Fuzzy InteroceptiveTensor stall classification: ASI vs BANK-dependent Vstall.
  readonly fuzzyStallSpeed1gMps?: number;
  readonly fuzzyStallSpeedRiskMargin?: number;
  readonly fuzzyStallMinCosBank?: number;
  readonly fuzzyVerticalSignScaleMps?: number;
  // Intuition expected-anomaly window and developed hazard override.
  readonly interoceptiveIncipientThreshold?: number;
  readonly interoceptiveDevelopedThreshold?: number;
  // C172 VSI full-scale indications: +2000 / -2000 ft/min.
  readonly maxVsiMps?: number;
  readonly minVsiMps?: number;
  // C172 turn coordinator full-scale: +/-3 standard rates (normalized +/-1).
  readonly maxTurnCoord?: number;
  readonly minTurnCoord?: number;
  // Synthetic-model envelope (deterministic guard; never trainable).
  readonly envelope?: {
    readonly maxBankRad: number;
    readonly minPitchRad: number;
    readonly maxPitchRad: number;
    readonly minSpeedMps: number;
    readonly maxSpeedMps: number;
    readonly minAltitudeAglM: number;
  };
  // Configured hazard / recovery profile catalogue (M5).
  readonly recoveryProfiles?: readonly string[];
  // Deterministic arbitration thresholds (M6; never trainable).
  readonly arbiter?: {
    readonly minSensorConfidenceClass: number;
    readonly protectiveHazardMinConfidenceClass: number;
    readonly maxAltitudeDeltaM: number;
    readonly maxReferenceAgeS: number;
  };
  // Baseline servo output bounds/rate limits (M7; never trainable).
  readonly servo?: {
    readonly maxSurfaceRateRadS: number;
    readonly maxThrottleRatePerS: number;
    readonly trimThrottle: number;
  };
}

export class AircraftProfile {
  readonly version: string;
  readonly pitchCentresRad: readonly number[];
  readonly bankCentresRad: readonly number[];
  readonly turnCentresStdRate: readonly number[];
  readonly verticalSpeedCentresMps: readonly number[];
  readonly speedCentresMps: readonly number[];
  readonly sideslipCentresRad: readonly number[];
  readonly loadFactorCentresG: readonly number[];
  readonly altitudeBandEdgesFt: readonly number[];
  readonly routeRelationCentresRad: readonly number[];
  readonly pitchForceCentresN: readonly number[];
  readonly rollForceCentresN: readonly number[];
  readonly rudderForceCentresN: readonly number[];
  readonly forceRateCentresNs: readonly number[];
  readonly criticalAoaRad: number;
  readonly stallMarginAoaCentresRad: readonly number[];
  readonly kineticSpeedCentresMps: readonly number[];
  readonly potentialAltitudeCentresM: readonly number[];
  readonly energyTrendCentresMps: readonly number[];
  readonly propulsivePowerCentres: readonly number[];
  readonly asymmetrySideslipEdgesRad: readonly number[];
  readonly departureYawRateRadS: number;
  readonly departureRollRateRadS: number;
  readonly departureSustainS: number;
  readonly maneuverWindowsS: readonly number[];
  readonly maneuverHysteresisS: number;
  readonly turnSeverityStdRateEdges: readonly number[];
  readonly verticalModeEdgesMps: readonly number[];
  readonly attitudeRegimeBankRad: number;
  readonly attitudeRegimePitchRad: number;
  readonly invertedBankRad: number;
  readonly missionAltitudeDeltaCentresM: readonly number[];
  readonly fuzzySpeedCentresMps: readonly number[];
  readonly fuzzyVerticalSpeedCentresMps: readonly number[];
  readonly fuzzyPitchCentresRad: readonly number[];
  readonly fuzzyBankCentresRad: readonly number[];
  readonly fuzzyTurnCentresStdRate: readonly number[];
  readonly fuzzyAltitudeCentresFt: readonly number[];
  readonly fuzzyControlSurfaceCentres: readonly number[];
  readonly fuzzyThrottleCentres: readonly number[];
  readonly fuzzyHeadingSectors: number;
  readonly fuzzyRateCentresRadS: readonly number[];
  readonly fuzzyErrorCentresRad: readonly number[];
  readonly fuzzySpeedErrorCentresMps: readonly number[];
  readonly fuzzyVsErrorCentresMps: readonly number[];
  readonly fuzzyIntegralCentres: readonly number[];
  readonly fuzzyStallSpeed1gMps: number;
  readonly fuzzyStallSpeedRiskMargin: number;
  readonly fuzzyStallMinCosBank: number;
  readonly fuzzyVerticalSignScaleMps: number;
  readonly interoceptiveIncipientThreshold: number;
  readonly interoceptiveDevelopedThreshold: number;
  readonly maxVsiMps: number;
  readonly minVsiMps: number;
  readonly maxTurnCoord: number;
  readonly minTurnCoord: number;
  readonly envelope: {
    readonly maxBankRad: number;
    readonly minPitchRad: number;
    readonly maxPitchRad: number;
    readonly minSpeedMps: number;
    readonly maxSpeedMps: number;
    readonly minAltitudeAglM: number;
  };
  readonly recoveryProfiles: readonly string[];
  readonly arbiter: {
    readonly minSensorConfidenceClass: number;
    readonly protectiveHazardMinConfidenceClass: number;
    readonly maxAltitudeDeltaM: number;
    readonly maxReferenceAgeS: number;
  };
  readonly servo: {
    readonly maxSurfaceRateRadS: number;
    readonly maxThrottleRatePerS: number;
    readonly trimThrottle: number;
  };

  constructor(input: ProfileInput = {}) {
    const deg = Math.PI / 180.0;
    this.version = input.version ?? DEFAULT_PROFILE_VERSION;
    this.pitchCentresRad = input.pitchCentresRad
      ?? [-20 * deg, -11 * deg, -4 * deg, 0, 4 * deg, 11 * deg, 20 * deg];
    this.bankCentresRad = input.bankCentresRad
      ?? [-40 * deg, -24 * deg, -10 * deg, 0, 10 * deg, 24 * deg, 40 * deg];
    this.turnCentresStdRate = input.turnCentresStdRate
      ?? [-2.0, -1.0, 0.0, 1.0, 2.0];
    this.verticalSpeedCentresMps = input.verticalSpeedCentresMps
      ?? [-8, -4, -1, 0, 1, 4, 8];
    this.speedCentresMps = input.speedCentresMps
      ?? [15, 25, 33, 38, 45, 55, 70];
    this.sideslipCentresRad = input.sideslipCentresRad
      ?? [-0.15, -0.06, 0.0, 0.06, 0.15];
    this.loadFactorCentresG = input.loadFactorCentresG
      ?? [-1.0, 0.5, 1.0, 2.0, 3.5];
    this.altitudeBandEdgesFt = input.altitudeBandEdgesFt
      ?? [500, 1000, 2000, 3000, 4000, 5000, 6000];
    this.routeRelationCentresRad = input.routeRelationCentresRad
      ?? [-0.6, -0.3, -0.1, 0.0, 0.1, 0.3, 0.6];
    this.pitchForceCentresN = input.pitchForceCentresN
      ?? [-120, -70, -25, 0, 25, 70, 120];
    this.rollForceCentresN = input.rollForceCentresN
      ?? [-80, -45, -15, 0, 15, 45, 80];
    this.rudderForceCentresN = input.rudderForceCentresN
      ?? [-100, -45, 0, 45, 100];
    this.forceRateCentresNs = input.forceRateCentresNs
      ?? [-200, -60, 0, 60, 200];
    this.criticalAoaRad = input.criticalAoaRad ?? 0.35;   // synthetic alphaStall
    this.stallMarginAoaCentresRad = input.stallMarginAoaCentresRad
      ?? [0.05, 0.13, 0.19, 0.25, 0.315, 0.37];
    this.kineticSpeedCentresMps = input.kineticSpeedCentresMps
      ?? [20, 28, 34, 42, 55];
    this.potentialAltitudeCentresM = input.potentialAltitudeCentresM
      ?? [100, 300, 800, 1500, 2500];
    this.energyTrendCentresMps = input.energyTrendCentresMps
      ?? [-3, -1, 0, 1, 3];
    this.propulsivePowerCentres = input.propulsivePowerCentres
      ?? [0.15, 0.4, 0.65, 0.85, 1.0];
    this.asymmetrySideslipEdgesRad = input.asymmetrySideslipEdgesRad
      ?? [0.03, 0.10];
    this.departureYawRateRadS = input.departureYawRateRadS ?? 0.5;
    this.departureRollRateRadS = input.departureRollRateRadS ?? 0.8;
    this.departureSustainS = input.departureSustainS ?? 0.4;
    this.maneuverWindowsS = input.maneuverWindowsS ?? [0.6, 2.0, 6.0];
    this.maneuverHysteresisS = input.maneuverHysteresisS ?? 0.4;
    this.turnSeverityStdRateEdges = input.turnSeverityStdRateEdges
      ?? [0.25, 1.0, 2.0];
    this.verticalModeEdgesMps = input.verticalModeEdgesMps
      ?? [-0.5, 0.5];
    this.attitudeRegimeBankRad = input.attitudeRegimeBankRad ?? 60 * deg;
    this.attitudeRegimePitchRad = input.attitudeRegimePitchRad ?? 30 * deg;
    this.invertedBankRad = input.invertedBankRad ?? 120 * deg;
    this.missionAltitudeDeltaCentresM = input.missionAltitudeDeltaCentresM
      ?? [-500, -250, -100, 0, 100, 250, 500];
    // C172 VSI full-scale: +2000 / -2000 ft/min = +/-10.16 m/s.
    const c172VsiFullScaleMps = 2000 * 0.3048 / 60;
    this.maxVsiMps = input.maxVsiMps ?? c172VsiFullScaleMps;
    this.minVsiMps = input.minVsiMps ?? -c172VsiFullScaleMps;
    this.maxTurnCoord = input.maxTurnCoord ?? 1.0;
    this.minTurnCoord = input.minTurnCoord ?? -1.0;
    this.fuzzySpeedCentresMps = input.fuzzySpeedCentresMps
      ?? [18, 22, 26, 30, 34, 38, 42, 46, 50, 58, 66];
    this.fuzzyVerticalSpeedCentresMps = input.fuzzyVerticalSpeedCentresMps
      ?? [this.minVsiMps, -8, -6, -4, -2, -1, 0, 1, 2, 4, 6, 8, this.maxVsiMps];
    this.fuzzyPitchCentresRad = input.fuzzyPitchCentresRad
      ?? Array.from({ length: 13 }, (_, i) => -1.5 + i * 0.25);
    this.fuzzyBankCentresRad = input.fuzzyBankCentresRad
      ?? Array.from({ length: 17 }, (_, i) =>
        -Math.PI + i * (Math.PI / 8));
    this.fuzzyTurnCentresStdRate = input.fuzzyTurnCentresStdRate
      ?? [-3, -2.25, -1.5, -0.75, 0, 0.75, 1.5, 2.25, 3];
    this.fuzzyAltitudeCentresFt = input.fuzzyAltitudeCentresFt
      ?? [0, 500, 1000, 2000, 3000, 4000, 5000, 6000];
    this.fuzzyControlSurfaceCentres = input.fuzzyControlSurfaceCentres
      ?? Array.from({ length: 11 }, (_, i) => -0.35 + i * 0.07);
    this.fuzzyThrottleCentres = input.fuzzyThrottleCentres
      ?? Array.from({ length: 9 }, (_, i) => i * 0.125);
    this.fuzzyHeadingSectors = input.fuzzyHeadingSectors ?? 24;
    this.fuzzyRateCentresRadS = input.fuzzyRateCentresRadS
      ?? [-2, -1, -0.5, -0.25, 0, 0.25, 0.5, 1, 2];
    this.fuzzyErrorCentresRad = input.fuzzyErrorCentresRad
      ?? [-1.2, -0.6, -0.3, -0.1, 0, 0.1, 0.3, 0.6, 1.2];
    this.fuzzySpeedErrorCentresMps = input.fuzzySpeedErrorCentresMps
      ?? [-20, -10, -5, -2, 0, 2, 5, 10, 20];
    this.fuzzyVsErrorCentresMps = input.fuzzyVsErrorCentresMps
      ?? [-8, -4, -2, -0.5, 0, 0.5, 2, 4, 8];
    this.fuzzyIntegralCentres = input.fuzzyIntegralCentres
      ?? [-0.05, -0.02, -0.01, 0, 0.01, 0.02, 0.05, 0.1, 0.15];
    // 1 g clean stall from the synthetic C172 model: CLmax 2.2 at 1111 kg /
    // 16.17 m² gives ~50 mph (~22.37 m/s). Bank raises Vstall by
    // sqrt(1 / cos(bank)); risk fades to zero at the configured margin.
    this.fuzzyStallSpeed1gMps = input.fuzzyStallSpeed1gMps ?? 22.37;
    this.fuzzyStallSpeedRiskMargin = input.fuzzyStallSpeedRiskMargin ?? 1.4;
    this.fuzzyStallMinCosBank = input.fuzzyStallMinCosBank ?? 0.2;
    this.fuzzyVerticalSignScaleMps = input.fuzzyVerticalSignScaleMps ?? 0.25;
    this.interoceptiveIncipientThreshold =
      input.interoceptiveIncipientThreshold ?? 0.5;
    this.interoceptiveDevelopedThreshold =
      input.interoceptiveDevelopedThreshold ?? 0.9;
    this.envelope = input.envelope ?? {
      maxBankRad: 50 * deg,       // guardian DANGER_BANK_RAD (synthetic)
      minPitchRad: -15 * deg,     // guardian DANGER_PITCH_RAD (synthetic)
      maxPitchRad: 25 * deg,      // synthetic symmetric envelope bound
      minSpeedMps: 55 / 2.23694,  // guardian DANGER_SPEED_MPH (synthetic)
      maxSpeedMps: 145 / 2.23694, // guardian DANGER_OVERSPEED_MPH (synthetic)
      minAltitudeAglM: 15.0,      // synthetic clearance floor
    };
    this.recoveryProfiles = input.recoveryProfiles
      ?? ["synthetic:push-reduce-aoa", "synthetic:wings-level-recover"];
    this.arbiter = input.arbiter ?? {
      minSensorConfidenceClass: 2,
      protectiveHazardMinConfidenceClass: 2,
      maxAltitudeDeltaM: 500,
      maxReferenceAgeS: 1.0,
    };
    this.servo = input.servo ?? {
      maxSurfaceRateRadS: 1.0,
      maxThrottleRatePerS: 0.5,
      trimThrottle: 0.8,
    };
    this.validate();
  }

  private validate(): void {
    const allFinite = (values: readonly number[]): boolean =>
      values.every((v) => Number.isFinite(v));
    const strictlyAscending = (values: readonly number[]): boolean =>
      values.every((v, i) => i === 0 || v > values[i - 1]);
    const tables: Array<[string, readonly number[]]> = [
      ["pitchCentresRad", this.pitchCentresRad],
      ["bankCentresRad", this.bankCentresRad],
      ["turnCentresStdRate", this.turnCentresStdRate],
      ["verticalSpeedCentresMps", this.verticalSpeedCentresMps],
      ["speedCentresMps", this.speedCentresMps],
      ["sideslipCentresRad", this.sideslipCentresRad],
      ["loadFactorCentresG", this.loadFactorCentresG],
      ["altitudeBandEdgesFt", this.altitudeBandEdgesFt],
      ["routeRelationCentresRad", this.routeRelationCentresRad],
      ["pitchForceCentresN", this.pitchForceCentresN],
      ["rollForceCentresN", this.rollForceCentresN],
      ["rudderForceCentresN", this.rudderForceCentresN],
      ["forceRateCentresNs", this.forceRateCentresNs],
      ["stallMarginAoaCentresRad", this.stallMarginAoaCentresRad],
      ["asymmetrySideslipEdgesRad", this.asymmetrySideslipEdgesRad],
      ["kineticSpeedCentresMps", this.kineticSpeedCentresMps],
      ["potentialAltitudeCentresM", this.potentialAltitudeCentresM],
      ["energyTrendCentresMps", this.energyTrendCentresMps],
      ["propulsivePowerCentres", this.propulsivePowerCentres],
      ["maneuverWindowsS", this.maneuverWindowsS],
      ["turnSeverityStdRateEdges", this.turnSeverityStdRateEdges],
      ["verticalModeEdgesMps", this.verticalModeEdgesMps],
      ["missionAltitudeDeltaCentresM", this.missionAltitudeDeltaCentresM],
      ["fuzzySpeedCentresMps", this.fuzzySpeedCentresMps],
      ["fuzzyVerticalSpeedCentresMps", this.fuzzyVerticalSpeedCentresMps],
      ["fuzzyPitchCentresRad", this.fuzzyPitchCentresRad],
      ["fuzzyBankCentresRad", this.fuzzyBankCentresRad],
      ["fuzzyTurnCentresStdRate", this.fuzzyTurnCentresStdRate],
      ["fuzzyAltitudeCentresFt", this.fuzzyAltitudeCentresFt],
      ["fuzzyControlSurfaceCentres", this.fuzzyControlSurfaceCentres],
      ["fuzzyThrottleCentres", this.fuzzyThrottleCentres],
      ["fuzzyRateCentresRadS", this.fuzzyRateCentresRadS],
      ["fuzzyErrorCentresRad", this.fuzzyErrorCentresRad],
      ["fuzzySpeedErrorCentresMps", this.fuzzySpeedErrorCentresMps],
      ["fuzzyVsErrorCentresMps", this.fuzzyVsErrorCentresMps],
      ["fuzzyIntegralCentres", this.fuzzyIntegralCentres],
    ];
    for (const [name, values] of tables) {
      if (values.length < 2 || !allFinite(values) || !strictlyAscending(values)) {
        throw new ProfileError(`${name} must be finite and strictly ascending`);
      }
    }
    if (!(this.criticalAoaRad > 0)) {
      throw new ProfileError("criticalAoaRad must be positive");
    }
    if (!(this.fuzzyStallSpeed1gMps > 0)) {
      throw new ProfileError("fuzzyStallSpeed1gMps must be positive");
    }
    if (!(this.fuzzyStallSpeedRiskMargin > 1)) {
      throw new ProfileError("fuzzyStallSpeedRiskMargin must be above 1");
    }
    if (!(this.fuzzyStallMinCosBank > 0 && this.fuzzyStallMinCosBank <= 1)) {
      throw new ProfileError("fuzzyStallMinCosBank must be in (0, 1]");
    }
    if (!(this.fuzzyVerticalSignScaleMps > 0)) {
      throw new ProfileError("fuzzyVerticalSignScaleMps must be positive");
    }
    if (!(this.interoceptiveIncipientThreshold > 0
          && this.interoceptiveIncipientThreshold
            < this.interoceptiveDevelopedThreshold
          && this.interoceptiveDevelopedThreshold <= 1)) {
      throw new ProfileError(
        "interoceptive thresholds must satisfy 0 < incipient < developed <= 1");
    }
    if (!(this.maxVsiMps > 0) || !(this.minVsiMps < 0)
        || !(this.minVsiMps < this.maxVsiMps)) {
      throw new ProfileError("VSI full-scale bounds must straddle zero");
    }
    if (!(this.maxTurnCoord > 0) || !(this.minTurnCoord < 0)
        || !(this.minTurnCoord < this.maxTurnCoord)) {
      throw new ProfileError("turn coordinator bounds must straddle zero");
    }
    if (!(this.maneuverHysteresisS >= 0)) {
      throw new ProfileError("maneuverHysteresisS must be non-negative");
    }
    if (this.maneuverWindowsS.length !== 3) {
      throw new ProfileError("maneuverWindowsS needs short/medium/long");
    }
    if (!Number.isSafeInteger(this.fuzzyHeadingSectors)
        || this.fuzzyHeadingSectors < 2) {
      throw new ProfileError("fuzzyHeadingSectors must be an integer >= 2");
    }
  }
}

export const DEFAULT_PROFILE = new AircraftProfile();
