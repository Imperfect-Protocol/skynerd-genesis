/** Canonical mapping from pre-training diagram nodes to the deep-dive
 *  documentation under docs/documentation. All links open on GitHub at
 *  the repository default branch (main). */
export const DOCUMENTATION_GITHUB_BASE =
  "https://github.com/Imperfect-Protocol/skynerd-genesis/blob/main/docs/documentation";

export const DOCUMENTATION_INDEX_PATH = "README.md";

const COMPONENTS = "07-tensors-and-fuzzy-components";

export const NODE_DOCUMENTATION_PATHS: Readonly<Record<string, string>> = {
  // Perception and control tensors.
  InertialTensor: `${COMPONENTS}/inertial-tensor.md`,
  NavigationTensor: `${COMPONENTS}/navigation-tensor.md`,
  InteroceptiveTensor: `${COMPONENTS}/interoceptive-tensor.md`,
  ControlsTensor: `${COMPONENTS}/controls-tensor.md`,
  TemporalTensor: `${COMPONENTS}/temporal-tensor.md`,
  ManoeuvreTensor: `${COMPONENTS}/manoeuvre-tensor.md`,
  IntuitionTensor: `${COMPONENTS}/intuition-tensor.md`,
  SkillsTensor: `${COMPONENTS}/skills-tensor.md`,
  ExecutiveTensor: `${COMPONENTS}/executive-tensor.md`,
  // Fuzzy encoders and feature builders.
  "FuzzyInertialTensor.encode()": `${COMPONENTS}/fuzzy-inertial-encoder.md`,
  "FuzzyNavigationTensor.encode()":
    `${COMPONENTS}/fuzzy-navigation-encoder.md`,
  "FuzzyInteroceptiveTensor.encode()":
    `${COMPONENTS}/fuzzy-interoceptive-encoder.md`,
  "FuzzyControlsTensor.encode()": `${COMPONENTS}/fuzzy-controls-encoder.md`,
  "FuzzyFeatureBuilder.encode()": `${COMPONENTS}/fuzzy-feature-builder-encode.md`,
  "FuzzyFeatureBuilder.current":
    `${COMPONENTS}/fuzzy-feature-builder-current.md`,
  "FuzzyFeatureBuilder.temporalDelta":
    `${COMPONENTS}/fuzzy-feature-builder-temporal-delta.md`,
  "FuzzyFeatureBuilder.goalDelta":
    `${COMPONENTS}/fuzzy-feature-builder-goal-delta.md`,
  "FuzzyFeatureBuilder.context": `${COMPONENTS}/fuzzy-feature-builder-context.md`,
  "FuzzyFeatureBuilder.intuitionBase()":
    `${COMPONENTS}/fuzzy-feature-builder-intuition-base.md`,
  PlanExecutor: `${COMPONENTS}/plan-executor.md`,
  ManoeuvreParameterSpace: `${COMPONENTS}/manoeuvre-parameter-space.md`,
  // AircraftProfile specification providers (anchored sections).
  fuzzySpeedCentresMps: `${COMPONENTS}/spec-providers.md#fuzzyspeedcentresmps`,
  fuzzyVerticalSpeedCentresMps:
    `${COMPONENTS}/spec-providers.md#fuzzyverticalspeedcentresmps`,
  fuzzyPitchCentresRad:
    `${COMPONENTS}/spec-providers.md#fuzzypitchcentresrad`,
  fuzzyBankCentresRad:
    `${COMPONENTS}/spec-providers.md#fuzzybankcentresrad`,
  fuzzyTurnCentresStdRate:
    `${COMPONENTS}/spec-providers.md#fuzzyturncentresstdrate`,
  fuzzyAltitudeCentresFt:
    `${COMPONENTS}/spec-providers.md#fuzzyaltitudecentresft`,
  fuzzyHeadingSectors:
    `${COMPONENTS}/spec-providers.md#fuzzyheadingsectors`,
  fuzzyControlSurfaceCentres:
    `${COMPONENTS}/spec-providers.md#fuzzycontrolsurfacecentres`,
  fuzzyThrottleCentres:
    `${COMPONENTS}/spec-providers.md#fuzzythrottlecentres`,
  sideslipCentresRad:
    `${COMPONENTS}/spec-providers.md#sideslipcentresrad`,
  fuzzyRateCentresRadS:
    `${COMPONENTS}/spec-providers.md#fuzzyratecentresrads`,
  fuzzyErrorCentresRad:
    `${COMPONENTS}/spec-providers.md#fuzzyerrorcentresrad`,
  fuzzySpeedErrorCentresMps:
    `${COMPONENTS}/spec-providers.md#fuzzyspeederrorcentresmps`,
  fuzzyVsErrorCentresMps:
    `${COMPONENTS}/spec-providers.md#fuzzyvserrorcentresmps`,
  fuzzyIntegralCentres:
    `${COMPONENTS}/spec-providers.md#fuzzyintegralcentres`,
  interoceptiveIncipientThreshold:
    `${COMPONENTS}/spec-providers.md#interoceptiveincipientthreshold`,
  interoceptiveDevelopedThreshold:
    `${COMPONENTS}/spec-providers.md#interoceptivedevelopedthreshold`,
};

export function documentationPathForNode(id: string): string {
  return NODE_DOCUMENTATION_PATHS[id] ?? DOCUMENTATION_INDEX_PATH;
}

export function documentationUrl(path: string): string {
  return `${DOCUMENTATION_GITHUB_BASE}/${path}`;
}

export function documentationUrlForNode(id: string): string {
  return documentationUrl(documentationPathForNode(id));
}

export function documentationIndexUrl(): string {
  return documentationUrl(DOCUMENTATION_INDEX_PATH);
}
