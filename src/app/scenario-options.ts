/** The scenario dropdown's options: lessons, then the Drone Attack and
 *  Free Flight scenarios in that order. Pure so Node tests can verify
 *  the menu without a DOM. */
export const WAVES_SCENARIO = "drone-attack-waves";
export const FREE_FLIGHT_SCENARIO = "free-flight";
export const FREE_FLIGHT_1500_SCENARIO = "free-flight-1500";

export function isFreeFlightScenario(id: string): boolean {
  return id === FREE_FLIGHT_SCENARIO || id === FREE_FLIGHT_1500_SCENARIO;
}

export interface ScenarioOption {
  readonly value: string;
  readonly label: string;
}

const SCENARIO_LABEL_OVERRIDES: Readonly<Record<string, string>> = {
  climb_to_5000: "Climb 1000 ft to 1500 ft",
  descend_to_1000: "Descend 1500 ft to 1000 ft",
};

function lessonTitleOf(name: string): string {
  const small = new Set(["to", "for", "and", "of", "in"]);
  return name.replace(/_/g, " ").split(" ")
    .map((word, i) => i > 0 && small.has(word)
      ? word
      : word.charAt(0).toUpperCase() + word.slice(1))
    .join(" ");
}

export function scenarioOptions(lessons: readonly string[]):
  ScenarioOption[] {
  const options: ScenarioOption[] = lessons.map((name, i) => ({
    value: name,
    label: `Lesson ${i + 1}: ${
      SCENARIO_LABEL_OVERRIDES[name] ?? lessonTitleOf(name)}`,
  }));
  options.push({
    value: WAVES_SCENARIO, label: "Scenario 1: Drone Attack",
  });
  options.push({
    value: FREE_FLIGHT_SCENARIO, label: "Scenario 2: Free Flight: Runway",
  });
  options.push({
    value: FREE_FLIGHT_1500_SCENARIO,
    label: "Scenario 3: Free Flight: 1500ft",
  });
  return options;
}
