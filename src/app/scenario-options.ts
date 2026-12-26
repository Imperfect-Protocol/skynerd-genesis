/** The scenario dropdown's options: lessons, then the Drone Attack and
 *  Free Flight scenarios in that order. Pure so Node tests can verify
 *  the menu without a DOM. */
export const WAVES_SCENARIO = "drone-attack-waves";
export const FREE_FLIGHT_SCENARIO = "free-flight";

export interface ScenarioOption {
  readonly value: string;
  readonly label: string;
}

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
    label: `Lesson ${i + 1}: ${lessonTitleOf(name)}`,
  }));
  options.push({
    value: WAVES_SCENARIO, label: "Scenario 1: Drone Attack",
  });
  options.push({
    value: FREE_FLIGHT_SCENARIO, label: "Scenario 2: Free Flight",
  });
  return options;
}
