/** Pure lesson-scenario dropdown sync helper.
 *
 * The school's auto Next Manoeuvre changes its active lesson without
 * firing the dropdown's change event. This helper mirrors that new
 * lesson into state + both scenario selects only when the current
 * scenario is a lesson (never for Drone Attack / Free Flight) and the
 * values diverge; it never triggers a scenario switch. */
export interface ScenarioSelects {
  readonly scenario: { value: string };
  readonly fullscreenScenario: { value: string } | null;
}

export function syncLessonScenario(
  state: { scenario: string },
  els: ScenarioSelects,
  currentLesson: string,
  specialScenario: boolean,
): boolean {
  if (specialScenario || state.scenario === currentLesson) {
    return false;
  }
  state.scenario = currentLesson;
  els.scenario.value = currentLesson;
  if (els.fullscreenScenario !== null) {
    els.fullscreenScenario.value = currentLesson;
  }
  return true;
}
