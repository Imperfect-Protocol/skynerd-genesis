/** Pure panel-width law for the side/left grips.
 *
 * A panel stays visible while its dragged width is >= 64 px. Crossing
 * below 64 px collapses it completely; from hidden, a pull of more than
 * 64 px in the grow direction reopens it and tracks the pointer from
 * the 64 px floor. Kept DOM-free so Node tests can gate the law. */
export const PANEL_HIDE_PX = 64;

export interface PanelDragResult {
  readonly width: number;
  readonly hidden: boolean;
}

export function dragPanelWidth(
  startWidth: number,
  growDelta: number,
  maxWidth: number,
  hiddenBefore: boolean,
): PanelDragResult {
  const max = Math.max(PANEL_HIDE_PX, maxWidth);
  if (hiddenBefore) {
    if (growDelta <= PANEL_HIDE_PX) {
      return { width: 0, hidden: true };
    }
    return {
      width: Math.min(max, Math.max(PANEL_HIDE_PX, growDelta)),
      hidden: false,
    };
  }
  const raw = startWidth + growDelta;
  if (raw < PANEL_HIDE_PX) {
    return { width: 0, hidden: true };
  }
  return { width: Math.min(max, Math.max(PANEL_HIDE_PX, raw)), hidden: false };
}
