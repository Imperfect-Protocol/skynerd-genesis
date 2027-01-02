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

/** MFD display in Zen/Fullscreen: ~24% of cockpit height, clamped, and
 *  a centered 4:3-ish instrument bezel that never resizes the side
 *  viewports (it overlays the lower centre dashboard above them). */
export const MFD_HEIGHT_FRACTION = 0.24;
export const MFD_MIN_HEIGHT_PX = 110;
export const MFD_MAX_HEIGHT_PX = 220;
/** Always leave at least this much cockpit view above the MFD. */
export const MFD_MIN_VIEW_PX = 60;
export const MFD_ASPECT_RATIO = 1.4;
export const MFD_BOTTOM_PX = 12;
export const MFD_CONTROLS_GAP_PX = 8;
export const MFD_SIDE_MARGIN_PX = 24;
/** Top/bottom padding around the centered MFD inside the cockpit panel. */
export const MFD_PANEL_PAD_PX = 34;
/** Bezel chrome per side (7 px padding + 2 px border in CSS). */
export const MFD_BEZEL_CHROME_PX = 9;

/** The MFD display height for a cockpit content height, in CSS pixels. */
export function mfdStripHeight(availableHeight: number): number {
  const available = Number.isFinite(availableHeight)
    ? Math.max(0, availableHeight) : 0;
  if (available <= 0) {
    return 0;
  }
  const desired = Math.max(MFD_MIN_HEIGHT_PX,
    Math.min(MFD_MAX_HEIGHT_PX, available * MFD_HEIGHT_FRACTION));
  return Math.min(desired, Math.max(0, available - MFD_MIN_VIEW_PX));
}

/** The centered MFD bezel size: height from mfdStripHeight, width from
 *  the instrument aspect ratio clamped inside the cockpit width. */
export function mfdDisplaySize(availableHeight: number,
                               availableWidth: number): {
  width: number; height: number;
} {
  const height = mfdStripHeight(availableHeight);
  if (height <= 0 || !Number.isFinite(availableWidth)
      || availableWidth <= 0) {
    return { width: 0, height: 0 };
  }
  const maxWidth = Math.max(0, availableWidth - MFD_SIDE_MARGIN_PX);
  const width = Math.min(maxWidth, Math.round(height * MFD_ASPECT_RATIO));
  return { width, height };
}
