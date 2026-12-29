/**
 * Keyboard focus policy: flight keys belong to the aircraft unless the
 * person is genuinely typing into a text field. Dropdowns, buttons,
 * sliders, checkboxes and the canvas never block flight keys.
 */

const TEXT_INPUT_TYPES: readonly string[] = [
  "", "text", "search", "email", "password", "number", "tel", "url",
];

/** True only for text-entry targets that legitimately consume keys. */
export function blocksPlayerKeys(tagName: string, inputType: string,
                                 contentEditable: boolean): boolean {
  if (contentEditable) {
    return true;
  }
  if (tagName.toUpperCase() === "TEXTAREA") {
    return true;
  }
  if (tagName.toUpperCase() !== "INPUT") {
    return false;
  }
  return TEXT_INPUT_TYPES.includes(inputType.toLowerCase());
}

/** DOM adapter for blocksPlayerKeys. */
export function isEditableTarget(target: EventTarget | null): boolean {
  if (target === null || typeof target !== "object") {
    return false;
  }
  const element = target as {
    tagName?: unknown; type?: unknown; isContentEditable?: unknown;
  };
  if (typeof element.tagName !== "string") {
    return false;
  }
  return blocksPlayerKeys(element.tagName,
    typeof element.type === "string" ? element.type : "",
    element.isContentEditable === true);
}
