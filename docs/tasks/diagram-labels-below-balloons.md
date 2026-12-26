# diagram-labels-below-balloons

## Bug

Diagram tensor labels (`#bootLabels`, z-index 20) drew on top of the selection
description balloon (`#bootInfo`, z-index 2).

## Fix

Raised `.boot-info` to z-index 40 and `.brain-tooltip` to z-index 50, keeping
both description surfaces above the label overlay.

## Verification

- Web TypeScript build clean.
