# c172-headlight-mounting

## Goal

Check the Cessna 172 POH and mount the headlight spot lights correctly.

## POH reference

Cessna 172S POH Section 7: exterior lighting includes a dual landing
(inboard) / taxi (outboard) light configuration in the **left wing leading
edge**, installed between wing stations WS 100.00 and WS 118.00
(~2.54-3.00 m left of centerline).

## Changes

- `C172_HEADLIGHT_MOUNTS` in `airport-lights.ts`: left wing leading edge
  body-FLU coordinates (x = +0.37 m LE, y = 2.64 m landing / 2.92 m taxi,
  z from 1.5 deg dihedral); landing aims farther/narrower, taxi shorter/wider.
- `DroneView` carries the aircraft body axes; `drawAircraftHeadlight`
  transforms each mount into world space and projects two ground spots.
- Added POH mount/geometry and spot-projection tests.
