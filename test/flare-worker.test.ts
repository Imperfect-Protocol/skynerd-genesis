/**
 * Flare Renderer Worker hybrid CPU+GPU: CPU geometry/occlusion/component
 * computation streamed through its ring; GPU half-float component quads.
 */
import { readFileSync } from "node:fs";
import { check, section, finish } from "./harness.js";
import {
  SharedFlareRing, FLARE_RING_CAPACITY, FLARE_WORKER_FPS,
} from "../src/app/flare-ring.js";
import {
  FLARE_COMPONENT_BYTES, FLARE_COMPONENT_PAYLOAD_BYTES,
  FLARE_MAX_COMPONENTS, encodeFlareComponents,
} from "../src/app/flare-components.js";
import { buildFlareComponents } from "../src/app/flare-render.js";
import { lensFlareGeometry } from "../src/app/lens-flare.js";

function source(rel: string): string {
  return readFileSync(new URL(rel, import.meta.url).pathname, "utf8");
}

section("Flare Renderer Worker ring and half-float components");
{
  const ring = SharedFlareRing.create();
  const payload = new Uint8Array(FLARE_COMPONENT_PAYLOAD_BYTES);
  payload[0] = 0x3c;
  payload[1] = 0x00;
  const seq = ring.publish(1000, 123.5, 45.25, 1, (bytes) => {
    bytes.set(payload);
  });
  const read = ring.readNext();
  check("flare ring publishes component payload + sun centre meta",
    ring.sab.byteLength === 64 + FLARE_RING_CAPACITY
      * (32 + FLARE_COMPONENT_PAYLOAD_BYTES)
    && read.found && read.seq === seq
    && read.sunX === 123.5 && read.sunY === 45.25
    && read.count === 1
    && read.bytes.length === FLARE_COMPONENT_PAYLOAD_BYTES
    && read.bytes[0] === 0x3c && read.bytes[1] === 0x00);
  const exhaustedFlare = ring.readNext();
  check("flare ring reports no next component set once consumed",
    !exhaustedFlare.found
    && exhaustedFlare.bytes === read.bytes
    && exhaustedFlare.bytes[0] === 0x3c && exhaustedFlare.bytes[1] === 0x00
    && FLARE_RING_CAPACITY >= 16);

  const geometry = lensFlareGeometry("michaelbay", 200, 120, 800, 600,
    1.0, 1.0, 600, 300, 0.2);
  const components = geometry === null ? [] :
    buildFlareComponents(geometry, [0.72, 0.42, 1.0], 1.0);
  const kinds = new Set(components.map((c) => c.kind));
  const encoded = new Uint8Array(FLARE_COMPONENT_PAYLOAD_BYTES);
  const count = encodeFlareComponents(components, encoded);
  let nonzero = false;
  for (let i = 0; i < count * FLARE_COMPONENT_BYTES; i++) {
    if (encoded[i] !== 0) {
      nonzero = true;
      break;
    }
  }
  check("CPU builds disc/ring/streak components encoded as half-floats",
    count === components.length && count > 20
    && count <= FLARE_MAX_COMPONENTS
    && kinds.has(0) && kinds.has(1) && kinds.has(2) && kinds.has(3)
    && nonzero);
}

section("Flare Renderer Worker CPU occlusion and GPU component wiring");
{
  const worker = source("../../src/app/flare-worker.ts");
  const client = source("../../src/app/flare-client.ts");
  const main = source("../../src/app/main.ts");
  const cockpit = source("../../src/app/cockpit.ts");
  const renderer = source(
    "../../imperfect-graphics/src/renderer/gpu-world-renderer.ts");
  check("CPU worker raytraces terrain, computes strength and components",
    worker.includes("sampleSunVisibility(")
    && worker.includes("terrainRayBlocked(origin, dir, terrainHeightAt)")
    && worker.includes("lensFlareStrength(")
    && worker.includes("projectDirectionToPanel(")
    && worker.includes("buildFlareComponents(geometry, tint, strength)")
    && worker.includes("encodeFlareComponents(components, bytes)")
    && FLARE_WORKER_FPS === 100);
  check("main uploads component records and per-pane panel rects",
    main.includes("new FlareClient(")
    && main.includes("panelFlareWorkerRequest(view, layout)")
    && main.includes("setFlareComponents(flare.bytes, flare.count)")
    && main.includes("flareCfd.fresh")
    && main.includes("setFlarePane(")
    && client.includes("this.ring.readNext()")
    && cockpit.includes("export function panelFlareWorkerRequest("));
  check("flare ring pop never blocks and reuses last components when caught up",
    !client.includes("Atomics.wait(")
    && !client.includes("waitAsync(")
    && !source("../../src/app/flare-ring.ts").includes("Atomics.wait(")
    && !source("../../src/app/flare-ring.ts").includes("waitAsync(")
    && client.includes("this.lastComponents = {")
    && client.includes("return this.lastComponents")
    && client.includes("get fresh(): boolean")
    && client.includes("if (!result.found)")
    && source("../../src/app/flare-ring.ts").includes("overwrites the oldest slot")
    && !worker.includes("Atomics.wait(")
    && !worker.includes("waitAsync("));
  check("GPU renders half-float component quads additively",
    renderer.includes("const FLARE_WGSL")
    && renderer.includes("format: \"float16x2\"")
    && renderer.includes("format: \"float16x4\"")
    && renderer.includes("setFlareComponents(bytes: Uint8Array, count: number)")
    && renderer.includes("setFlarePane(x: number, y: number, width: number, height: number)")
    && renderer.includes("tonePass.draw(6, this.flareComponentCount)")
    && renderer.includes("srcFactor: \"one\", dstFactor: \"one\""));
}

finish("flare-worker.test");
