/**
 * T36 — explicit bounded loops and documented loop limits.
 */
import { readFileSync } from "node:fs";
import { check, section, finish } from "./harness.js";

function source(rel: string): string {
  return readFileSync(new URL(rel, import.meta.url).pathname, "utf8");
}

const LIMITS = source("../../src/core/loop-limits.ts");
const DOC = source("../../docs/documentation/02-flight-physics-of-skynerd.md");
const AI_DOC = source("../../docs/documentation/04-artificial-intelligence.md");
const BRAIN_DOC = source("../../docs/documentation/06-skynerd-brain-architecture.md");

section("T36 every loop-limits constant is documented");
{
  const constants = [...LIMITS.matchAll(
    /export const (MAX_[A-Z0-9_]+) = ([0-9_]+);/g)]
    .map((match) => ({ name: match[1]!, value: match[2]! }));
  check("loop-limits exports the documented constant set",
    constants.length === 24);
  const missing: string[] = [];
  for (const entry of constants) {
    const row = DOC.split("\n").find((line) =>
      line.startsWith(`| \`${entry.name}\` |`));
    if (row === undefined) {
      missing.push(entry.name);
      continue;
    }
    const cells = row.split("|").map((cell) => cell.trim());
    const ok = row.includes(`\`${entry.value}\``)
      && cells.length >= 6
      && (cells[3]?.length ?? 0) > 0
      && (cells[4]?.length ?? 0) > 0;
    if (!ok) {
      missing.push(entry.name);
    }
  }
  check("every loop-limits constant has value, loop use and rationale",
    missing.length === 0);
  check("AI and brain docs cross-link the loop bounds section",
    AI_DOC.includes("02-flight-physics-of-skynerd.md#loop-bounds-and-safety-limits")
    && BRAIN_DOC.includes("02-flight-physics-of-skynerd.md#loop-bounds-and-safety-limits"));
}

section("T36 physics/AI loops have explicit header bounds");
{
  const files = [
    "src/learning/servo-tensor.ts",
    "src/brain/learning/plan-executor.ts",
    "src/learning/guardian.ts",
    "src/app/hud-delta.ts",
    "src/app/cockpit.ts",
    "src/physics/flaps.ts",
    "src/learning/school.ts",
    "src/learning/genetic-classroom.ts",
    "src/core/rng.ts",
    "src/brain/gpu/engine.ts",
    "src/app/flora.ts",
    "src/app/ground.ts",
    "src/app/lens-flare.ts",
    "src/app/pretrain-worker.ts",
    "src/app/pretrain-orchestrator.ts",
    "src/app/main.ts",
  ];
  const bad: string[] = [];
  for (const rel of files) {
    const text = source(`../../${rel}`);
    if (text.includes("for (;;)") || text.includes("while (true)")
        || /\bdo\s*\{/.test(text)) {
      bad.push(`${rel}: unbounded loop form`);
    }
    const whilePattern = /\bwhile\s*\(([^)]*)\)/g;
    for (const match of text.matchAll(whilePattern)) {
      const condition = match[1] ?? "";
      if (!condition.includes("<")) {
        bad.push(`${rel}: while (${condition.trim()})`);
      }
    }
  }
  check("no unbounded for/while/do loops remain in physics/AI paths",
    bad.length === 0);
}

finish("loop-bounds.test");
