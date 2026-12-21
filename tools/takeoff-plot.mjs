/** Render experiments/results/takeoff-steering-y.csv as a simple SVG/HTML
 *  chart: Instructor (blue) vs AI (orange) Steering Y over takeoff. */
import { readFileSync, writeFileSync } from "node:fs";

const csv = readFileSync("experiments/results/takeoff-steering-y.csv", "utf8")
  .trim().split("\n");
const header = csv.shift().split(",");
const at = (name) => header.indexOf(name);
const rows = csv.map((line) => {
  const cells = line.split(",");
  return {
    time: Number(cells[at("time_s")]),
    element: cells[at("element")],
    instructor: Number(cells[at("instructor_y_rad")]),
    ai: Number(cells[at("ai_y_rad")]),
  };
});
const W = 1200, H = 420, padL = 60, padR = 20, padT = 30, padB = 40;
const tMax = Math.max(1, rows[rows.length - 1]?.time ?? 1);
let lo = Infinity, hi = -Infinity;
for (const row of rows) {
  lo = Math.min(lo, row.instructor, row.ai);
  hi = Math.max(hi, row.instructor, row.ai);
}
if (!Number.isFinite(lo) || !Number.isFinite(hi)) { lo = -0.05; hi = 0.3; }
const span = Math.max(0.05, hi - lo);
const xOf = (t) => padL + (t / tMax) * (W - padL - padR);
const yOf = (v) => padT + (1 - (v - lo) / span) * (H - padT - padB);
const path = (key) => rows.map((row, i) =>
  `${i === 0 ? "M" : "L"}${xOf(row.time).toFixed(2)},${yOf(row[key]).toFixed(2)}`
).join(" ");
const ticks = 5;
let grid = "";
for (let i = 0; i <= ticks; i++) {
  const t = (i / ticks) * tMax;
  const x = xOf(t);
  grid += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${H - padB}" stroke="#173042" stroke-width="1"/>`
    + `<text x="${x}" y="${H - 14}" fill="#8fb4c8" font-size="12" text-anchor="middle">${t.toFixed(0)}s</text>`;
}
for (let i = 0; i <= 4; i++) {
  const v = lo + (i / 4) * span;
  const y = yOf(v);
  grid += `<line x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="#173042" stroke-width="1"/>`
    + `<text x="${padL - 8}" y="${y + 4}" fill="#8fb4c8" font-size="12" text-anchor="end">${v.toFixed(3)}</text>`;
}
const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">
<rect width="100%" height="100%" fill="#071320"/>
<text x="${padL}" y="20" fill="#d6f1ff" font-family="monospace" font-size="14">Takeoff — Steering Y (rad): Instructor vs AI</text>
${grid}
<path d="${path("instructor")}" fill="none" stroke="#35c8ff" stroke-width="1.5"/>
<path d="${path("ai")}" fill="none" stroke="#ff9f45" stroke-width="1.5"/>
<line x1="${W - 220}" y1="18" x2="${W - 190}" y2="18" stroke="#35c8ff" stroke-width="2"/>
<text x="${W - 184}" y="22" fill="#35c8ff" font-family="monospace" font-size="12">Instructor</text>
<line x1="${W - 110}" y1="18" x2="${W - 80}" y2="18" stroke="#ff9f45" stroke-width="2"/>
<text x="${W - 74}" y="22" fill="#ff9f45" font-family="monospace" font-size="12">AI</text>
</svg>\n`;
writeFileSync("experiments/results/takeoff-steering-y.svg", svg);
const html = `<!doctype html><meta charset="utf-8"><title>Takeoff Steering Y</title>
<body style="margin:0;background:#071320;color:#d6f1ff;font-family:monospace">
${svg.replace('<?xml version="1.0"?>', "")}</body>`;
writeFileSync("experiments/results/takeoff-steering-y.html", html);
console.log("wrote experiments/results/takeoff-steering-y.svg and .html");
