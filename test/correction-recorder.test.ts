/**
 * T14/T21 — CorrectionRecorder fixed-size typed rows, O(1) active metadata,
 * capacity/eviction, and CSV-only multi-run export with snapshot columns.
 */
import { readFileSync } from "node:fs";
import { check, section, finish } from "./harness.js";
import {
  CORRECTION_AOA_SURFACES, CORRECTION_CSV_COLUMNS,
  CORRECTION_GUST_SURFACES, CORRECTION_ROW_LAYOUT, CORRECTION_ROW_STRIDE,
  CorrectionRecorder, buildCorrectionCsv, buildCorrectionExport,
  correctionFilename, correctionsCsv, decodeCorrectionRow,
  encodeCorrectionRow, encodeCorrectionRowInto, snapshotHash,
  type CorrectionRowInput, type CorrectionRunMetadata,
} from "../src/app/correction-recorder.js";
import type { UnifiedNetworkSnapshot } from "../src/brain/learning/unified-network.js";
import { parseCsv } from "./csv-helper.js";

const aoa = (base: number): Record<string, number> =>
  Object.fromEntries(CORRECTION_AOA_SURFACES.map((name, i) => [name, base + i]));
const gust = (base: number): Record<string, number> =>
  Object.fromEntries(CORRECTION_GUST_SURFACES.map((name, i) => [name, base + i]));

function sample(overrides: Partial<CorrectionRowInput> = {}):
    CorrectionRowInput {
  return {
    tick: 12,
    time: 0.12,
    picControls: [0.1, 0.2, 0.3, 0.4],
    playerCorrection: [0.01, 0.02, 0.03, 0.04],
    finalControls: [0.11, 0.22, 0.33, 0.44],
    surfaces: [0.5, 0.6, 0.7, 0.8],
    position: [10, 20, 30],
    velocity: [1, 2, 3],
    attitude: [0.05, 0.06, 0.07],
    rates: [0.08, 0.09, 0.1],
    asi: 31,
    alpha: 0.12,
    beta: 0.02,
    altitude: 500,
    vsi: 2.5,
    surfaceAoA: aoa(0.01),
    stall: Object.fromEntries(CORRECTION_AOA_SURFACES.map((name, i) =>
      [name, i % 2])),
    flapSelector: 1,
    flapPositionDeg: 10,
    brakeLeft: 0.25,
    brakeRight: 0.5,
    trim: 0.03,
    gustWind: [4, 5, 6],
    gustAlpha: gust(0.001),
    ...overrides,
  };
}

const metadata: CorrectionRunMetadata = {
  runId: "run-1",
  attemptId: "level_cruise-1",
  lesson: "level_cruise",
  scenario: "level_cruise",
  picChoice: "instructor",
  secondSeatChoice: "player",
  gustSeed: 7,
  sampleRateHz: 100,
  startedAt: "2026-12-26T10:00:00.000Z",
  endedAt: null,
  endReason: null,
};

section("CorrectionRecorder fixed-size row arrays (T21)");
{
  check("fixed row layout is contiguous and documented",
    CORRECTION_ROW_STRIDE === CORRECTION_ROW_LAYOUT.stride
    && CORRECTION_ROW_LAYOUT.surfaceAoA === CORRECTION_ROW_LAYOUT.gustWind + 3
    && CORRECTION_ROW_LAYOUT.stall ===
      CORRECTION_ROW_LAYOUT.surfaceAoA + CORRECTION_AOA_SURFACES.length
    && CORRECTION_ROW_LAYOUT.gustAlpha ===
      CORRECTION_ROW_LAYOUT.stall + CORRECTION_AOA_SURFACES.length
    && CORRECTION_ROW_STRIDE ===
      CORRECTION_ROW_LAYOUT.gustAlpha + CORRECTION_GUST_SURFACES.length);
  {
    const input = sample();
    const array = encodeCorrectionRow(7, input);
    const decoded = decodeCorrectionRow(array, metadata);
    check("fixed row array round-trips every field and per-surface map",
      array instanceof Float64Array
      && array.length === CORRECTION_ROW_STRIDE
      && decoded.seq === 7 && decoded.runId === metadata.runId
      && decoded.attemptId === metadata.attemptId
      && decoded.lesson === metadata.lesson
      && decoded.scenario === metadata.scenario
      && decoded.picChoice === metadata.picChoice
      && decoded.secondSeatChoice === metadata.secondSeatChoice
      && decoded.tick === input.tick && decoded.time === input.time
      && JSON.stringify(decoded.picControls) ===
        JSON.stringify(input.picControls)
      && JSON.stringify(decoded.playerCorrection) ===
        JSON.stringify(input.playerCorrection)
      && JSON.stringify(decoded.finalControls) ===
        JSON.stringify(input.finalControls)
      && JSON.stringify(decoded.surfaces) === JSON.stringify(input.surfaces)
      && JSON.stringify(decoded.position) === JSON.stringify(input.position)
      && JSON.stringify(decoded.velocity) === JSON.stringify(input.velocity)
      && JSON.stringify(decoded.attitude) === JSON.stringify(input.attitude)
      && JSON.stringify(decoded.rates) === JSON.stringify(input.rates)
      && decoded.asi === input.asi && decoded.alpha === input.alpha
      && decoded.beta === input.beta && decoded.altitude === input.altitude
      && decoded.vsi === input.vsi
      && JSON.stringify(decoded.surfaceAoA) ===
        JSON.stringify(input.surfaceAoA)
      && JSON.stringify(decoded.stall) === JSON.stringify(input.stall)
      && decoded.flapSelector === input.flapSelector
      && decoded.flapPositionDeg === input.flapPositionDeg
      && decoded.brakeLeft === input.brakeLeft
      && decoded.brakeRight === input.brakeRight
      && decoded.trim === input.trim
      && JSON.stringify(decoded.gustWind) ===
        JSON.stringify(input.gustWind)
      && JSON.stringify(decoded.gustAlpha) ===
        JSON.stringify(input.gustAlpha));
    const reused = new Float64Array(CORRECTION_ROW_STRIDE);
    encodeCorrectionRowInto(reused, 9, input);
    check("encodeInto fills an existing fixed row in place",
      reused[CORRECTION_ROW_LAYOUT.seq] === 9
      && reused[CORRECTION_ROW_LAYOUT.gustWind] === 4);
    const nullable = sample({ gustWind: null, gustAlpha: null });
    const decodedNull = decodeCorrectionRow(
      encodeCorrectionRow(1, nullable), metadata);
    check("nullable gustWind/gustAlpha round-trip via NaN sentinel",
      decodedNull.gustWind === null && decodedNull.gustAlpha === null);
  }
  {
    const recorder = new CorrectionRecorder(1000);
    const meta = recorder.beginRun({
      attemptId: "a", lesson: "level_cruise", scenario: "level_cruise",
      picChoice: "instructor", secondSeatChoice: "player",
      gustSeed: 0, sampleRateHz: 100,
    });
    const activeMeta = recorder.activeRunMetadata;
    for (let i = 0; i < 2000; i++) {
      recorder.record(sample({ tick: i, time: i * 0.01 }));
    }
    const storage = recorder as unknown as {
      runs_: { rows: unknown[]; rowCount: number; head: number }[];
    };
    const stored = storage.runs_[0]!;
    const materialized = recorder.runs[0]!;
    check("hot path stores fixed Float64Array rows with O(1) active metadata",
      recorder.activeRunMetadata === activeMeta
      && activeMeta === meta
      && recorder.count === 1000 && recorder.dropped === 1000
      && recorder.runCount === 1
      && stored.rows.length === 1000
      && stored.rowCount === 1000
      && stored.rows.every((row) =>
        row instanceof Float64Array && row.length === CORRECTION_ROW_STRIDE)
      && materialized.rows.length === 1000
      && materialized.summary.rowCount === 1000
      && materialized.summary.dropped === 1000
      && materialized.rows[0]!.tick === 1000
      && materialized.rows[0]!.seq === 1001
      && materialized.rows[999]!.tick === 1999
      && materialized.summary.durationSeconds > 9.9
      && materialized.summary.durationSeconds < 10.0);
  }
  {
    const recorder = new CorrectionRecorder(3);
    recorder.beginRun({
      attemptId: "a", lesson: "x", scenario: "x", picChoice: "instructor",
      secondSeatChoice: "player", gustSeed: null, sampleRateHz: 100,
    });
    for (let i = 0; i < 5; i++) {
      recorder.record(sample({ tick: i, time: i }));
    }
    const run = recorder.runs[0]!;
    check("bounded capacity evicts oldest rows in chronological order",
      run.rows.map((row) => row.tick).join(",") === "2,3,4"
      && run.rows.map((row) => row.seq).join(",") === "3,4,5"
      && run.summary.rowCount === 3 && run.summary.dropped === 2
      && recorder.dropped === 2 && recorder.count === 3);
  }
}

section("CSV-only multi-run export (T14)");
{
  const recorder = new CorrectionRecorder(100);
  const specialLesson = 'lesson,"quoted"\nline';
  recorder.beginRun({
    attemptId: "attempt,1", lesson: specialLesson,
    scenario: 'scenario "quoted"', picChoice: "instructor",
    secondSeatChoice: "player", gustSeed: 12, sampleRateHz: 100,
    startedAt: "2026-12-26T10:00:00.000Z",
  });
  recorder.record(sample({ tick: 0, time: 0 }));
  recorder.record(sample({ tick: 1, time: 0.01,
    gustWind: null, gustAlpha: null }));
  recorder.endRun("flight-ended", "2026-12-26T10:00:01.000Z");
  recorder.beginRun({
    attemptId: "attempt-2", lesson: "takeoff", scenario: "takeoff",
    picChoice: "ai", secondSeatChoice: "player", gustSeed: 12,
    sampleRateHz: 100, startedAt: "2026-12-26T10:00:02.000Z",
  });
  recorder.record(sample({ tick: 0, time: 0, playerCorrection: [0, 0, 0, 0] }));
  const studentSnapshot = {
    version: "unified-network/1", marker: "student",
  } as unknown as UnifiedNetworkSnapshot;
  const aiSnapshot = {
    version: "unified-network/1", marker: "ai",
  } as unknown as UnifiedNetworkSnapshot;
  const countBefore = recorder.count;
  const exported = buildCorrectionExport(recorder, {
    students: [{ id: 1, snapshot: studentSnapshot }],
    ai: aiSnapshot,
    pretraining: { checkpoint: "weights/unified-tensor-network.csv" },
    exportedAt: "2026-12-26T10:00:00Z",
  });
  const csv = correctionsCsv(exported);
  const parsed = parseCsv(csv);
  const header = parsed[0]!;
  const rows = parsed.slice(1);
  const col = (name: string): number => header.indexOf(name);
  const first = rows[0]!;
  const second = rows[1]!;
  const third = rows[2]!;
  check("CSV header has run metadata, fixed row columns and snapshot columns",
    header.join(",") === CORRECTION_CSV_COLUMNS.join(",")
    && header.slice(0, 11).join(",") ===
      "runId,attemptId,lesson,scenario,picChoice,secondSeatChoice,gustSeed,sampleRateHz,startedAt,endedAt,endReason"
    && header.includes("seq") && header.includes("tick")
    && header.includes("time") && header.includes("picControls")
    && header.includes("playerCorrection") && header.includes("finalControls")
    && header.includes("surfaces") && header.includes("position")
    && header.includes("velocity") && header.includes("attitude")
    && header.includes("rates") && header.includes("asi")
    && header.includes("alpha") && header.includes("beta")
    && header.includes("altitude") && header.includes("vsi")
    && header.includes("surfaceAoA") && header.includes("stall")
    && header.includes("flapSelector") && header.includes("flapPositionDeg")
    && header.includes("brakeLeft") && header.includes("brakeRight")
    && header.includes("trim") && header.includes("gustWind")
    && header.includes("gustAlpha")
    && header.includes("studentSnapshots")
    && header.includes("aiSnapshot") && header.includes("pretraining")
    && csv.endsWith("\n"));
  check("CSV flattens runs with metadata, escaping and fixed row fields",
    rows.length === 3
    && rows.every((row) => row.length === header.length)
    && first[col("runId")] === "run-1"
    && first[col("attemptId")] === "attempt,1"
    && first[col("lesson")] === specialLesson
    && first[col("scenario")] === 'scenario "quoted"'
    && first[col("gustSeed")] === "12"
    && first[col("sampleRateHz")] === "100"
    && first[col("startedAt")] === "2026-12-26T10:00:00.000Z"
    && first[col("endedAt")] === "2026-12-26T10:00:01.000Z"
    && first[col("endReason")] === "flight-ended"
    && first[col("seq")] === "1" && first[col("tick")] === "0"
    && JSON.parse(first[col("picControls")]!) .length === 4
    && JSON.parse(first[col("surfaceAoA")]!).left_wing === 0.01
    && Object.keys(JSON.parse(first[col("surfaceAoA")]!)).length ===
      CORRECTION_AOA_SURFACES.length
    && Object.keys(JSON.parse(first[col("stall")]!)).length ===
      CORRECTION_AOA_SURFACES.length
    && second[col("gustWind")] === ""
    && second[col("gustAlpha")] === ""
    && third[col("runId")] === "run-2"
    && third[col("attemptId")] === "attempt-2"
    && third[col("lesson")] === "takeoff"
    && third[col("picChoice")] === "ai");
  check("CSV snapshot columns carry Students/AI/pretraining on first row only",
    JSON.parse(first[col("studentSnapshots")]!)[0].hash ===
      snapshotHash(studentSnapshot)
    && JSON.parse(first[col("studentSnapshots")]!)[0].snapshot.marker ===
      "student"
    && JSON.parse(first[col("aiSnapshot")]!).id === 0
    && JSON.parse(first[col("aiSnapshot")]!).pristine === true
    && JSON.parse(first[col("aiSnapshot")]!).referenceHash ===
      snapshotHash(aiSnapshot)
    && JSON.parse(first[col("aiSnapshot")]!).snapshot.marker === "ai"
    && JSON.parse(first[col("pretraining")]!).checkpoint ===
      "weights/unified-tensor-network.csv"
    && second[col("studentSnapshots")] === ""
    && third[col("studentSnapshots")] === ""
    && third[col("aiSnapshot")] === "");
  check("CSV filename is .csv and export does not clear the recorder",
    correctionFilename("2026-12-26T10:00:00Z")
      === "skynerd-corrections-2026-12-26T10-00-00Z.csv"
    && buildCorrectionCsv(recorder, {
      students: [{ snapshot: studentSnapshot }],
      ai: aiSnapshot,
    }).startsWith(header.join(",") + "\n")
    && recorder.count === countBefore);
  const main = readFileSync(
    new URL("../../src/app/main.ts", import.meta.url).pathname, "utf8");
  const worker = readFileSync(
    new URL("../../src/app/physics-worker.ts", import.meta.url).pathname,
    "utf8");
  const schoolShow = readFileSync(
    new URL("../../src/app/school-show.ts", import.meta.url).pathname, "utf8");
  const html = readFileSync(
    new URL("../../index.html", import.meta.url).pathname, "utf8");
  check("download wiring is CSV-only and hot path uses activeRunMetadata",
    worker.includes("correctionsCsv")
    && main.includes("text/csv")
    && !main.includes("correctionsJson")
    && worker.includes("correctionFilename(exported.exportedAt)")
    && schoolShow.includes("correctionRecorder.activeRunMetadata")
    && !schoolShow.includes("correctionRecorder.activeRun;")
    && html.includes("Student models as CSV")
    && !html.includes("as JSON"));
}

finish("correction-recorder.test");
