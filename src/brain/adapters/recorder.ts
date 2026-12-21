/**
 * Recorder and replay reader (M2) — compatibility facade.
 */
export {
  EpisodeRecorder,
  type LogEvent,
} from "./episode-recorder.js";
export {
  EpisodeReplay,
  ReplayError,
  framesIdentical,
} from "./episode-replay.js";
