import type { ForecastRecord } from "./contract";
import { validateRecord } from "./contract";
import { FIXTURE_NOW, FIXTURE_RECORDS } from "./fixtures";
import { LIVE } from "./live";

/**
 * The only seam between the UI and where forecasts come from. To go fully live, implement
 * this against the read API (GET /forecast) and change `forecastSource` below.
 */
export interface ForecastSource {
  load(modelId: string, stationId: string): Promise<ForecastRecord[]>;
  /** The clock a model's report is written against (live and fixture records have different runs). */
  now(modelId: string): Date;
}

function checked(records: ForecastRecord[]): ForecastRecord[] {
  for (const r of records) {
    const issues = validateRecord(r);
    if (issues.length) throw new Error(`${r.model_id} ${r.variable}: ${issues.join("; ")}`);
  }
  return records;
}

export const fixtureSource: ForecastSource = {
  async load(modelId, stationId) {
    return checked(FIXTURE_RECORDS.filter((r) => r.model_id === modelId && r.station_id === stationId));
  },
  now: () => new Date(FIXTURE_NOW),
};

/** Models with records in the bundled live snapshot. */
export const isLiveModel = (modelId: string) => LIVE.records.some((r) => r.model_id === modelId);

/** Show the live run from the real time, held inside its first day so an old bundle still renders. */
export function liveNow(real: Date = new Date()): Date {
  const init = Date.parse(LIVE.init_time);
  return new Date(Math.min(Math.max(real.getTime(), init), init + 24 * 3600e3));
}

/** Whether the bundled live run is older than the clock (more than a day past its initialization). */
export const liveIsStale = (real: Date = new Date()) => real.getTime() > Date.parse(LIVE.init_time) + 24 * 3600e3;

/** Live records where the snapshot has them (hrrr_cnn, raw HRRR), demo fixtures for the other models. */
export const snapshotSource: ForecastSource = {
  async load(modelId, stationId) {
    const live = LIVE.records.filter((r) => r.model_id === modelId && r.station_id === stationId);
    return live.length ? checked(live) : fixtureSource.load(modelId, stationId);
  },
  now: (modelId) => (isLiveModel(modelId) ? liveNow() : fixtureSource.now(modelId)),
};

// Live API example (not wired up):
// export const apiSource: ForecastSource = {
//   load: async (modelId, stationId) =>
//     (await fetch(`${API_URL}/forecast?station=${stationId}&model=${modelId}`)).json(),
//   now: () => new Date(),
// };

export const forecastSource: ForecastSource = snapshotSource;
