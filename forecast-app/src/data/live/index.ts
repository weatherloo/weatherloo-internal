// LIVE snapshot: real hrrr_cnn and raw HRRR forecasts for the latest complete HRRR 48 h run,
// written by `modal run models/hrrr_cnn/modal_region.py::live_run --out forecast-app/src/data/live/latest.json`.
// Do not hand-edit latest.json; rerun that command to refresh it.
import type { ForecastRecord } from "../contract";

export interface LiveSiteInputs {
  obs_t2m_T0: boolean;
  obs_wind_T0: boolean;
  obs_precip_T0: boolean;
  obs_hours_t2m: number;
  obs_hours_wind: number;
  obs_window_hours: number;
  lagged_runs: string[];
}

export interface LiveSnapshot {
  init_time: string;
  issued_at: string;
  region: string;
  /** Which issue-time observations each site's model received, keyed by station id. */
  inputs: Record<string, LiveSiteInputs>;
  records: ForecastRecord[];
}

export const LIVE: LiveSnapshot = require("./latest.json");
