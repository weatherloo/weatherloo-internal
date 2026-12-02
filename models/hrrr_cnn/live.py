"""Live hrrr_cnn forecasts from the latest complete HRRR 48 h run.

At issue time T0 the CNN needs: the T0 run's native patch around the site, the site's
point forecasts from runs T0, T0-6 h, ..., T0-24 h (lagged-run and recent-error inputs),
and the site's observations up to T0. This module rebuilds those inputs from live
sources with the training code itself (mos.build, precip.build, precip.blocks), runs the
saved checkpoints (modal_region.py::checkpoint), and returns forecast records in the
app's contract v1 (UTC, SI units, valid_time = init_time + lead_hours).

Live observation sources (training sources in brackets):
- eric_d_soulis: UW HOBO 15-min file, :00 sample, wind km/h / 3.6; precipitation as
  hour-ending tipping-bucket totals [the same files]
- eccc_51459 (Pearson): IEM METAR CYYZ, routine reports [ECCC climate-hourly, which
  lags by about a day]. METAR temperature is whole degrees.
"""

import repo_paths  # noqa: F401  (shared pipelines modules on sys.path)
import csv
from datetime import datetime, timedelta, timezone
import io
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

import mos
import precip
from cnn_correction import STATION_CONSTANT, build_model

if Path("/repo/pipelines/download").is_dir():  # on Modal (modal_region.live_image)
    sys.path.insert(0, "/repo/pipelines/download")

UTC = timezone.utc
LAG_HOURS = (24, 18, 12, 6, 0)  # runs before T0 that feed the lagged-run and recent-error inputs
OBS_HOURS = 30  # observation history needed: T0-18 h for recent errors, T0-5 h for precipitation sums
UW_HOBO = "https://www.civil.uwaterloo.ca/weather/download/Hobo_15minutedata_{year}.csv"
IEM_ASOS = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
LIVE_OBS = {"eric_d_soulis": "uw_hobo", "eccc_51459": ("iem_asos", "CYYZ")}
UA = {"User-Agent": "weatherloo-live-forecast"}


def stamp(t):
    return datetime.fromtimestamp(int(t), UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def fetch(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as response:
        return response.read().decode()


# ----------------------------------------------------------------------------- HRRR

def latest_init(site, now=None, search=8):
    """Newest 00/06/12/18 UTC run in the catalog whose 49 leads are all present at the site."""
    import dynamical_catalog
    from pyproj import CRS, Transformer
    from points import CATALOG

    ds = dynamical_catalog.open(CATALOG, chunks=None)
    to_grid = Transformer.from_crs("EPSG:4326", CRS.from_cf(ds.spatial_ref.attrs), always_xy=True)
    px, py = to_grid.transform(site["lon"], site["lat"])
    xi, yi = int(np.argmin(np.abs(ds.x.values - px))), int(np.argmin(np.abs(ds.y.values - py)))
    for value in ds.init_time.values[::-1][:search]:
        init = datetime.fromtimestamp(int(value.astype("datetime64[s]").astype(np.int64)), UTC)
        if init.hour % 6 or (now and init > now):
            continue
        series = ds["temperature_2m"].sel(init_time=value).isel(x=xi, y=yi).values
        if np.isfinite(series).all():
            return init
    raise RuntimeError("no complete 48 h HRRR run among the latest catalog entries")


def read_hrrr(stations, anchor, targets, init, half):
    """Point values [run, 49, station, variable] for runs T0-24 h..T0 (missing runs dropped), and each
    target's context patch at T0 ([49, variable, y, x] float16, as stored for training) and wide view."""
    from points import ContextReader, PointReader

    reader = PointReader(stations, anchor)
    ids = [s["id"] for s in reader.stations]
    runs, inits = [], []
    for back in LAG_HOURS:
        run = init - timedelta(hours=back)
        try:
            runs.append(reader.read(run))
            inits.append(int(run.timestamp()))
        except Exception:
            if back == 0:
                raise
    context = {}
    for target in targets:
        site = next(s for s in stations if s["id"] == target)
        context[target] = ContextReader(site, half).read(init)
    return np.stack(runs), np.array(inits, dtype=np.int64), ids, context


# ----------------------------------------------------------------------------- observations

def hourly_axis(init):
    end = int(init.timestamp())
    return np.arange(end - OBS_HOURS * 3600, end + 3600, 3600, dtype=np.int64)


def soulis_labels(times, files=None):
    """[hour, 4] labels (wind m/s, t2m degC, pressure hPa, precipitation mm in the hour ending then)."""
    from fetch_station_observations import load_soulis_hobo_csv

    labels = np.full((len(times), 4), np.nan, dtype=np.float32)
    years = sorted({datetime.fromtimestamp(int(t), UTC).year for t in times} |
                   {(datetime.fromtimestamp(int(times[-1]), UTC) - timedelta(hours=5)).year})
    position = {int(t): k for k, t in enumerate(times)}
    with tempfile.TemporaryDirectory() as temp:
        for year in years:
            path = Path(files[year]) if files else Path(temp) / f"hobo_{year}.csv"
            if not files:
                path.write_text(fetch(UW_HOBO.format(year=year)))
            for dt, sample in load_soulis_hobo_csv(path):
                k = position.get(int(dt.timestamp()))
                if k is not None:
                    wind = sample["wind_speed"]
                    labels[k, 0] = np.nan if wind is None else wind / 3.6
                    labels[k, 1] = np.nan if sample["t2m"] is None else sample["t2m"]
            hours, totals = precip.hourly_totals(*precip.read_hobo_tipping(path))
            for t, mm in zip(hours, totals):
                k = position.get(int(t))
                if k is not None:
                    labels[k, 3] = mm
    return labels


def asos_labels(times, station, text=None):
    """[hour, 4] labels from IEM routine METARs, matched to the hour as station_labels.fetch_asos does."""
    labels = np.full((len(times), 4), np.nan, dtype=np.float32)
    if text is None:
        begin = datetime.fromtimestamp(int(times[0]), UTC) - timedelta(hours=1)
        end = datetime.fromtimestamp(int(times[-1]), UTC) + timedelta(hours=1)
        query = urllib.parse.urlencode([("station", station), ("data", "tmpc"), ("data", "sknt"), ("data", "p01m"),
                                        ("sts", begin.strftime("%Y-%m-%dT%H:%MZ")),
                                        ("ets", end.strftime("%Y-%m-%dT%H:%MZ")), ("tz", "Etc/UTC"),
                                        ("format", "onlycomma"), ("latlon", "no"), ("missing", "null"),
                                        ("trace", "0.0001"), ("report_type", "3")])
        text = fetch(f"{IEM_ASOS}?{query}")
    position = {int(t): k for k, t in enumerate(times)}
    best = np.full(len(times), 99.0)
    for row in csv.DictReader(io.StringIO(text)):
        when = datetime.strptime(row["valid"], "%Y-%m-%d %H:%M").replace(tzinfo=UTC)
        hour = (when + timedelta(minutes=15)).replace(minute=0)
        offset = abs((when - hour).total_seconds()) / 60
        k = position.get(int(hour.timestamp()))
        if offset > 15 or k is None or offset >= best[k]:
            continue
        number = lambda key: float(row[key]) if row.get(key) not in (None, "", "null", "M") else np.nan
        labels[k] = (number("sknt") * 0.514444, number("tmpc"), np.nan, number("p01m"))
        best[k] = offset
    return labels


def live_labels(target, times):
    source = LIVE_OBS[target]
    labels = soulis_labels(times) if source == "uw_hobo" else asos_labels(times, source[1])
    from station_labels import apply_bounds

    labels = labels[:, None]
    apply_bounds(labels)
    return labels  # [hour, 1, 4]


# ----------------------------------------------------------------------------- models

def _normalized(patch, checkpoint, key="patch", channels=None):
    """Normalize as in training: (x - mean) / std, NaN -> 0, rounded through float16."""
    norm = checkpoint["norm"][key]
    p = patch if channels is None else patch[:, channels]
    p = (p.astype(np.float32) - norm["mean"][None, :, None, None]) / norm["std"][None, :, None, None]
    return np.nan_to_num(p).astype(np.float16).astype(np.float32)


def predict_t2m_wind(checkpoint, scalars, names, patch, wide=None, variables=None):
    """Residual (t2m degC, wind m/s) for leads 1..48 from a cnn_weights.pt checkpoint.

    scalars [48, n] in the checkpoint's scalar_names order; patch [49, variable, y, x] with `variables` naming
    the variable axis (points.ALL_VARIABLES for context patches)."""
    import torch
    from points import ALL_VARIABLES, WIDE_VARIABLES

    if list(names) != list(checkpoint["scalar_names"]):
        raise ValueError("live scalar features differ from the checkpoint's")
    variables = list(variables or ALL_VARIABLES)
    p = _normalized(patch, checkpoint, channels=[variables.index(v) for v in checkpoint["patch_variables"]])
    leads = np.arange(1, 49)
    idx = np.clip(leads[:, None] + np.array(checkpoint["context"])[None], 0, 48)
    inputs = {"patch": torch.tensor(p[idx].reshape(48, -1, *p.shape[-2:]))}
    norm = checkpoint["norm"]["scalar"]
    s = (scalars - norm["mean"]) / norm["std"]
    inputs["scalars"] = torch.tensor(np.concatenate((np.nan_to_num(s), np.isfinite(s)), -1), dtype=torch.float32)
    extra = {}
    if checkpoint["trajectory"]:
        mid = p.shape[-1] // 2
        extra["traj"] = torch.tensor(p[:, :, mid, mid].T.copy())[None].expand(48, -1, -1)
        extra["lead"] = torch.tensor(leads)
    if checkpoint["wide"]:
        order = list(checkpoint.get("wide_variables") or WIDE_VARIABLES)
        w = _normalized(wide, checkpoint, "wide", [list(WIDE_VARIABLES).index(v) for v in order])
        extra["wide"] = torch.tensor(w[leads])
    out = []
    for state in checkpoint["members"]:
        model = build_model(**checkpoint["build_model"])
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            out.append(model(inputs["patch"], inputs["scalars"], **extra).numpy())
    return np.mean(out, axis=0) * checkpoint["norm"]["residual_std"]


def predict_precip(checkpoint, block_scalars, names, patch, variables=None):
    """pop1 [48], pop6 [8], amt6 [8] mm from a precip_weights.pt checkpoint; block_scalars [8, n]."""
    import torch
    from points import ALL_VARIABLES

    if list(names) != list(checkpoint["scalar_names"]):
        raise ValueError("live precipitation features differ from the checkpoint's")
    variables = list(variables or ALL_VARIABLES)
    p = _normalized(patch, checkpoint, channels=[variables.index(v) for v in checkpoint["patch_variables"]])
    block, n_blocks = checkpoint["block"], checkpoint["n_blocks"]
    end = (np.arange(n_blocks) + 1) * block
    idx = end[:, None] + np.arange(-block + 1, 1)[None]
    patch_in = torch.tensor(p[idx].reshape(n_blocks, -1, *p.shape[-2:]))
    norm = checkpoint["norm"]["scalar"]
    s = np.nan_to_num((block_scalars - norm["mean"]) / norm["std"])
    scal = torch.tensor(np.concatenate((s, np.isfinite(block_scalars)), -1), dtype=torch.float32)
    mid = p.shape[-1] // 2
    traj = torch.tensor(p[:, :, mid, mid].T.copy())[None].expand(n_blocks, -1, -1)
    raw = []
    for state in checkpoint["members"]:
        model = build_model(**checkpoint["build_model"])
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            raw.append(model(patch_in, scal, traj=traj, lead=torch.tensor(end)).numpy())
    sigmoid = lambda x: 1 / (1 + np.exp(-x))
    return {"pop1": np.mean([sigmoid(m[:, :6]) for m in raw], axis=0).reshape(-1),
            "pop6": np.mean([sigmoid(m[:, 6]) for m in raw], axis=0),
            "amt6": np.mean([np.exp(np.clip(m[:, 13], -12, 6)) for m in raw], axis=0)}


def site_inputs(values, inits, point_ids, station, label_times, labels, patch, variables=None):
    """Training-identical scalar inputs at the latest init for one site.

    values [run, 49, station, variable] (points.VARIABLES); labels [hour, 1, 4] for this site only.
    Returns point scalars [48, n] and names, HRRR base [48, 2] (t2m, wind), and the precipitation block inputs.
    """
    from points import ALL_VARIABLES, VARIABLES

    sid = station["id"]
    column = point_ids.index(sid)
    v = values[:, :, [column]]
    X, names, _, base, _ = mos.build(v, inits, [sid], list(VARIABLES), [station], label_times, labels, [sid], [sid])
    keep = [i for i, n in enumerate(names) if n not in STATION_CONSTANT]
    scalars = X[-1, :, 0][:, keep]
    hrrr = np.stack((base["t2m"][-1, :, 0], base["wind"][-1, :, 0]), -1)
    patch_precip = np.full((len(inits), 49) + patch.shape[-2:], np.nan, dtype=np.float32)
    patch_precip[-1] = patch[:, list(variables or ALL_VARIABLES).index("precipitation_surface")].astype(np.float32)
    Xp, pnames, yp, hp, _, _ = precip.build(v, inits, [sid], list(VARIABLES), [station], label_times, labels, [sid],
                                            [sid], patch_precip)
    Xb, bnames, _, hb = precip.blocks(Xp[:, :, :1], pnames, yp[:, :, :1], hp[:, :, :1])
    return {"scalars": scalars, "names": [names[i] for i in keep], "hrrr": hrrr, "hrrr_precip": hp[-1, :, 0],
            "hrrr_precip6": hb[-1, :, 0], "block_scalars": Xb[-1, :, 0], "block_names": bnames}


# ----------------------------------------------------------------------------- records

def record(model_id, meta, station_id, init, issued, variable, unit, leads, values):
    points = [{"lead_hours": int(h), "valid_time": stamp(init + int(h) * 3600), "value": round(float(v), 3)}
              for h, v in zip(leads, values) if np.isfinite(v)]
    return {"schema_version": 1, "model_id": model_id, "model": meta, "station_id": station_id,
            "variable": variable, "unit": unit, "init_time": stamp(init), "issued_at": stamp(issued),
            "points": points}


def site_records(site_id, init, issued, inputs, residual, rain=None, notes=None):
    """hrrr_cnn and raw HRRR (hrrr_interpolated) records for one site."""
    hours, blocks = np.arange(1, 49), np.arange(6, 49, 6)
    cnn = inputs["hrrr"] + residual
    cnn[:, 1] = np.maximum(cnn[:, 1], 0)
    cnn_meta = {"family": "hrrr", "version": "cnn_live_v1", "tags": ["station_corrected", "cnn", "live"],
                "inputs": notes or {}}
    raw_meta = {"family": "regional_nwp", "version": "hrrr_v4_bilinear", "tags": ["raw_nwp", "live"],
                "notes": "pop is HRRR's own wet/dry (>= 0.2 mm), not a probability"}
    out = [record("hrrr_cnn", cnn_meta, site_id, init, issued, "t2m", "degC", hours, cnn[:, 0]),
           record("hrrr_cnn", cnn_meta, site_id, init, issued, "wind_speed", "m/s", hours, cnn[:, 1]),
           record("hrrr_interpolated", raw_meta, site_id, init, issued, "t2m", "degC", hours, inputs["hrrr"][:, 0]),
           record("hrrr_interpolated", raw_meta, site_id, init, issued, "wind_speed", "m/s", hours,
                  inputs["hrrr"][:, 1])]
    wet1 = np.where(np.isfinite(inputs["hrrr_precip"]), inputs["hrrr_precip"] >= precip.WET, np.nan)
    wet6 = np.where(np.isfinite(inputs["hrrr_precip6"]), inputs["hrrr_precip6"] >= precip.WET, np.nan)
    out += [record("hrrr_interpolated", raw_meta, site_id, init, issued, "pop1", "fraction", hours, wet1),
            record("hrrr_interpolated", raw_meta, site_id, init, issued, "pop6", "fraction", blocks, wet6),
            record("hrrr_interpolated", raw_meta, site_id, init, issued, "amt6", "mm", blocks, inputs["hrrr_precip6"])]
    if rain is not None:
        out += [record("hrrr_cnn", cnn_meta, site_id, init, issued, "pop1", "fraction", hours, rain["pop1"]),
                record("hrrr_cnn", cnn_meta, site_id, init, issued, "pop6", "fraction", blocks, rain["pop6"]),
                record("hrrr_cnn", cnn_meta, site_id, init, issued, "amt6", "mm", blocks, rain["amt6"])]
    return out


def input_notes(labels, times, init):
    """Which issue-time observations the model received (it was trained with gaps, but fewer is worse)."""
    at = lambda hours_back, column: bool(np.isfinite(labels[np.searchsorted(times, init - hours_back * 3600), 0,
                                                            column]))
    return {"obs_t2m_T0": at(0, 1), "obs_wind_T0": at(0, 0), "obs_precip_T0": at(0, 3),
            "obs_hours_t2m": int(np.isfinite(labels[:, 0, 1]).sum()),
            "obs_hours_wind": int(np.isfinite(labels[:, 0, 0]).sum()), "obs_window_hours": int(len(times))}
