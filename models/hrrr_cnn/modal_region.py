"""Region pipeline on Modal: HRRR points/patches -> patch CNN per site -> site export.

    modal run models/hrrr_cnn/modal_region.py --region waterloo              # plan only (default)
    modal run models/hrrr_cnn/modal_region.py --region waterloo --execute    # run missing stages
    modal run models/hrrr_cnn/modal_region.py --region waterloo --execute --force cnn

Every stage is idempotent: extraction months with a manifest are skipped, and a
CNN stage is skipped when its output exists unless --force cnn;
re-extracting data needs a new ``version`` in the region config. The plan
lists what would run and its compute class before anything is spent.
"""

import json
from pathlib import Path
import sys

import modal

if not modal.is_local():
    sys.path.insert(0, "/app")

app = modal.App("weatherloo-region-pipeline")
HERE = Path(__file__).resolve().parent
data_volume = modal.Volume.from_name("weatherloo-temporal-data")

SHARED_FILES = (("pipelines/download/station_labels.py", "/app/station_labels.py"),
                ("pipelines/benchmarks/site_scoring.py", "/app/site_scoring.py"))


def with_shared(image):
    """Add this directory and the shared repository modules to an image at /app."""
    image = image.add_local_dir(str(HERE), "/app")
    for source, target in SHARED_FILES:
        image = image.add_local_file(str(HERE.parents[1] / source), target)
    return image
cpu_image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "dynamical-catalog>=0.8.0,<1", "pyproj==3.7.0", "scipy", "numpy", "lightgbm==4.5.0", "scikit-learn==1.5.2")
gpu_image = modal.Image.debian_slim(python_version="3.12").pip_install("numpy", "torch==2.5.1", "scikit-learn==1.5.2")
precip_image = gpu_image.pip_install("lightgbm==4.5.0")
live_image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "dynamical-catalog>=0.8.0,<1", "pyproj==3.7.0", "scipy", "numpy").pip_install(
    "torch==2.5.1", index_url="https://download.pytorch.org/whl/cpu")
if modal.is_local():
    cpu_image, gpu_image, precip_image, live_image = (with_shared(i) for i in
                                                      (cpu_image, gpu_image, precip_image, live_image))
    site = HERE.parents[1] / "benchmarking-site/data"
    for source in sorted(site.glob("*/*_2025.npz")) + sorted(site.glob("observations/*/observations_6h_2025.json")):
        cpu_image = cpu_image.add_local_file(str(source), "/benchmark/" + str(source.relative_to(site)))
    # Soulis HOBO 15-min files (tipping-bucket precipitation truth), HRRRv4 years only.
    for year in range(2021, 2026):
        source = site / f"observations/eric_d_soulis/raw/uw_hobo_15min_{year}.csv"
        precip_image = precip_image.add_local_file(str(source), f"/soulis_raw/{source.name}")
        live_image = live_image.add_local_file(str(source), f"/soulis_raw/{source.name}")
    # Kept at its repository depth: the module resolves the repository root from its own path at import.
    live_image = live_image.add_local_file(str(HERE.parents[1] / "pipelines/download/fetch_station_observations.py"),
                                           "/repo/pipelines/download/fetch_station_observations.py")
STAGES = ("stations", "points", "patches", "cnn", "final", "export")
COMPUTE = {"stations": "2 cpu, IEM/ECCC downloads", "points": "cpu x months", "patches": "cpu x months (all fields + chunk view)", "cnn": "L4/A10 gpu",
           "final": "2 cpu", "export": "2 cpu"}


def region_of(name):
    from regions import load
    return load(name)


def stations_of(region):
    return json.loads((Path(region.station_root) / "stations.json").read_text())["stations"]


def done_months(root):
    return {p.parent.name for p in Path(root).glob("*/manifest.json")}


@app.function(image=cpu_image, cpu=2, memory=8192, timeout=30 * 60, volumes={"/data": data_volume})
def plan(name: str, force: str = ""):
    """Validate the config against the station table and native chunk; list pending work."""
    from points import PointReader, months
    from regions import check

    data_volume.reload()
    region = region_of(name)
    if not (Path(region.station_root) / "stations.json").is_file():
        if not region.station_build:
            return {"region": region.name, "problems": [f"no station table at {region.station_root} and no stations spec"],
                    "steps": [], "months": [], "method": ""}
        return {"region": region.name, "anchor": region.anchor, "problems": [], "months": months(),
                "method": region.extra.get("method", ""), "note": "remaining stages are planned once the table exists",
                "steps": [{"stage": "stations", "spec": region.station_build, "compute": COMPUTE["stations"]}]}
    stations = stations_of(region)
    reader = PointReader(stations, region.anchor)
    chunk = [s["id"] for s in reader.stations]
    problems = check(region, stations, chunk)
    forced = set(filter(None, force.split(",")))
    all_months = months()
    steps = []
    missing = sorted(set(all_months) - done_months(region.point_root))
    if missing:
        steps.append({"stage": "points", "months": len(missing), "compute": COMPUTE["points"]})
    for t in region.targets:
        missing = sorted(set(all_months) - done_months(region.patch_root(t.id)))
        if missing:
            steps.append({"stage": "patches", "target": t.id, "months": len(missing), "compute": COMPUTE["patches"]})
        if "cnn" in forced or not Path(region.outputs(t.id)["cnn"]).is_file():
            steps.append({"stage": "cnn", "target": t.id, "compute": COMPUTE["cnn"]})
        steps.append({"stage": "final", "target": t.id, "compute": COMPUTE["final"]})
    steps.append({"stage": "export", "compute": COMPUTE["export"]})
    return {"region": region.name, "anchor": region.anchor, "chunk_stations": len(chunk),
            "native_window": reader.window, "problems": problems, "steps": steps, "months": all_months,
            "method": region.extra.get("method", "")}


@app.function(image=cpu_image, cpu=2, memory=8192, timeout=4 * 60 * 60, volumes={"/data": data_volume})
def build_stations(name: str):
    """Station table for a region with a stations spec (IEM ASOS, optionally ECCC); targets are always kept."""
    import numpy as np
    from station_labels import build_region

    data_volume.reload()
    region = region_of(name)
    spec = region.station_build
    manifest = build_region(region.station_root, spec["bbox"], spec.get("asos_networks", ()), spec.get("eccc", False),
                            keep=[t.id for t in region.targets])
    data_volume.commit()
    with np.load(Path(region.station_root) / "labels.npz") as saved:
        labels = saved["labels"]
    ids = [s["id"] for s in manifest["stations"]]
    coverage = {t.id: {v: float(np.isfinite(labels[:, ids.index(t.id), j]).mean())
                       for j, v in enumerate(("wind", "t2m", "pressure", "precip"))} for t in region.targets}
    return {"stations": len(ids), "dropped": len(manifest["dropped"]), "target_coverage": coverage}


@app.function(image=cpu_image, cpu=8, memory=16384, timeout=3 * 60 * 60, max_containers=20, retries=1,
              volumes={"/data": data_volume})
def point_month(name: str, key: str):
    from points import build_month

    data_volume.reload()
    region = region_of(name)
    manifest = build_month(key, stations_of(region), region.anchor, Path(region.point_root) / key)
    data_volume.commit()
    return {"month": key, "samples": manifest["samples"], "planned": manifest["planned"]}


@app.function(image=gpu_image, gpu=["L4", "A10"], cpu=8, memory=65536, timeout=4 * 60 * 60,
              volumes={"/data": data_volume})
def cnn(name: str, target: str):
    from cnn_correction import run_cnn

    data_volume.reload()
    region = region_of(name)
    out = Path(region.outputs(target)["cnn"])
    out.parent.mkdir(parents=True, exist_ok=True)
    from points import PATCH_VARIABLES

    options = {"variables": list(PATCH_VARIABLES), **region.target(target).cnn_options}
    report = run_cnn(region.point_root, region.patch_root(target), region.station_root, target,
                     out=out.with_suffix(".json"), **options)
    data_volume.commit()
    return json.loads(json.dumps({"val_rmse": report["val_rmse"], "test_rmse": {
        m: {v: r[v]["rmse"] for v in r} for m, r in report["methods"].items()}}, default=float))


@app.function(image=cpu_image, cpu=2, memory=8192, timeout=30 * 60, volumes={"/data": data_volume})
def finalize(name: str, method: str = ""):
    """Score each target's CNN, write the site export and the matched comparison with every site method."""
    from site_scoring import matched_comparison
    from final import final_target, site_export

    data_volume.reload()
    region = region_of(name)
    finals, summary = {}, {}
    for t in region.targets:
        report, finals[t.id] = final_target(region, t.id)
        summary[t.id] = {**{v: report["variables"][v]["rmse"] for v in ("t2m", "wind")},
                         **{f"{v}_raw": report["variables"][v]["raw_rmse"] for v in ("t2m", "wind")}}
    if not any(t.site_id for t in region.targets):
        data_volume.commit()
        return json.loads(json.dumps({"targets": summary, "site_export": None}, default=float))
    method = method or region.extra.get("method", f"hrrr_correction_{region.name}")
    out = Path(region.output_root) / "site_export"
    exported = site_export(region, finals, "/benchmark/observations", out, method)
    comparison = {p.parent.name: matched_comparison(exported, p) for p in sorted(Path("/benchmark").glob("*/*_2025.npz"))}
    (out / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    data_volume.commit()
    pooled = {base: {s: {v: {k: e["pooled"][k]["rmse"] for k in ("hyperds", "baseline")} if e["pooled"] else None
                         for v, e in by_var.items()} for s, by_var in by_station.items()}
              for base, by_station in comparison.items()}
    # JSON round trip: the local entrypoint has no numpy to unpickle numpy scalars.
    return json.loads(json.dumps({"targets": summary, "site_export": str(exported), "pooled_vs_site_methods": pooled},
                                 default=float))


@app.local_entrypoint()
def main(region: str = "waterloo", execute: bool = False, force: str = ""):
    """Print the plan; with --execute, run the pending stages in order."""
    pending = plan.remote(region, force)
    if execute and any(s["stage"] == "stations" for s in pending["steps"]):
        print(json.dumps({"stations": build_stations.remote(region)}, indent=2))
        pending = plan.remote(region, force)
    months = pending.pop("months")
    print(json.dumps(pending, indent=2))
    if pending["problems"]:
        raise SystemExit("config problems; fix before executing")
    if not execute:
        print("plan only; pass --execute to run")
        return
    steps = pending["steps"]
    if any(s["stage"] == "points" for s in steps):
        results = list(point_month.starmap([(region, k) for k in months]))
        print(json.dumps({"points": sum(r["samples"] for r in results), "planned": sum(r["planned"] for r in results)}))
    patch_jobs = [(region, s["target"], k) for s in steps if s["stage"] == "patches" for k in months]
    if patch_jobs:
        results = list(context_month.starmap(patch_jobs))
        print(json.dumps({"patches": sum(r["samples"] for r in results), "planned": sum(r["planned"] for r in results)}))
    # Sites train concurrently; the final step waits for all of them.
    calls = [(s, cnn.spawn(region, s["target"])) for s in steps if s["stage"] == "cnn"]
    for step, call in calls:
        print(json.dumps({step["stage"]: step["target"], "result": call.get()}))
    result = finalize.remote(region, pending["method"])
    print(json.dumps(result, indent=2))


# CNN input ablations: all catalog fields + whole-chunk view, time context, site trajectory.

def context_root(region, target):
    return region.patch_root(target)


@app.function(image=cpu_image, cpu=8, memory=32768, timeout=3 * 60 * 60, max_containers=20, retries=1,
              volumes={"/data": data_volume})
def context_month(name: str, target: str, key: str):
    from points import build_context_month

    data_volume.reload()
    region = region_of(name)
    site = next(s for s in stations_of(region) if s["id"] == target)
    manifest = build_context_month(key, site, Path(context_root(region, target)) / key, region.patch_half)
    data_volume.commit()
    return {"month": key, "samples": manifest["samples"], "planned": manifest["planned"],
            "failures": len(manifest["failures"])}


@app.function(image=gpu_image, gpu=["L4", "A10"], cpu=8, memory=98304, timeout=6 * 60 * 60,
              volumes={"/data": data_volume})
def cnn_ablation(name: str, target: str, tag: str, options: str):
    """One CNN variant; options is JSON: context, trajectory, wide, variables, source ("v1" or "context")."""
    from cnn_correction import run_cnn

    data_volume.reload()
    region = region_of(name)
    opts = json.loads(options)
    source = opts.pop("source", "v1")
    legacy = f"/data/processed/patches/hrrr_{target}_{2 * region.patch_half + 1}_v1"  # Pa/rate float16 bug
    patch_root = region.patch_root(target) if source == "context" else legacy
    out = Path(region.target_root(target)) / "cnn_ablation" / f"{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    report = run_cnn(region.point_root, patch_root, region.station_root, target,
                     out=out, **opts)
    data_volume.commit()
    return json.loads(json.dumps({"tag": tag, "options": report["options"] | {"source": source},
                                  "val_rmse": report["val_rmse"],
                                  "test_rmse": {m: {v: r[v]["rmse"] for v in r} for m, r in report["methods"].items()}},
                                 default=float))


# All variants read the context extraction (float16-safe units). The control uses the original 15
# fields, so a3 isolates the extra fields and a1/a2/a4 isolate one input each.
ORIGINAL = ["temperature_2m", "dew_point_temperature_2m", "relative_humidity_2m", "wind_u_10m", "wind_v_10m",
            "wind_u_80m", "wind_v_80m", "wind_gust_surface", "pressure_surface", "total_cloud_cover_atmosphere",
            "downward_short_wave_radiation_flux_surface", "downward_long_wave_radiation_flux_surface",
            "snow_area_fraction_surface", "precipitable_water_atmosphere", "precipitation_surface"]  # = PATCH_VARIABLES
ABLATIONS = {
    "a0_control": {"source": "context", "variables": ORIGINAL},
    "a1_time_context": {"source": "context", "variables": ORIGINAL, "context": [-3, 0, 3]},
    "a2_trajectory": {"source": "context", "variables": ORIGINAL, "trajectory": True},
    "a3_all_fields": {"source": "context"},
    "a4_wide_view": {"source": "context", "variables": ORIGINAL, "wide": True},
    # Combinations of the inputs that improved 2024 validation (a1, a2; a4 for wind only).
    "a5_traj_context": {"source": "context", "variables": ORIGINAL, "trajectory": True, "context": [-3, 0, 3]},
    "a6_traj_context_wide": {"source": "context", "variables": ORIGINAL, "trajectory": True, "context": [-3, 0, 3],
                             "wide": True},
}


@app.local_entrypoint()
def ablate(region: str = "waterloo", target: str = "eric_d_soulis", tags: str = "", extract: bool = False,
           options: str = ""):
    """--extract builds the context patches; --tags runs named ablations (or --options JSON with one tag)."""
    if extract:
        months = plan.remote(region)["months"]
        results = list(context_month.starmap([(region, target, k) for k in months]))
        print(json.dumps({"context_samples": sum(r["samples"] for r in results),
                          "planned": sum(r["planned"] for r in results),
                          "failures": sum(r["failures"] for r in results)}))
    names = [t for t in tags.split(",") if t]
    jobs = [(t, json.dumps(json.loads(options) if options else ABLATIONS[t])) for t in names]
    calls = [(t, cnn_ablation.spawn(region, target, t, o)) for t, o in jobs]
    for tag, call in calls:
        print(json.dumps(call.get()), flush=True)


# Precipitation (targets with "precip": true).

@app.function(image=precip_image, cpu=4, memory=32768, timeout=60 * 60, volumes={"/data": data_volume})
def precip_check(name: str, target: str = "eric_d_soulis"):
    """Gauge coverage and timing: wet/dry correlation of the Soulis hourly series with HRRR (leads 1-6 at the
    site) and with the nearest gauges, at lags -3..3 h, training period only."""
    import numpy as np
    import mos
    from precip import soulis_hourly, lag_check, WET

    data_volume.reload()
    region = region_of(name)
    meta = stations_of(region)
    with np.load(Path(region.station_root) / "labels.npz") as saved:
        label_times, labels = saved["times"], saved["labels"]
    ids = [s["id"] for s in meta]
    times, mm = soulis_hourly("/soulis_raw")
    index = np.searchsorted(times, label_times)
    hit = (index < len(times)) & (times[np.minimum(index, len(times) - 1)] == label_times)
    soulis = np.full(len(label_times), np.nan)
    soulis[hit] = mm[index[hit]]
    years = {}
    for year in range(2021, 2026):
        start, end = (int(__import__("datetime").datetime(y, 1, 1, tzinfo=__import__("datetime").timezone.utc).timestamp())
                      for y in (year, year + 1))
        sel = (label_times >= start) & (label_times < end)
        years[year] = {"coverage": float(np.isfinite(soulis[sel]).mean()), "total_mm": float(np.nansum(soulis[sel])),
                       "wet_hour_rate": float(np.nanmean(soulis[sel] >= WET))}
    values, inits, point_ids, variables = mos.load_points(region.point_root)
    hrrr = np.full(len(label_times), np.nan)
    pr = values[:, 1:7, point_ids.index(target), variables.index("precipitation_surface")] * 3600
    for lead in range(6):
        stamps = inits + (lead + 1) * 3600
        i = np.searchsorted(label_times, stamps)
        ok = (i < len(label_times)) & (label_times[np.minimum(i, len(label_times) - 1)] == stamps)
        hrrr[i[ok]] = pr[ok, lead]
    train = label_times < mos.TRAIN_END
    coverage = np.isfinite(labels[train, :, 3]).mean(axis=0)
    gauges = [i for i in ids if i != target and coverage[ids.index(i)] >= 0.3]
    nearest = mos.nearest_stations(meta, gauges + [target], target, 3)[1:]
    out = {"years": years, "lag_vs_hrrr": lag_check(label_times, soulis, hrrr, before=mos.TRAIN_END),
           "note": "lag L correlates Soulis at t with the reference at t + L; the peak should be at 0"}
    for station in nearest:
        out[f"lag_vs_{station}"] = lag_check(label_times, soulis, labels[:, ids.index(station), 3].astype(float),
                                             before=mos.TRAIN_END)
    return json.loads(json.dumps(out, default=float))


@app.function(image=precip_image, gpu=["L4", "A10"], cpu=16, memory=98304, timeout=6 * 60 * 60,
              volumes={"/data": data_volume})
def precip(name: str, target: str = "eric_d_soulis"):
    from precip import run

    data_volume.reload()
    region = region_of(name)
    out = Path(region.outputs(target)["precip"])
    out.parent.mkdir(parents=True, exist_ok=True)
    report = run(region.point_root, region.station_root, target, k=region.k_neighbors,
                 soulis_raw="/soulis_raw" if target == "eric_d_soulis" else None,
                 patch_root=region.patch_root(target), out=out)
    data_volume.commit()
    summary = {"model": "cnn", "val_score": {p: v["val_score"] for p, v in report["selection"].items()}}
    for product, by_season in report["scores"].items():
        summary[product] = {season: {k: (v["brier"] if "brier" in v else v["rmse"]) if isinstance(v, dict) else v
                                     for k, v in entry.items()} for season, entry in by_season.items()}
    return json.loads(json.dumps(summary, default=float))


@app.local_entrypoint()
def rain(region: str = "waterloo", target: str = "eric_d_soulis", check: bool = False):
    """--check reports gauge coverage and timing only; otherwise trains and scores the precipitation models."""
    if check:
        print(json.dumps(precip_check.remote(region, target), indent=1))
    else:
        print(json.dumps(precip.remote(region, target), indent=1))


# Live checkpoints: retrain with the same split and seeds, save weights and normalization, and compare
# the 2025 scores with the evaluated run. Writes only under <target>/live/; evaluated outputs are untouched.
def live_root(region, target):
    return Path(region.target_root(target)) / "live"


@app.function(image=gpu_image, gpu=["L4", "A10"], cpu=8, memory=65536, timeout=4 * 60 * 60,
              volumes={"/data": data_volume})
def checkpoint_cnn(name: str, target: str):
    from cnn_correction import run_cnn
    from points import PATCH_VARIABLES

    data_volume.reload()
    region = region_of(name)
    root = live_root(region, target)
    options = {"variables": list(PATCH_VARIABLES), **region.target(target).cnn_options}
    report = run_cnn(region.point_root, region.patch_root(target), region.station_root, target,
                     out=root / "cnn.json", checkpoint=root / "cnn_weights.pt", **options)
    data_volume.commit()
    evaluated = json.loads(Path(region.outputs(target)["cnn"]).with_suffix(".json").read_text())
    return json.loads(json.dumps({
        "target": target, "checkpoint": str(root / "cnn_weights.pt"),
        "test_rmse_live": {m: {v: r[v]["rmse"] for v in r} for m, r in report["methods"].items()},
        "test_rmse_evaluated": {m: {v: r[v]["rmse"] for v in r} for m, r in evaluated["methods"].items()},
    }, default=float))


@app.function(image=precip_image, gpu=["L4", "A10"], cpu=16, memory=98304, timeout=6 * 60 * 60,
              volumes={"/data": data_volume})
def checkpoint_precip(name: str, target: str = "eric_d_soulis"):
    from precip import run

    data_volume.reload()
    region = region_of(name)
    root = live_root(region, target)
    root.mkdir(parents=True, exist_ok=True)
    report = run(region.point_root, region.station_root, target, k=region.k_neighbors,
                 soulis_raw="/soulis_raw" if target == "eric_d_soulis" else None,
                 patch_root=region.patch_root(target), out=root / "precip.json",
                 checkpoint=root / "precip_weights.pt")
    data_volume.commit()

    def headline(rep):
        return {product: {k: (v["brier"] if "brier" in v else v["rmse"]) for k, v in by_season["all"].items()
                          if isinstance(v, dict)} for product, by_season in rep["scores"].items()}

    evaluated = json.loads(Path(region.outputs(target)["precip"]).read_text())
    return json.loads(json.dumps({"target": target, "checkpoint": str(root / "precip_weights.pt"),
                                  "live": headline(report), "evaluated": headline(evaluated)}, default=float))


@app.local_entrypoint()
def checkpoint(region: str = "waterloo", precipitation: bool = True):
    """Retrain every target's CNN (and precipitation where configured) and save live checkpoints."""
    config = region_of(region)
    calls = [checkpoint_cnn.spawn(region, t.id) for t in config.targets]
    if precipitation:
        calls += [checkpoint_precip.spawn(region, t.id) for t in config.targets if t.precip]
    for call in calls:
        print(json.dumps(call.get(), indent=1))


# Live forecasts: the latest complete 48 h HRRR run through the saved checkpoints (see live.py).
def live_checkpoints(region, target):
    import torch

    root = live_root(region, target)
    cnn_ = torch.load(root / "cnn_weights.pt", weights_only=False)
    rain_ = torch.load(root / "precip_weights.pt", weights_only=False) if region.target(target).precip else None
    return cnn_, rain_


@app.function(image=live_image, cpu=4, memory=16384, timeout=30 * 60, volumes={"/data": data_volume})
def live_forecast(name: str = "waterloo", init: str = ""):
    """Forecast records for every target with a site id, from the latest complete run (or --init)."""
    from datetime import datetime, timezone
    import live

    data_volume.reload()
    region = region_of(name)
    stations = stations_of(region)
    targets = [t for t in region.targets if t.site_id]
    anchor = next(s for s in stations if s["id"] == region.anchor)
    t0 = (datetime.fromisoformat(init).replace(tzinfo=timezone.utc) if init
          else live.latest_init(anchor, now=datetime.now(timezone.utc)))
    wanted = [s for s in stations if s["id"] in {region.anchor, *(t.id for t in targets)}]
    values, inits, point_ids, context = live.read_hrrr(wanted, region.anchor, [t.id for t in targets], t0,
                                                       region.patch_half)
    issued = int(datetime.now(timezone.utc).timestamp())
    times = live.hourly_axis(t0)
    records, notes = [], {}
    for target in targets:
        station = next(s for s in stations if s["id"] == target.id)
        labels = live.live_labels(target.id, times)
        patch, wide = context[target.id]
        inputs = live.site_inputs(values, inits, point_ids, station, times, labels, patch)
        cnn_, rain_ = live_checkpoints(region, target.id)
        residual = live.predict_t2m_wind(cnn_, inputs["scalars"], inputs["names"], patch, wide)
        rain = (live.predict_precip(rain_, inputs["block_scalars"], inputs["block_names"], patch)
                if rain_ is not None else None)
        notes[target.site_id] = live.input_notes(labels, times, int(t0.timestamp()))
        notes[target.site_id]["lagged_runs"] = [live.stamp(t) for t in inits]
        records += live.site_records(target.site_id, int(t0.timestamp()), issued, inputs, residual, rain,
                                     notes[target.site_id])
    document = {"init_time": live.stamp(int(t0.timestamp())), "issued_at": live.stamp(issued),
                "region": name, "inputs": notes, "records": records}
    out = Path(region.output_root) / "live_forecasts"
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(document, indent=1) + "\n"
    (out / f"{t0.strftime('%Y%m%dT%H')}.json").write_text(text)
    (out / "latest.json").write_text(text)
    data_volume.commit()
    return document


@app.local_entrypoint()
def live_run(region: str = "waterloo", init: str = "", out: str = ""):
    """Run the live forecast and print a summary; --out also writes the document locally."""
    document = live_forecast.remote(region, init)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(document, indent=1) + "\n")
    print(json.dumps({"init_time": document["init_time"], "issued_at": document["issued_at"],
                      "records": len(document["records"]), "inputs": document["inputs"]}, indent=1))


@app.function(image=live_image, cpu=4, memory=32768, timeout=30 * 60, volumes={"/data": data_volume})
def live_parity(name: str = "waterloo", init: str = "2025-06-01T12:00"):
    """Run live.py's input builder and predictors on stored training data for a 2025 init and compare with the
    retrain's own 2025 predictions (live/cnn.npz, live/precip.npz). Same data in, same numbers out."""
    from datetime import datetime, timedelta, timezone
    import numpy as np
    import live
    import precip as precip_mod
    from points import ALL_VARIABLES

    data_volume.reload()
    region = region_of(name)
    stations = stations_of(region)
    t0 = datetime.fromisoformat(init).replace(tzinfo=timezone.utc)
    months = sorted({(t0 - timedelta(hours=h)).strftime("%Y-%m") for h in live.LAG_HOURS})
    values, inits, point_ids = [], [], None
    for month in months:
        detail = json.loads((Path(region.point_root) / month / "manifest.json").read_text())
        point_ids = detail["stations"]
        with np.load(Path(region.point_root) / month / "points.npz") as saved:
            values.append(saved["values"])
            inits.append(saved["init_time"])
    values, inits = np.concatenate(values), np.concatenate(inits)
    want = [int((t0 - timedelta(hours=h)).timestamp()) for h in live.LAG_HOURS]
    rows = [int(np.flatnonzero(inits == t)[0]) for t in want if t in inits]
    values, inits = values[rows], inits[rows]
    station_root = Path(region.station_root)
    label_ids = [s["id"] for s in stations]
    with np.load(station_root / "labels.npz") as saved:
        all_times, all_labels = saved["times"], saved["labels"]
    times = live.hourly_axis(t0)
    report = {}
    for target in [t for t in region.targets if t.site_id]:
        station = next(s for s in stations if s["id"] == target.id)
        labels = all_labels[np.searchsorted(all_times, times)][:, [label_ids.index(target.id)]].astype(np.float32)
        if target.id == "eric_d_soulis":
            hours, mm = precip_mod.soulis_hourly("/soulis_raw")
            labels = precip_mod.with_target_precip(labels, times, [target.id], target.id, hours, mm)
        month_dir = Path(region.patch_root(target.id)) / t0.strftime("%Y-%m")
        patches, patch_inits = np.load(month_dir / "patches.npy", mmap_mode="r"), np.load(month_dir / "init_time.npy")
        meta = json.loads((month_dir / "manifest.json").read_text())
        patch = np.asarray(patches[int(np.flatnonzero(patch_inits == int(t0.timestamp()))[0])])
        wide = None
        inputs = live.site_inputs(values, inits, point_ids, station, times, labels, patch, meta["variables"])
        cnn_, rain_ = live_checkpoints(region, target.id)
        residual = live.predict_t2m_wind(cnn_, inputs["scalars"], inputs["names"], patch, wide, meta["variables"])
        with np.load(live_root(region, target.id) / "cnn.npz") as saved:
            row = int(np.flatnonzero(saved["init"] == int(t0.timestamp()))[0])
            stored = saved["cnn"][row]
        mine = inputs["hrrr"] + residual
        entry = {"max_abs_diff_t2m_degC": float(np.nanmax(np.abs(mine[:, 0] - stored[:, 0]))),
                 "max_abs_diff_wind_ms": float(np.nanmax(np.abs(mine[:, 1] - stored[:, 1]))),
                 "sample_t2m": [round(float(x), 3) for x in mine[:6, 0]],
                 "stored_t2m": [round(float(x), 3) for x in stored[:6, 0]]}
        if rain_ is not None:
            rain = live.predict_precip(rain_, inputs["block_scalars"], inputs["block_names"], patch, meta["variables"])
            with np.load(live_root(region, target.id) / "precip.npz") as saved:
                row = int(np.flatnonzero(saved["init"] == int(t0.timestamp()))[0])
                for product in ("pop1", "pop6", "amt6"):
                    entry[f"max_abs_diff_{product}"] = float(np.nanmax(np.abs(rain[product] - saved[product][row])))
        report[target.id] = entry
    return report


@app.local_entrypoint()
def parity(region: str = "waterloo", init: str = "2025-06-01T12:00"):
    print(json.dumps(live_parity.remote(region, init), indent=1))
