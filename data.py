"""
Data download and preprocessing for CMEMS HYCOM tidal currents.
"""

from pathlib import Path
from datetime import datetime

import numpy as np
import xarray as xr
import copernicusmarine as cm
from dateutil.relativedelta import relativedelta

from config import (
    DATA_DIR, OUT_DIR, HYCOM_DIR,
    CMEMS_USER, CMEMS_PASS,
    HYCOM_DATASET_ID, HYCOM_PART, HYCOM_VARIABLES,
    BBOX, DATA_START, DATA_END,BBOX_LARGE, HYCOM_DIR_LARGE,
)

BBOX=BBOX_LARGE
def _month_range(start: datetime, end: datetime):
    """Yield (year, month) tuples from start to end (exclusive)."""
    current = start.replace(day=1)
    while current < end:
        yield current.year, current.month
        current += relativedelta(months=1)

def _get_dirs(bbox):
    """Return (download_dir, label) depending on which bbox is used."""
    if bbox is BBOX_LARGE or bbox == BBOX_LARGE:
        HYCOM_DIR_LARGE.mkdir(parents=True, exist_ok=True)
        return HYCOM_DIR_LARGE, "large"
    else:
        HYCOM_DIR.mkdir(parents=True, exist_ok=True)
        return HYCOM_DIR, "hycom"

def download_month(year: int, month: int) -> Path:
    """Download one month of HYCOM data for the configured BBOX.

    Returns the path to the saved NetCDF file.  Skips if already on disk.
    """
    HYCOM_DIR.mkdir(parents=True, exist_ok=True)
    fname = HYCOM_DIR / f"hycom_{year}_{month:02d}.nc"

    if fname.exists():
        print(f"  [skip] {fname.name}")
        return fname

    start = datetime(year, month, 1)
    end = start + relativedelta(months=1)

    print(f"  Downloading {start:%Y-%m}...")
    ds = cm.open_dataset(
        dataset_id=HYCOM_DATASET_ID,
        dataset_part=HYCOM_PART,
        variables=HYCOM_VARIABLES,
        minimum_longitude=BBOX["lon_min"],
        maximum_longitude=BBOX["lon_max"],
        minimum_latitude=BBOX["lat_min"],
        maximum_latitude=BBOX["lat_max"],
        start_datetime=start.isoformat(),
        end_datetime=end.isoformat(),
        username=CMEMS_USER,
        password=CMEMS_PASS,
    )
    ds.load()
    ds.to_netcdf(fname)
    size_mb = fname.stat().st_size / 1e6
    print(f"    -> {fname.name} ({size_mb:.0f} MB)")
    ds.close()
    return fname

def download_month2(year: int, month: int, bbox=None) -> Path:
    """Download one month. bbox defaults to BBOX; pass BBOX_LARGE for larger domain."""
    if bbox is None:
        bbox = BBOX_LARGE
    dl_dir, label = _get_dirs(bbox)

    import calendar
    out_file = dl_dir / f"{label}_{year}_{month:02d}.nc"
    if out_file.exists():
        print(f"  Skip (exists): {out_file.name}")
        return out_file

    last_day = calendar.monthrange(year, month)[1]
    start_dt = f"{year}-{month:02d}-01T00:00:00"
    end_dt   = f"{year}-{month:02d}-{last_day}T23:45:00"

    print(f"  Downloading {year}-{month:02d} [{label}]...")
    ds = cm.open_dataset(
        dataset_id=HYCOM_DATASET_ID,
        dataset_part=HYCOM_PART,
        variables=HYCOM_VARIABLES,
        minimum_longitude=bbox["lon_min"],
        maximum_longitude=bbox["lon_max"],
        minimum_latitude=bbox["lat_min"],
        maximum_latitude=bbox["lat_max"],
        start_datetime=start_dt,
        end_datetime=end_dt,
        username=CMEMS_USER,
        password=CMEMS_PASS,
    )
    ds.load()
    ds.to_netcdf(out_file)
    ds.close()
    print(f"  Saved: {out_file.name} ({out_file.stat().st_size / 1e6:.1f} MB)")
    return out_file


def download_all() -> list[Path]:
    """Download every month between DATA_START and DATA_END."""
    files = []
    for year, month in _month_range(DATA_START, DATA_END):
        files.append(download_month(year, month))
    print(f"  {len(files)} monthly files ready")
    return files

def download_all2(bbox=None) -> list[Path]:
    """Download all months. Pass bbox=BBOX_LARGE for the larger domain."""
    if bbox is None:
        bbox = BBOX
    files = []
    for year, month in _month_range(DATA_START, DATA_END):
        files.append(download_month2(year, month, bbox=bbox))
    print(f"  {len(files)} files ready")
    return files


def preprocess(monthly_files: list[Path], out_path: Path | None = None) -> Path:
    """Merge monthly files and write an OpenDrift-ready NetCDF.

    - Renames vxo/vyo -> u/v with CF standard names
    - Renames latitude/longitude -> lat/lon
    - Drops depth dimension if present
    """
    if out_path is None:
        # Detect if these are large-domain files
        if HYCOM_DIR_LARGE.exists() and any(HYCOM_DIR_LARGE in f.parents for f in monthly_files):
            out_path = OUT_DIR / "hycom_subset_large.nc"
        else:
            out_path = OUT_DIR / "hycom_subset.nc"

    if out_path.exists():
        print(f"  [skip] {out_path}")
        return out_path

    ds = xr.open_mfdataset(
    [str(f) for f in monthly_files],
    combine="nested",
    concat_dim="time",
    join="inner",          # ← add this
    chunks={"time": 96},
)
    _, idx = np.unique(ds.time.values, return_index=True)
    if len(idx) < len(ds.time):
        ds = ds.isel(time=sorted(idx))

    # Detect names
    lat_c = "latitude" if "latitude" in ds.coords else "lat"
    lon_c = "longitude" if "longitude" in ds.coords else "lon"
    u_var = next(v for v in ["vxo", "uo"] if v in ds.data_vars)
    v_var = next(v for v in ["vyo", "vo"] if v in ds.data_vars)

    ds = ds[[u_var, v_var]]

    # Drop depth (surface only)
    if "depth" in ds.dims:
        ds = ds.isel(depth=0).drop_vars("depth", errors="ignore")

    # CF standard names
    ds[u_var].attrs["standard_name"] = "x_sea_water_velocity"
    ds[v_var].attrs["standard_name"] = "y_sea_water_velocity"

    # Rename
    rename = {u_var: "u", v_var: "v"}
    if lat_c == "latitude":
        rename["latitude"] = "lat"
    if lon_c == "longitude":
        rename["longitude"] = "lon"
    ds = ds.rename(rename)

    encoding = {v: {"zlib": True, "complevel": 4} for v in ds.data_vars}
    ds.to_netcdf(out_path, encoding=encoding)
    size_mb = out_path.stat().st_size / 1e6
    print(f"  Saved: {out_path} ({size_mb:.0f} MB, {dict(ds.dims)})")
    ds.close()
    return out_path




from config import WIND_DATASET_ID, WIND_VARIABLES, WIND_DIR


def download_wind_month(year: int, month: int, bbox=None) -> Path:
    """Download one month of hourly wind data."""
    if bbox is None:
        bbox = BBOX_LARGE
    import calendar
    # Choose folder based on domain
    if bbox is BBOX_LARGE or bbox == BBOX_LARGE:
        wind_dir = WIND_DIR
    else:
        wind_dir = WIND_DIR.parent / "wind_monthly_small"

    wind_dir.mkdir(parents=True, exist_ok=True)
    out_file = wind_dir / f"wind_{year}_{month:02d}.nc"
    if out_file.exists():
        print(f"  Skip (exists): {out_file.name}")
        return out_file

    last_day = calendar.monthrange(year, month)[1]
    start_dt = f"{year}-{month:02d}-01T00:00:00"
    end_dt   = f"{year}-{month:02d}-{last_day}T23:00:00"

    print(f"  Downloading wind {year}-{month:02d}...")
    ds = cm.open_dataset(
        dataset_id=WIND_DATASET_ID,
        variables=WIND_VARIABLES,
        minimum_longitude=bbox["lon_min"],
        maximum_longitude=bbox["lon_max"],
        minimum_latitude=bbox["lat_min"],
        maximum_latitude=bbox["lat_max"],
        start_datetime=start_dt,
        end_datetime=end_dt,
        username=CMEMS_USER,
        password=CMEMS_PASS,
    )
    ds.load()
    ds.to_netcdf(out_file)
    ds.close()
    print(f"  Saved: {out_file.name} ({out_file.stat().st_size / 1e6:.1f} MB)")
    return out_file


def download_all_wind(bbox=None) -> list[Path]:
    files = []
    for year, month in _month_range(DATA_START, DATA_END):
        files.append(download_wind_month(year, month, bbox=bbox))
    print(f"  {len(files)} wind files ready")
    return files


def preprocess_wind(monthly_files: list[Path]) -> Path:
    """Merge wind files, ensure CF standard names for OpenDrift."""
    out_path = OUT_DIR / "wind_subset.nc"
    if out_path.exists():
        print(f"  [skip] {out_path}")
        return out_path

    ds = xr.open_mfdataset(
    [str(f) for f in monthly_files],
    combine="nested",
    concat_dim="time",
    join="inner",          # ← add this
    chunks={"time": 48},
)

    # Rename coords if needed
    rename = {}
    if "latitude" in ds.coords:
        rename["latitude"] = "lat"
    if "longitude" in ds.coords:
        rename["longitude"] = "lon"

    # Ensure CF standard names for OpenDrift auto-detection
    for v in ds.data_vars:
        sn = ds[v].attrs.get("standard_name", "")
        if "eastward" in sn or "x_wind" in v.lower():
            ds[v].attrs["standard_name"] = "x_wind"
        elif "northward" in sn or "y_wind" in v.lower():
            ds[v].attrs["standard_name"] = "y_wind"

    if rename:
        ds = ds.rename(rename)

    encoding = {v: {"zlib": True, "complevel": 4} for v in ds.data_vars}
    ds.to_netcdf(out_path, encoding=encoding)
    size_mb = out_path.stat().st_size / 1e6
    print(f"  Saved: {out_path} ({size_mb:.0f} MB)")
    ds.close()
    return out_path

# ...existing code...

# ═══════════════════════════════════════════════════════════════
# DATASET REGISTRY — add new datasets here
# ═══════════════════════════════════════════════════════════════

DATASETS = {
    "ocean": {
        "dataset_id": HYCOM_DATASET_ID,
        "variables": HYCOM_VARIABLES,
        "dir": HYCOM_DIR,
        "prefix": "hycom",
        "out_file": "hycom_subset.nc",
        "standard_names": {},  # already correct
    },
    "wind": {
        "dataset_id": "cmems_obs-wind_glo_phy_nrt_l4_0.125deg_PT1H",
        "variables": ["eastward_wind", "northward_wind"],
        "dir": OUT_DIR / "wind_monthly",
        "prefix": "wind",
        "out_file": "wind_subset.nc",
        "standard_names": {},  # already correct
    },
    "waves": {
        "dataset_id": "dataset-wam-arctic-1hr3km-be",
        "variables": ["VSDX", "VSDY", "VHM0"],  # ← update after discovery step
        "dir": OUT_DIR / "waves_monthly",
        "prefix": "waves",
        "out_file": "waves_subset.nc",
        "standard_names": {
            "VSDX": "sea_surface_wave_stokes_drift_x_velocity",
            "VSDY": "sea_surface_wave_stokes_drift_y_velocity",
            "VHM0": "sea_surface_wave_significant_height",
            #"depth": "sea_floor_depth_below_sea_level",
        },
    },
    # Add more datasets here...
    # "waves": {
    #     "dataset_id": "cmems_mod_arc_wav_...",
    #     "variables": ["VHM0"],
    #     "dir": OUT_DIR / "waves_monthly",
    #     "prefix": "waves",
    #     "out_file": "waves_subset.nc",
    #     "standard_names": {
    #         "VHM0": "sea_surface_wave_significant_height",
    #     },
    # },
}


def download_month3(dataset_key: str, year: int, month: int, bbox=None) -> Path:
    """Download one month of any registered dataset."""
    if bbox is None:
        bbox = BBOX_LARGE
    import calendar

    info = DATASETS[dataset_key]
    info["dir"].mkdir(parents=True, exist_ok=True)
    out_file = info["dir"] / f"{info['prefix']}_{year}_{month:02d}.nc"

    if out_file.exists():
        print(f"  Skip (exists): {out_file.name}")
        return out_file

    last_day = calendar.monthrange(year, month)[1]
    start_dt = f"{year}-{month:02d}-01T00:00:00"
    end_dt   = f"{year}-{month:02d}-{last_day}T23:00:00"

    print(f"  Downloading {dataset_key} {year}-{month:02d}...")
    ds = cm.open_dataset(
        dataset_id=info["dataset_id"],
        variables=info["variables"],
        minimum_longitude=bbox["lon_min"],
        maximum_longitude=bbox["lon_max"],
        minimum_latitude=bbox["lat_min"],
        maximum_latitude=bbox["lat_max"],
        start_datetime=start_dt,
        end_datetime=end_dt,
        username=CMEMS_USER,
        password=CMEMS_PASS,
    )
    ds.load()
    ds.to_netcdf(out_file)
    ds.close()
    print(f"  Saved: {out_file.name} ({out_file.stat().st_size / 1e6:.1f} MB)")
    return out_file


def download_all_generic(dataset_key: str, bbox=None) -> list[Path]:
    """Download all months for a registered dataset."""
    files = []
    for year, month in _month_range(DATA_START, DATA_END):
        files.append(download_month3(dataset_key, year, month, bbox=None))
    print(f"  {len(files)} {dataset_key} files ready")
    return files

# ...existing code...

def crop_to_common_bbox(*nc_paths: Path) -> dict:
    """
    Compute the intersection bbox of all datasets and return it.
    Use this to re-crop readers to a common domain.
    """
    import xarray as xr
    lat_mins, lat_maxs, lon_mins, lon_maxs = [], [], [], []

    for path in nc_paths:
        ds = xr.open_dataset(path)
        if "lat" in ds.coords:
            lat_mins.append(float(ds.lat.min()))
            lat_maxs.append(float(ds.lat.max()))
        if "lon" in ds.coords:
            lon_mins.append(float(ds.lon.min()))
            lon_maxs.append(float(ds.lon.max()))
        ds.close()

    common = {
        "lat_min": max(lat_mins),
        "lat_max": min(lat_maxs),
        "lon_min": max(lon_mins),
        "lon_max": min(lon_maxs),
    }
    print(f"  Common bbox: {common}")

    if common["lat_min"] >= common["lat_max"] or common["lon_min"] >= common["lon_max"]:
        raise ValueError("Readers have no spatial overlap!")

    return common
def preprocess_generic(dataset_key: str, monthly_files: list[Path]) -> Path:
    """Merge monthly files, rename coords, apply standard names for OpenDrift."""
    info = DATASETS[dataset_key]
    out_path = OUT_DIR / info["out_file"]

    if out_path.exists():
        print(f"  [skip] {out_path}")
        return out_path

    ds = xr.open_mfdataset(
    [str(f) for f in monthly_files],
    combine="nested",
    concat_dim="time",
    join="inner",          # ← add this
    chunks={"time": 48},
)

    # Rename coords
    rename = {}
    if "latitude" in ds.coords:
        rename["latitude"] = "lat"
    if "longitude" in ds.coords:
        rename["longitude"] = "lon"

    # Drop depth if present (surface only)
    
    # Apply CF standard names from registry
    for var_name, std_name in info["standard_names"].items():
        if var_name in ds.data_vars:
            ds[var_name].attrs["standard_name"] = std_name

    if rename:
        ds = ds.rename(rename)

    encoding = {v: {"zlib": True, "complevel": 4} for v in ds.data_vars}
    ds.to_netcdf(out_path, encoding=encoding)
    size_mb = out_path.stat().st_size / 1e6
    print(f"  Saved: {out_path} ({size_mb:.0f} MB)")
    ds.close()
    return out_path
# ...existing code...
def build_gebco_bathymetry(bbox, out_path: Path):
    """Crop GEBCO NetCDF to bbox and rename variable."""
    import xarray as xr
    import pandas as pd

    if out_path.exists():
        print(f"  [skip] {out_path.name} exists")
        return out_path

    # Support dict bbox (comme config.BBOX) ou list/tuple [lon_min, lat_min, lon_max, lat_max]
    if isinstance(bbox, dict):
        lon_min = bbox["lon_min"]
        lat_min = bbox["lat_min"]
        lon_max = bbox["lon_max"]
        lat_max = bbox["lat_max"]
    else:
        lon_min, lat_min, lon_max, lat_max = bbox

    gebco_url = (
        "https://www.gebco.net/data_and_products/gridded_bathymetry_data/"
        "gebco_2023/gebco_2023_n{n}_s{s}_w{w}_e{e}.nc"
    ).format(n=lat_max+0.1, s=lat_min-0.1, w=lon_min-0.1, e=lon_max+0.1)

    ds = xr.open_dataset(gebco_url)
    
    depth = -ds["elevation"].where(ds["elevation"] < 0, 0)
    depth = depth.rename("sea_floor_depth_below_sea_level")
    ds_out = depth.to_dataset()
    ds_out = ds_out.expand_dims(
        time=[pd.Timestamp("2000-01-01"), pd.Timestamp("2100-01-01")]
    )
    ds_out["sea_floor_depth_below_sea_level"].attrs = {
        "standard_name": "sea_floor_depth_below_sea_level",
        "long_name": "water depth",
        "units": "m",
    }
    ds_out.to_netcdf(out_path)
    print(f"  Saved GEBCO bathymetry: {out_path}")
    return out_path
# ...existing code...