"""
Configuration for Sisimiut wastewater dispersion simulations.

Edit this file to change parameters, paths, credentials, or domain settings.
"""

from pathlib import Path
from datetime import datetime
import os

# ── Paths ──
DATA_DIR = Path(__file__).resolve().parent
OUT_DIR = DATA_DIR / "derived"
HYCOM_DIR = OUT_DIR / "hycom_monthly"

# ── CMEMS credentials ──
CMEMS_USER = os.getenv("CMEMS_USER", "")
CMEMS_PASS = os.getenv("CMEMS_PASS", "")

# ── CMEMS dataset ──
# HYCOM 3 km / 15-min with tides (surface currents only)
HYCOM_DATASET_ID = "dataset-topaz6-arc-15min-3km-be"
HYCOM_PART = "lowResolution"        # regular lat/lon grid (~0.06 deg)
HYCOM_VARIABLES = ["vxo", "vyo"]    # eastward / northward surface current

# ── Domain ──
SISIMIUT_LON = -53.681
SISIMIUT_LAT = 66.926

RELEASE2_LON= -53.697
RELEASE2_LAT= 66.943
BBOX = dict(lon_min=-54.4, lon_max=-52.8, lat_min=66.6, lat_max=67.3)
BBOX_LARGE = dict(lon_min=-56.0, lon_max=-50.5, lat_min=65.5, lat_max=68.5)
HYCOM_DIR_LARGE = OUT_DIR / "hycom_monthly_large"


# Plot bbox: ±2.5° around Sisimiut
PLOT_BBOX = {
    "lon_min": SISIMIUT_LON - 1,
    "lon_max": SISIMIUT_LON + 1,
    "lat_min": SISIMIUT_LAT - 1,
    "lat_max": SISIMIUT_LAT + 1,
}

# Zoomed plot bbox: ±0.5° around Sisimiut (~50 km)
PLOT_BBOX_ZOOM = {
    "lon_min": SISIMIUT_LON - 0.25,
    "lon_max": SISIMIUT_LON + 0.25, 
    "lat_min": SISIMIUT_LAT - 0.25,
    "lat_max": SISIMIUT_LAT + 0.25,
}

# ── Time window ──
# HYCOM tidal product available from 2018-01-01 onward
DATA_START = datetime(2024, 1, 1)
DATA_END = datetime(2025, 5, 5)  # include full year + buffer for particle lifetime

# ── Simulation ──
RELEASE_START = datetime(2024, 1, 5)
RELEASE_END = datetime(2024, 12, 25)
SIMULATION_END = datetime(2024, 12, 31)

PARTICLES_PER_DAY = 4               # keep low for readability
PARTICLE_LIFETIME_DAYS = 40         # deactivate after N days
TERMINAL_VELOCITY = 0.0             # neutral particles (m/s)
RELEASE_RADIUS_M = 100              # spread around outfall (m)

# ── OpenDrift settings ──
COASTLINE_ACTION = "previous"       # bounce off coast
HORIZONTAL_DIFFUSIVITY = 10.0       # m^2/s
VERTICAL_MIXING = True             # 2D surface simulation
TIME_STEP = 900                     # 15 min (matches forcing)
TIME_STEP_OUTPUT = 21600            # 6 h

# ── Plotting ──
GRID_RES = 0.01                     # heatmap bin size (degrees, ~0.5 km)

# ── Season definitions (month numbers) ──
SEASON_MONTHS = {
    "winter": [12, 1, 2],
    "spring": [3, 4, 5],
    "summer": [6, 7, 8],
    "autumn": [9, 10, 11],
}
# Ekman depth ~ sqrt(2 * Kv / f), with f = 2Ω sin(lat)
CORIOLIS_LAT = SISIMIUT_LAT  # Sisimiut latitude
DOWNWELLING_CMAP = "RdBu_r"  # red = downwelling, blue = upwelling


# --- Wind forcing (ERA5 from CMEMS) ---
WIND_ENABLED = True
WIND_DATASET_ID = "cmems_obs-wind_glo_phy_nrt_l4_0.125deg_PT1H"  # includes wind
WIND_VARIABLES = ["eastward_wind", "northward_wind"]
WIND_DIR = OUT_DIR / "wind_monthly"

# Wind drift factor: fraction of wind speed applied to particle drift
# Typical values: 0.02 (2%) for submerged, 0.03 (3%) for floating plastics
WIND_DRIFT_FACTOR = 0.02
#SEDIMENTATION_HALFLIFE_DAYS = 2   # au lieu de 10

#For the beaching probablistic

# --- Probabilistic beaching (Hinata et al. 2017) ---
# Beaching half-life: time for 50% of near-coast particles to beach
# Hinata et al. found T_b ~ 1–12 hours depending on coastline exposure
BEACHING_HALFLIFE_HOURS = 24*5                           # hours — 12h for semi-sheltered fjord (Hinata: 1–12h)
BEACHING_HALFLIFE_S = BEACHING_HALFLIFE_HOURS * 3600.0     # seconds

# Resuspension half-life: time for 50% of beached particles to re-float
# Hinata et al. found T_r ~ 40–75 days
RESUSPENSION_HALFLIFE_DAYS = 46                              # days — faster cycling, fewer permanently stuck near source
RESUSPENSION_HALFLIFE_S = RESUSPENSION_HALFLIFE_DAYS * 86400.0   # seconds


RELEASE_LAT=SISIMIUT_LAT
RELEASE_LON=SISIMIUT_LON

SEDIMENTATION_HALFLIFE_DAYS     = 7.0    # mean
SEDIMENTATION_HALFLIFE_STD_DAYS = 2.5    # std → 95% in [2–12 d]
PERMANENT_BEACHING_DAYS         = 60.0   # no resuspension after 60 days (was 30)
DEACTIVATION_STOP_FRACTION      = 0.80   # stop at 80%