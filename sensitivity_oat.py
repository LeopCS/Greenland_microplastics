"""
OAT sensitivity: single-particle runs, vary one parameter at a time.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, timedelta
import gc

import config, simulation

# ═══════════════════════════════════════════════════════════════
# BASELINE values & perturbation ranges
# ═══════════════════════════════════════════════════════════════
OAT_OUTDIR = config.OUT_DIR / "oat"
OAT_OUTDIR.mkdir(exist_ok=True)
BASELINE = {
    "wind_drift_factor":          0.03,
    "beaching_halflife_hours":    config.BEACHING_HALFLIFE_HOURS,
    "resuspension_halflife_days": config.RESUSPENSION_HALFLIFE_DAYS,
   
}

# Each parameter: list of values to test (baseline is always included)
SWEEP = {
    "wind_drift_factor":          [0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
    "beaching_halflife_hours":    [1, 3, 6, 12, 24, 48],
    "resuspension_halflife_days": [1, 3, 7, 14, 30],
   
}

RELEASE_TIME = datetime(2024, 4, 1, 0, 0)
SIM_DURATION = timedelta(days=30)  # how long to track the particle


# ...existing code...

import tempfile

# Single reusable temp file for all OAT runs
_TMPFILE = config.OUT_DIR / "_oat_tmp.nc"

def run_plastdrift_prob_annual_release(readers, 
                                       release_time,
                                       n_particles=50,
                                       beaching_halflife_s=None,
                                       resuspension_halflife_s=None,
                                       wind_drift_factor=0.03,
                                       outfile=None, 
                                       duration_days=120):
    """
    Release a fixed batch of particles once from both locations,
    then let them drift for up to a full year.

    Particles are deactivated if they exit the reader domain.

    Parameters
    ----------
    readers : reader or list of readers
    release_time : datetime
        Single release time
    n_particles : int
        Total number of particles (split 50/50 between two release sites)
    beaching_halflife_s : float, optional
    resuspension_halflife_s : float, optional
    wind_drift_factor : float
    outfile : Path or None
    duration_days : int
        Maximum tracking duration (days) — particles live until they exit domain or reach this age
    """
    import config
    from opendrift.models.plastdriftprob2 import PlastDriftProb2
    import xarray as xr

    if beaching_halflife_s is None:
        beaching_halflife_s = config.BEACHING_HALFLIFE_S
    if resuspension_halflife_s is None:
        resuspension_halflife_s = config.RESUSPENSION_HALFLIFE_S

    o = PlastDriftProb2(loglevel=20)

    if isinstance(readers, list):
        for r in readers:
            o.add_reader(r)
    else:
        o.add_reader(readers)

    # Config
    o.set_config("beaching:beaching_halflife_seconds", beaching_halflife_s)
    o.set_config("beaching:resuspension_halflife_seconds", resuspension_halflife_s)
    o.set_config("drift:horizontal_diffusivity", config.HORIZONTAL_DIFFUSIVITY)
    o.set_config("drift:vertical_mixing", True)
    o.set_config("drift:stokes_drift_profile", "monochromatic")

    # ── FIX: add auto landmask so particles don't get NaN land_binary_mask ──
    o.set_config("general:use_auto_landmask", True)

    # NO max_age — particles live the entire simulation
    # Particles exiting the domain will be deactivated automatically

    n_per_site = n_particles // 2
    n_site2 = n_particles - n_per_site  # handles odd numbers

    print(f"\n  === ANNUAL RELEASE — PlastDriftProb2 ===")
    print(f"  Release time: {release_time}")
    print(f"  Site 1 ({config.SISIMIUT_LON:.3f}, {config.SISIMIUT_LAT:.3f}): {n_per_site} particles")
    print(f"  Site 2 ({config.RELEASE2_LON:.3f}, {config.RELEASE2_LAT:.3f}): {n_site2} particles")
    print(f"  T_beach  = {beaching_halflife_s/3600:.1f} h")
    print(f"  T_resus  = {resuspension_halflife_s/86400:.1f} d")
    print(f"  Wind drift factor: {wind_drift_factor}")

    # Seed at site 1
    o.seed_elements(
        lon=config.SISIMIUT_LON,
        lat=config.SISIMIUT_LAT,
        time=release_time,
        radius=config.RELEASE_RADIUS_M,
        number=n_per_site,
        z=0,
        wind_drift_factor=wind_drift_factor,
    )

    # Seed at site 2
    o.seed_elements(
        lon=config.RELEASE2_LON,
        lat=config.RELEASE2_LAT,
        time=release_time,
        radius=config.RELEASE_RADIUS_M,
        number=n_site2,
        z=0,
        wind_drift_factor=wind_drift_factor,
    )

    if outfile is None:
        outfile = config.OUT_DIR / "plastdrift_prob_annual_release.nc"

    # Run until data ends
    sim_end = release_time + timedelta(days=duration_days)

    print(f"  Simulation: {release_time.date()} → {sim_end.date()}")
    print(f"  Duration: {(sim_end - release_time).days} days")

    o.run(
        end_time=sim_end,
        time_step=config.TIME_STEP,
        time_step_output=config.TIME_STEP_OUTPUT,
        outfile=str(outfile),
    )

    # Summary
    n_beached  = np.sum(o.elements.particle_state == 1)
    n_floating = np.sum(o.elements.particle_state == 0)
    n_active = len(o.elements)
    n_deactivated = n_particles - n_active
    print(f"\n  ✓ Done.")
    print(f"    Active:      {n_active} (floating: {n_floating}, beached: {n_beached})")
    print(f"    Deactivated: {n_deactivated} (exited domain or other)")
    print(f"    Saved: {outfile}")
    return outfile

# ...existing code...
def run_single_particle(
    readers,
    release_time=RELEASE_TIME,
    duration=SIM_DURATION,
    wind_drift_factor=0.03,
    beaching_halflife_hours=12.0,
    resuspension_halflife_days=7.0,
    horizontal_diffusivity=0.0,
):
    """Run a single particle and return final (lon, lat, status)."""
    from opendrift.models.plastdriftprob import PlastDriftProb
    import xarray as xr

    o = PlastDriftProb(loglevel=50)

    for r in readers:
        o.add_reader(r)

    o.set_config("general:coastline_action", "previous")
    o.set_config("drift:horizontal_diffusivity", horizontal_diffusivity)

    o.seed_elements(
        lon=config.RELEASE_LON,
        lat=config.RELEASE_LAT,
        number=1,
        time=release_time,
        wind_drift_factor=wind_drift_factor,
    )

    # Always write to the same temp file (overwritten each run)
    o.run(
        end_time=release_time + duration,
        time_step=900,
        time_step_output=3600,
        outfile=str(_TMPFILE),
    )

    # Read final position
    ds = xr.open_dataset(_TMPFILE)
    lon_all = ds["lon"].values
    lat_all = ds["lat"].values
    status_all = ds["status"].values if "status" in ds else np.zeros_like(lon_all)

    valid = np.isfinite(lon_all[0])
    if valid.any():
        last_idx = np.where(valid)[0][-1]
        lon_final = float(lon_all[0, last_idx])
        lat_final = float(lat_all[0, last_idx])
        status_final = int(status_all[0, last_idx])
    else:
        lon_final = float(config.RELEASE_LON)
        lat_final = float(config.RELEASE_LAT)
        status_final = -1

    ds.close()
    del o
    gc.collect()

    return lon_final, lat_final, status_final


def run_oat(ocean_nc, wind_nc,  waves_nc, stokes_nc=None):
    """Full OAT sweep: vary each parameter independently."""
    rows = []
    import xarray as xr
    from pyproj import Geod
    for param_name, values in SWEEP.items():
        for val in values:
            # Start from baseline, override one parameter
            params = BASELINE.copy()
            params[param_name] = val

            tag = f"oat_{param_name}_{val}"
            print(f"  {tag} ...", end=" ", flush=True)

            # Fresh readers each run
            readers = [
                simulation.build_reader(ocean_nc),
                simulation.build_reader(wind_nc),
            ]
            if stokes_nc:
                readers.append(simulation.build_reader(stokes_nc))
            if waves_nc:
                readers.append(simulation.build_reader(waves_nc))
                
            outfile = OAT_OUTDIR / f"oat_{param_name}_{val}.nc"
            run_plastdrift_prob_annual_release(
                readers,
                release_time=RELEASE_TIME,
                n_particles=50,
                wind_drift_factor=params["wind_drift_factor"],
                beaching_halflife_s=params["beaching_halflife_hours"]*3600,
                resuspension_halflife_s=params["resuspension_halflife_days"]*86400,
                outfile=outfile,
                duration_days=120
            )

            
            ds = xr.open_dataset(outfile)
            lon = ds['lon'].values
            lat = ds['lat'].values
            xi = lon[0, :]
            yi = lat[0, :]
            xf = np.full_like(xi, np.nan)
            yf = np.full_like(yi, np.nan)
            for i in range(len(xi)):
                valid = np.where(np.isfinite(lon[:, i]))[0]
                if len(valid) > 0:
                    xf[i] = lon[valid[-1], i]
                    yf[i] = lat[valid[-1], i]
            g = Geod(ellps="WGS84")
            _, _, dist = g.inv(xi, yi, xf, yf)
            mean_disp_km = np.nanmean(dist) / 1000
            ds.close()

            rows.append({
                "param": param_name,
                "value": val,
                "mean_disp_km": mean_disp_km,
                # ...other fields if needed...
            })
    return pd.DataFrame(rows)

# ...existing code...
def plot_oat(df: pd.DataFrame, outdir: Path = None):
    """Plot OAT results. Supports new mean_disp_km metric or older dx/dy/dist columns."""
    import matplotlib.pyplot as plt
    import numpy as np

    params = df["param"].unique()
    n = len(params)
    fig, axes = plt.subplots(1, n, figsize=(4 * max(1, n), 4), squeeze=False)
    axes = axes.flatten()

    for j, param in enumerate(params):
        sub = df[df["param"] == param].sort_values("value")
        x = sub["value"]
        ax = axes[j]

        if "mean_disp_km" in sub.columns:
            y = sub["mean_disp_km"]
            ax.plot(x, y, "o-", color="#1976d2")
            ax.set_ylabel("Mean dispersion (km)")
        else:
            # fallback to older diagnostics if available
            plotted = False
            if "dx_km" in sub.columns and "dy_km" in sub.columns:
                ax.plot(x, sub["dx_km"], "o-", color="#1976d2", label="Δx (E-W)")
                ax.plot(x, sub["dy_km"], "s-", color="#d32f2f", label="Δy (N-S)")
                ax.axhline(0, color="k", lw=0.5, ls="--")
                ax.legend(fontsize=8)
                ax.set_ylabel("Displacement (km)")
                plotted = True
            if "dist_km" in sub.columns:
                ax2 = ax.twinx() if plotted else ax
                ax2.plot(x, sub["dist_km"], "D-", color="#388e3c")
                ax2.set_ylabel("Total distance (km)")
        # baseline marker
        base_val = BASELINE.get(param, None)
        if base_val is not None:
            ax.axvline(base_val, color="gray", ls=":", lw=1, alpha=0.7)

        ax.set_title(param.replace("_", " "), fontsize=11)
        ax.set_xlabel(param.replace("_", " "))

    # hide any unused axes
    for k in range(len(params), len(axes)):
        axes[k].set_visible(False)

    fig.suptitle(
        f"OAT Sensitivity — released {RELEASE_TIME:%Y-%m-%d}  (tracking {SIM_DURATION.days} days)",
        fontsize=14,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if outdir:
        out = Path(outdir) / "sensitivity_oat.png"
        plt.savefig(str(out), dpi=150, bbox_inches="tight")
        print(f"Saved: {out}")
    plt.show()
# ...existing code...
    import numpy as np

def run_dispersion_sensitivity(
    readers,
    release_time,
    n_particles=50,
    param_overrides=None,
    outfile=None,
):
    """
    Run a simulation with n_particles and parameter overrides.
    Returns mean final dispersion (km) from starting point.
    """
    import config
    from opendrift.models.plastdriftprob2 import PlastDriftProb2

    # Default parameters
    params = {
        "beaching:beaching_halflife_seconds": getattr(config, "BEACHING_HALFLIFE_S", 24*3600),
        "beaching:resuspension_halflife_seconds": getattr(config, "RESUSPENSION_HALFLIFE_S", 7*86400),
        "drift:horizontal_diffusivity": getattr(config, "HORIZONTAL_DIFFUSIVITY", 1.0),
        "drift:vertical_mixing": True,
        "drift:stokes_drift_profile": "monochromatic",
        "general:use_auto_landmask": True,
        "wind_drift_factor": getattr(config, "WIND_DRIFT_FACTOR", 0.03),
    }
    if param_overrides:
        params.update(param_overrides)

    o = PlastDriftProb2(loglevel=30)
    if isinstance(readers, list):
        for r in readers:
            o.add_reader(r)
    else:
        o.add_reader(readers)

    # Set configs except wind_drift_factor (used in seeding)
    for k, v in params.items():
        if k != "wind_drift_factor":
            o.set_config(k, v)

    o.seed_elements(
        lon=config.SISIMIUT_LON,
        lat=config.SISIMIUT_LAT,
        time=release_time,
        radius=getattr(config, "RELEASE_RADIUS_M", 100),
        number=n_particles,
        z=0,
        wind_drift_factor=params["wind_drift_factor"],
    )

    if outfile is None:
        outfile = config.OUT_DIR / "dispersion_sensitivity.nc"

    sim_end = getattr(config, "DATA_END", release_time.replace(year=release_time.year+1))
    o.run(
        end_time=sim_end,
        time_step=getattr(config, "TIME_STEP", 900),
        time_step_output=getattr(config, "TIME_STEP_OUTPUT", 3600),
        outfile=str(outfile),
    )

    # Compute mean dispersion
    import xarray as xr
    ds = xr.open_dataset(outfile)
    lon = ds['lon'].values
    lat = ds['lat'].values
    xi = lon[0, :]
    yi = lat[0, :]
    xf = np.full_like(xi, np.nan)
    yf = np.full_like(yi, np.nan)
    for i in range(n_particles):
        valid = np.where(np.isfinite(lon[:, i]))[0]
        if len(valid) > 0:
            xf[i] = lon[valid[-1], i]
            yf[i] = lat[valid[-1], i]
    # Haversine distance (km)
    from pyproj import Geod
    g = Geod(ellps="WGS84")
    _, _, dist = g.inv(xi, yi, xf, yf)
    mean_disp_km = np.nanmean(dist) / 1000
    ds.close()
    return mean_disp_km