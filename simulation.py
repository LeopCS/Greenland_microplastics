"""
OpenDrift simulation runner for continuous-release dispersion.
"""

from pathlib import Path
from datetime import timedelta

import numpy as np

from opendrift.models.oceandrift import OceanDrift
from opendrift.readers import reader_netCDF_CF_generic

from config import (
    OUT_DIR,
    SISIMIUT_LON, SISIMIUT_LAT,
    RELEASE_START, RELEASE_END, SIMULATION_END,
    PARTICLES_PER_DAY, PARTICLE_LIFETIME_DAYS,
    TERMINAL_VELOCITY, RELEASE_RADIUS_M,
    COASTLINE_ACTION, HORIZONTAL_DIFFUSIVITY,
    VERTICAL_MIXING, TIME_STEP, TIME_STEP_OUTPUT,WIND_DRIFT_FACTOR
)


def build_reader(nc_path):
    """Create an OpenDrift CF-generic reader from a preprocessed NetCDF."""
    from opendrift.readers import reader_netCDF_CF_generic
    reader = reader_netCDF_CF_generic.Reader(str(nc_path))
    reader.set_buffer_size(10)  # increase from default 3 to 10 grid cells
    return reader


def build_bathymetry_reader(waves_nc: Path):
    import xarray as xr
    import pandas as pd
    import numpy as np
    from opendrift.readers import reader_netCDF_CF_generic

    bathy_path = Path(waves_nc).parent / "bathymetry_static.nc"

    if not bathy_path.exists():
        ds = xr.open_dataset(waves_nc)
        depth_2d = ds["depth"].median(dim="time")
        
        # ← Renommer la variable avec le standard_name exact
        ds_bathy = depth_2d.rename("sea_floor_depth_below_sea_level").to_dataset()
        
        ds_bathy = ds_bathy.expand_dims(
            time=[pd.Timestamp("2023-01-01"), pd.Timestamp("2025-01-01")]
        )
        ds_bathy["sea_floor_depth_below_sea_level"].attrs = {
            "standard_name": "sea_floor_depth_below_sea_level",
            "long_name": "water depth",
            "units": "m",
        }
        ds_bathy.to_netcdf(bathy_path)
        ds.close()

    reader = reader_netCDF_CF_generic.Reader(str(bathy_path))
    print(f"  Bathymetry reader: {reader}")
    return reader
def build_gebco_reader(gebco_path=None):
    """Build an OpenDrift reader from the GEBCO bathymetry NetCDF.

    GEBCO stores elevation with the sign convention that ocean depths are
    negative (e.g. -597 m).  OpenDrift expects sea_floor_depth_below_sea_level
    as a positive value.  We write a corrected NetCDF (once) and read that.
    """
    import xarray as xr
    import numpy as np
    from opendrift.readers import reader_netCDF_CF_generic
    from config import OUT_DIR

    if gebco_path is None:
        gebco_path = OUT_DIR / "bathymetry_gebco.nc"

    fixed_path = Path(str(gebco_path).replace(".nc", "_positive.nc"))

    if not fixed_path.exists():
        ds = xr.open_dataset(gebco_path)
        # GEBCO 'elevation' is negative for ocean — flip to positive depth
        if "elevation" in ds:
            depth = (-ds["elevation"]).clip(min=0)
            ds_out = depth.rename("sea_floor_depth_below_sea_level").to_dataset()
            ds_out["sea_floor_depth_below_sea_level"].attrs = {
                "standard_name": "sea_floor_depth_below_sea_level",
                "long_name": "sea floor depth below sea level",
                "units": "m",
                "positive": "down",
            }
            # Copy coordinate attributes
            for coord in ds_out.coords:
                if coord in ds.coords:
                    ds_out[coord].attrs = ds[coord].attrs
            ds.close()
            ds_out.to_netcdf(fixed_path)
            print(f"  GEBCO sign-corrected → {fixed_path.name}")
        else:
            ds.close()
            fixed_path = gebco_path   # already correct format

    reader = reader_netCDF_CF_generic.Reader(str(fixed_path))
    return reader

# ...existing code...
def build_reader2(nc_path: Path):
    """Create a CF-generic reader from a preprocessed NetCDF."""
    return reader_netCDF_CF_generic.Reader(str(nc_path))


def run_continuous(
    reader,
    label: str = "neutral",
    terminal_velocity: float | None = None,
    particles_per_day: int | None = None,
    lifetime_days: int | None = None,
    outfile: Path | None = None,
) -> OceanDrift:
    """Run a continuous-release Lagrangian simulation.

    Parameters
    ----------
    reader : OpenDrift reader
    label : str
        Name used for the output file.
    terminal_velocity : float, optional
        Override config TERMINAL_VELOCITY (m/s).
    particles_per_day : int, optional
        Override config PARTICLES_PER_DAY.
    lifetime_days : int, optional
        Override config PARTICLE_LIFETIME_DAYS.
    outfile : Path, optional
        Override default output path.

    Returns
    -------
    OceanDrift simulation object.
    """
    tv = terminal_velocity if terminal_velocity is not None else TERMINAL_VELOCITY
    ppd = particles_per_day if particles_per_day is not None else PARTICLES_PER_DAY
    lt = lifetime_days if lifetime_days is not None else PARTICLE_LIFETIME_DAYS

    n_days = (RELEASE_END - RELEASE_START).days
    release_times = [RELEASE_START + timedelta(days=d) for d in range(n_days)]

    print(f"  Release: {n_days} days x {ppd}/day = {n_days * ppd} particles")
    print(f"  Lifetime: {lt} days | terminal_velocity: {tv:+.4f} m/s")

    o = OceanDrift(loglevel=30)
    o.add_reader(reader)

    o.set_config("general:coastline_action", COASTLINE_ACTION)
    o.set_config("drift:horizontal_diffusivity", HORIZONTAL_DIFFUSIVITY)
    o.set_config("drift:vertical_mixing", VERTICAL_MIXING)
    o.set_config("drift:max_age_seconds", lt * 86400)

    for t in release_times:
        o.seed_elements(
            lon=SISIMIUT_LON,
            lat=SISIMIUT_LAT,
            time=t,
            radius=RELEASE_RADIUS_M,
            number=ppd,
            terminal_velocity=tv,
            z=0,
        )

    if outfile is None:
        outfile = OUT_DIR / f"opendrift_tidal_{label}.nc"

    o.run(
        end_time=SIMULATION_END,
        time_step=TIME_STEP,
        time_step_output=TIME_STEP_OUTPUT,
        outfile=str(outfile),
        export_buffer_length=96,
    )

    print(f"  Saved: {outfile}")
    return o

# ...existing code...

def run_annual_particles(reader, n_particles=20, outfile=None):
    """
    Release a small batch of particles once, let them drift for a full year.
    No max_age — particles live until the simulation ends.
    """
    from opendrift.models.oceandrift import OceanDrift
    from datetime import timedelta
    import config

    o = OceanDrift(loglevel=30)
    o.add_reader(reader)

    o.set_config("general:coastline_action", "previous")
    o.set_config("drift:horizontal_diffusivity", config.HORIZONTAL_DIFFUSIVITY)
    o.set_config("drift:vertical_mixing", False)
    o.set_config("drift:max_age_seconds", lt * 86400)
    # No max_age — particles live the entire year

    o.seed_elements(
        lon=config.SISIMIUT_LON,
        lat=config.SISIMIUT_LAT,
        time=config.RELEASE_START,
        radius=300,
        number=n_particles,
        terminal_velocity=0.0,  # neutral
        z=0,
    )

    if outfile is None:
        outfile = config.OUT_DIR / "opendrift_tidal_annual_particles.nc"

    o.run(
        end_time=config.SIMULATION_END,
        time_step=config.TIME_STEP,
        time_step_output=3600,  # hourly output for smooth trajectories
        outfile=str(outfile),
    )

    print(f"  Annual particles: {n_particles} particles, saved to {outfile}")
    return o




def _setup_model(readers):
    """
    Create and configure an OceanDrift model.
    
    Parameters
    ----------
    readers : reader or list of readers
        Ocean current reader(s), optionally including wind reader
    wind_drift_factor : float or None
        If not None, enables wind drift with this factor (e.g. 0.03 = 3%)
        If None, reads from config.WIND_DRIFT_FACTOR if WIND_ENABLED
    """
    from opendrift.models.oceandrift import OceanDrift
    import config

    o = OceanDrift(loglevel=30)

    # Add readers (can be a single reader or a list)
    if isinstance(readers, list):
        for r in readers:
            o.add_reader(r)
    else:
        o.add_reader(readers)

    o.set_config("general:coastline_action", "previous")
    o.set_config("drift:horizontal_diffusivity", config.HORIZONTAL_DIFFUSIVITY)
    o.set_config("drift:vertical_mixing", False)

   
    return o
def run_continuous_2(readers, label="neutral", outfile=None,
                   wind_drift_factor=None):
    """
    Continuous-release simulation with wind drift.
    Accepts single reader or list of readers.
    Includes max_age. Set loglevel=20 for progress updates.
    """
    from datetime import timedelta
    import config

    if wind_drift_factor is None:
        wind_drift_factor = config.WIND_DRIFT_FACTOR

    # Use loglevel=20 (INFO) to see progress every 100 steps
    o = OceanDrift(loglevel=20)

    # Add readers
    if isinstance(readers, list):
        for r in readers:
            o.add_reader(r)
    else:
        o.add_reader(readers)

    o.set_config("general:coastline_action", "previous")
    o.set_config("drift:horizontal_diffusivity", config.HORIZONTAL_DIFFUSIVITY)
    o.set_config("drift:vertical_mixing", False)

    # Key fix: deactivate particles after lifetime
    lt = config.PARTICLE_LIFETIME_DAYS
    o.set_config("drift:max_age_seconds", lt * 86400)

    n_days = (config.RELEASE_END - config.RELEASE_START).days
    release_times = [config.RELEASE_START + timedelta(days=d) for d in range(n_days)]

    print(f"  Release: {n_days} days × {config.PARTICLES_PER_DAY}/day = "
          f"{n_days * config.PARTICLES_PER_DAY} particles")
    print(f"  Lifetime: {lt} days | wind_drift_factor: {wind_drift_factor}")
    print(f"  Max alive at once: ~{config.PARTICLES_PER_DAY * lt}")

    for t in release_times:
        o.seed_elements(
            lon=config.SISIMIUT_LON,
            lat=config.SISIMIUT_LAT,
            time=t,
            radius=config.RELEASE_RADIUS_M,
            number=config.PARTICLES_PER_DAY,
            terminal_velocity=0.0,
            z=0,
            wind_drift_factor=wind_drift_factor,
        )

    if outfile is None:
        outfile = config.OUT_DIR / f"opendrift_tidal_{label}.nc"

    o.run(
        end_time=config.SIMULATION_END,
        time_step=config.TIME_STEP,
        time_step_output=config.TIME_STEP_OUTPUT,
        outfile=str(outfile),
    )

    print(f"  {label}: saved to {outfile}")
    return o



def run_annual_particles(readers, n_particles=20, outfile=None,
                         wind_drift_factor=None):
    """
    Release a batch of particles once, let them drift for a full year.
    Accepts single reader or list of readers.
    """
    import config

    o = _setup_model(readers, wind_drift_factor=wind_drift_factor)

    o.seed_elements(
        lon=config.SISIMIUT_LON,
        lat=config.SISIMIUT_LAT,
        time=config.RELEASE_START,
        radius=300,
        number=n_particles,
        terminal_velocity=0.0,
        z=0,
    )

    if outfile is None:
        outfile = config.OUT_DIR / "opendrift_tidal_annual_particles.nc"

    o.run(
        end_time=config.SIMULATION_END,
        time_step=config.TIME_STEP,
        time_step_output=3600,
        outfile=str(outfile),
    )
    print(f"  Annual particles: {n_particles}, saved to {outfile}")
    return o




def run_continuous_season(readers, season_name, release_start, release_end,
                          wind_drift_factor=None, outfile=None):
    """
    Run a single season of continuous-release simulation with wind.
    release_start / release_end define both seeding and simulation window.
    """
    import config

    if wind_drift_factor is None:
        wind_drift_factor = config.WIND_DRIFT_FACTOR

    o = OceanDrift(loglevel=20)

    if isinstance(readers, list):
        for r in readers:
            o.add_reader(r)
    else:
        o.add_reader(readers)

    o.set_config("general:coastline_action", "previous")
    o.set_config("drift:horizontal_diffusivity", config.HORIZONTAL_DIFFUSIVITY)
    o.set_config("drift:vertical_mixing", False)
    o.set_config("drift:max_age_seconds", config.PARTICLE_LIFETIME_DAYS * 86400)

    n_days = (release_end - release_start).days

    print(f"\n  === {season_name.upper()} ===")
    print(f"  Period: {release_start.date()} → {release_end.date()} ({n_days} days)")
    print(f"  Particles: {n_days} × {config.PARTICLES_PER_DAY} = {n_days * config.PARTICLES_PER_DAY}")
    print(f"  Max alive: ~{config.PARTICLES_PER_DAY * config.PARTICLE_LIFETIME_DAYS}")
    print(f"  Wind drift factor: {wind_drift_factor}")

    for d in range(n_days):
        t = release_start + timedelta(days=d)
        o.seed_elements(
            lon=config.SISIMIUT_LON,
            lat=config.SISIMIUT_LAT,
            time=t,
            radius=config.RELEASE_RADIUS_M,
            number=config.PARTICLES_PER_DAY,
            terminal_velocity=0.0,
            z=0,
            wind_drift_factor=wind_drift_factor,
        )

    if outfile is None:
        outfile = config.OUT_DIR / f"opendrift_wind_{season_name}.nc"

    # Simulation runs until release_end + max_age buffer
    sim_end = release_end + timedelta(days=config.PARTICLE_LIFETIME_DAYS)
    # But don't exceed data availability
    sim_end = min(sim_end, config.DATA_END)

    print(f"  Simulation end (with buffer): {sim_end.date()}")

    o.run(
        end_time=sim_end,
        time_step=config.TIME_STEP,
        time_step_output=config.TIME_STEP_OUTPUT,
        outfile=str(outfile),
    )

    print(f"  ✓ {season_name}: saved to {outfile}")
    return o



# ...existing code...

from opendrift.models.oceandrift import OceanDrift
from opendrift.readers import reader_netCDF_CF_generic

# Add PlastDrift import
try:
    from opendrift.models.plastdrift import PlastDrift
except ImportError:
    print("WARNING: PlastDrift not available, install opendrift with plastic support")

# ...existing code...


def run_plastdrift_season(readers, season_name, release_start, release_end,
                          coastline_action="previous",
                          wind_drift_factor=0.03,
                          outfile=None):
    """
    Run a PlastDrift simulation for one season.

    Parameters
    ----------
    readers : reader or list of readers (ocean + wind)
    season_name : str  — label for logging
    release_start, release_end : datetime
    coastline_action : "previous" or "stranding"
    wind_drift_factor : float (default 0.03)
    outfile : Path or None
    """
    import config

    o = PlastDrift(loglevel=20)

    if isinstance(readers, list):
        for r in readers:
            o.add_reader(r)
    else:
        o.add_reader(readers)

    # Coastline behaviour
    o.set_config("general:coastline_action", coastline_action)

    # Diffusion
    o.set_config("drift:horizontal_diffusivity", config.HORIZONTAL_DIFFUSIVITY)
    o.set_config("drift:vertical_mixing", False)

    # Particle lifetime
    o.set_config("drift:max_age_seconds", config.PARTICLE_LIFETIME_DAYS * 86400)

    n_days = (release_end - release_start).days

    print(f"\n  === PLASTDRIFT · {season_name.upper()} · coastline={coastline_action} ===")
    print(f"  Period: {release_start.date()} → {release_end.date()} ({n_days} days)")
    print(f"  Particles: {n_days} × {config.PARTICLES_PER_DAY} = {n_days * config.PARTICLES_PER_DAY}")
    print(f"  Max alive: ~{config.PARTICLES_PER_DAY * config.PARTICLE_LIFETIME_DAYS}")

    for d in range(n_days):
        t = release_start + timedelta(days=d)
        o.seed_elements(
            lon=config.SISIMIUT_LON,
            lat=config.SISIMIUT_LAT,
            time=t,
            radius=config.RELEASE_RADIUS_M,
            number=config.PARTICLES_PER_DAY,
            z=0,
            wind_drift_factor=wind_drift_factor,
        )

    if outfile is None:
        tag = coastline_action.replace(" ", "_")
        outfile = config.OUT_DIR / f"plastdrift_{tag}_{season_name}.nc"

    # Simulation end = release_end + particle lifetime (capped by data)
    sim_end = min(release_end + timedelta(days=config.PARTICLE_LIFETIME_DAYS),
                  config.DATA_END)

    print(f"  Sim end (with buffer): {sim_end.date()}")

    o.run(
        end_time=sim_end,
        time_step=config.TIME_STEP,
        time_step_output=config.TIME_STEP_OUTPUT,
        outfile=str(outfile),
    )
    o.run(
        end_time=sim_end,
        time_step=config.TIME_STEP,
        time_step_output=config.TIME_STEP_OUTPUT,
        outfile=str(outfile),
    )

    # --- FIX: patch flag_meanings if missing ---
    import xarray as xr
    ds = xr.open_dataset(str(outfile))
    if "status" in ds and "flag_meanings" not in ds["status"].attrs:
        ds["status"].attrs["flag_meanings"] = " ".join(
            [s for s in o.status_categories.keys()]
        )
        ds["status"].attrs["flag_values"] = list(range(len(o.status_categories)))
        ds.to_netcdf(str(outfile))
    ds.close()

    print(f"  ✓ Saved: {outfile}")
    return o


def plot_plastdrift(o, title="PlastDrift"):
    """Plot results using OpenDrift's built-in o.plot(), zoomed on Sisimiut ±2.5°."""
    import config
    bb = config.PLOT_BBOX

    # Trajectory plot
    o.plot(
        linecolor="z",
        buffer=0.0,
        corners=[bb["lon_min"], bb["lon_max"], bb["lat_min"], bb["lat_max"]],
        fast=True,
    )

    # Animation (optional — uncomment if desired)
    # o.animation(
    #     corners=[bb["lon_min"], bb["lon_max"], bb["lat_min"], bb["lat_max"]],
    #     fast=True,
    # )


from opendrift.models.plastdriftprob2 import PlastDriftProb2


def run_plastdrift_prob_season(readers, season_name, release_start, release_end,
                                beaching_halflife_s=None,
                                resuspension_halflife_s=None,
                                wind_drift_factor=0.03,
                                outfile=None):
    """
    Run probabilistic PlastDrift for one season.

    Parameters
    ----------
    beaching_halflife_s : float
        T_b in seconds. Default from config.BEACHING_HALFLIFE_S.
    resuspension_halflife_s : float
        T_r in seconds. Default from config.RESUSPENSION_HALFLIFE_S.
    """
    import config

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
    o.set_config("drift:max_age_seconds", config.PARTICLE_LIFETIME_DAYS * 86400)

    n_days = (release_end - release_start).days

    # Compute probabilities for display
    dt_s = abs(config.TIME_STEP.total_seconds()) if hasattr(config.TIME_STEP, 'total_seconds') else abs(config.TIME_STEP)
    p_b = 1 - np.exp(-np.log(2) / beaching_halflife_s * dt_s)
    p_r = 1 - np.exp(-np.log(2) / resuspension_halflife_s * dt_s)

    print(f"\n  === PLASTDRIFT PROBABILISTIC · {season_name.upper()} ===")
    print(f"  T_beach  = {beaching_halflife_s/3600:.1f} h  → p_beach/step  = {p_b:.4f}")
    print(f"  T_resus  = {resuspension_halflife_s/86400:.1f} d → p_resus/step = {p_r:.6f}")
    print(f"  Period: {release_start.date()} → {release_end.date()} ({n_days} days)")
    print(f"  Particles: {n_days} × {config.PARTICLES_PER_DAY}")

    for d in range(n_days):
        t = release_start + timedelta(days=d)
        o.seed_elements(
            lon=config.SISIMIUT_LON,
            lat=config.SISIMIUT_LAT,
            time=t,
            radius=config.RELEASE_RADIUS_M,
            number=config.PARTICLES_PER_DAY//2,
            z=0,
            wind_drift_factor=wind_drift_factor,
        )
        o.seed_elements(
            lon=config.RELEASE2_LON,
            lat=config.RELEASE2_LAT,
            time=t,
            radius=config.RELEASE_RADIUS_M,
            number=config.PARTICLES_PER_DAY//2,
            z=0,
            wind_drift_factor=wind_drift_factor,
        )

    if outfile is None:
        outfile = config.OUT_DIR / f"plastdrift_prob_{season_name}.nc"

    sim_end = min(release_end + timedelta(days=config.PARTICLE_LIFETIME_DAYS),
                  config.DATA_END)

    o.run(
        end_time=sim_end,
        time_step=config.TIME_STEP,
        time_step_output=config.TIME_STEP_OUTPUT,
        outfile=str(outfile),
    )

    # Summary
    n_beached  = np.sum(o.elements.particle_state == 1)
    n_floating = np.sum(o.elements.particle_state == 0)
    print(f"  ✓ Done. Floating: {n_floating}, Beached: {n_beached}")
    print(f"  Saved: {outfile}")
    return o



# ...existing code...

def run_plastdrift_prob_annual_release(readers, 
                                       release_time,
                                       n_particles=500,
                                       beaching_halflife_s=None,
                                       resuspension_halflife_s=None,
                                       wind_drift_factor=0.03,
                                       outfile=None):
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
    """
    import config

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

    o.set_config('sedimentation:sedimentation_halflife_seconds',
             config.SEDIMENTATION_HALFLIFE_DAYS * 86400)
    o.set_config('sedimentation:sedimentation_halflife_std_seconds',
                config.SEDIMENTATION_HALFLIFE_STD_DAYS * 86400)
    o.set_config('beaching:permanent_beaching_seconds',
                config.PERMANENT_BEACHING_DAYS * 86400)
    o.set_config('simulation:deactivation_fraction',
                config.DEACTIVATION_STOP_FRACTION)

    # ── FIX: add auto landmask so particles don't get NaN land_binary_mask ──
    o.set_config("general:use_auto_landmask", True)

    # Safety net: deactivate particles after 1 year so out-of-domain runaways
    # don't accumulate indefinitely at the fallback seafloor depth
    o.set_config("drift:max_age_seconds", 365 * 86400)
    # Particles exiting the domain will be deactivated automatically

    n_per_site = int((n_particles // 4)*3)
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
    sim_end = config.DATA_END

    print(f"  Simulation: {release_time.date()} → {sim_end.date()}")
    print(f"  Duration: {(sim_end - release_time).days} days")
    KEEP = ["status", "lon", "lat", "z", "terminal_velocity", "particle_state"]
    print(KEEP)
    o.run(
        end_time=sim_end,
        time_step=config.TIME_STEP,
        time_step_output=config.TIME_STEP_OUTPUT,
        export_variables=KEEP,
        outfile=str(outfile),
        # export_variables=['lon', 'lat', 'z', 'status', 'beached', 'sedimented'],
    )

    # Summary
    n_beached   = np.sum(o.elements.particle_state == 1)
    n_floating  = np.sum(o.elements.particle_state == 0)
    n_sedimented = np.sum(o.elements.particle_state == 2)
    n_active = len(o.elements)
    n_deactivated = n_particles - n_active
    print(f"\n  ✓ Done.")
    print(f"    Active:      {n_active} (floating: {n_floating}, beached: {n_beached}, sedimented: {n_sedimented})")
    print(f"    Deactivated: {n_deactivated} (exited domain or other)")
    print(f"    Saved: {outfile}")
    return o

# ...existing code...