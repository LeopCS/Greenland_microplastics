"""
Visualisation helpers: heatmaps and seasonal plots.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import cartopy.crs as ccrs
import cartopy.feature as cfeature

from config import (
    OUT_DIR, BBOX,
    SISIMIUT_LON, SISIMIUT_LAT,
    GRID_RES, TIME_STEP_OUTPUT,
    SEASON_MONTHS,RELEASE_LON, RELEASE_LAT,PLOT_BBOX, PLOT_BBOX_ZOOM,
)

# Precompute bins from config
LON_BINS = np.arange(BBOX["lon_min"], BBOX["lon_max"] + GRID_RES, GRID_RES)
LAT_BINS = np.arange(BBOX["lat_min"], BBOX["lat_max"] + GRID_RES, GRID_RES)
OUTPUT_DT_HOURS = TIME_STEP_OUTPUT / 3600


# ── Data loading ──

def load_positions(nc_path: Path, season: str | None = None):
    """Load active particle lon/lat from an OpenDrift NetCDF.

    Parameters
    ----------
    nc_path : Path to OpenDrift output.
    season : optional season name (key in SEASON_MONTHS).

    Returns
    -------
    (lons, lats) as 1-D arrays of active positions.
    """
    ds = xr.open_dataset(nc_path)
    lons = ds["lon"].values
    lats = ds["lat"].values
    status = ds["status"].values

    if season is not None:
        times = pd.to_datetime(ds["time"].values)
        months = SEASON_MONTHS[season]
        t_mask = np.array([t.month in months for t in times])
        lons = lons[:, t_mask]
        lats = lats[:, t_mask]
        status = status[:, t_mask]

    ds.close()
    mask = (status == 0) & np.isfinite(lons) & np.isfinite(lats)
    return lons[mask].flatten(), lats[mask].flatten()
def load_positions2(nc_path: Path, season: str | None = None, state_filter=None):
    """Load active particle lon/lat from an OpenDrift NetCDF.

    state_filter: None=all active, 0=floating only, 1=beached only, 2=sedimented only.
    Uses 'particle_state' variable (0=floating, 1=beached, 2=sedimented).
    """
    ds = xr.open_dataset(nc_path)
    lons = ds["lon"].values
    lats = ds["lat"].values
    status = ds["status"].values
    particle_state = ds["particle_state"].values if "particle_state" in ds else None

    if season is not None:
        times = pd.to_datetime(ds["time"].values)
        months = SEASON_MONTHS[season]
        t_mask = np.array([t.month in months for t in times])
        lons = lons[:, t_mask]
        lats = lats[:, t_mask]
        status = status[:, t_mask]
        if particle_state is not None:
            particle_state = particle_state[:, t_mask]

    ds.close()
    mask = (status == 0) & np.isfinite(lons) & np.isfinite(lats)

    if state_filter is not None and particle_state is not None:
        mask = mask & (particle_state == state_filter)

    return lons[mask].flatten(), lats[mask].flatten()

# ── Single heatmap on an axis ──

def heatmap(ax, lons, lats, title: str = "",
            lon_bins=None, lat_bins=None, cmap="hot_r"):
    """Draw a particle-density heatmap on a Cartopy GeoAxes.

    Returns the pcolormesh artist (for colorbar).
    """
    if lon_bins is None:
        lon_bins = LON_BINS
    if lat_bins is None:
        lat_bins = LAT_BINS

    H, xe, ye = np.histogram2d(lons, lats, bins=[lon_bins, lat_bins])
    H = H.T * OUTPUT_DT_HOURS          # particle-hours
    H = np.ma.masked_where(H == 0, H)

    ax.set_extent([BBOX["lon_min"], BBOX["lon_max"],
                   BBOX["lat_min"], BBOX["lat_max"]])
    ax.add_feature(cfeature.LAND, facecolor="lightgray",
                   edgecolor="black", linewidth=0.5)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)

    im = ax.pcolormesh(xe, ye, H, cmap=cmap, norm=LogNorm(vmin=1),
                       transform=ccrs.PlateCarree())
    ax.plot(SISIMIUT_LON, SISIMIUT_LAT, "c*", markersize=12,
            transform=ccrs.PlateCarree(), zorder=5)
    ax.set_title(title, fontsize=13)
    return im


# ── Full-year heatmap ──

def plot_full_year(nc_path: Path, save: bool = True):
    """Single-panel full-year accumulation heatmap."""
    lons, lats = load_positions(nc_path)
    n = len(lons)

    proj = ccrs.PlateCarree()
    fig, ax = plt.subplots(figsize=(10, 8), subplot_kw={"projection": proj})
    im = heatmap(ax, lons, lats, title=f"Full year ({n:,} positions)")
    fig.colorbar(im, ax=ax, shrink=0.7,
                 label="Particle-hours per cell (log)")
    fig.suptitle("Tidal dispersion -- neutral particles, continuous release",
                 fontsize=14)

    if save:
        out = OUT_DIR / "heatmap_tidal_full_year.png"
        fig.savefig(str(out), dpi=200, bbox_inches="tight")
        print(f"  Saved: {out}")
    plt.show()


# ── Seasonal comparison ──

def plot_seasons(nc_path: Path, save: bool = True):
    """Four-panel (2×2) seasonal comparison heatmap with shared color scale."""
    proj = ccrs.PlateCarree()
    fig, axes = plt.subplots(4, 1, figsize=(18, 40),
                             subplot_kw={"projection": proj},
                             constrained_layout=True)

    # --- First pass: compute histograms & find global vmax ---
    season_data = {}
    for season in SEASON_MONTHS:
        lons, lats = load_positions(nc_path, season=season)
        H, xe, ye = np.histogram2d(lons, lats, bins=[LON_BINS, LAT_BINS])
        H = H.T * OUTPUT_DT_HOURS
        season_data[season] = (H, xe, ye, len(lons))

    global_vmax = max(H.max() for H, _, _, _ in season_data.values())

    # --- Second pass: plot with consistent scale ---
    im = None
    for ax, (season, (H, xe, ye, n_pts)) in zip(axes.flat, season_data.items()):
        H_plot = np.ma.masked_where(H == 0, H)

        ax.set_extent([BBOX["lon_min"], BBOX["lon_max"],
                       BBOX["lat_min"], BBOX["lat_max"]])
        ax.add_feature(cfeature.LAND, facecolor="#d9d9d9",
                       edgecolor="black", linewidth=0.5)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
        gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)
        gl.top_labels = False
        gl.right_labels = False

        im = ax.pcolormesh(xe, ye, H_plot, cmap="hot_r",
                           norm=LogNorm(vmin=1, vmax=global_vmax),
                           transform=ccrs.PlateCarree())
        ax.plot(SISIMIUT_LON, SISIMIUT_LAT, "c*", markersize=14,
                transform=ccrs.PlateCarree(), zorder=5)
        ax.set_title(f"{season.capitalize()}  ({n_pts:,} positions)", fontsize=13)

    fig.suptitle("Seasonal dispersion — neutral particles (tidal forcing)",
                 fontsize=16)
    fig.colorbar(im, ax=axes, shrink=0.5, aspect=30, pad=0.03,
                 label="Particle-hours per cell (log scale)")

    if save:
        out = OUT_DIR / "heatmap_tidal_seasonal.png"
        fig.savefig(str(out), dpi=200, bbox_inches="tight")
        print(f"  Saved: {out}")
    plt.show()


# ── Monthly spread (dispersion metric) ──

def plot_monthly_spread(nc_path: Path, save: bool = True):
    """Plot monthly std-dev of lon & lat as a proxy for dispersion distance."""
    ds = xr.open_dataset(nc_path)
    lons = ds["lon"].values      # (trajectory, time)
    lats = ds["lat"].values
    status = ds["status"].values
    times = pd.to_datetime(ds["time"].values)
    ds.close()

    months_list, std_lon, std_lat = [], [], []
    for m in range(1, 13):
        t_mask = np.array([t.month == m for t in times])
        if not t_mask.any():
            continue
        lo = lons[:, t_mask]
        la = lats[:, t_mask]
        st = status[:, t_mask]
        active = (st == 0) & np.isfinite(lo) & np.isfinite(la)
        if active.sum() == 0:
            continue
        months_list.append(m)
        std_lon.append(np.std(lo[active]))
        std_lat.append(np.std(la[active]))

    month_labels = [pd.Timestamp(2024, m, 1).strftime("%b") for m in months_list]

    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax2 = ax1.twinx()

    ax1.plot(month_labels, std_lon, "o-", color="tab:blue", label="σ(lon)")
    ax2.plot(month_labels, std_lat, "s-", color="tab:red", label="σ(lat)")

    ax1.set_xlabel("Month")
    ax1.set_ylabel("Std-dev longitude (°)", color="tab:blue")
    ax2.set_ylabel("Std-dev latitude (°)", color="tab:red")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:red")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    fig.suptitle("Monthly particle spread — neutral, tidal forcing", fontsize=14)
    plt.tight_layout()

    if save:
        out = OUT_DIR / "monthly_spread_tidal.png"
        fig.savefig(str(out), dpi=200, bbox_inches="tight")
        print(f"  Saved: {out}")
    plt.show()


# ...existing code...

from config import (
    OUT_DIR, BBOX, BBOX_LARGE,
    SISIMIUT_LON, SISIMIUT_LAT,
    GRID_RES, TIME_STEP_OUTPUT,
    SEASON_MONTHS,
)

# ...existing code...


def plot_annual_trajectories(nc_path: Path, bbox=None, save: bool = True):
    """Plot individual trajectories of long-lived particles over the full year."""
    if bbox is None:
        bbox = BBOX_LARGE

    ds = xr.open_dataset(nc_path)
    lons = ds["lon"].values
    lats = ds["lat"].values
    status = ds["status"].values
    times = pd.to_datetime(ds["time"].values)
    n_traj = lons.shape[0]
    ds.close()

    proj = ccrs.PlateCarree()
    fig, ax = plt.subplots(figsize=(16, 12), subplot_kw={"projection": proj})

    ax.set_extent([bbox["lon_min"], bbox["lon_max"],
                   bbox["lat_min"], bbox["lat_max"]])
    ax.add_feature(cfeature.LAND, facecolor="#d9d9d9", edgecolor="black", linewidth=0.5)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)
    gl.top_labels = False
    gl.right_labels = False
    gl.xlabel_style = {"size": 12}
    gl.ylabel_style = {"size": 12}

    cmap = plt.cm.get_cmap("tab20", n_traj)
    for i in range(n_traj):
        mask = (status[i] == 0) & np.isfinite(lons[i]) & np.isfinite(lats[i])
        lo, la = lons[i, mask], lats[i, mask]
        if len(lo) < 2:
            continue
        ax.plot(lo, la, color=cmap(i), linewidth=0.8, alpha=0.7,
                transform=ccrs.PlateCarree())
        ax.plot(lo[0], la[0], "o", color=cmap(i), markersize=5,
                transform=ccrs.PlateCarree(), zorder=4)
        ax.plot(lo[-1], la[-1], "s", color=cmap(i), markersize=5,
                transform=ccrs.PlateCarree(), zorder=4)

    ax.plot(SISIMIUT_LON, SISIMIUT_LAT, "c*", markersize=18,
            transform=ccrs.PlateCarree(), zorder=5, label="Release point")

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="o", color="gray", linestyle="None",
               markersize=6, label="Start"),
        Line2D([0], [0], marker="s", color="gray", linestyle="None",
               markersize=6, label="End"),
        Line2D([0], [0], marker="*", color="cyan", linestyle="None",
               markersize=12, label="Sisimiut"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=12)

    duration_days = (times[-1] - times[0]).days
    ax.set_title(f"Annual particle trajectories — {n_traj} particles, "
                 f"{duration_days} days\nNeutral, tidal forcing (TOPAZ6 15-min)",
                 fontsize=16, fontweight="bold")

    if save:
        out = OUT_DIR / "trajectories_annual_particles.png"
        fig.savefig(str(out), dpi=200, bbox_inches="tight")
        print(f"  Saved: {out}")
    plt.show()


def plot_annual_heatmap(nc_path: Path, bbox=None, save: bool = True):
    """Accumulation heatmap for the annual particles."""
    if bbox is None:
        bbox = BBOX_LARGE

    lon_bins = np.arange(bbox["lon_min"], bbox["lon_max"] + GRID_RES, GRID_RES)
    lat_bins = np.arange(bbox["lat_min"], bbox["lat_max"] + GRID_RES, GRID_RES)

    lons, lats = load_positions(nc_path)
    print(f"  Annual particles: {len(lons)} active positions")

    proj = ccrs.PlateCarree()
    fig, ax = plt.subplots(figsize=(16, 12), subplot_kw={"projection": proj})

    im = heatmap(ax, lons, lats,
                 title="Annual particle accumulation — neutral (tidal forcing)",
                 lon_bins=lon_bins, lat_bins=lat_bins,
                 bbox=bbox)

    fig.colorbar(im, ax=ax, shrink=0.7, aspect=30,
                 label="Particle-hours per cell (log scale)")

    if save:
        out = OUT_DIR / "heatmap_annual_particles.png"
        fig.savefig(str(out), dpi=200, bbox_inches="tight")
        print(f"  Saved: {out}")
    plt.show()


# ...existing code...
# ...existing code...

def heatmap(ax, lons, lats, title: str = "",
            lon_bins=None, lat_bins=None, bbox=None, cmap="hot_r"):
    """Draw a particle-density heatmap on a Cartopy GeoAxes."""
    if lon_bins is None:
        lon_bins = LON_BINS
    if lat_bins is None:
        lat_bins = LAT_BINS
    if bbox is None:
        bbox = BBOX

    H, xe, ye = np.histogram2d(lons, lats, bins=[lon_bins, lat_bins])
    H = H.T * OUTPUT_DT_HOURS
    H = np.ma.masked_where(H == 0, H)

    ax.set_extent([bbox["lon_min"], bbox["lon_max"],
                   bbox["lat_min"], bbox["lat_max"]])
    ax.add_feature(cfeature.LAND, facecolor="lightgray",
                   edgecolor="black", linewidth=0.5)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)

    im = ax.pcolormesh(xe, ye, H, cmap=cmap, norm=LogNorm(vmin=1),
                       transform=ccrs.PlateCarree())
    ax.plot(SISIMIUT_LON, SISIMIUT_LAT, "c*", markersize=12,
            transform=ccrs.PlateCarree(), zorder=5)
    ax.set_title(title, fontsize=13)
    return im

# ...existing code...

def plot_heatmap_smooth(nc_path, title=None, bbox=None, grid_res=0.005,
                        sigma=2.0, cmap="hot_r", outfile=None):
    """
    Smooth particle-hours heatmap with Gaussian interpolation.
    Uses roaring_landmask (same as OpenDrift) for precise land masking & rendering.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from scipy.ndimage import gaussian_filter
    import roaring_landmask
    import config
    import xarray as xr

    if bbox is None:
        bbox = config.PLOT_BBOX

    # Load positions
    lons, lats = load_positions(nc_path)

    # Build grid
    lon_bins = np.arange(bbox["lon_min"], bbox["lon_max"] + grid_res, grid_res)
    lat_bins = np.arange(bbox["lat_min"], bbox["lat_max"] + grid_res, grid_res)
    ds = xr.open_dataset(nc_path)
    ds_vars = list(ds.data_vars)
    ds.close()
    # 2D histogram
    counts, _, _ = np.histogram2d(lons, lats, bins=[lon_bins, lat_bins])
    counts = counts.T  # shape (n_lat, n_lon)

    # Convert to hours
    import xarray as xr
    ds = xr.open_dataset(nc_path)
    if "time" in ds.dims and ds.sizes["time"] > 1:
        times = ds["time"].values
        dt_hours = (times[1] - times[0]) / np.timedelta64(1, "h")
    else:
        dt_hours = config.TIME_STEP_OUTPUT.total_seconds() / 3600.0
    ds.close()

    hours = counts * float(dt_hours)

    # Gaussian smoothing
    hours_smooth = gaussian_filter(hours, sigma=sigma)

    # Grid cell centres
    lon_c = 0.5 * (lon_bins[:-1] + lon_bins[1:])
    lat_c = 0.5 * (lat_bins[:-1] + lat_bins[1:])

    # ── Roaring landmask: same resolution as OpenDrift ──
    rl = roaring_landmask.RoaringLandmask.new()
    LON_C, LAT_C = np.meshgrid(lon_c, lat_c)
    lon_flat = LON_C.ravel().astype(np.float64)
    lat_flat = LAT_C.ravel().astype(np.float64)
    land_flat = rl.contains_many(lon_flat, lat_flat)
    land_mask = np.array(land_flat).reshape(LON_C.shape)

    # Mask heatmap on land
    hours_smooth[land_mask] = np.nan
    hours_smooth[hours_smooth < 1e-6] = np.nan

    # ── Create a land array to render as gray cells ──
    land_display = np.where(land_mask, 1.0, np.nan)

    # Plot
    proj = ccrs.PlateCarree()
    fig, ax = plt.subplots(figsize=(12, 10), subplot_kw={"projection": proj})
    ax.set_extent([bbox["lon_min"], bbox["lon_max"],
                   bbox["lat_min"], bbox["lat_max"]])

    # 1) Draw roaring_landmask land as gray cells (zorder=0, behind heatmap)
    from matplotlib.colors import ListedColormap
    land_cmap = ListedColormap(["lightgray"])
    ax.pcolormesh(
        lon_c, lat_c, land_display,
        cmap=land_cmap, vmin=0.5, vmax=1.5,
        transform=proj, shading="nearest",
        zorder=0,
    )

    # 2) Ocean background (for cells with no data)
    ax.set_facecolor("#d6eaf8")  # light blue for empty ocean

    # 3) Heatmap
    valid = np.isfinite(hours_smooth) & (hours_smooth > 0)
    if not np.any(valid):
        print("⚠️  No valid data to plot.")
        return fig, ax

    
    vmax = np.nanmax(hours_smooth)
    vmin_percentile=20
    # ← raise the percentile (5→25) to cut off the very low tail and
    #   stretch the colour scale over the interesting range
    vmin = max(float(dt_hours) * 0.1,
               np.nanpercentile(hours_smooth[valid], vmin_percentile))
    power_norm = None
    # ← optional: replace LogNorm with PowerNorm for gentler compression
    if power_norm is not None:
        norm = mcolors.PowerNorm(gamma=power_norm, vmin=vmin, vmax=vmax)
    else:
        norm = mcolors.LogNorm(vmin=vmin, vmax=vmax)

    im = ax.pcolormesh(
        lon_c, lat_c, hours_smooth,
        cmap=cmap,
        norm=norm,          # ← use the chosen norm
        transform=proj,
        shading="nearest",
        zorder=1,
    )
    

    gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5, zorder=3)
    gl.top_labels = False
    gl.right_labels = False

    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Particle presence in the grid (hours, log scale)", fontsize=11)
    if "particle_state" in ds_vars or ("beached" in ds_vars and "sedimented" in ds_vars):
        states = _extract_final_states(nc_path)
        final_lon = states["lon"]
        final_lat = states["lat"]
        ps = states["particle_state"]   # 0=floating, 1=beached, 2=sedimented

        is_floating = (ps == 0)
        is_beached  = (ps == 1)
        is_sediment = (ps == 2)
        n_f = is_floating.sum()
        n_b = is_beached.sum()
        n_s = is_sediment.sum()
        n_t = len(final_lon)

        if is_floating.any():
            ax.scatter(final_lon[is_floating], final_lat[is_floating],
                       s=12, c="#1976d2", alpha=0.5, edgecolors="none",
                       label=f"Floating ({n_f})",
                       transform=proj, zorder=3)
        if is_beached.any():
            ax.scatter(final_lon[is_beached], final_lat[is_beached],
                       s=18, c="#d32f2f", alpha=0.8, edgecolors="k", linewidths=0.3,
                       label=f"Beached ({n_b})",
                       transform=proj, zorder=4)
        if is_sediment.any():
            ax.scatter(final_lon[is_sediment], final_lat[is_sediment],
                       s=22, c="#6d4c41", alpha=0.9, marker="v",
                       label=f"Sedimented ({n_s})",
                       transform=proj, zorder=4)

        ax.legend(loc="upper right", fontsize=10, framealpha=0.9)
        print(f"  Floating: {n_f}/{n_t} ({100*n_f/n_t:.1f}%)")
        print(f"  Beached:  {n_b}/{n_t} ({100*n_b/n_t:.1f}%)")
        print(f"  Sediment: {n_s}/{n_t} ({100*n_s/n_t:.1f}%)")

    if title:
        ax.set_title(title, fontsize=14)

    plt.tight_layout()

    if outfile:
        fig.savefig(str(outfile), dpi=200, bbox_inches="tight")
        print(f"Saved: {outfile}")

    return fig, ax




# ...existing code...

def _extract_final_states(nc_path):
    """Extract final position and fate of each particle.

    Returns particle_state: 0=floating, 1=beached, 2=sedimented.
    Supports both new files (particle_state) and old files (beached + sedimented).

    OpenDrift NC shape is always (trajectory, obs) = (n_particles, nt).
    We use that convention directly — no transposition needed.
    """
    import xarray as xr
    import numpy as np

    ds = xr.open_dataset(nc_path)
    # OpenDrift always writes (trajectory, obs) i.e. (n_particles, nt)
    lon_all = ds["lon"].values.astype(float)   # (n_particles, nt)
    lat_all = ds["lat"].values.astype(float)

    if "particle_state" in ds:
        ps_all     = ds["particle_state"].values   # (n_particles, nt)
        legacy     = False
        beached_raw = sedimented_raw = None
    elif "beached" in ds and "sedimented" in ds:
        ps_all         = None
        beached_raw    = ds["beached"].values
        sedimented_raw = ds["sedimented"].values
        legacy         = True
    else:
        ps_all = beached_raw = sedimented_raw = None
        legacy = False
    ds.close()

    n_particles = lon_all.shape[0]
    final_lon = np.full(n_particles, np.nan)
    final_lat = np.full(n_particles, np.nan)
    final_ps  = np.zeros(n_particles, dtype=int)

    for i in range(n_particles):
        v = np.isfinite(lon_all[i])          # time series for particle i
        if not v.any():
            continue
        last = np.where(v)[0][-1]
        final_lon[i] = lon_all[i, last]
        final_lat[i] = lat_all[i, last]
        if not legacy and ps_all is not None:
            final_ps[i] = int(ps_all[i, last])
        elif legacy:
            s = sedimented_raw[i, last]
            b = beached_raw[i, last]
            if np.isfinite(s) and int(s) == 1:
                final_ps[i] = 2
            elif np.isfinite(b) and int(b) == 1:
                final_ps[i] = 1
            else:
                final_ps[i] = 0

    mask = np.isfinite(final_lon)
    return {
        "lon":            final_lon[mask],
        "lat":            final_lat[mask],
        "particle_state": final_ps[mask],
    }


# ...existing code...

def plot_fate_map(
    nc_path,
    title   = "Particle final fates",
    bbox    = None,
    outfile = None,
):
    """
    Map showing the final position of every particle, coloured by fate.
    Uses the same roaring_landmask background as plot_heatmap_smooth.
        ● blue   — still floating at end of simulation
        ● red    — beached on coastline
        ▼ brown  — sedimented on seabed
    """
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    from matplotlib.colors import ListedColormap
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import roaring_landmask

    if bbox is None:
        bbox = PLOT_BBOX

    # ------------------------------------------------------------------
    # 1. Extract final states
    # ------------------------------------------------------------------
    states = _extract_final_states(nc_path)
    lon_f, lat_f = states["lon"], states["lat"]
    ps   = states["particle_state"]   # 0=floating, 1=beached, 2=sedimented
    n_t  = len(lon_f)

    if n_t == 0:
        print("[plot_fate_map] No valid particles found.")
        return

    is_floating = (ps == 0)
    is_beached  = (ps == 1)
    is_sediment = (ps == 2)

    n_f = is_floating.sum()
    n_b = is_beached.sum()
    n_s = is_sediment.sum()

    # ------------------------------------------------------------------
    # 2. Build roaring landmask background (same as plot_heatmap_smooth)
    # ------------------------------------------------------------------
    grid_res = 0.005
    lon_bins = np.arange(bbox["lon_min"], bbox["lon_max"] + grid_res, grid_res)
    lat_bins = np.arange(bbox["lat_min"], bbox["lat_max"] + grid_res, grid_res)
    lon_c = 0.5 * (lon_bins[:-1] + lon_bins[1:])
    lat_c = 0.5 * (lat_bins[:-1] + lat_bins[1:])

    rl = roaring_landmask.RoaringLandmask.new()
    LON_C, LAT_C = np.meshgrid(lon_c, lat_c)
    land_flat = rl.contains_many(LON_C.ravel().astype(np.float64),
                                 LAT_C.ravel().astype(np.float64))
    land_mask    = np.array(land_flat).reshape(LON_C.shape)
    land_display = np.where(land_mask, 1.0, np.nan)

    # ------------------------------------------------------------------
    # 3. Figure
    # ------------------------------------------------------------------
    proj = ccrs.PlateCarree()
    fig, ax = plt.subplots(figsize=(12, 10), subplot_kw={"projection": proj})
    ax.set_extent([bbox["lon_min"], bbox["lon_max"],
                   bbox["lat_min"], bbox["lat_max"]])

    # Ocean background
    ax.set_facecolor("#d6eaf8")

    # Land from roaring_landmask
    ax.pcolormesh(lon_c, lat_c, land_display,
                  cmap=ListedColormap(["lightgray"]),
                  vmin=0.5, vmax=1.5,
                  transform=proj, shading="nearest", zorder=0)

    # Coastline on top
    ax.add_feature(cfeature.COASTLINE, linewidth=0.7, zorder=2)

    gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5, zorder=3)
    gl.top_labels = gl.right_labels = False

    # ------------------------------------------------------------------
    # 4. Scatter per fate
    # ------------------------------------------------------------------
    COMMON = dict(transform=proj, edgecolors="k", linewidths=0.3, zorder=4)

    if is_floating.any():
        ax.scatter(lon_f[is_floating], lat_f[is_floating],
                   s=14, c="#1976d2", alpha=0.7, marker="o",
                   label=f"Floating — {n_f} ({100*n_f/n_t:.0f}%)", **COMMON)

    if is_beached.any():
        ax.scatter(lon_f[is_beached], lat_f[is_beached],
                   s=20, c="#d32f2f", alpha=0.9, marker="o",
                   label=f"Beached — {n_b} ({100*n_b/n_t:.0f}%)", **COMMON)

    if is_sediment.any():
        ax.scatter(lon_f[is_sediment], lat_f[is_sediment],
                   s=22, c="#6d4c41", alpha=0.9, marker="v",
                   label=f"Sedimented — {n_s} ({100*n_s/n_t:.0f}%)", **COMMON)

    # Release point
    ax.scatter([RELEASE_LON], [RELEASE_LAT],
               s=150, c="gold", marker="*", edgecolors="k", linewidths=0.8,
               label="Release point", transform=proj, zorder=5)

    # ------------------------------------------------------------------
    # 5. Pie chart inset
    # ------------------------------------------------------------------
    ax_inset = fig.add_axes([0.13, 0.13, 0.17, 0.17])
    wedge_data   = [x for x in [n_f, n_b, n_s] if x > 0]
    wedge_colors = [c for c, x in zip(["#1976d2", "#d32f2f", "#6d4c41"],
                                       [n_f, n_b, n_s]) if x > 0]
    wedge_labels = [l for l, x in zip(["Float", "Beach", "Sedim."],
                                       [n_f, n_b, n_s]) if x > 0]
    ax_inset.pie(wedge_data, colors=wedge_colors, labels=wedge_labels,
                 autopct="%1.0f%%", textprops={"fontsize": 7},
                 startangle=90, wedgeprops={"linewidth": 0.5, "edgecolor": "white"})
    ax_inset.set_title("Fates", fontsize=8, pad=3)

    # ------------------------------------------------------------------
    # 6. Legend & title
    # ------------------------------------------------------------------
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
    ax.set_title(title, fontsize=14, fontweight="bold", pad=10)

    plt.tight_layout()

    if outfile is not None:
        plt.savefig(outfile, dpi=200, bbox_inches="tight")
        print(f"Saved → {outfile}")

    plt.show()

    print(f"\n=== FINAL FATES  ({n_t} particles) ===")
    print(f"  🔵 Floating:    {n_f:4d}  ({100*n_f/n_t:.1f}%)")
    print(f"  🔴 Beached:     {n_b:4d}  ({100*n_b/n_t:.1f}%)")
    print(f"  🟫 Sedimented:  {n_s:4d}  ({100*n_s/n_t:.1f}%)")

# ...existing code...