"""
Downwelling diagnostics from horizontal current fields.

Computes surface convergence/divergence as a proxy for vertical velocity:
  div(u,v) = du/dx + dv/dy
  
  div < 0  →  convergence  →  downwelling  →  microplastic accumulation
  div > 0  →  divergence   →  upwelling
"""

import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from pathlib import Path

from config import (
    OUT_DIR, BBOX, BBOX_LARGE,
    SISIMIUT_LON, SISIMIUT_LAT,
    
)


def compute_divergence(ds: xr.Dataset) -> xr.DataArray:
    """
    Compute horizontal divergence: div = du/dx + dv/dy.
    
    Accounts for spherical geometry (latitude-dependent dx).
    Returns DataArray with same dims as u/v.
    """
    R = 6.371e6  # Earth radius (m)
    lat_rad = np.deg2rad(ds["lat"])
    
    # Grid spacings in meters
    dlon = float(ds["lon"].diff("lon").mean()) 
    dlat = float(ds["lat"].diff("lat").mean())
    dx = R * np.cos(lat_rad) * np.deg2rad(dlon)  # varies with latitude
    dy = R * np.deg2rad(dlat)                     # constant
    
    # Centred finite differences
    dudx = ds["u"].differentiate("lon") / (R * np.cos(lat_rad) * np.deg2rad(1.0))
    dvdy = ds["v"].differentiate("lat") / (R * np.deg2rad(1.0))
    
    div = dudx + dvdy
    div.name = "divergence"
    div.attrs = {
        "long_name": "Horizontal divergence",
        "units": "s-1",
        "note": "Negative = convergence = downwelling proxy",
    }
    return div


def compute_mean_divergence(nc_path: Path, season: str = None) -> xr.DataArray:
    """
    Compute time-mean divergence from a preprocessed current file.
    
    Parameters
    ----------
    nc_path : Path to hycom_subset.nc or hycom_subset_large.nc
    season : None (full year), or 'winter'/'spring'/'summer'/'autumn'
    """
    SEASON_MONTHS = {
        "winter": [12, 1, 2],
        "spring": [3, 4, 5],
        "summer": [6, 7, 8],
        "autumn": [9, 10, 11],
    }
    
    ds = xr.open_dataset(nc_path, chunks={"time": 96})
    
    if season is not None:
        months = SEASON_MONTHS[season]
        ds = ds.sel(time=ds.time.dt.month.isin(months))
    
    div = compute_divergence(ds)
    div_mean = div.mean(dim="time").compute()
    ds.close()
    return div_mean


def find_accumulation_zones(div_mean: xr.DataArray, 
                            threshold_percentile: float = 10):
    """
    Identify persistent downwelling zones (strongest convergence).
    
    Returns a boolean mask where divergence < threshold (most negative values).
    """
    threshold = np.nanpercentile(div_mean.values, threshold_percentile)
    mask = div_mean < threshold
    mask.name = "accumulation_zone"
    mask.attrs = {
        "long_name": f"Downwelling zones (div < {threshold:.2e} s-1)",
        "threshold_percentile": threshold_percentile,
    }
    print(f"  Threshold (p{threshold_percentile}): {threshold:.2e} s-1")
    print(f"  Accumulation cells: {int(mask.sum())}")
    return mask, threshold


# ── Plotting ──

def plot_divergence(div_mean: xr.DataArray, bbox=None, 
                    title: str = "Mean horizontal divergence",
                    save: bool = True):
    """Plot mean divergence field — red = downwelling, blue = upwelling."""
    if bbox is None:
        bbox = BBOX
    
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
    
    # Symmetric colour scale
    vmax = float(np.nanpercentile(np.abs(div_mean.values), 95))
    
    im = ax.pcolormesh(div_mean.lon, div_mean.lat, div_mean,
                       cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                       transform=ccrs.PlateCarree())
    
    ax.plot(SISIMIUT_LON, SISIMIUT_LAT, "k*", markersize=18,
            transform=ccrs.PlateCarree(), zorder=5)
    
    cb = fig.colorbar(im, ax=ax, shrink=0.7, aspect=30, pad=0.02)
    cb.set_label("Divergence (s⁻¹)\n← convergence (downwelling)    "
                 "divergence (upwelling) →", fontsize=12)
    
    ax.set_title(title, fontsize=16, fontweight="bold")
    
    if save:
        out = OUT_DIR / "divergence_mean.png"
        fig.savefig(str(out), dpi=200, bbox_inches="tight")
        print(f"  Saved: {out}")
    plt.show()


def plot_accumulation_zones(div_mean: xr.DataArray, bbox=None,
                            threshold_percentile: float = 10,
                            save: bool = True):
    """Overlay accumulation zones (strongest convergence) on the divergence map."""
    if bbox is None:
        bbox = BBOX
    
    mask, threshold = find_accumulation_zones(div_mean, threshold_percentile)
    
    proj = ccrs.PlateCarree()
    fig, ax = plt.subplots(figsize=(16, 12), subplot_kw={"projection": proj})
    
    ax.set_extent([bbox["lon_min"], bbox["lon_max"],
                   bbox["lat_min"], bbox["lat_max"]])
    ax.add_feature(cfeature.LAND, facecolor="#d9d9d9", edgecolor="black", linewidth=0.5)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)
    gl.top_labels = False
    gl.right_labels = False
    
    # Background: divergence field
    vmax = float(np.nanpercentile(np.abs(div_mean.values), 95))
    ax.pcolormesh(div_mean.lon, div_mean.lat, div_mean,
                  cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                  transform=ccrs.PlateCarree(), alpha=0.5)
    
    # Overlay: accumulation zones in solid red
    ax.contourf(div_mean.lon, div_mean.lat,
                mask.astype(float), levels=[0.5, 1.5],
                colors=["red"], alpha=0.4,
                transform=ccrs.PlateCarree())
    ax.contour(div_mean.lon, div_mean.lat,
               mask.astype(float), levels=[0.5],
               colors=["darkred"], linewidths=1.5,
               transform=ccrs.PlateCarree())
    
    ax.plot(SISIMIUT_LON, SISIMIUT_LAT, "k*", markersize=18,
            transform=ccrs.PlateCarree(), zorder=5)
    
    ax.set_title(f"Microplastic accumulation zones (downwelling)\n"
                 f"Bottom {threshold_percentile}% convergence "
                 f"(div < {threshold:.2e} s⁻¹)",
                 fontsize=15, fontweight="bold")
    
    if save:
        out = OUT_DIR / "accumulation_zones_downwelling.png"
        fig.savefig(str(out), dpi=200, bbox_inches="tight")
        print(f"  Saved: {out}")
    plt.show()


def plot_seasonal_divergence(nc_path: Path, bbox=None, save: bool = True):
    """Four-panel seasonal divergence maps."""
    if bbox is None:
        bbox = BBOX
    
    seasons = ["winter", "spring", "summer", "autumn"]
    
    proj = ccrs.PlateCarree()
    fig, axes = plt.subplots(4, 1, figsize=(18, 40),
                             subplot_kw={"projection": proj},
                             constrained_layout=True)
    
    # Compute all seasons first for consistent colour scale
    divs = {}
    for season in seasons:
        divs[season] = compute_mean_divergence(nc_path, season=season)
    
    vmax = max(float(np.nanpercentile(np.abs(d.values), 95)) for d in divs.values())
    
    for ax, season in zip(axes, seasons):
        d = divs[season]
        ax.set_extent([bbox["lon_min"], bbox["lon_max"],
                       bbox["lat_min"], bbox["lat_max"]])
        ax.add_feature(cfeature.LAND, facecolor="#d9d9d9",
                       edgecolor="black", linewidth=0.5)
        ax.add_feature(cfeature.COASTLINE, linewidth=0.5)
        gl = ax.gridlines(draw_labels=True, linewidth=0.3, alpha=0.5)
        gl.top_labels = False
        gl.right_labels = False
        
        im = ax.pcolormesh(d.lon, d.lat, d, cmap="RdBu_r",
                           vmin=-vmax, vmax=vmax,
                           transform=ccrs.PlateCarree())
        ax.plot(SISIMIUT_LON, SISIMIUT_LAT, "k*", markersize=16,
                transform=ccrs.PlateCarree(), zorder=5)
        ax.set_title(f"{season.capitalize()}", fontsize=15, fontweight="bold")
    
    fig.suptitle("Seasonal divergence — convergence zones = downwelling\n"
                 "(red = downwelling / microplastic accumulation)",
                 fontsize=18, fontweight="bold")
    fig.colorbar(im, ax=axes, shrink=0.4, aspect=40, pad=0.02,
                 label="Divergence (s⁻¹)")
    
    if save:
        out = OUT_DIR / "divergence_seasonal.png"
        fig.savefig(str(out), dpi=200, bbox_inches="tight")
        print(f"  Saved: {out}")
    plt.show()