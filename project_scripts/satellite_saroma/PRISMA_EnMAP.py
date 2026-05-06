# -*- coding: utf-8 -*-

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import rioxarray as rxr
import re
from rasterio.enums import Resampling
from datetime import datetime


# ---------------------------------------------------------------------
# ROOT
# ---------------------------------------------------------------------
ROOT = Path(r"E:\SLOPE25_HSI_satellite\sea_ice\compiled")

FILES = [
    "crop2_SLOPE_EnMAP_mosaic_2026-01-26T03-50-46Z",   # image 1
    "Saroma_PRISMA_band_stack_20250205",               # image 2
    "crop2_EnMAP_mosaic_2026-01-26T03-50-46Z"          # image 3
]

TARGET_CRS = "EPSG:4326"   # longitude / latitude in degrees
RGB_WL = {"R": 650.0, "G": 560.0, "B": 470.0}
STRETCH_PCT = (2, 98)

# Exact common crop window for images 1 and 2
LAT_MIN = 44.075
LAT_MAX = 44.225
LON_MIN = 143.65
LON_MAX = 143.99

# Font sizes
TITLE_FONTSIZE = 15
AXIS_LABEL_FONTSIZE = 15
TICK_FONTSIZE = 13
DATE_FONTSIZE = 12


# ---------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------
def parse_wavelengths_nm(hdr_path: Path):
    txt = hdr_path.read_text(errors="ignore")
    m = re.search(r"wavelength\s*=\s*\{(.*?)\}", txt, flags=re.IGNORECASE | re.DOTALL)
    if not m:
        raise RuntimeError(f"No wavelength block found in: {hdr_path}")

    vals = [float(v) for v in re.split(r"[\s,]+", m.group(1).strip()) if v]
    wl = np.array(vals, dtype=float)

    if np.nanmedian(wl) < 100.0:
        wl *= 1000.0

    return wl


def format_date_nicely(date_str: str) -> str:
    """
    Convert common date formats into a nice display string.
    """
    patterns = [
        ("%Y-%m-%d %H:%M:%S UTC", "%d %b %Y, %H:%M UTC"),
        ("%Y-%m-%d", "%d %b %Y"),
        ("%Y%m%d", "%d %b %Y"),
    ]

    for in_fmt, out_fmt in patterns:
        try:
            return datetime.strptime(date_str, in_fmt).strftime(out_fmt)
        except Exception:
            pass

    return date_str


def extract_acquisition_datetime(hdr_path: Path, stem: str):
    """
    Try to extract acquisition date/time from the ENVI header.
    Fallback to parsing the filename.
    """
    txt = hdr_path.read_text(errors="ignore")

    candidate_keys = [
        "acquisition time",
        "acquisition date",
        "timestamp",
        "start time",
        "scene start time",
        "product start time",
        "time"
    ]

    for key in candidate_keys:
        m = re.search(
            rf"^\s*{re.escape(key)}\s*=\s*(.+?)\s*$",
            txt,
            flags=re.IGNORECASE | re.MULTILINE
        )
        if m:
            raw = m.group(1).strip().strip('"').strip("'")
            return format_date_nicely(raw)

    # Fallback 1: ISO-like datetime in filename: 2026-01-26T03-50-46Z
    m = re.search(r"(\d{4}-\d{2}-\d{2})T(\d{2})-(\d{2})-(\d{2})Z", stem)
    if m:
        raw = f"{m.group(1)} {m.group(2)}:{m.group(3)}:{m.group(4)} UTC"
        return format_date_nicely(raw)

    # Fallback 2: date only in filename: 20250205
    m = re.search(r"(20\d{2})(\d{2})(\d{2})", stem)
    if m:
        raw = f"{m.group(1)}{m.group(2)}{m.group(3)}"
        return format_date_nicely(raw)

    return "Acquisition date unknown"


def nearest_band_index(wl_nm: np.ndarray, target_nm: float) -> int:
    return int(np.nanargmin(np.abs(wl_nm - target_nm)))


def robust_scale_0_1(arr: np.ndarray, pct=(2, 98)) -> np.ndarray:
    lo, hi = np.nanpercentile(arr, pct)
    if not np.isfinite(lo) or not np.isfinite(hi) or np.isclose(lo, hi):
        return np.zeros_like(arr, dtype=np.float32)

    out = (arr - lo) / (hi - lo)
    return np.clip(out, 0, 1).astype(np.float32)


def get_extent_lonlat(da):
    b = da.rio.bounds()
    return (b[0], b[2], b[1], b[3])   # xmin, xmax, ymin, ymax


def crop_by_latlon(da_ll, lat_min, lat_max, lon_min, lon_max):
    ycoord_name = None
    xcoord_name = None

    for candidate in ["y", "latitude", "lat"]:
        if candidate in da_ll.coords:
            ycoord_name = candidate
            break

    for candidate in ["x", "longitude", "lon"]:
        if candidate in da_ll.coords:
            xcoord_name = candidate
            break

    if ycoord_name is None:
        raise ValueError("Could not find a latitude/y coordinate for cropping.")
    if xcoord_name is None:
        raise ValueError("Could not find a longitude/x coordinate for cropping.")

    y = da_ll[ycoord_name]
    x = da_ll[xcoord_name]

    lat_lo = min(lat_min, lat_max)
    lat_hi = max(lat_min, lat_max)
    lon_lo = min(lon_min, lon_max)
    lon_hi = max(lon_min, lon_max)

    da_crop = da_ll.where(
        (y >= lat_lo) & (y <= lat_hi) &
        (x >= lon_lo) & (x <= lon_hi),
        drop=True
    )

    if da_crop.sizes.get("y", 0) == 0 or da_crop.sizes.get("x", 0) == 0:
        y_min = float(np.nanmin(y.values))
        y_max = float(np.nanmax(y.values))
        x_min = float(np.nanmin(x.values))
        x_max = float(np.nanmax(x.values))
        raise ValueError(
            "Crop returned no data.\n"
            f"Requested latitude : {lat_lo} to {lat_hi}\n"
            f"Requested longitude: {lon_lo} to {lon_hi}\n"
            f"Raster latitude range : {y_min:.6f} to {y_max:.6f}\n"
            f"Raster longitude range: {x_min:.6f} to {x_max:.6f}"
        )

    return da_crop


def load_cube_geographic(dat_path: Path, hdr_path: Path):
    da = rxr.open_rasterio(dat_path, masked=True)

    if da.rio.crs is None:
        raise ValueError(
            f"Raster has no CRS: {dat_path}\n"
            "Cannot convert axis to longitude/latitude degrees without a valid CRS."
        )

    da_ll = da.rio.reproject(TARGET_CRS)
    wl = parse_wavelengths_nm(hdr_path)

    if wl.size != da_ll.sizes["band"]:
        raise ValueError(
            f"Wavelength count ({wl.size}) does not match band count "
            f"({da_ll.sizes['band']}) for {dat_path.name}"
        )

    return da_ll, wl


def cube_to_rgb(da_ll, wl):
    r_idx = nearest_band_index(wl, RGB_WL["R"])
    g_idx = nearest_band_index(wl, RGB_WL["G"])
    b_idx = nearest_band_index(wl, RGB_WL["B"])

    R = robust_scale_0_1(da_ll.isel(band=r_idx).values, STRETCH_PCT)
    G = robust_scale_0_1(da_ll.isel(band=g_idx).values, STRETCH_PCT)
    B = robust_scale_0_1(da_ll.isel(band=b_idx).values, STRETCH_PCT)

    rgb = np.dstack([R, G, B])
    ext = get_extent_lonlat(da_ll)

    return rgb, ext, (r_idx, g_idx, b_idx)


def pretty_title(name: str) -> str:
    if "SLOPE" in name:
        return "SLOPE EnMAP"
    if "PRISMA" in name:
        return "Saroma PRISMA"
    return "EnMAP"


def add_date_label_top(ax, label):
    ax.text(
        0.5, 0.985, label,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=DATE_FONTSIZE,
        color="white",
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.25",
            facecolor="black",
            alpha=0.60,
            edgecolor="none"
        )
    )


# ---------------------------------------------------------------------
# LOAD ALL 3 AS GEOGRAPHIC CUBES
# ---------------------------------------------------------------------
cubes = []
wls = []
title_list = []
date_list = []

for name in FILES:
    dat = ROOT / f"{name}.dat"
    hdr = ROOT / f"{name}.hdr"

    da_ll, wl = load_cube_geographic(dat, hdr)
    acq_date = extract_acquisition_datetime(hdr, name)

    cubes.append(da_ll)
    wls.append(wl)
    title_list.append(pretty_title(name))
    date_list.append(acq_date)

    print(f"\n{name}")
    print(f"  acquisition: {acq_date}")
    print(f"  reprojected bounds: {da_ll.rio.bounds()}")
    print(f"  shape: bands={da_ll.sizes['band']}, y={da_ll.sizes['y']}, x={da_ll.sizes['x']}")


# ---------------------------------------------------------------------
# CROP FIRST TWO TO THE SAME GEOGRAPHIC WINDOW
# ---------------------------------------------------------------------
cube1_crop = crop_by_latlon(cubes[0], LAT_MIN, LAT_MAX, LON_MIN, LON_MAX)
cube2_crop = crop_by_latlon(cubes[1], LAT_MIN, LAT_MAX, LON_MIN, LON_MAX)

print("\nAfter crop:")
print(f"  image 1 cropped shape: bands={cube1_crop.sizes['band']}, y={cube1_crop.sizes['y']}, x={cube1_crop.sizes['x']}")
print(f"  image 2 cropped shape: bands={cube2_crop.sizes['band']}, y={cube2_crop.sizes['y']}, x={cube2_crop.sizes['x']}")


# ---------------------------------------------------------------------
# FORCE IMAGE 2 ONTO IMAGE 1 GRID -> EXACT SAME SIZE
# ---------------------------------------------------------------------
cube2_crop_matched = cube2_crop.rio.reproject_match(
    cube1_crop,
    resampling=Resampling.bilinear
)

print("\nAfter reproject_match:")
print(f"  image 1 final shape: bands={cube1_crop.sizes['band']}, y={cube1_crop.sizes['y']}, x={cube1_crop.sizes['x']}")
print(f"  image 2 final shape: bands={cube2_crop_matched.sizes['band']}, y={cube2_crop_matched.sizes['y']}, x={cube2_crop_matched.sizes['x']}")

# Replace the first two cubes with aligned versions
cubes[0] = cube1_crop
cubes[1] = cube2_crop_matched


# ---------------------------------------------------------------------
# BUILD RGB IMAGES
# ---------------------------------------------------------------------
rgb_list = []
ext_list = []

for i in range(3):
    rgb, ext, idxs = cube_to_rgb(cubes[i], wls[i])
    rgb_list.append(rgb)
    ext_list.append(ext)

    print(f"\nRGB image {i+1}")
    print(f"  RGB band indices: R={idxs[0]}, G={idxs[1]}, B={idxs[2]}")
    print(f"  extent: {ext}")
    print(f"  rgb shape: {rgb.shape}")


# ---------------------------------------------------------------------
# USE EXACT SAME EXTENT FOR FIRST TWO PANELS
# ---------------------------------------------------------------------
common_extent_12 = get_extent_lonlat(cubes[0])


# ---------------------------------------------------------------------
# PLOT
# ---------------------------------------------------------------------
fig = plt.figure(figsize=(18, 10))
gs = fig.add_gridspec(
    2, 2,
    width_ratios=[1.15, 1.0],
    height_ratios=[1, 1],
    wspace=0.16,
    hspace=0.05
)

ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[1, 0], sharex=ax1, sharey=ax1)
ax3 = fig.add_subplot(gs[:, 1])

# image 1
ax1.imshow(rgb_list[0], extent=common_extent_12, origin="upper", aspect="auto")
ax1.set_title(title_list[0], fontsize=TITLE_FONTSIZE)
ax1.set_ylabel("Latitude (°)", fontsize=AXIS_LABEL_FONTSIZE)
ax1.tick_params(axis="x", labelbottom=False)
add_date_label_top(ax1, date_list[0])

# image 2
ax2.imshow(rgb_list[1], extent=common_extent_12, origin="upper", aspect="auto")
ax2.set_title(title_list[1], fontsize=TITLE_FONTSIZE)
ax2.set_xlabel("Longitude (°)", fontsize=AXIS_LABEL_FONTSIZE)
ax2.set_ylabel("Latitude (°)", fontsize=AXIS_LABEL_FONTSIZE)
add_date_label_top(ax2, date_list[1])

# image 3
ax3.imshow(rgb_list[2], extent=ext_list[2], origin="upper", aspect="auto")
ax3.set_title(title_list[2], fontsize=TITLE_FONTSIZE)
ax3.set_xlabel("Longitude (°)", fontsize=AXIS_LABEL_FONTSIZE)
ax3.set_ylabel("Latitude (°)", fontsize=AXIS_LABEL_FONTSIZE)
add_date_label_top(ax3, date_list[2])

# lock first two panels to identical geographic extent
ax1.set_xlim(LON_MIN, LON_MAX)
ax1.set_ylim(LAT_MIN, LAT_MAX)
ax2.set_xlim(LON_MIN, LON_MAX)
ax2.set_ylim(LAT_MIN, LAT_MAX)

for ax in (ax1, ax2, ax3):
    ax.set_aspect("auto")
    ax.tick_params(labelsize=TICK_FONTSIZE)

plt.tight_layout()
plt.show()


#%% spectra plot

#%% spectra plot

# -*- coding: utf-8 -*-
"""
Figure 1: EnMAP vs PRISMA (side-by-side)
Figure 2: Grouped by ice type (snow/mixed/new/drift)
Greyscale only, EnMAP vs PRISMA different greys.
Thin sharp lines.
Large water absorption bands show gaps + blue shading.
Smaller atmospheric bands show blue shading ONLY (line intact).
SavGol smoothing applied to mean curves only.
"""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.signal import savgol_filter
import numpy as np

##############################################################################
# USER INPUT
##############################################################################

meta_lines = 7
data_folder = Path(r"E:\SLOPE25_HSI_satellite")

file_list = [
    "EnMAP_drift.txt",
    "EnMAP_drift_A.txt",
    "EnMAP_snow.txt",
    "EnMAP_mixed.txt",
    "EnMAP_new.txt",
    "PRISMA_snow.txt",
    "PRISMA_mixed.txt",
    "PRISMA_new.txt"
]

##############################################################################
# HELPERS
##############################################################################

def extract_class(fname: str):
    f = fname.lower()
    if "snow" in f: return "snow"
    if "mixed" in f: return "mixed"
    if "new" in f: return "new"
    if "drift" in f: return "drift"
    return None

def is_enmap(fname: str):
    return "enmap" in fname.lower()

##############################################################################
# ATMOSPHERIC ABSORPTION BANDS
##############################################################################

large_bands = [
    (1300, 1500),
    (1750, 2000)
]

small_bands = [
    (759, 770),
    (820, 840),
    (930, 980),
    (1100, 1160)
]

blue_shade = (0.6, 0.8, 1.0, 0.08)

def apply_nan_gaps(wav, low, mean, high):
    wav = wav.copy()
    low = low.copy()
    mean = mean.copy()
    high = high.copy()
    for (a, b) in large_bands:
        mask = (wav >= a) & (wav <= b)
        low[mask] = np.nan
        mean[mask] = np.nan
        high[mask] = np.nan
    return wav, low, mean, high

##############################################################################
# READ FILES
##############################################################################

data_enmap = []
data_prisma = []

for fname in file_list:
    cls = extract_class(fname)
    if cls is None:
        continue

    df = pd.read_csv(
        data_folder / fname,
        sep=r"\s+",
        header=None,
        skiprows=meta_lines,
        engine="python"
    )

    wav = df[0].values
    low = df[2].values
    mean = df[3].values
    high = df[4].values

    if is_enmap(fname):
        low /= 10000.0
        mean /= 10000.0
        high /= 10000.0

    wav, low, mean, high = apply_nan_gaps(wav, low, mean, high)

    entry = {
        "sensor": fname.replace(".txt", ""),
        "class_": cls,
        "wav": wav,
        "low": low,
        "mean": mean,
        "high": high
    }

    if is_enmap(fname):
        data_enmap.append(entry)
    else:
        data_prisma.append(entry)

##############################################################################
# COLORS
##############################################################################

color_enmap  = "#444444"   # original grey
color_prisma = "#003366"   # dark navy blue

##############################################################################
# SHADING
##############################################################################

def shade_all_bands(ax):
    for (a, b) in small_bands:
        ax.axvspan(a, b, color=blue_shade)
    for (a, b) in large_bands:
        ax.axvspan(a, b, color=blue_shade)

##############################################################################
# FIGURE 1 — WIDER + SHARPER LINES
##############################################################################

plt.figure(figsize=(11, 4), dpi=300)

# EnMAP panel
ax1 = plt.subplot(1, 2, 1)
ax1.set_title("EnMAP", fontsize=9)
shade_all_bands(ax1)

for item in data_enmap:
    ax1.plot(
        item["wav"], item["mean"],
        color=color_enmap,
        linewidth=0.6,         # thinner, sharper lines
        antialiased=True
    )
    ax1.fill_between(item["wav"], item["low"], item["high"],
                     color=color_enmap, alpha=0.15)

ax1.set_xlabel("Wavelength (nm)", fontsize=8)
ax1.set_ylabel("Reflectance", fontsize=8)
ax1.tick_params(labelsize=7)
ax1.grid(alpha=0.2)

# Thin axis border
for spine in ax1.spines.values():
    spine.set_linewidth(0.3)

# PRISMA panel
ax2 = plt.subplot(1, 2, 2)
ax2.set_title("PRISMA", fontsize=9)
shade_all_bands(ax2)

for item in data_prisma:
    ax2.plot(
        item["wav"], item["mean"],
        color=color_prisma,
        linewidth=0.6,         # thinner, sharper lines
        antialiased=True
    )
    ax2.fill_between(item["wav"], item["low"], item["high"],
                     color=color_prisma, alpha=0.15)

ax2.set_xlabel("Wavelength (nm)", fontsize=8)
ax2.set_ylabel("Reflectance", fontsize=8)
ax2.tick_params(labelsize=7)
ax2.grid(alpha=0.2)

# Thin border
for spine in ax2.spines.values():
    spine.set_linewidth(0.3)

plt.tight_layout()
plt.show()

##############################################################################
# FIGURE 2 — GROUPED BY ICE TYPE (WIDER + SHARPER, NO LEGEND)
##############################################################################

fig, axes = plt.subplots(2, 2, figsize=(11, 6), dpi=300)
axes = axes.flatten()

classes = ["snow", "mixed", "new", "drift"]

for ax, cls in zip(axes, classes):

    shade_all_bands(ax)

    for item in (data_enmap + data_prisma):
        if item["class_"] != cls:
            continue

        wav  = item["wav"]
        low  = item["low"]
        mean = item["mean"]
        high = item["high"]

        valid = ~np.isnan(mean)
        if valid.sum() > 5:
            win = 11 if valid.sum() > 11 else (valid.sum() // 2) * 2 + 1
            mean_smooth = mean.copy()
            mean_smooth[valid] = savgol_filter(mean[valid], win, 2)
        else:
            mean_smooth = mean

        color = color_enmap if "enmap" in item["sensor"].lower() else color_prisma

        ax.plot(
            wav, mean_smooth,
            color=color,
            linewidth=0.6,       # thinner
            antialiased=True
        )
        ax.fill_between(wav, low, high, color=color, alpha=0.15)

    ax.set_title(cls.capitalize(), fontsize=10)
    ax.set_xlabel("Wavelength (nm)", fontsize=8)
    ax.set_ylabel("Reflectance", fontsize=8)
    ax.grid(alpha=0.2)
    ax.tick_params(labelsize=7)

    for spine in ax.spines.values():
        spine.set_linewidth(0.3)

plt.tight_layout()
plt.show()