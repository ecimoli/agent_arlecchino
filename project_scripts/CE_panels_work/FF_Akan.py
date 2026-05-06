# -*- coding: utf-8 -*-
"""
Specim FX17 frost-flower workflow (ENVI BIL):
- Load a single crop cube (.hdr + .bil)
- Read sky reference CSV (same folder, named sky_ref_CSV*)
  Columns (by position):
    1) wavelength
    2) minimum
    3) lower std spectrum  <-- USED FOR NORMALISATION (requested)
    4) mean
    5) upper std
    6) max
- Convert radiance -> reflectance by: R(λ) = L(λ) / SkyLowerStd(λ)
- Visual QC:
    * Radiance mean ± std spectrum (radiance scaled /1000 ONLY for plotting labels)
    * Reflectance mean ± std spectrum
    * Bright vs dark split (top 25% vs bottom 25% intensity) on reflectance
      with mean ± std spectra for both groups + spatial masks
- PCA on reflectance (recommended post normalisation)

Fix: Python 3.7/3.8 safe typing (no tuple[...] etc.)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from typing import Tuple  # <-- Python 3.7/3.8 safe

from data_imp.xarray_imp import load_envi_rioxr


# ---------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------
DATA_DIR = Path(r"E:\Akan_FF25\FX17\crops")

file_name = "AkanFF"  # <-- CHANGE THIS (stem only, no extension)
hdr_file = DATA_DIR / f"{file_name}.hdr"
bil_file = DATA_DIR / f"{file_name}.bil"

# Sky reference CSV file: "sky_ref_CSV" (may or may not have extension)
sky_candidates = sorted(DATA_DIR.glob("sky_ref_CSV*"))
if len(sky_candidates) == 0:
    raise FileNotFoundError(f"No sky_ref_CSV* found in {DATA_DIR}")
sky_csv = sky_candidates[0]


# ---------------------------------------------------------------------
# SETTINGS
# ---------------------------------------------------------------------
# Loader options
BAND_INDEX_BASE = 1
X_CHUNK = 300
Y_CHUNK = 300
X_LABEL = "longitude"
Y_LABEL = "latitude"

# Dim names expected from your loader
band_dim = "wavelength"
x_dim = "longitude"
y_dim = "latitude"

# Header: (mW/cm^2*sr*um)*1000.00 -> for radiance plots only
RADIANCE_PLOT_SCALE_FACTOR = 1000.0

# Visualisation
ROBUST_STRETCH_PCT = (2, 98)

# Bright/dark split
LOW_PCT = 25
HIGH_PCT = 75

# PCA
N_COMPONENTS = 6


# ---------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------
def to_numpy(da: xr.DataArray) -> np.ndarray:
    data = da.data
    if hasattr(data, "compute"):
        data = data.compute()
    return np.asarray(data)


def robust_scale_0_1(arr: np.ndarray, pct=(2, 98)) -> np.ndarray:
    lo, hi = np.nanpercentile(arr, pct)
    if not np.isfinite(lo) or not np.isfinite(hi) or np.isclose(hi, lo):
        return np.zeros_like(arr, dtype=float)
    return np.clip((arr - lo) / (hi - lo), 0, 1)


def spectral_mean_std(cube: xr.DataArray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Per-band mean and std across all pixels (ignoring NaNs).
    Returns arrays (n_bands,), (n_bands,)
    """
    arr = cube.transpose(band_dim, y_dim, x_dim)
    a = to_numpy(arr).reshape(arr.sizes[band_dim], -1)
    mean = np.nanmean(a, axis=1)
    std = np.nanstd(a, axis=1)
    return mean, std


def plot_mean_pm_std(wl, mean, std, title, ylabel):
    plt.figure(figsize=(10, 5))
    plt.plot(wl, mean, label="mean")
    plt.fill_between(wl, mean - std, mean + std, alpha=0.25, label="±1 std")
    plt.xlabel("Wavelength")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_group_spectra_mean_std(wl, mean_lo, std_lo, mean_hi, std_hi, title, ylabel):
    plt.figure(figsize=(10, 5))
    plt.plot(wl, mean_hi, label=f"Top {100-HIGH_PCT}% intensity (bright)")
    plt.fill_between(wl, mean_hi - std_hi, mean_hi + std_hi, alpha=0.25)

    plt.plot(wl, mean_lo, label=f"Bottom {LOW_PCT}% intensity (dark)")
    plt.fill_between(wl, mean_lo - std_lo, mean_lo + std_lo, alpha=0.25)

    plt.xlabel("Wavelength")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


def read_sky_reference(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if df.shape[1] < 6:
        raise ValueError(f"{csv_path} must have at least 6 columns; got {df.shape[1]}")
    return df


def interp_sky_lower_std_to_cube(df_sky: pd.DataFrame, cube_wavelengths: np.ndarray) -> np.ndarray:
    wl_sky = df_sky.iloc[:, 0].to_numpy(dtype=float)
    lower_std = df_sky.iloc[:, 2].to_numpy(dtype=float)  # 3rd column

    order = np.argsort(wl_sky)
    wl_sky = wl_sky[order]
    lower_std = lower_std[order]

    return np.interp(cube_wavelengths.astype(float), wl_sky, lower_std)


def radiance_to_reflectance_using_sky_lower_std(cube_radiance: xr.DataArray, sky_lower_interp: np.ndarray) -> xr.DataArray:
    sky_da = xr.DataArray(
        sky_lower_interp,
        coords={band_dim: cube_radiance.coords[band_dim]},
        dims=(band_dim,),
        name="sky_lower_std"
    )
    denom = xr.where(sky_da == 0, np.nan, sky_da)
    refl = cube_radiance / denom
    refl.attrs["units"] = "reflectance (normalised by sky lower-std spectrum)"
    return refl


def intensity_split_masks(cube_for_intensity: xr.DataArray):
    """
    Returns: mask_low, mask_high, intensity_map (DataArray), p_low, p_high
    """
    intensity = cube_for_intensity.mean(dim=band_dim)  # (x,y)
    I = to_numpy(intensity)
    I_flat = I.reshape(-1)
    valid = np.isfinite(I_flat)

    p_low = np.nanpercentile(I_flat[valid], LOW_PCT)
    p_high = np.nanpercentile(I_flat[valid], HIGH_PCT)

    mask_low = (I <= p_low)
    mask_high = (I >= p_high)
    return mask_low, mask_high, intensity, p_low, p_high


def group_spectral_stats(cube: xr.DataArray, mask_2d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    arr = cube.transpose(band_dim, x_dim, y_dim)  # (bands, x, y)
    A = to_numpy(arr).reshape(arr.sizes[band_dim], -1)  # (bands, pixels)
    idx = mask_2d.reshape(-1)

    group = A[:, idx]
    mean = np.nanmean(group, axis=1)
    std = np.nanstd(group, axis=1)
    return mean, std


# ---------------------------------------------------------------------
# LOAD
# ---------------------------------------------------------------------
img = load_envi_rioxr(
    hdr_file,
    bil_file,
    band=BAND_INDEX_BASE,
    x=X_CHUNK,
    y=Y_CHUNK,
    x_label=X_LABEL,
    y_label=Y_LABEL
)

wavelengths = img.coords[band_dim].to_numpy()

print("Loaded cube:", img.shape, "dims:", img.dims)
print("Wavelength range:", float(np.nanmin(wavelengths)), "-", float(np.nanmax(wavelengths)))
print("Sky CSV:", sky_csv)


# ---------------------------------------------------------------------
# SKY REFERENCE -> REFLECTANCE
# ---------------------------------------------------------------------
df_sky = read_sky_reference(sky_csv)
sky_lower_interp = interp_sky_lower_std_to_cube(df_sky, wavelengths)

plt.figure(figsize=(10, 4))
plt.plot(wavelengths, sky_lower_interp)
plt.title("Sky reference LOWER-STD spectrum (interpolated; used for normalisation)")
plt.xlabel("Wavelength")
plt.ylabel("Sky radiance (same scale as cube)")
plt.grid(True)
plt.tight_layout()
plt.show()

refl = radiance_to_reflectance_using_sky_lower_std(img, sky_lower_interp)


# ---------------------------------------------------------------------
# OVERVIEW STATS
# ---------------------------------------------------------------------
rad_mean, rad_std = spectral_mean_std(img)
rad_mean_plot = rad_mean / RADIANCE_PLOT_SCALE_FACTOR
rad_std_plot = rad_std / RADIANCE_PLOT_SCALE_FACTOR

plot_mean_pm_std(
    wavelengths,
    rad_mean_plot,
    rad_std_plot,
    title=f"{file_name} — Radiance spectral stats (mean ± std; scaled for display)",
    ylabel=r"Radiance (mW cm$^{-2}$ sr$^{-1}$ µm$^{-1}$)"
)

refl_mean, refl_std = spectral_mean_std(refl)
plot_mean_pm_std(
    wavelengths,
    refl_mean,
    refl_std,
    title=f"{file_name} — Reflectance spectral stats (mean ± std)",
    ylabel="Reflectance (unitless)"
)

mean_rad_img = img.mean(dim=band_dim) / RADIANCE_PLOT_SCALE_FACTOR
mean_refl_img = refl.mean(dim=band_dim)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].imshow(robust_scale_0_1(to_numpy(mean_rad_img), pct=ROBUST_STRETCH_PCT), cmap="gray")
axes[0].set_title("Mean radiance image (scaled for display)")
axes[0].axis("off")

axes[1].imshow(robust_scale_0_1(to_numpy(mean_refl_img), pct=ROBUST_STRETCH_PCT), cmap="gray")
axes[1].set_title("Mean reflectance image")
axes[1].axis("off")

plt.tight_layout()
plt.show()


# ---------------------------------------------------------------------
# BRIGHT vs DARK SPLIT (TOP 25% vs BOTTOM 25%) ON REFLECTANCE
# ---------------------------------------------------------------------
mask_low, mask_high, intensity_map, p_low, p_high = intensity_split_masks(refl)

print(f"Reflectance intensity thresholds: P{LOW_PCT}={p_low:.6g}, P{HIGH_PCT}={p_high:.6g}")
print(f"Low pixels:  {int(np.nansum(mask_low))}")
print(f"High pixels: {int(np.nansum(mask_high))}")

low_mean, low_std = group_spectral_stats(refl, mask_low)
high_mean, high_std = group_spectral_stats(refl, mask_high)

plot_group_spectra_mean_std(
    wavelengths,
    low_mean, low_std,
    high_mean, high_std,
    title=f"{file_name} — Reflectance spectra: bottom {LOW_PCT}% vs top {100-HIGH_PCT}% intensity",
    ylabel="Reflectance (unitless)"
)

# Mask display
fig, ax = plt.subplots(1, 3, figsize=(15, 5))
ax[0].imshow(to_numpy(intensity_map), cmap="gray")
ax[0].set_title("Intensity metric (mean reflectance)")
ax[0].axis("off")

ax[1].imshow(mask_low, cmap="gray")
ax[1].set_title(f"Bottom {LOW_PCT}% mask (dark ice)")
ax[1].axis("off")

ax[2].imshow(mask_high, cmap="gray")
ax[2].set_title(f"Top {100-HIGH_PCT}% mask (bright frost flowers)")
ax[2].axis("off")

plt.tight_layout()
plt.show()


# ---------------------------------------------------------------------
# PCA ON REFLECTANCE
# ---------------------------------------------------------------------
cube = refl.transpose(y_dim, x_dim, band_dim)  # (y, x, bands)
data = to_numpy(cube)
ny, nx, nb = data.shape
X = data.reshape(-1, nb)

valid = np.isfinite(X).all(axis=1)
Xv = X[valid]

pca = PCA(n_components=N_COMPONENTS, random_state=0)
scores_valid = pca.fit_transform(Xv)

scores = np.full((ny * nx, N_COMPONENTS), np.nan, dtype=float)
scores[valid] = scores_valid
scores_img = scores.reshape(ny, nx, N_COMPONENTS)

pc_scores = xr.DataArray(
    scores_img.transpose(2, 1, 0),
    dims=("component", x_dim, y_dim),
    coords={"component": np.arange(1, N_COMPONENTS + 1), x_dim: refl.coords[x_dim], y_dim: refl.coords[y_dim]},
    name="pca_scores_reflectance"
)

evr = pca.explained_variance_ratio_
print("PCA explained variance ratio:", evr)
print("PCA cumulative variance:", np.cumsum(evr))

plt.figure()
plt.plot(np.arange(1, N_COMPONENTS + 1), evr, marker="o")
plt.xlabel("Principal Component")
plt.ylabel("Explained Variance Ratio")
plt.title("PCA explained variance (reflectance)")
plt.grid(True)
plt.tight_layout()
plt.show()

n_show = min(4, N_COMPONENTS)
fig, axes = plt.subplots(1, n_show, figsize=(4 * n_show, 4))
if n_show == 1:
    axes = [axes]

for i in range(n_show):
    pc = pc_scores.sel(component=i + 1).to_numpy()
    axes[i].imshow(robust_scale_0_1(pc, pct=ROBUST_STRETCH_PCT), cmap="viridis")
    axes[i].set_title(f"PC{i+1}")
    axes[i].axis("off")

plt.tight_layout()
plt.show()

plt.figure(figsize=(10, 5))
for i in range(min(4, N_COMPONENTS)):
    plt.plot(wavelengths, pca.components_[i, :], label=f"PC{i+1}")
plt.xlabel("Wavelength")
plt.ylabel("Loading")
plt.title("PCA loadings (reflectance; normalised by sky lower-std)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

#%%

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

# -----------------------------
# File path (Windows raw string)
# -----------------------------
file_path = r"E:\Akan_FF25\Akan_FF\ff_transect.csv"

# -----------------------------
# Load CSV (NO header)
# -----------------------------
df = pd.read_csv(file_path, header=None)

distance_cm = df.iloc[:, 0] * 100
height_cm = df.iloc[:, 1] * 100

# -----------------------------
# Plot styling
# -----------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.linewidth": 1.2
})

fig, ax = plt.subplots(figsize=(8, 4.5))

# Profile line
ax.plot(distance_cm, height_cm,
        color="black",
        linewidth=1.6)

# Subtle terrain fill
ax.fill_between(distance_cm,
                height_cm,
                height_cm.min(),
                color="0.85",
                alpha=0.6)

# Axis labels
ax.set_xlabel("Distance (cm)", fontsize=13)
ax.set_ylabel("Height (cm)", fontsize=13)

# Gridlines
ax.grid(which="major", linestyle="--", linewidth=0.6, alpha=0.6)
ax.grid(which="minor", linestyle=":", linewidth=0.4, alpha=0.5)

ax.xaxis.set_minor_locator(AutoMinorLocator())
ax.yaxis.set_minor_locator(AutoMinorLocator())

plt.tight_layout()

# Save figure
plt.savefig(r"E:\Akan_FF25\Akan_FF\ff_transect_profile.png",
            dpi=600,
            bbox_inches="tight")

plt.show()

#%% FF stats

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 14,
    "axes.linewidth": 1.2
})

fig, ax = plt.subplots(figsize=(8, 4.5))

ax.plot(distance_cm, height_cm,
        color="#8B0000",
        linewidth=1.8)

ax.axhline(baseline,
           color="black",
           linestyle="--",
           linewidth=1)

ax.scatter(peak_distances,
           peak_absolute_heights,
           color="black",
           s=50,
           zorder=5)

ax.set_xlabel("Distance (cm)", fontsize=16)
ax.set_ylabel("Height (cm)", fontsize=16)

ax.tick_params(axis='both', labelsize=14)

ax.grid(which="major", linestyle="--", linewidth=0.6, alpha=0.6)
ax.grid(which="minor", linestyle=":", linewidth=0.4, alpha=0.5)

ax.xaxis.set_minor_locator(AutoMinorLocator())
ax.yaxis.set_minor_locator(AutoMinorLocator())

plt.tight_layout()
plt.show()