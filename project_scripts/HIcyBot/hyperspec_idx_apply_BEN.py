# -*- coding: utf-8 -*-
"""
Apply spectral indices to RGB, multispectral, or hyperspectral imagery
(ENVI format supported)

Author: Emiliano Cimoli
Created: Wed Sep 30 17:34:12 2020
"""

__version__ = "0.2"

# ======================================================================
# Imports
# ======================================================================

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from dask.distributed import performance_report

# Project-specific modules
from data_imp.numpy_imp import *
from data_imp.xarray_imp import *
from specidx.hyperspec_idx_wrap import *
from modules.filters_xr import *
from modules.spec_func import *
from modules.utilities_xr import *
from modules.visual import *

# ======================================================================
# Input hyperspectral data (ENVI)
# ======================================================================

folder_in = Path(
    r"D:\K882A_HYPERSPECTRAL_DIVES\202311_selected_dives\spec_indices"
)

file_name = "MPB_a"

spectra_file = folder_in / f"{file_name}.dat"
hdr_file     = folder_in / f"{file_name}.hdr"

# ======================================================================
# Output folder (INSIDE input folder)
# ======================================================================

data_folder_out = folder_in / f"out_{file_name}"
data_folder_out.mkdir(parents=True, exist_ok=True)

# Output processed ENVI header
proc_hdr_file = data_folder_out / f"{file_name}_refl.hdr"

# Dask performance report
daskreport_name = data_folder_out / "dask-report.html"

# ======================================================================
# Reference spectra
# ======================================================================

ref_folder_in = Path(
    r"D:\K882A_HYPERSPECTRAL_DIVES\202311_selected_dives\ref_spectra"
)

ref_file = ref_folder_in / "UW_panels_spectra_all.csv"

# Water optical properties
file_path_trans = ref_folder_in / "water_trans.csv"
file_path_abs   = ref_folder_in / "water_abs.csv"

# ======================================================================
# Read & smooth water optical properties
# ======================================================================

data_trans = pd.read_csv(
    file_path_trans,
    delimiter=",",
    names=["wavelength", "water_trans"],
    header=0
)

data_trans["smoothed_water_trans"] = savgol_filter(
    data_trans["water_trans"],
    window_length=7,
    polyorder=3
)

data_abs = pd.read_csv(
    file_path_abs,
    delimiter=",",
    names=["wavelength", "water_abs"],
    header=0
)

data_abs["smoothed_water_abs"] = savgol_filter(
    data_abs["water_abs"],
    window_length=7,
    polyorder=3
)

# ======================================================================
# Diagnostic plot (sanity check)
# ======================================================================

plt.figure(figsize=(10, 6))
plt.plot(
    data_trans["wavelength"],
    data_trans["smoothed_water_trans"],
    label="Smoothed Water Transmittance",
    linewidth=2
)
plt.plot(
    data_abs["wavelength"],
    data_abs["smoothed_water_abs"],
    label="Smoothed Water Absorption",
    linewidth=2
)

plt.xlabel("Wavelength (nm)", fontsize=12)
plt.ylabel("Value", fontsize=12)
plt.title("Smoothed Water Transmittance and Absorption", fontsize=14)
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)
plt.tight_layout()
plt.show()

# ======================================================================
# Processing configuration
# ======================================================================

# Data model
use_xarray, use_ndarray = True, False

# NaN / zero handling
zero_to_nan, nan_to_zero, interpolate_nans = False, False, False

# Water correction
water_correction = True
water_correction_factor = 1.0

# Shadow masking
shadow_band_nm, shadow_threshold = 600, 0.05

# Spatial resampling
spatial_resampling = False
native_res_deg, desired_res_deg = 0.000624, 0.001
res_ratio = int(np.ceil(desired_res_deg / native_res_deg))

# Reference normalization
ref_norm_nm = None  # wavelength (nm) or None

# Spectral smoothing
apply_smoothing = True
savgol_window, savgol_polyorder = 7, 2

# Spectral cropping
apply_cropping = True
crop_w1_nm, crop_w2_nm = 400, 700

# NDVI masking
apply_NDVI_mask = False
NDVI_w1_nm, NDVI_w2_nm, NDVI_threshold = 550, 800, 0.7

# Derivatives
apply_derivative = False

# Indices to compute
index_list = ["NDVI", "ANMB_CCA", "ANMB", "SD", "AUC", "MPBI_75"]

# ======================================================================
# Data import (ENVI)
# ======================================================================

# Dask client (dashboard URL printed for convenience)
client = Client(processes=False)
print(client)
print(f"Dask dashboard: {client.dashboard_link}")

t0 = time.perf_counter()

# ----------------------------------------------------------------------
# Read ENVI hyperspectral data
# ----------------------------------------------------------------------

if spectra_file.suffix.lower() in {".bsq", ".bil", ".dat"}:

    if use_xarray:
        # Xarray + Dask-backed read
        img_array = load_envi_rioxr(
            hdr_file,
            spectra_file,
            band=1,
            x=300,
            y=300,
            x_label="longitude",
            y_label="latitude",
        )
        img_bands = img_array.coords["wavelength"].values

    elif use_ndarray:
        # NumPy-based read
        (
            img_array,
            alpha,
            GeoTransform,
            geodata,
            Projection,
            envi_data,
            hdr_data,
            img_bands,
            driver,
        ) = read_array(str(spectra_file), str(hdr_file))

# ----------------------------------------------------------------------
# Timing
# ----------------------------------------------------------------------

tdiff = time.perf_counter() - t0
print(f"File read completed in {tdiff:.3f} s")

# ======================================================================
# Preprocessing (xarray)
# ======================================================================

if isinstance(img_array, xr.DataArray):

    with performance_report(filename=daskreport_name):

        # NaN / zero handling
        if nan_to_zero:
            img_array = img_array.fillna(0)
        elif zero_to_nan:
            img_array = img_array.where(img_array != 0)

        if interpolate_nans:
            img_array = img_array.interpolate_na(dim="wavelength")

        # Water correction
        if water_correction:
            water_abs = (
                data_abs.set_index("wavelength")["smoothed_water_abs"]
                .reindex(img_array.wavelength, method="nearest")
            )
            img_array = img_array * xr.DataArray(
                water_abs.values,
                dims=["wavelength"],
                coords={"wavelength": img_array.wavelength},
            ) * water_correction_factor

        # Spatial resampling
        if spatial_resampling:
            img_array = img_array.coarsen(
                latitude=res_ratio, longitude=res_ratio, boundary="pad"
            ).mean()

        # Reference normalization
        if ref_norm_nm is not None:
            ref_spectra = pd.read_csv(ref_file, index_col=0)
            img_array = ref_norm_xr(img_array, ref_spectra.iloc[:, 2])

        # Spectral cropping
        if apply_cropping:
            img_array = img_array.sel(
                wavelength=slice(crop_w1_nm, crop_w2_nm)
            )
            img_bands = img_array.wavelength.values

        # Spectral smoothing
        if apply_smoothing:
            savgol_window += savgol_window % 2 == 0
            if savgol_window <= savgol_polyorder:
                raise ValueError("savgol_window must be > savgol_polyorder")
            img_array = savgol_filter_xr(
                img_array.fillna(0),
                window_length=savgol_window,
                polyorder=savgol_polyorder,
                dim="wavelength",
                mode="interp",
                dask_arg="allowed",
            )

        # NDVI + shadow mask
        if apply_NDVI_mask:
            NDVI = f_NDVI(img_array, NDVI_w1_nm, NDVI_w2_nm, client=client)
            img_array = img_array.where(
                (NDVI >= NDVI_threshold) & (NDVI <= 1)
            )
            img_array = img_array.where(
                img_array.sel(
                    wavelength=shadow_band_nm, method="nearest"
                ) > shadow_threshold
            )

        # Second derivative
        if apply_derivative:
            img_array = (
                img_array
                .differentiate("wavelength")
                .differentiate("wavelength")
            )

# Timing
print(f"Preprocessing completed in {time.perf_counter() - t0:.3f} s")

# ENVI output
write_envi(
    proc_hdr_file,
    img_array,
    dtype=img_array.dtype,
    ext="bil",
    interleave="bil",
    force=True,
)

# ======================================================================
# Apply spectral indices
# ======================================================================

def write_out(arr, name):
    fout = data_folder_out / f"{file_name}_{name}.TIFF"
    if isinstance(arr, xr.DataArray):
        arr.squeeze(drop=True).transpose("latitude", "longitude").rio.to_raster(fout)
    elif isinstance(arr, np.ndarray):
        array2geotiff(arr, geodata, str(fout), gdal_driver="GTiff")

with performance_report(filename=daskreport_name):

    if "AUC" in index_list:
        write_out(f_AUC(img_array, 543, 583, img_bands, client), "AUC_proc")

    if "NDVI" in index_list:
        write_out(f_NDVI(img_array, 563, 695, img_bands, client), "NDVI_proc")

    if "ANMB" in index_list:
        write_out(f_ANMB(img_array, 543, 583, img_bands, client), "ANMB_proc")

    if "ANMB_CCA" in index_list:
        write_out(
            f_ANMB_CCA(
                img_array,
                w1=400, w2=800,
                w3=553, w4=573,
                bands=img_bands,
                client=client,
                plot_check=True,
            ),
            "ANMB_CCA_proc",
        )

    if "NDI" in index_list:
        write_out(f_NDI(img_array, 695, 494, img_bands, client), "NDI_proc")

    if "MPBI_75" in index_list:
        write_out(
            f_MPBI_75(img_array, 650, 700, 675, img_bands, client),
            "MPBI_75_proc",
        )

    if "GIT_THREEBAND_CHL" in index_list:
        write_out(
            f_GIT_THREE_BAND(
                img_array, img_bands,
                540, 560, 760, 800, 760, 800,
                client=client,
            ),
            "GIT_THREEBAND_CHL_proc",
        )

    if "GIT_THREEBAND_CAR" in index_list:
        write_out(
            f_GIT_THREE_BAND(
                img_array, img_bands,
                510, 520, 690, 710, 760, 800,
                client=client,
            ),
            "GIT_THREEBAND_CAR_proc",
        )

    if "GIT_THREEBAND_ANT" in index_list:
        write_out(
            f_GIT_THREE_BAND(
                img_array, img_bands,
                530, 570, 690, 710, 760, 800,
                client=client,
            ),
            "GIT_THREEBAND_ANT_proc",
        )

    if "CRI1" in index_list:
        write_out(f_CRI(img_array, 510, 550, img_bands, client), "CRI1_proc")

    if "CRI2" in index_list:
        write_out(f_CRI(img_array, 510, 670, img_bands, client), "CRI2_proc")

    if "TO" in index_list:
        write_out(f_TO(img_array, 550, 670, 700, 800, img_bands, client), "TO_proc")

    if "AUC" in index_list:
        write_out(f_AUC(img_array, 650, 700, img_bands, client), "AUC_proc")

    if "LAUC" in index_list:
        write_out(f_LAUC(img_array, 650, 700, img_bands, client), "LAUC_proc")

    if "ANCB" in index_list:
        write_out(f_ANCB(img_array, 650, 700, 681, img_bands, client), "ANCB_proc")

    if "PRI_canopy" in index_list:
        write_out(f_PRI(img_array, 531, 550, img_bands, client), "PRI_canopy")

    if "PRI_leaf" in index_list:
        write_out(f_PRI(img_array, 531, 570, img_bands, client), "PRI_leaf")

    if "triPRI" in index_list:
        write_out(f_triPRI(img_array, 490, 520, 545, img_bands, client), "triPRI")

    if "CCI" in index_list:
        write_out(f_CCI(img_array, 531, 645, img_bands, client), "CCI")

    if "ARI1" in index_list:
        write_out(f_ARI1(img_array, 550, 700, img_bands, client), "ARI1")

    if "ARI2" in index_list:
        write_out(f_ARI2(img_array, 550, 700, 800, img_bands, client), "ARI2")

    if "TVI" in index_list:
        write_out(f_TVI(img_array, 650, 700, 675, img_bands, client), "TVI")

    if "TTVI" in index_list:
        write_out(f_TTVI(img_array, 740, 783, 865, img_bands, client), "TTVI")

    if "PSRI" in index_list:
        write_out(f_PSRI(img_array, 500, 678, 750, img_bands, client), "PSRI")

    if "SIPI" in index_list:
        write_out(f_SIPI(img_array, 445, 680, 800, img_bands, client), "SIPI")

    if "RGRI" in index_list:
        write_out(f_RGRI(img_array, 699, 599, img_bands, client), "RGRI")

    if "Car_ratio" in index_list:
        write_out(f_RGRI(img_array, 570, 515, img_bands, client), "Car_ratio")

    if "PRI_norm" in index_list:
        write_out(
            f_PRI_norm(img_array, 531, 570, 670, 700, 800, img_bands, client),
            "PRI_norm",
        )

    if "PSSRb" in index_list:
        write_out(f_SR(img_array, 652, 800, img_bands, client), "PSSRb")

    if "IOW2" in index_list:
        write_out(f_IOW2(img_array, 1126, 1193, img_bands, client), "IOW2")

    if "NRI1" in index_list:
        write_out(f_NDI(img_array, 1567, 1584, img_bands, client), "NRI1")

    if "NRI2" in index_list:
        write_out(f_NDI(img_array, 1243, 1294, img_bands, client), "NRI2")

    if "REIP" in index_list:
        write_out(f_REIP(img_array, 670, 700, 740, 780, img_bands, client), "REIP")

    if "Datt_Cab" in index_list:
        write_out(f_Datt_Cab(img_array, 680, 710, 850, img_bands, client), "Datt_Cab")

    if "Datt_Ccar" in index_list:
        write_out(f_Datt_Car(img_array, 550, 708, 672, img_bands, client), "Datt_Ccar")

    if "SR_487_675" in index_list:
        write_out(f_SR(img_array, 487, 675, img_bands, client), "SR_487_675")

    if "SR_508_675" in index_list:
        write_out(f_SR(img_array, 508, 675, img_bands, client), "SR_508_675")

    if "SR_508_630" in index_list:
        write_out(f_SR(img_array, 508, 630, img_bands, client), "SR_508_630")

    if "NDI_517_449" in index_list:
        write_out(f_NDI(img_array, 449, 517, img_bands, client), "NDI_517_449")

    if "SD" in index_list:
        write_out(f_SD(img_array, 494, img_bands, client), "SD")


# %% TODO stack output


