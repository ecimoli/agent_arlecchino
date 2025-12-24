# -*- coding: utf-8 -*-
"""
Apply linear regressions to spectral-index rasters (ENVI / GeoTIFF)

Author: Emiliano Cimoli
Created: Wed Sep 30 17:34:12 2020
"""

__version__ = "0.2"

# ======================================================================
# Imports
# ======================================================================

from pathlib import Path
import time
import numpy as np
import xarray as xr
import rioxarray as rxr
from dask.distributed import Client, performance_report

from data_imp.numpy_imp import *
from data_imp.xarray_imp import *
from modules.spec_func import *
from modules.utilities_xr import *
from regression.regress_func import apply_linear_reg

# ======================================================================
# Dask client
# ======================================================================

client = Client(processes=False)
print(client)
print(f"Dask dashboard: {client.dashboard_link}")

# ======================================================================
# Paths
# ======================================================================

in_dir  = Path(r"D:\K882A_HYPERSPECTRAL_DIVES\202311_selected_dives\spec_indices\out_CCA_rock_a")
out_dir = in_dir / "final_maps"
out_dir.mkdir(parents=True, exist_ok=True)

# ======================================================================
# Regression coefficients (alpha, beta)
# ======================================================================

regression_coeffs = {
    "MPB_a_MPBI_75_proc": (1776, 0),
    "MPB_b_MPBI_75_proc": (1776, 0),
    "MPB_c_main_MPBI_75_proc": (1776, 0),
    "MPB_d_MPBI_75_proc": (1776, 0),
    "MPB_e_main_MPBI_75_proc": (1776, 0),
    "SR_487_675_proc": (0.621, 0.693),
    "SR_508_675_proc": (0.633, 0.707),
    "SR_508_630_proc": (0.24, -0.28),
    "CCA_a_NDVI_proc": (0.20455, 0.00411),
    "CCA_a_ANMB_proc": (0.006, 0.03),
    "CCA_rock_a_AUC_proc": (0.0067, 0.031),
    "CCA_b_ANMB_proc": (0.06631, 0.025),
    "CCA_b_AUC_proc": (0.0067, 0.031),
    "LAUC_proc": (0.836, 0.7633),
    "PRI_car_proc": (6.63, -14.43),
    "CCA_rock_b_SD_proc": (37.946, 0.02692),
}

# ======================================================================
# Spatial coarsening (optional)
# ======================================================================

apply_coarsening = False
native_res_deg  = 0.000624
desired_res_deg = 0.001
res_ratio = int(np.ceil(desired_res_deg / native_res_deg))

# ======================================================================
# Output helper
# ======================================================================

def write_raster(da, outfile):
    da = da.squeeze(drop=True)
    if {"latitude", "longitude"}.issubset(da.dims):
        da = da.transpose("latitude", "longitude")
    da.rio.to_raster(outfile)

# ======================================================================
# Main loop
# ======================================================================

with performance_report(filename=out_dir / "dask-report.html"):

    for file in in_dir.glob("*proc.TIFF"):

        name = file.stem
        print(f"\nProcessing: {name}")
        t0 = time.perf_counter()

        # --------------------------------------------------------------
        # Load raster
        # --------------------------------------------------------------
        da = rxr.open_rasterio(file).sel(band=1)

        # --------------------------------------------------------------
        # Optional spatial coarsening
        # --------------------------------------------------------------
        if apply_coarsening:
            y_dim, x_dim = da.dims[-2:]
            da = da.coarsen(
                {y_dim: res_ratio, x_dim: res_ratio},
                boundary="pad"
            ).mean()

        # --------------------------------------------------------------
        # Get regression coefficients
        # --------------------------------------------------------------
        if name not in regression_coeffs:
            print(f"  → No regression coefficients defined, skipping.")
            continue

        alpha, beta = regression_coeffs[name]

        # --------------------------------------------------------------
        # Apply regression / scaling
        # --------------------------------------------------------------
        if "MPB" in name:
            result = da * alpha
        else:
            reg = apply_linear_reg(da, alpha=alpha, beta=beta, client=client)
            result = np.exp(reg) if name == "LAUC_proc" else reg

        # --------------------------------------------------------------
        # Output naming logic
        # --------------------------------------------------------------
        if "CCA" in name:
            prefix = "phycoerythrin_B"
        elif "PRI" in name:
            prefix = "PPC_PSC"
        else:
            prefix = "chla"

        out_file = out_dir / f"{prefix}_{name}_result.TIFF"

        # --------------------------------------------------------------
        # Write output
        # --------------------------------------------------------------
        write_raster(result, out_file)

        print(f"  → Done in {time.perf_counter() - t0:.2f} s")
        print(f"  → Saved: {out_file}")
