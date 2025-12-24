
"""
Created on Wed Sep 30 17:34:12 2020

Code to apply any spectral index to an RGB, multispectral or hyperspectral image

@author: ecimoli
"""
__version__ = '0.1'

from dask.distributed import Client

import numpy as np
from dask.distributed import performance_report
from data_imp.numpy_imp import *
from regression.regress_func import apply_linear_reg
from modules.spec_func import *
from modules.utilities_xr import *
from regression import regress_func
import rioxarray as rxr
from dask.distributed import Client
from diversity.data_manager import *
from diversity.div_algorithms import *
from data_imp.xarray_imp import *

#%%
client = Client(processes=False)
print(client)
print("Open browser and enter the following URL for Dask dashboard: " + str(client.dashboard_link))
t0 = time.perf_counter()
# Set input and output directories
in_dir = Path(r"E:\sympagic_types_UHI\output_melosira")
out_dir = in_dir / "output"
out_dir.mkdir(parents=True, exist_ok=True)

# Define linear regression coefficients for each trait
regression_coeffs = {
    # "MPB_a_MPBI_75_proc": (1407, 0),
    # "MPB_b_MPBI_75_proc": (1407, 0),
    # "MPB_c_main_MPBI_75_proc": (1407, 0),
    # "MPB_d_main_large_MPBI_75_proc": (1407, 0),
    # "MPB_e_main_MPBI_75_proc": (1407, 0),
    "SR_487_675_proc": (0.621, 0.693),
    "SR_508_675_proc": (0.633, 0.707),
    "SR_508_630_proc": (0.24, -0.28),
    # "CCA_rock_a_ANMB_proc": (0.06631, 0.02692), # 0.00678 0.03139
    "LAUC_proc": (0.836, 0.7633),
    "PRI_car_proc": (6.63, -14.43),
    # Add more filename: (alpha, beta) pairs if needed
}

# Define coarsening option
spatial_res = 1  # Set to 1 to activate coarsening
native_res = 0.000624
desired_res = 0.002
res_ratio = int(np.ceil(desired_res / native_res))

# Loop through all files in directory containing 'proc' in name
for file in in_dir.glob("*proc.TIFF"):
    name = file.stem
    print(f"Processing: {name}")

    # Load raster
    da = rxr.open_rasterio(file).sel(band=1)

    # Optionally coarsen the image
    if spatial_res == 1:
        dims = list(da.dims)
        if len(dims) >= 2:
            spatial_dims = dims[-2:]  # usually ('y', 'x') or similar
            da = da.coarsen({spatial_dims[0]: res_ratio, spatial_dims[1]: res_ratio}, boundary="pad").mean()

        # Get regression coefficients or skip if not defined
    if name in regression_coeffs:
        alpha, beta = regression_coeffs[name]
    else:
        print(f"Warning: No regression coefficients for {name}, skipping.")
        continue

    # Apply regression or scaling
    t0 = time.perf_counter()
    if "MPB" in name:
        chla_result = da * alpha  # Use alpha as scale factor for MPB traits
    else:
        reg_result = apply_linear_reg(da, alpha=alpha, beta=beta, client=client)
        chla_result = np.exp(reg_result) if name == "LAUC_proc" else reg_result

    # Save result
    if "CCA" in name:
        prefix = "phycoerythrin_B_"
    elif "PRI" in name:
        prefix = "PPC_PSC"
    else:
        prefix = "chla"
    out_file = out_dir / f"{prefix}_{name}_result.TIFF"
    chla_result.rio.to_raster(out_file)

    t1 = time.perf_counter()
    print(f"Finished {name} in {t1 - t0:.2f} seconds. Saved to {out_file}")

