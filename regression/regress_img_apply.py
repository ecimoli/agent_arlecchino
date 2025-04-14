# -*- coding: utf-8 -*-
"""
Created on Wed Sep 30 17:34:12 2020

Code to apply any spectral index to an RGB, multispectral or hyperspectral image

@author: ecimoli
"""
__version__ = '0.1'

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

# %% Set directories prepare file
# select folder with traits GeoTIFF data
in_dir = Path(r"E:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_transects\selection_2\BR_out")

# create output folder in case not existent
if not os.path.exists(os.path.join(in_dir, 'out')):
    os.mkdir(os.path.join(in_dir, 'out'))

# select folder and files names for the outputs
out_dir = Path(r"E:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_transects\selection_2\BR_out\out")

# Name files for the outputs
outfile_idx = str(out_dir / 'stacked_idx_BR.TIFF')
outfile_idx_norm = str(out_dir / 'stacked_traits_BR_norm.TIFF')
outfile_traits = str(out_dir / 'stacked_traits_BR.TIFF')

# select folder of regression models / coefficients
folder_in_models = Path(r"E:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_transects\selection_2")
coeff_ln_file = folder_in_models / "coeff_ln.xlsx"
coeff_norm = pd.read_excel(coeff_ln_file, sheet_name='normal', index_col=0)
coeff_int = pd.read_excel(coeff_ln_file, sheet_name='integrated', index_col=0)

# create a dictionary of all imports
trait_files = {
    "NDI_517_449": str(in_dir / "NDI_517_449_proc.TIFF"),
    "CRI_510_670": str(in_dir / "CRI2_proc.TIFF"),
    "SR_487_675": str(in_dir / "SR_487_675_proc.TIFF"),
    "SR_508_630": str(in_dir / "SR_508_630_proc.TIFF"),
    "PRI_531_570": str(in_dir / "PRI_leaf_proc.TIFF"),

    # ... add more traits if needed
}

# Load the GeoTIFF files into rioxarray DataArrays and store them in a dictionary
img_procs = {trait: rxr.open_rasterio(file) for trait, file in trait_files.items()}
from regression import regress_func

# %% index traits stack and normalized
# name the traits for random_plotting and analysis in the same order as above
trait_names = ['LAUC', 'ANCB', 'SR', 'SR2', 'NDI',  'CRI', 'PRI', 'PRI2']

# select traits you are going to analyze
trait_1_file = str(in_dir / "LAUC_proc.TIFF")  # 2 Green
trait_2_file = str(in_dir / "ANCB_proc.TIFF")  #
trait_3_file = str(in_dir / "SR_508_630_proc.TIFF")  # 1
trait_4_file = str(in_dir / "SR_487_675_proc.TIFF")  #
trait_5_file = str(in_dir / "NDI_487_675_proc.TIFF")  #
trait_6_file = str(in_dir / "CRI2_proc.TIFF")  #
trait_7_file = str(in_dir / "PRI_leaf_proc.TIFF")  # 3
trait_8_file = str(in_dir / "PRI_canopy.TIFF")  # 3
# ... add more traits if needed replicating the same line

# load trait stack as Xarray format
GTiff_stack(trait_1_file, trait_2_file, trait_3_file, trait_4_file, trait_5_file, trait_6_file, trait_7_file, trait_8_file, outfile=outfile_idx, model=trait_1_file)

# loads a copy of the stacked trait matrix
traits_xr = load_traits_rioxr(outfile_idx, traits=trait_names)

percentiles = (0.5, 99.5)

# normalizes trait values over the specifies min and max
traits_xr_norm = xr.apply_ufunc(normalise_traits_xr, traits_xr.groupby('traits'), dask='parallelized', keep_attrs=True,
                                kwargs={"percentiles": percentiles})

# outputs a copy of the normalized stacked trait matrix
traits_xr_norm.rio.to_raster(outfile_idx_norm)

#%% Apply relationships

client = Client(processes=False)
print(client)
print("Open browser and enter the following URL for Dask dashboard: " + str(client.dashboard_link))
t0 = time.perf_counter()

# %% PCSC # TODO something wrong in this loop takes the wrong coefficients
# Initialize an empty dictionary to store the results
results_dict = {}

for key, img in img_procs.items():
    if key in coeff_int.index:
        params = coeff_int.loc[key]
        # Extract parameters from the DataFrame row
        param1 = params['pcsc_intercepts']  # replace 'column_name1' with your actual column name
        param2 = params['pcsc_coefs']  # replace 'column_name2' with your actual column name
        # ... add more parameters if needed

        # Apply the function with the parameters
        result = apply_linear_reg(img, param1, param2, client=client)  # replace 'func_to_apply' with your actual function

        # Store the result in the new dictionary
        results_dict[key] = result

        # Define the output file path
        file_out = out_dir / f"{key}_PCSC_result.TIFF"

        # Save the result as a GeoTIFF file
        result.rio.to_raster(file_out)

# %% dddt
# Initialize an empty dictionary to store the results
results_dict = {}

for key, img in img_procs.items():
    if key in coeff_int.index:
        params = coeff_int.loc[key]
        # Extract parameters from the DataFrame row
        param1 = params['dddt_intercepts']  # replace 'column_name1' with your actual column name
        param2 = params['dddt_coefs']  # replace 'column_name2' with your actual column name
        # ... add more parameters if needed

        # Apply the function with the parameters
        result = apply_linear_reg(img, param1, param2, client=client)  # replace 'func_to_apply' with your actual function

        # Store the result in the new dictionary
        results_dict[key] = result

        # Define the output file path
        file_out = out_dir / f"{key}_DDDT_result.TIFF"

        # Save the result as a GeoTIFF file
        result.rio.to_raster(file_out)

# %% fuco
# Initialize an empty dictionary to store the results
results_dict_fuco = {}

for key, img in img_procs.items():
    if key in coeff_int.index:
        params = coeff_int.loc[key]
        # Extract parameters from the DataFrame row
        param1 = params['fuco_intercepts']  # replace 'column_name1' with your actual column name
        param2 = params['fuco_coefs']  # replace 'column_name2' with your actual column name
        # ... add more parameters if needed

        # Apply the function with the parameters
        result = apply_linear_reg(img, param1, param2, client=client)  # replace 'func_to_apply' with your actual function

        # Store the result in the new dictionary
        results_dict_fuco[key] = result

        # Define the output file path
        file_out = out_dir / f"{key}_FUCO_result.TIFF"

        # Save the result as a GeoTIFF file
        result.rio.to_raster(file_out)

# %% chl-a
file_out_chla_LAUC = out_dir / "chla_LAUC_result.TIFF"
file_out_chla_ANCB = out_dir / "chla_ANCB_result.TIFF"

trait_1 = traits_xr.sel(traits='LAUC')
trait_2 = traits_xr.sel(traits='ANCB')

# apply relationships
LAUC_Chla = np.exp(apply_linear_reg(trait_1, alpha=0.836, beta=0.7633, client=client))
# LAUC_Chla = np.exp(LAUC_Chla)
ANCB_Chla = apply_linear_reg(trait_2, alpha=-8.232, beta=0.371, client=client)

# export images
# LAUC_Chla = LAUC_Chla.transpose('latitude', 'longitude')
LAUC_Chla.rio.to_raster(file_out_chla_LAUC)
# ANCB_Chla = ANCB_Chla.transpose('latitude', 'longitude')
ANCB_Chla.rio.to_raster(file_out_chla_ANCB)

# time check
t1 = time.perf_counter()
tdiff = t1 - t0
print("It took %.3f second to read the file" % (tdiff))

# %% other attempt
# PCSC PRI
file_out_pcsc_PRI = out_dir / "pcsc_PRI_result.TIFF"

trait_1 = traits_xr.sel(traits='PRI')
# apply relationships
PRI_pcsc = np.exp(apply_linear_reg(trait_1, alpha=5.65, beta=-16.73, client=client))
PRI_pcsc.rio.to_raster(file_out_pcsc_PRI)

# PCSC SR
file_out_pcsc_SR = out_dir / "pcsc_SR_result.TIFF"

trait_1 = traits_xr.sel(traits='SR')
# apply relationships
SR_pcsc = np.exp(apply_linear_reg(trait_1, alpha=6.74, beta=-2.16, client=client))
SR_pcsc.rio.to_raster(file_out_pcsc_SR)


# DDDT 508 630
file_out_dddt_SR = out_dir / "dddt_SR_result.TIFF"

trait_1 = traits_xr.sel(traits='SR')
# apply relationships
SR_dddt = np.exp(apply_linear_reg(trait_1, alpha=2.74, beta=-1.12, client=client))
SR_dddt.rio.to_raster(file_out_dddt_SR)

#  DDDT PRI
file_out_dddt_PRI = out_dir / "dddt_PRI_result.TIFF"

trait_1 = traits_xr.sel(traits='PRI')
# apply relationships
PRI_dddt = np.exp(apply_linear_reg(trait_1, alpha=1.73, beta=-4.86, client=client))
PRI_dddt.rio.to_raster(file_out_dddt_PRI)

