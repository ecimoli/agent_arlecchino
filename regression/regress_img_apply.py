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
from specidx.hyperspec_idx_wrap import *
from modules.visual import *
from data_imp.xarray_imp import *
from modules.filters_xr import *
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
in_dir = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_transects\selection\trs_9_1_coars_03_masked_full_RED_REMOVED_add")

# create output folder in case not existent
if not os.path.exists(os.path.join(in_dir, 'out')):
    os.mkdir(os.path.join(in_dir, 'out'))

# select folder and files names for the outputs
out_dir = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_transects\selection\trs_9_1_coars_03_masked_full_RED_REMOVED_add\out")

# Name files for the outputs
outfile_idx = str(out_dir / 'stacked_idx_RED_REMOVED.TIFF')
outfile_idx_norm = str(out_dir / 'stacked_traits_RED_REMOVED_norm.TIFF')
outfile_traits = str(out_dir / 'stacked_traits_RED_REMOVED.TIFF')

# select folder of regression models / coefficients
folder_in_models = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_transects\selection")
coeff_ln_file = folder_in_models / "coeff_ln.xlsx"
coeff_norm = pd.read_excel(coeff_ln_file, sheet_name='normal', index_col=0)
coeff_int = pd.read_excel(coeff_ln_file, sheet_name='integrated', index_col=0)

# create a dictionary of all imports
trait_files = {
    "trait_1": str(in_dir / "ANCB_proc.TIFF"),
    "trait_2": str(in_dir / "LAUC_proc.TIFF"),
    "trait_3": str(in_dir / "NDI_517_449_proc.TIFF"),
    "trait_4": str(in_dir / "CRI2_proc.TIFF"),
    "trait_5": str(in_dir / "SR_487_675_proc.TIFF"),
    "trait_6": str(in_dir / "SR_508_630_proc.TIFF"),
    "trait_7": str(in_dir / "PRI_leaf_proc.TIFF"),
    "trait_8": str(in_dir / "PRI_canopy.TIFF"),
    "trait_9": str(in_dir / "ANCB_507_556_proc.TIFF"),
    "trait_10": str(in_dir / "ANMB_507_556_proc.TIFF"),
    # ... add more traits if needed
}

# Load the GeoTIFF files into rioxarray DataArrays and store them in a dictionary
img_procs = {trait: rxr.open_rasterio(file) for trait, file in trait_files.items()}
from regression import regress_func

# %% index traits stack and normalized
# name the traits for plotting and analysis in the same order as above
trait_names = ['chl_a', 'SR', 'NDI', 'CRI', 'ANCB', 'PRI']

# select traits you are going to analyze
trait_1_file = str(in_dir / "ANCB_proc.TIFF")  #
trait_2_file = str(in_dir / "LAUC_proc.TIFF")  #
trait_3_file = str(in_dir / "SR_508_630_proc.TIFF")  #
trait_4_file = str(in_dir / "NDI_517_449_proc.TIFF")  #
trait_5_file = str(in_dir / "CRI2_proc.TIFF")  #
trait_6_file = str(in_dir / "ANCB_507_556_proc.TIFF")  #
trait_7_file = str(in_dir / "PRI_leaf_proc.TIFF")  #
# ... add more traits if needed replicating the same line


# load trait stack as Xarray format
GTiff_stack(trait_1_file, trait_2_file, trait_3_file, trait_4_file, trait_5_file, trait_6_file,  outfile=outfile_idx, model=trait_1_file)

# loads a copy of the stacked trait matrix
traits_xr = load_traits_rioxr(outfile_idx, traits=trait_names)

percentiles = (0.5, 99.5)

# normalizes trait values over the specifies min and max
traits_xr_norm = xr.apply_ufunc(normalise_traits_xr, traits_xr.groupby('traits'), dask='parallelized', keep_attrs=True,
                                kwargs={"percentiles": percentiles})

# outputs a copy of the normalized stacked trait matrix
traits_xr_norm.rio.to_raster(outfile_idx_norm)

#%% Apply relationships

for key, img in img_procs.items():
    if key in coeff_int.index:
        params = coeff_int.loc[key]
        # Extract parameters from the DataFrame row
        param1 = params['column_name1']  # replace 'column_name1' with your actual column name
        param2 = params['column_name2']  # replace 'column_name2' with your actual column name
        # ... add more parameters if needed

        # Apply the function with the parameters
        result = apply_linear_reg(img, param1, param2)  # replace 'func_to_apply' with your actual function

        # Do something with the result (e.g., store it back in the dictionary or in a new one)
        img_procs[key] = result

#chl-a
ANCB_Chla = apply_linear_reg(trait_1_file, alpha=-14.50269525, beta=0.54469678, client=None)
LAUC_Chla = apply_linear_reg(trait_2_file, alpha=0.36338677, beta=0.33151076, client=None)
LAUC_Chla = np.exp(LAUC_Chla)

#PCSC

#DDDT

#FUCO

regress_img_np = regress_img.data.squeeze()
regress_img.plot()

if isinstance(regress_img_np, np.ndarray):
    array2tiff(regress_img_np, file_out)
if isinstance(regress_img, xr.DataArray):
    regress_img.rio.to_raster(file_out)
elif isinstance(regress_img, np.ndarray):
    array2geotiff(regress_img, geodata, str(file_out), gdal_driver='GTiff')

# %% stacks traits tiffs together and normalize, also produces file in the outfile folder

# load trait stack as Xarray format
GTiff_stack(trait_1_file, trait_2_file, trait_3_file, outfile=outfile, model=trait_1_file)

traits_idx = load_traits_rioxr(outfile_idx, traits=trait_names)

# normalizes trait values over the specifies min and max
traits_xr_norm = xr.apply_ufunc(normalise_traits_xr, traits_xr.groupby('traits'), dask='parallelized', keep_attrs=True,
                                kwargs={"percentiles": percentiles})

# outputs a copy of the normalized stacked trait matrix
traits_xr_norm.rio.to_raster(outfile_norm)

# re-import import in dask array format
traits_xr = load_traits_rioxr(outfile_norm, traits=trait_names, band=band, x=x, y=y)

# re-chunk to fit all dimensions
traits_xr = traits_xr.chunk({'traits': len(trait_names)})

# generate voxel space to fit the data through, ndim is represented in dimension 1 of each array chunk
cells_xr = generate_ndcell_xr(n_cells, norm_min, norm_max, ndim=traits_xr.shape[0], trait_names=trait_names)


if isinstance(regress_img_np, np.ndarray):
    array2tiff(regress_img_np, file_out)
if isinstance(regress_img, xr.DataArray):
    regress_img.rio.to_raster(file_out)
elif isinstance(regress_img, np.ndarray):
    array2geotiff(regress_img, geodata, str(file_out), gdal_driver='GTiff')


