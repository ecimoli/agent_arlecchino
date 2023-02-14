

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

# %% Set directories prepare file
# select folder with traits GeoTIFF data
folder_in_img = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_transects\2019_transect_6\CE2019_t6_forward_2019-11-24_10-28-11\calibrations")

file_out = folder_in_img / 'regress_file_correct.tiff'

# select folder of regression models / coefficients
folder_in_models = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_transects\2019_transect_6\CE2019_t6_forward_2019-11-24_10-28-11\calibrations")

# select traits you are going to analyze
trait_1_file = str(folder_in_img / "LAUC_proc_new_dark.TIFF")  #
# trait_2_file = str(folder_in / "Datt_Cab.TIFF")  #
# trait_3_file = str(folder_in / "GIT_THREEBAND_ANT_proc.TIFF")  #
# trait_4_file = str(in_dir / "Datt_Ccar.TIFF")  #
# ... add more traits if needed

# Load the GeoTIFF file into a rioxarray DataArray
img_proc = rxr.open_rasterio(trait_1_file)

from regression import regress_func

regress_img = apply_linear_reg(img_proc, alpha=0.64, beta= 0.82, client=None)

regress_img = np.exp(regress_img)

regress_img_np = regress_img.data.squeeze()
regress_img.plot()

if isinstance(regress_img_np, np.ndarray):
    array2tiff(regress_img_np, file_out)
if isinstance(regress_img, xr.DataArray):
    regress_img.rio.to_raster(file_out)
elif isinstance(regress_img, np.ndarray):
    array2geotiff(regress_img, geodata, str(file_out), gdal_driver='GTiff')


