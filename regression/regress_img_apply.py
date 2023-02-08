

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
from specidx.hyperspec_idx_wrap import *
from modules.visual import *
from data_imp.xarray_imp import *
from modules.filters_xr import *
from modules.spec_func import *
from modules.utilities_xr import *

# %% Set directories prepare file
# select folder with traits GeoTIFF data
folder_in = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_transects\2019_transect_6\CE2019_t6_forward_2019-11-24_10-28-11\proc_chunks\out_1_light_chunk")

# define output folders
# create output folder in case not existent
if not os.path.exists(os.path.join(folder_in, 'out_regress')):
    os.mkdir(os.path.join(folder_in, 'out_regress'))

# select folder with traits GeoTIFF data
out_dir = folder_in + 'out_regress'


# select traits you are going to analyze
trait_1_file = str(folder_in / "triPRI_proc.TIFF")  #
trait_2_file = str(folder_in / "Datt_Cab.TIFF")  #
trait_3_file = str(folder_in / "GIT_THREEBAND_ANT_proc.TIFF")  #
# trait_4_file = str(in_dir / "Datt_Ccar.TIFF")  #
# ... add more traits if needed

for idx_proc:
    def apply_linear_reg(img_proc, alpha, beta, client=None):