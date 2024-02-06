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
import datacube
from sklearn.decomposition import PCA
from data_imp.xarray_imp import *
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from modules.filters_xr import *

# %% import entire ENVI image data
# define working folders and files

# define folder and file of hyperspectral image BLUE
folder_in = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_transects\2019_transect_3\CE2019_T3_BA4_panel_removal_2019-11-20_12-19-27\calibrations")
file_name = "CE2019_T3_BA4_panel_removal_2019-11-20_12-19-27_radiance"
spectra_file = folder_in / str(file_name + ".dat") #
hdr_file = folder_in / str(file_name + ".hdr") #

# define folder and file reference vector to normalize image BLUE
ref_folder_in = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_vertical_cores\15")
ref_file = ref_folder_in / "after_dark_zone.csv"

# define folder and file of hyperspectral image RED
folder_in = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_transects\2019_transect_3\CE2019_T3_BA4_panel_removal_2019-11-20_12-19-27\calibrations")
file_name = "CE2019_CTRL1_left_max_2019-11-15_16-59-58_radiance_ROI"
spectra_file = folder_in / str(file_name + ".dat") #
hdr_file = folder_in / str(file_name + ".hdr") #

# define folder and file reference vector to normalize image RED
ref_folder_in = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_vertical_cores\15")
ref_file = ref_folder_in / "after_dark_zone.csv"


# define output folders
# create output folder in case not existent
if not os.path.exists(os.path.join(folder_in, 'out_panel_removal')):
    os.mkdir(os.path.join(folder_in, 'out_panel_removal'))

data_folder_out = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_transects\out_panel_removal")
daskreport_name = folder_in / 'dask-report.html'

# name of the preprocessed file output
proc_hdr_file = folder_in / str("trs_" + file_name + ".hdr")
