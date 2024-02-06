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


# %% import entire ENVI image data
# define working folders and files

# define folder and file of hyperspectral image
folder_in = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_transects\2019_transect_6\CE2019_t6_forward_2019-11-24_10-28-11\proc_chunks")
file_name = "6_after_dark_chunk"
spectra_file = folder_in / str(file_name + ".bil") #
hdr_file = folder_in / str(file_name + ".hdr") #

# define folder and file reference vector to normalize image
ref_folder_in = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_transects\2019_transect_6\CE2019_t6_forward_2019-11-24_10-28-11\proc_chunks")
ref_file = ref_folder_in / "after_dark_zone.csv"

# define output folders
# create output folder in case not existent
if not os.path.exists(os.path.join(folder_in, 'out_'+ file_name)):
    os.mkdir(os.path.join(folder_in, 'out_'+ file_name))

data_folder_out = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_transects\2019_transect_6\CE2019_t6_forward_2019-11-24_10-28-11\proc_chunks\out_"+ file_name)

daskreport_name = folder_in / 'dask-report.html'

# name of the preprocessed file output
proc_hdr_file = folder_in / str("trs_" + file_name + ".hdr")

# %%
# open xarray with chunks creates a dask array
img_array = load_envi_rioxr(hdr_file, spectra_file, band=1, x=300, y=300, x_label='x', y_label='y')
img_bands = img_array.coords[
    'wavelength'].values  # creates a wavelengths vector array for compatibility with other functions
if img_array.rio.crs == None:
    img_array.rio.write_crs("epsg:3857", inplace=True)
else:
    None


x = sklearn_flatten(img_array)

rgb(ds,
    bands=['nbart_swir_2', 'nbart_nir_2', 'nbart_red_edge_1'],
    col='time',
    col_wrap=3)