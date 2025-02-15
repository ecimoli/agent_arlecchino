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
folder_in = Path(r"I:\Saroma_data\FX17\REFL\refl_cores")
file_name = "rescan_reflec_eartificial_embedded_2025-02-03_17-06-00"
spectra_file = folder_in / str(file_name + ".RAW") #
hdr_file = folder_in / str(file_name + ".hdr") #

# import image and geodata from ENVI format into a numpy array
img_array, alpha, GeoTransform, geodata, Projection, envi_data, hdr_data, img_bands, \
    driver = read_array(str(spectra_file), str(hdr_file))

# define folder and file reference vector to normalize image BLUE
ref_folder_in = Path(r"I:\Saroma_data\FX17\reference_spectra")
ref_file = ref_folder_in / "ref_trans.csv"

# define output folders
# create output folder in case not existent
if not os.path.exists(os.path.join(folder_in, 'out_refl')):
    os.mkdir(os.path.join(folder_in, 'out_refl'))

data_folder_out = Path(r"I:\Saroma_data\FX17\REFL\refl_cores")


# name of the preprocessed file output
proc_hdr_file = folder_in / str("refl_" + file_name + ".hdr")

ref_spectra = pd.read_csv(ref_file, sep=',', index_col=0)
norm_img_array = ref_norm_xr(img_array, ref_spectra, dim=None)
plt.figure()
norm_img_array.isel(wavelength=80).plot()
ref_spectra.plot()
img_array.isel(longitude=5, latitude=5).plot()
norm_img_array.isel(longitude=5, latitude=5).plot()
img_array = norm_img_array