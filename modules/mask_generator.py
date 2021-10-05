# -*- coding: utf-8 -*-
"""
Created on Wed Sep 30 17:34:12 2020

Produces masks of an image

@author: ecimoli
"""

##############################################################################
# IMPORT STATEMENTS

# import standard library modules
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import sys
import pylab
import spectral as spy
from spectral import imshow, view_cube
from pathlib import Path
import pandas as pd
import spectral.io.envi as envi
import scipy.io
import numpy.ma as ma

# %% import HSS modules

# select folder to import particular modules
sys.path.append(r'/modules')

import spectral_indices as spi
import import_export
import visualization as vis
import spectral_functions as specf
import spatial_functions as spatf

# %%
# define folder and file of image for which masks will be generated
data_folder_in = Path(r"D:\Tumba\hyperspec\subset_tumba")
img_file = data_folder_in / "subset_tumba_F1.bsq"  #
file_hdr = data_folder_in / "subset_tumba_F1.hdr"  #

# define output folders
data_folder_out = Path(r"D:\Tumba\hyperspec\subset_tumba\FD_outputs")
file_out = data_folder_out / "traits_indices.bsq"
hdr_out = data_folder_out / "traits_indices.hdr"

# define multi- (TIF file) or hyperspectral (ENVI file)

hyperspectral = True
multispectral = False
RGB = False

# %%

if hyperspectral:
    # import image and geodata from ENVI format
    img_array, alpha, GeoTransform, geodata, Projection, envi_data, hdr_data, img_bands, driver = import_export.read_array(
        str(img_file), str(file_hdr))
elif RGB:
    # import image and geodata from GeoTif format
    img_array, alpha, GeoTransform, Projection, driver = import_export.read_array(str(img_file))
    # create or import bands vector for GeoTif
    multi_bands = [455, 530, 600]  # define bands of standard RGB image.
else:
    # import image and geodata from GeoTif format
    img_array, alpha, GeoTransform, Projection, driver = import_export.read_array(str(img_file))
    # create or import bands vector for GeoTif
    multi_bands = [475, 560, 668, 717, 842]  # define bands of multispectral image.

# %%

# TODO create function form
# NDVI vegetation mask

NDVI_proc = spi.f_NDVI(spectral_array=img_array, bands=img_bands, w1=550, w2=800)  # 490:570  800:550  750:705
NDVI_mask = (NDVI_proc >= 0.4) & (NDVI_proc < 1)

# test mask single dimension
test_array = np.where(NDVI_mask, NDVI_proc, 0)
plt.imshow(test_array)

# test mask multiple dimensions
_, NDVI_mask_multi = np.broadcast_arrays(img_array, NDVI_mask[..., None])
xm = np.where(NDVI_mask_multi, img_array, 0)

# plot test
vis.img_view(xm, img_bands, 450, 550, 700)
vis.stats_view(xm, img_bands)

# %%
# TODO shadow mask algorithm's
# Shadows mask

# %% Classification mask

# %% Export mask products
