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
