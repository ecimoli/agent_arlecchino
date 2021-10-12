# -*- coding: utf-8 -*-
"""
Created on Wed Oct 14 14:30:23 2020

@author: ecimoli
"""

import numpy as np
import rasterio


# %% ##########################################################################

def pixel_crop(spectral_array, y1=None, y2=None, x1=None, x2=None):
    # y1 and y2 are the pixels along the y dimension of the image
    # x1 and x2 are the pixels along the y dimension of the image

    spectral_array = spectral_array[y1:y2, x1:x2, :]  # here select pixels to be kept

    return spectral_array
# %% ##########################################################################


# %% ##########################################################################


# %% ##########################################################################
