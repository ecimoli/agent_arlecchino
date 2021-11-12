# -*- coding: utf-8 -*-
"""
Created on Wed Oct 14 14:30:23 2020

@author: ecimoli
"""
import numpy as np
import pandas as pd
import xarray as xr

import numpy as np
import math

import pandas as pd
import xarray as xr
from dask.distributed import Client, progress
import rioxarray as rio

from modules_np.spectral_functions import spectra_crop, continuum_removal
#%%

# def
# # C(origin) categoraical data cla
#     model = ols('kCal ~ Fat', food)
#     model = model.fit()
#%% ##########################################################################

# pearson correlation surface

#%% ##########################################################################
def apply_linear_reg(img_proc, alpha, beta, client=None):
    """
    Apply a linear regression to a processed image such an index proc
    """
    if isinstance(img_proc, xr.DataArray):
        equation = alpha + img_proc * beta
        value_img = client.compute(equation)
        value_img_xda = value_img.result()
        value_img_xda.rio.write_crs(img_proc.rio.crs, inplace=True)
        value_img_xda.rio.update_encoding(img_proc.encoding, inplace=True)
        return value_img
    elif isinstance(img_proc, np.ndarray) or isinstance(img_proc, pd.DataFrame):
        value_img = alpha + img_proc * beta
        return value_img


#%% ##########################################################################

#%% ##########################################################################

#%% ##########################################################################