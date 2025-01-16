# -*- coding: utf-8 -*-
"""
Created on Wed Oct 14 14:30:23 2020

@author: ecimoli
"""
import numpy as np
import pandas as pd
import xarray as xr
import math
import numpy as np
import pandas as pd
import xarray as xr
from dask.distributed import Client, progress
import rioxarray as rio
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
    result = alpha + img_proc * beta

    if isinstance(img_proc, xr.DataArray):
        if client is None:
            raise ValueError("A Dask client is required for xarray.DataArray inputs.")
        client.compute(result)
        result.rio.write_crs(img_proc.rio.crs, inplace=True)
        result.rio.update_encoding(img_proc.encoding, inplace=True)
    elif isinstance(img_proc, np.ndarray) or isinstance(img_proc, pd.DataFrame):
        pass
    else:
        raise TypeError("img_proc must be an xarray.DataArray, numpy.ndarray, or pandas.DataFrame.")

    return result

#%% ##########################################################################

#%% ##########################################################################

#%% ##########################################################################