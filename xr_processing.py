# -*- coding: utf-8 -*-
"""
Created on Tue Oct 20 19:43:56 2020

@author: ecimoli
"""

import xarray as xr
import numpy as np
import pandas as pd
import holoviews as hv
from sklearn import svm
import sklearn
from sklearn.model_selection import GridSearchCV
import visacc
import maskacc

# xarray method

hdr = read_header(test_file_hdr)

hdr = _process_envi_fields(test_dict)
    
cube = load_envi(test_file_hdr, test_file_raw, data_suffix = '.bsq')


# select based on coordinates
cube.sel(latitude=slice(39,40),longitute=slice(116,117),wavelength(400,700))

# visiualization holoviews 
cube =xarray.DataArray(...)
hv.image(cube.sel(wavelength=800,method='nearest'))


# complex visualization using holoview

%%opts Image [fontsize+{{'title':15, \'xlabel':15,'ylabel'15,'ticks':15}},\
              fig_size=350]
    ds = hv.Dataset(cube,vdims=['Value'])
    ds.to(hv.Image,kdims=['x','y'],dynamic=True)
    
    
    
cube = xr.open_dataarray(test_file_raw)