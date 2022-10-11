# -*- coding: utf-8 -*-
"""
@author:         Arko Lucieer
@organization:   TerraLuma (University of Tasmania)
@detail:         This script is an example of processing hyperspectral imagery with 
                 with xarray and dask for parallel processing and efficient memory management  
                 Note, this is poorly documented experimental code for testing only!                 
@created:        Wed 14 April 2021
@modified:       Wed 14 April 2021
@version:        0.1 (20210414

@change:         NA
"""

import os
#import json
import rasterio
#import requests
import matplotlib.pyplot as plt
import xarray as xr
import dask
from dask.distributed import Client
from dask.diagnostics import ProgressBar

pbar = ProgressBar()
pbar.register()

# dask web interface: http://distributed.dask.org/en/latest/web.html
#client = Client(processes=False)
#client

img_name = r'C:\Users\alucieer\Data\20190322_Swansea\hyperspec\flight2\pass4_rad_savgol_geo_refl2.bsq'

#src = rasterio.open(img_name)
#print(src.tags()) # dict of metadata for the whole array
#print(src.tags(1)) # same for band 1
#print(src.is_tiled)

# rasterio properties 
# https://automating-gis-processes.github.io/CSC18/lessons/L6/reading-raster.html
# https://rasterio.readthedocs.io/en/stable/quickstart.html
src = rasterio.open(img_name)
nbands = src.count
ncols = src.width
nrows = src.height
wavelengths = []

for b in range(nbands):
    w = src.tags(b+1).get('wavelength')
    wl = float(w)
    print(b+1, wl)
    wavelengths.append(wl)


# open carray with chunks creates a dask array
# read all bands, all columns, but only 100 rows at a time

ds = xr.open_rasterio(img_name, chunks={'band':nbands, 'x': ncols, 'y':100})
print(ds)
#ds = ds.to_dataset("hyper")
#ds.isel(band=102).hyper.plot(robust=True,cmap='viridis')

ds = ds.where(ds >= 0.0)
ds = ds.where(ds <= 1.0)

def ndvi_func(red,nir):
    ndvi = (nir-red)/(nir+red)
    return ndvi

#nir = ds.sel(band=103)
#red = ds.sel(band=68)

nir = ds.sel(band=30)
red = ds.sel(band=41)

ndvi = (nir-red)/(nir+red)
#ndvi2d = ndvi.squeeze()
result = ndvi.compute()

im = result.plot.imshow(cmap='viridis', vmin=-0.5, vmax=1)

plt.axis('equal')
plt.show()

#client = Client(processes=False)

