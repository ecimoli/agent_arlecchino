# -*- coding: utf-8 -*-
"""
Created on Wed Oct 14 14:30:23 2020

@author: ecimoli
"""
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

#%%
# K-means clustering

def Kmeans(spectral_array, class_n, iter_n):

    (class_array, center_clusters) = spy.kmeans(spectral_array, class_n, iter_n)

    return class_array, center_clusters
   

#%% ##########################################################################
# PCA

from data_imp.xarray_imp import *
from sklearn.decomposition import PCA

dir = Path(r"C:\Users\ecimoli\PycharmProjects\HSS\calib\inputs")

# define input image files within each folder
spectra_file = dir / "Rad_Cal_AK10_2x1_A25_3ms_2012-01-01_00-48-06.raw"  # import sphere DN raw data
hdr_file = dir / "Rad_Cal_AK10_2x1_A25_3ms_2012-01-01_00-48-06.hdr"  # import sphere DN raw data

# open xarray with chunks creates a dask array
img_array = load_envi_rioxr(hdr_file, spectra_file, band=1, x=300, y=300, x_label='longitude',
                            y_label='latitude')
img_bands = img_array.coords[
    'wavelength'].values  # creates a wavelengths vector array for compatibility with other functions

stacked = img_array.stack(desired=['longitude', 'latitude'])

pca = PCA(n_components=3)
pca.fit(stacked)

print('Relative variance in principal components:',
      pca.explained_variance_ratio_)


#%% ##########################################################################

# Spectral Angular Mapper (SAM)

#%% ##########################################################################

# Gaussian Maximum Likelihood Classification


#%% ##########################################################################

# Gaussian Maximum Likelihood Classification


#%% ##########################################################################

# Minimum Noise Fraction

#%% ##########################################################################

# successive projection algorithm (SPA)

#%% ##########################################################################

# competitive adaptive reweighted sampling (CARS)



