# -*- coding: utf-8 -*-
"""
Created on Wed Sep 30 17:34:12 2020

@author: ecimoli
"""

#%% set environment

# import standard library modules
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import sys	
import pylab
import spectral.io.envi as envi
import spectral as spy
from spectral import imshow, view_cube

#%% import HyperSpecCode modules 

#select folder to import particular modules
sys.path.append(r'C:/Users/emici/Documents/GitHub/HyperSpecCode')
sys.path.append(r'C:/Users/emici/Documents/GitHub/HyperSpecCode/xr_array_based')

# import modules
import spectral_indices as spi
import imp_exp
import vis

#%% import entire ENVI image data
# set path image data to be imported

# forest
test_file_raw=('C:/Users/emici/Downloads/data_tests/Samford3_16113_18658_rad_geo.bsq')
test_file_hdr=('C:/Users/emici/Downloads/data_tests/Samford3_16113_18658_rad_geo.hdr')

# forest single band
test_file_raw=('C:/Users/emici/Downloads/data_tests/testing.bsq')


test_file_raw=('G:/2019_Cape_Evans_data/2018-19_GIS_DEMs_Orthos/area_maps/under_SFM_2019_1_Ortho_GEO.tif')

# sea ice

test_file_raw=('C:/Users/emici/Dropbox/Sharing Groups/Arjun_sharing_Antarctic/t4_paper_subset_long_2.dat')
test_file_hdr=('C:/Users/emici/Dropbox/Sharing Groups/Arjun_sharing_Antarctic/t4_paper_subset_long_2.hdr')

#%% import data

# # extract one band image array and geodata (useful for georeferenced images)
# img_array, geodata = imp_exp.read_GTiff(test_file_raw, gdal_driver='GTiff')

# ENVI image and geodata
img_array, alpha, GeoTransform, Projection, envi_data, hdr_data, bands, driver = imp_exp.read_array(test_file_raw, test_file_hdr)

# Geotif image and geodata
img_array, alpha, GeoTransform, Projection, driver = imp_exp.read_array(test_file_raw)

# import XR array

load_envi(header_file, data_file = None, data_suffix = '.dat')

#%% vis

band_view(img_array,bands,450)

view = comp_view(img_array,bands,450,550,670)

#%% crop array dimensions

# select wavelength range of interest

minb=min(bands, key=lambda x:abs(x-400))
maxb=min(bands, key=lambda x:abs(x-850))
minbi=bands.index(minb)
maxbi=bands.index(maxb)

bands_str=bands_str[minbi:maxbi]
bands = bands[minbi:maxbi]

# extract subimage as a numpy array

img_array=envi_data[1500:2000, 1500:2000, minbi:maxbi]

img_array=envi_data[:, :, minbi:maxbi]

# from bounding boxes ROI


    
#%% normalization

#% by single vector


#%% Apply indices

# apply a specific index from the indices module (no georeferencing)
# NDVI 
NDVI_proc = spi.f_NDVI(img_array,bands,650,750)
plt.imshow(NDVI_proc, origin="lower", cmap='viridis', interpolation='nearest')
plt.colorbar()
plt.show()

# THREE_Band_CHL
THREEBAND_CHL_proc = spi.f_THREE_BAND(img_array,bands,540,560,760,800,760,800)
plt.imshow(THREEBAND_CHL_proc, origin="lower", cmap='viridis', interpolation='nearest')
plt.colorbar()
plt.show()

# THREE_Band_CAR
THREEBAND_CAR_proc = spi.f_THREE_BAND(img_array,bands,510,520,690,710,760,800)
plt.imshow(THREEBAND_CAR_proc, origin="lower", cmap='viridis', interpolation='nearest')
plt.colorbar()
plt.show()

# THREE_Band_ANT
THREEBAND_ANT_proc = spi.f_THREE_BAND(img_array,bands,530,570,690,710,760,800)
plt.imshow(THREEBAND_ANT_proc, origin="lower", cmap='viridis', interpolation='nearest')
plt.colorbar()
plt.show()

# MCARI
MCARI2_proc = spi.f_MCARI2(img_array,bands,550,670,800)
plt.imshow(MCARI2_proc, origin="lower", cmap='viridis', interpolation='nearest')
plt.colorbar()
plt.show()
    
#%%




#%% Ouput files

file_out="C:/Users/emici/Downloads/data_tests/testing.bsq"
hdr_out="C:/Users/emici/Downloads/data_tests/testing.hdr"

# output in ENVI format without georeferencing

envi.save_image(hdr_out, img_array, dtype=np.float32, ext='bsq',interleave='bsq')

# output modified single band georeferenced image data in geoTIF or other GDAL formats

geocode.array2raster(img_array, geodata, file_out, gdal_driver='GTiff')

# output a multidimensional array 

geocode.array2array(img_array, GeoTransform, Projection, file_out, driver)
