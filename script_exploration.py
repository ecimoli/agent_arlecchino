# -*- coding: utf-8 -*-
"""
Created on Wed Sep 30 17:34:12 2020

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
import spectral.io.envi as envi
import spectral as spy
from spectral import imshow, view_cube
from pathlib import Path

#%% import HSS modules 

# select folder to import particular modules
sys.path.append(r'C:\Users\ecimoli\github\HSS\modules')
sys.path.append(r'C:\Users\ecimoli\github\HSS\xr_array_based\xr_project')

# import HSS modules
import spectral_indices as spi
import imp_exp
import visualization as vis
import spectral_functions as spf

#%% import entire ENVI image data
# define working folders and files

# import hyperspectral image
data_folder = Path(r"E:\Tumbarumba\hyperspec\flight3\Pass1")
img_file = data_folder / "Tumba3_10789_13248_rad_geo_refl_crop.bsq" # 
file_hdr = data_folder / "Tumba3_10789_13248_rad_geo_refl_crop.hdr" #

# import multispectral image
data_folder = Path(r"E:\Tumbarumba\Micasense_RedEdge" ) # multispectral image
img_file = data_folder / "tumba_rededge_20190919_refl.tif" # 

# import RGB image
data_folder = Path(r"E:\Tumbarumba\P4_Orthos" ) # RGB image
img_file = data_folder / "190919_Tumba_Flight3_ortho.tif" # 

# # sea ice test
# img_file = ('E:\CE_tests/t4_paper_subset_long_2.dat')
# file_hdr = ('E:\CE_tests/t4_paper_subset_long_2.hdr')

# define output folders
file_out="C:/Users/emici/Downloads/data_tests/testing.bsq"
hdr_out="C:/Users/emici/Downloads/data_tests/testing.hdr"

#import CSV dataframe spectra (non-imaging)


#%% import data

# # extract one band image array and geodata (useful for georeferenced images)
# img_array, geodata = imp_exp.read_GTiff(test_file_raw, gdal_driver='GTiff')

# import image and geodata from ENVI format
img_array, alpha, GeoTransform, Projection, envi_data, hdr_data, bands, driver = imp_exp.read_array(str(img_file), str(file_hdr))

# import image and geodata from GeoTif format
img_array, alpha, GeoTransform, Projection, driver = imp_exp.read_array(str(img_file))

# create or import bands vector for GeoTif
bands = [475, 560, 668, 717, 842] # define bands of multispectral image.

#%% clear outliers / convert nans

img_array[img_array > 1] = 1
img_array[img_array < 0] = 0

#%% basic visualization and statistics

vis.img_view(img_array,bands,450,650,750) # need to add bands into plot (maximun of three for composite)

vis.stats_view(img_array,bands)

#%% crop array dimensions

# select wavelength range of interest
minb=min(bands, key=lambda x:abs(x-400))
maxb=min(bands, key=lambda x:abs(x-800))
minbi=bands.index(minb)
maxbi=bands.index(maxb)

# crop image array subsection with bands
img_array=envi_data[:, :, minbi:maxbi] # here select pixels to be kept

# crop bands vector
bands = bands[minbi:maxbi]
    
#%% spectra pre-processing

smooth = spf.f_savgol(img_array,bands,3,1)
vis.stats_view(img_array,bands)

continuum_removed = spf.f_continuum_remove(img_array, bands, 0.2,0)
vis.stats_view(continuum_removed,bands)

#%% Apply trait indices

# apply a specific index from the indices module (no georeferencing)
# NDVI 
import visualization as vis
NDVI_proc = spi.f_NDVI(img_array,bands,650,750)
vis.proc_view(NDVI_proc,-1,1)

# THREE_Band_CHL
THREEBAND_CHL_proc = spi.f_THREE_BAND(img_array,bands,540,560,760,800,760,800)
vis.proc_view(THREEBAND_CHL_proc)
 
# THREE_Band_CAR
THREEBAND_CAR_proc = spi.f_THREE_BAND(img_array,bands,510,520,690,710,760,800)
vis.proc_view(THREEBAND_CAR_proc)
 
# THREE_Band_ANT
THREEBAND_ANT_proc = spi.f_THREE_BAND(img_array,bands,530,570,690,710,760,800)
vis.proc_view(THREEBAND_ANT_proc)
 
# MTVI2 (or MCARI2)
MTVI2_proc = spi.f_MTVI2(img_array,bands,550,670,800)
vis.proc_view(THREEBAND_ANT_proc)

# TO   
TO_proc = spi.f_TO(img_array,bands,550,670,700,800)
vis.proc_view(THREEBAND_ANT_proc)


#%% Ouput files

# output in ENVI format without georeferencing

envi.save_image(hdr_out, img_array, dtype=np.float32, ext='bsq',interleave='bsq')

# output modified single band georeferenced image data in geoTIF or other GDAL formats

imp_exp.array2raster(img_array, geodata, file_out, gdal_driver='GTiff')

# output a hyperspectral or multispectral image with georeferencing

imp_exp.array2array(img_array, GeoTransform, Projection, file_out, driver)
