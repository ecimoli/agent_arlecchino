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
import spectral as spy
from spectral import imshow, view_cube
from pathlib import Path
import pandas as pd
import spectral.io.envi as envi
import scipy.io

#%% import HSS modules 

# select folder to import particular modules
sys.path.append(r'C:\Users\ecimoli\gitlab\HSS\modules')

# import HSS modules
import spectral_indices as spi
import imp_exp
import visualization as vis
import spectral_functions as specf
import spatial_functions as spatf

#%% import entire ENVI image data
# define working folders and files

# define folder and file of  hyperspectral image
data_folder = Path(r"E:\Tumbarumba\hyperspec\flight3\Pass1")
img_file = data_folder / "Tumba3_10789_13248_rad_geo_refl_crop.bsq" # 
file_hdr = data_folder / "Tumba3_10789_13248_rad_geo_refl_crop.hdr" #

# define folder and file of  multispectral image
data_folder = Path(r"E:\Tumbarumba\Micasense_RedEdge" ) # multispectral image
img_file = data_folder / "tumba_rededge_20190919_refl.tif" # 

# define folder and file of  RGB image
data_folder = Path(r"E:\Tumbarumba\P4_Orthos" ) # RGB image
img_file = data_folder / "190919_Tumba_Flight3_ortho.tif" # 

# define output folders
file_out=r"E:\Tumbarumba\hyperspec\testing3.bsq"
hdr_out=r"E:\Tumbarumba\hyperspec\testing3.hdr"

# # define folder and file of CSV dataframe of spectra (non-imaging)
# data_folder = Path(r"R:\SET\Spatial Science\UAV\_data\Riveaux_HuonPine\20210107\Spectral_Evolution\2021_Jan_07_Riveaux_Creek_IRRAD_samples")
# spectra_file = data_folder / "Specim_FX10_sensor_riveaux_solar_irrad.csv" 

# # define folder and file of CSV dataframe samples related to spectra
# data_folder = Path(r"R:\SET\Spatial Science\UAV\_data\Riveaux_HuonPine\20210107\Spectral_Evolution\2021_Jan_07_Riveaux_Creek_IRRAD_samples")
# spectra_file = data_folder / "riveaux_solar_irrad.csv"

#%% import data

# # extract one band image array and geodata (useful for georeferenced images)
# img_array, geodata = imp_exp.read_GTiff(test_file_raw, gdal_driver='GTiff')

# import image and geodata from ENVI format
img_array, alpha, GeoTransform, Projection, envi_data, hdr_data, img_bands, driver = imp_exp.read_array(str(img_file), str(file_hdr))

# import image and geodata from GeoTif format
img_array, alpha, GeoTransform, Projection, driver = imp_exp.read_array(str(img_file))
# create or import bands vector for GeoTif
multi_bands = [475, 560, 668, 717, 842] # define bands of multispectral image.

# import CSV dataframe spectra (non-imaging)
spectra_df = pd.read_csv(spectra_file, sep=',', index_col=0)
spec_array = spectra_df.to_numpy()
spec_bands = list(spectra_df.index.values)
spec_samples = list(spectra_df.columns.values)

# import CSV dataframe of samples to relate to spectra
samples_df = pd.read_csv(spectra_file, sep=',', index_col=0)
samples_array = samples_df.to_numpy()
samples_rows = list(spectra_df.index.values)
samples_cols = list(spectra_df.columns.values)
    
#%% clear outliers / convert nans /negative noise
img_array[img_array > 1] = 1
img_array[img_array < 0] = 0.00001

#%% basic visualization and statistics
vis.img_view(img_array,img_bands,450,650,750) # need to add bands into plot (maximun of three for composite)
vis.stats_view(img_array,img_bands)

#%% crop array dimensions
img_array, img_bands = specf.f_spectra_crop(img_array,img_bands,400,800)  
img_array = spatf.f_pixel_crop(img_array,500,1500)

#%% spectra pre-processing

img_array = specf.f_savgol(img_array,img_bands,5,1)
vis.stats_view(img_array,img_bands) 
 
img_array = specf.f_continuum_removal(img_array,img_bands)
vis.stats_view(img_array,img_bands)

#%% binning

img_array, img_bands = specf.f_spectral_bin(img_array,img_bands,bin_size)


#%% Apply trait indices

# apply a specific index from the indices module (no georeferencing)


#%% SPECTRAL INDICES

# General Greenness 
# NDVI 
NDI_proc = spi.f_NDI(spectral_array=img_array,bands=img_bands,w1=680,w2=750) 
vis.proc_view(NDI_proc,-1,1)

# MSAVI2
MSAVI2_proc = spi.f_MSAVI2(img_array,img_bands,670,800)
vis.proc_view(MSAVI2_proc,-1,1)

#Chlorophylls
# THREE_Band_CHL
GIT_THREEBAND_CHL_proc = spi.f_GIT_THREE_BAND(img_array,img_bands,540,560,760,800,760,800)
vis.proc_view(GIT_THREEBAND_CHL_proc, -1, 1)

#Carotenoids
# THREE_Band_CAR
GIT_THREEBAND_CAR_proc = spi.f_GIT_THREE_BAND(img_array,img_bands,510,520,690,710,760,800)
vis.proc_view(GIT_THREEBAND_CAR_proc)

# CRI1
CRI1_proc = spi.f_CRI(img_array,img_bands,508,548)
# Carotenoid Reflectance Index 1 CRI1 (1/r508)  (1/r548) Gitelson et al. (2002)

# CRI2
CRI2_proc = spi.f_CRI(img_array,img_bands,508,698)
# Carotenoid Reflectance Index 2 CRI2 (1/r508)  (1/r698) Gitelson et al. (2002)

# TO   
TO_proc = spi.f_TO(img_array,img_bands,550,670,700,800)
vis.proc_view(TO_proc)

#LAUC
LAUC_proc = spi.f_LAUC(img_array,img_bands,650,700)
vis.proc_view(LAUC_proc,-2,2)

# ANMB
ANMB_proc = spi.f_ANMB(img_array,img_bands,650,700)
vis.proc_view(ANMB_proc,20,32)

# ANCB
ANCB_proc = spi.f_ANCB(img_array,img_bands,650,700,675)
vis.proc_view(ANCB_proc,20,45)

# PRI_canopy
PRI_proc = spi.f_PRI(img_array,img_bands,531,550)
vis.proc_view(PRI_proc,0,0.05)

# PRI_leaf
PRI_proc = spi.f_PRI(img_array,img_bands,531,570)
vis.proc_view(PRI_proc,0,0.5)

# CCI_leaf
CCI_proc = spi.f_CCI(img_array,img_bands,531,645):

# Anthocyanins
# GIT_THREE_Band_ANT (mARI)

ARI1_proc = spi.f_ARI1(img_array,img_bands,550,700)
vis.proc_view(ARI1_proc,0,150)

ARI2_proc  = spi.f_ARI2(img_array,img_bands,550,700,800)
vis.proc_view(ARI2_proc)

GIT_THREEBAND_ANT_proc = spi.f_GIT_THREE_BAND(img_array,img_bands,530,570,690,710,760,800)
vis.proc_view(GIT_THREEBAND_ANT_proc)

# triPRI
triPRI_proc = spi.f_triPRI(img_array,img_bands,490,520,545)
vis.proc_view(triPRI_proc,0,0.3)

# TVI
TVI_proc = spi.f_TVI(img_array,img_bands,650,700,675)
vis.proc_view(ANCB_proc,20,45)
  
# LAI  
# TTVI    
TTVI_proc = spi.f_TTVI(img_array,img_bands,740,783,865)
vis.proc_view(ANCB_proc,20,45)

# MTVI2 (or MCARI2)
MTVI2_proc = spi.f_MTVI2(img_array,img_bands,550,670,800)
vis.proc_view(MTVI2_proc)

# SENESCENCE
# PSRI
PSRI_proc = spi.f_PSRI(img_array,img_bands,500,678,750)   


 
#%% Output files

# output in ENVI format without georeferencing

imp_exp.array2envi(hdr_out, img_array, dtype=np.float32, ext='bsq',interleave='bsq')

# output modified single band georeferenced image data in geoTIF or other GDAL formats

imp_exp.array2geotiff(NDI_proc, GeoTransform, file_out, gdal_driver='GTiff')

# output a hyperspectral or multispectral image with georeferencing

imp_exp.array2geoenvi(img_array, GeoTransform, Projection, file_out, driver)

