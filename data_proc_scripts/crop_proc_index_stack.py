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

import spectral_indices as spi
import imp_exp
import visualization as vis
import spectral_functions as specf
import spatial_functions as spatf

#%% import entire ENVI image data
# define working folders and files

# define folder and file of  hyperspectral image
data_folder_in = Path(r"D:\Tumba\hyperspec\flight1\Pass1")
img_file = data_folder_in / "Tumba1_pass1_rad_geo_refl_crop.bsq" # 
file_hdr = data_folder_in / "Tumba1_pass1_rad_geo_refl_crop.hdr" #

# define output folders
data_folder_out = Path(r"D:\Tumba\hyperspec\traits_indices")
file_out=r"D:\Tumba\hyperspec\traits_indices.bsq"
hdr_out=r"D:\Tumba\hyperspec\traits_indices.hdr"

# define mask folder 

# define multi- (TIF file) or hyperspectral (ENVI file)

hyperspectral = True

# select indices (tune wavelengths below)

# NDI = True 
# NDVI = True
MSAVI2 = True
GIT_THREEBAND_CHL = True
GIT_THREEBAND_CAR = True
GIT_THREEBAND_ANT = True
# CRI1 = True
# CRI2 = True
# TO = True
# LAUC = True
# ANMB = True
# ANCB = True
# PRI_canopy = True
# PRI_leaf = True
# triPRI = True
# CCI = True
# ARI1 = True
# ARI2 = True
# TVI = True
# TTVI = True
MTVI2 = True
# PSRI = True
# SIPI = True
# RGRI = True

#%% import data

if hyperspectral:
# import image and geodata from ENVI format
   img_array, alpha, GeoTransform, geodata, Projection, envi_data, hdr_data, img_bands, driver = imp_exp.read_array(str(img_file), str(file_hdr))

else: 
# import image and geodata from GeoTif format
    img_array, alpha, GeoTransform, Projection, driver = imp_exp.read_array(str(img_file))
    # create or import bands vector for GeoTif
    multi_bands = [475, 560, 668, 717, 842] # define bands of multispectral image.

#%% clear outliers / convert nans / negative noise
img_array[img_array > 1] = 1
img_array[img_array < 0] = 0.00001

#%% basic visualization and statistics
vis.img_view(img_array,img_bands,450,650,750) # need to add bands into plot (maximun of three for composite)
vis.stats_view(img_array,img_bands)

#%% crop array dimensions
img_array, img_bands = specf.f_spectra_crop(img_array,img_bands,400,810)  
# img_array = spatf.f_pixel_crop(img_array,500,1500)

#%% spectra pre-processing

# img_array = specf.f_savgol(img_array,img_bands,5,1)
# vis.stats_view(img_array,img_bands) 

#%% APPLY SPECTRAL INDICES

if NDI:
# NDI 
    NDI_proc = spi.f_NDI(spectral_array=img_array,bands=img_bands,w1=680,w2=750) 
    vis.proc_view(NDI_proc,-1,1)
    file_out= data_folder_out / "NDI_proc" # 
    imp_exp.array2geotiff(NDI_proc, geodata, str(file_out), gdal_driver='GTiff')

if NDVI:
# NDVI 
    NDVI_proc = spi.f_NDVI(spectral_array=img_array,bands=img_bands,w1=680,w2=750)
    vis.proc_view(NDVI_proc,-1,1)
    file_out= data_folder_out / "NDVI_proc" # 
    imp_exp.array2geotiff(NDVI_proc, geodata, str(file_out), gdal_driver='GTiff')

if MSAVI2:
# MSAVI2
    MSAVI2_proc = spi.f_MSAVI2(img_array,img_bands,670,800)
    vis.proc_view(MSAVI2_proc,-1,1)
    file_out= data_folder_out / "MSAVI2_proc" # 
    imp_exp.array2geotiff(MSAVI2_proc, geodata, str(file_out), gdal_driver='GTiff')

if GIT_THREEBAND_CHL:
# THREE_Band_CHL
    GIT_THREEBAND_CHL_proc = spi.f_GIT_THREE_BAND(img_array,img_bands,540,560,760,800,760,800)
    vis.proc_view(GIT_THREEBAND_CHL_proc,-1,1)
    file_out= data_folder_out / "GIT_THREEBAND_CHL_proc" # 
    imp_exp.array2geotiff(GIT_THREEBAND_CHL_proc, geodata, str(file_out), gdal_driver='GTiff')

if GIT_THREEBAND_CAR:
# THREE_Band_CAR
    GIT_THREEBAND_CAR_proc = spi.f_GIT_THREE_BAND(img_array,img_bands,510,520,690,710,760,800)
    vis.proc_view(GIT_THREEBAND_CAR_proc,-1,1)
    file_out= data_folder_out / "GIT_THREEBAND_CAR_proc" # 
    imp_exp.array2geotiff(GIT_THREEBAND_CAR_proc, geodata, str(file_out), gdal_driver='GTiff')

if GIT_THREEBAND_ANT:
# THREE_Band_ANT
    GIT_THREEBAND_ANT_proc = spi.f_GIT_THREE_BAND(img_array,img_bands,530,570,690,710,760,800)
    vis.proc_view(GIT_THREEBAND_ANT_proc,-1,1)
    file_out= data_folder_out / "GIT_THREEBAND_ANT_proc" # 
    imp_exp.array2geotiff(GIT_THREEBAND_ANT_proc, geodata, str(file_out), gdal_driver='GTiff')

if CRI1:
# CRI1
    CRI1_proc = spi.f_CRI(img_array,img_bands,508,548)
    vis.proc_view(CRI1_proc,-1,1)
    file_out= data_folder_out / "CRI1_proc" # 
    imp_exp.array2geotiff(CRI1_proc, geodata, str(file_out), gdal_driver='GTiff')

if CRI2:
# CRI2
    CRI2_proc = spi.f_CRI(img_array,img_bands,508,698)
    vis.proc_view(CRI2_proc,-1,1)
    file_out= data_folder_out / "CRI2_proc" # 
    imp_exp.array2geotiff(CRI2_proc, geodata, str(file_out), gdal_driver='GTiff')

if TO :
# TO   
    TO_proc = spi.f_TO(img_array,img_bands,550,670,700,800)
    vis.proc_view(TO_proc,-1,1)
    file_out= data_folder_out / "TO_proc" # 
    imp_exp.array2geotiff(TO_proc, GeoTransform, str(file_out), gdal_driver='GTiff')

if LAUC:
# LAUC
    LAUC_proc = spi.f_LAUC(img_array,img_bands,650,700)
    vis.proc_view(LAUC_proc,-1,1)
    file_out= data_folder_out / "LAUC_proc" # 
    imp_exp.array2geotiff(LAUC_proc, geodata, str(file_out), gdal_driver='GTiff')

if ANMB:
# ANMB
    ANMB_proc = spi.f_ANMB(img_array,img_bands,650,700)
    vis.proc_view(ANMB_proc,-1,1)
    file_out= data_folder_out / "ANMB_proc" # 
    imp_exp.array2geotiff(ANMB_proc, geodata, str(file_out), gdal_driver='GTiff')

if ANCB:
# ANCB
    ANCB_proc = spi.f_ANCB(img_array,img_bands,650,700,675)
    vis.proc_view(ANCB_proc,-1,1)
    file_out= data_folder_out / "ANCB_proc" # 
    imp_exp.array2geotiff(ANCB_proc, geodata, str(file_out), gdal_driver='GTiff')

if PRI_canopy:
# PRI_canopy
    PRI_canopy_proc = spi.f_PRI(img_array,img_bands,531,550)
    vis.proc_view(PRI_canopy,-1,1)
    file_out= data_folder_out / "PRI_canopy" # 
    imp_exp.array2geotiff(PRI_canopy, geodata, str(file_out), gdal_driver='GTiff')
    
if PRI_leaf:
# PRI_leaf
    PRI_leaf_proc = spi.f_PRI(img_array,img_bands,531,570)
    vis.proc_view(PRI_leaf_proc,-1,1)
    file_out= data_folder_out / "PRI_leaf_proc" # 
    imp_exp.array2geotiff(PRI_leaf_proc, geodata, str(file_out), gdal_driver='GTiff')

if triPRI:
# triPRI
    triPRI_proc = spi.f_triPRI(img_array,img_bands,490,520,545)
    vis.proc_view(triPRI_proc,-1,1)
    file_out= data_folder_out / "triPRI_proc" # 
    imp_exp.array2geotiff(triPRI_proc, geodata, str(file_out), gdal_driver='GTiff')

if CCI:
# CCI_leaf
    CCI_proc = spi.f_CCI(img_array,img_bands,531,645)
    vis.proc_view(CCI_proc,-1,1)
    file_out= data_folder_out / "CCI_proc" # 
    imp_exp.array2geotiff(CCI_proc, geodata, str(file_out), gdal_driver='GTiff')

if ARI1:
# ARI1 
    ARI1_proc = spi.f_ARI1(img_array,img_bands,550,700)
    vis.proc_view(ARI1_proc,-1,1)
    file_out= data_folder_out / "ARI1_proc" # 
    imp_exp.array2geotiff(ARI1_proc, geodata, str(file_out), gdal_driver='GTiff')

if ARI2 :
# AR12 
    ARI2_proc  = spi.f_ARI2(img_array,img_bands,550,700,800)
    vis.proc_view(ARI2_proc,-1,1)
    file_out= data_folder_out / "ARI2_proc" # 
    imp_exp.array2geotiff(ARI2_proc, geodata, str(file_out), gdal_driver='GTiff')

if TVI:
# TVI
    TVI_proc = spi.f_TVI(img_array,img_bands,650,700,675)
    vis.proc_view(TVI_proc,-1,1)
    file_out= data_folder_out / "TVI_proc" # 
    imp_exp.array2geotiff(TVI_proc, geodata, str(file_out), gdal_driver='GTiff')

if TTVI:
# TTVI    
    TTVI_proc = spi.f_TTVI(img_array,img_bands,740,783,865)
    vis.proc_view(TTVI_proc,-1,1)
    file_out= data_folder_out / "TTVI_proc" # 
    imp_exp.array2geotiff(TTVI_proc, geodata, str(file_out), gdal_driver='GTiff')

if MTVI2:
# MTVI2 (or MCARI2)
    MTVI2_proc = spi.f_MTVI2(img_array,img_bands,550,670,800)
    vis.proc_view(MTVI2_proc,-1,1)
    file_out= data_folder_out / "MTVI2_proc" # 
    imp_exp.array2geotiff(MTVI2_proc, geodata, str(file_out), gdal_driver='GTiff')

if PSRI:
# PSRI
    PSRI_proc = spi.f_PSRI(img_array,img_bands,500,678,750) 
    vis.proc_view(PSRI_proc,-1,1)
    file_out= data_folder_out / "PSRI_proc" # 
    imp_exp.array2geotiff(PSRI_proc, GeoTransform, str(file_out), gdal_driver='GTiff')

if SIPI:
# SIPI
    SIPI_proc = spi.f_SIPI(img_array,img_bands,445,680,800)
    vis.proc_view(SIPI_proc,-1,1)
    file_out= data_folder_out / "SIPI_proc" # 
    imp_exp.array2geotiff(SIPI_proc, geodata, str(file_out), gdal_driver='GTiff')

if RGRI:
# RGRI
    RGRI_proc = spi.f_RGRI(img_array,img_bands,699,599)
    vis.proc_view(RGRI_proc,-1,1)
    file_out= data_folder_out / "RGRI_proc" # 
    imp_exp.array2geotiff(RGRI_proc, geodata, str(file_out), gdal_driver='GTiff')


#%% output stack file

# output in ENVI format without georeferencing

imp_exp.array2envi(hdr_out, img_array, dtype=np.float32, ext='bsq',interleave='bsq')

# output modified single band georeferenced image data in geoTIF or other GDAL formats

imp_exp.array2geotiff(NDI_proc, GeoTransform, file_out, gdal_driver='GTiff')

# output a hyperspectral or multispectral image with georeferencing

imp_exp.array2geoenvi(img_array, GeoTransform, Projection, file_out, driver)

