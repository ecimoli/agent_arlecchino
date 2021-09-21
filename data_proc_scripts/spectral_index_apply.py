# -*- coding: utf-8 -*-
"""
Created on Wed Sep 30 17:34:12 2020

Code to apply any spectral index to an RGB, multispectral or hyperspectral image

@author: ecimoli
"""

##############################################################################
# IMPORT STATEMENTS

# import standard library modules
import math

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

# %% import HSS modules

# select folder to import particular modules
sys.path.append(r'C:\Users\ecimoli\gitlab\HSS\modules')

import spectral_indices as spi
import imp_exp
import visualization as vis
import spectral_functions as specf
import spatial_functions as spatf

# %% import entire ENVI image data
# define working folders and files

# define folder and file of  hyperspectral image
data_folder_in = Path(r"D:\Swansea\FX10\test_subsets_Swansea")
img_file = data_folder_in / "Swansea_test_subset.bsq"  #
file_hdr = data_folder_in / "Swansea_test_subset.hdr"  #

# define mask folder
mask_folder_in = Path(r"D:\Swansea\FX17\subsets")
mask_file = data_folder_in / "study_site_morning_INT_REFL.bsq"  #
mask_hdr = data_folder_in / "study_site_morning_INT_REFL.hdr"  #

# define output folders
data_folder_out = Path(r"D:\Swansea\FX10\test_subsets_Swansea\traits_tiff")
file_out = data_folder_out / "traits_indices.bsq"
hdr_out = data_folder_out / "traits_indices.hdr"

# define multi- (TIF file) or hyperspectral (ENVI file)

hyperspectral = True
multispectral = False
RGB = False

# select indices (tune wavelengths below)

NDI = True
NDVI = True
MSAVI2 = True
GIT_THREEBAND_CHL = True
GIT_THREEBAND_CAR = True
GIT_THREEBAND_ANT = True
CRI1 = True
CRI2 = True
TO = True
AUC = True
LAUC = True
ANMB = True
ANCB = True
PRI_canopy = True
PRI_leaf = True
triPRI = True
CCI = True
ARI1 = True
ARI2 = True
TVI = True
TTVI = True
MTVI2 = True
PSRI = True
SIPI = True
RGRI = True
PRI_norm = True

# Beyond visible

# LWVI_2 = True
# ANMB1450 = True
# ANMB1200 = True
# AUC1450 = True
# AUC1200 = True
# IOW2 = True

# %% import data
if hyperspectral:
    # import image and geodata from ENVI format
    img_array, alpha, GeoTransform, geodata, Projection, envi_data, hdr_data, img_bands, driver = imp_exp.read_array(
        str(img_file), str(file_hdr))

elif RGB:
    # import image and geodata from GeoTif format
    img_array, alpha, GeoTransform, Projection, driver = imp_exp.read_array(str(img_file))
    # create or import bands vector for GeoTif
    multi_bands = [455, 530, 600]  # define bands of standard RGB image.
else:
    # import image and geodata from GeoTif format
    img_array, alpha, GeoTransform, Projection, driver = imp_exp.read_array(str(img_file))
    # create or import bands vector for GeoTif
    multi_bands = [475, 560, 668, 717, 842]  # define bands of multispectral image.

# %% vegetation mask
NDVI_proc = spi.f_NDVI(spectral_array=img_array, bands=img_bands, w1=550, w2=800)  # 490:570  800:550  750:705
NDVI_mask = (NDVI_proc >= 0.5) & (NDVI_proc <= 1)
_, NDVI_mask_multi = np.broadcast_arrays(img_array, NDVI_mask[..., None])
img_array = np.where(NDVI_mask_multi, img_array, 0)

# %% apply mask / clear outliers / convert nans / negative noi
img_array = img_array + 0.05
img_array[img_array > 1] = 1
img_array[img_array <= 0] = math.nan

# %% crop array dimensions
img_array, img_bands = specf.f_spectra_crop(img_array, img_bands, 400, 850)

# %% spectra pre-processing
img_array = specf.f_savgol(img_array, img_bands, 3, 1)

# %% basic visualization and statistics
vis.img_view(img_array, img_bands, 450, 550, 700)  # need to add bands into plot (maximum of three for composite)
vis.stats_view(img_array, img_bands)

# %% APPLY SPECTRAL INDICES

if NDI:
    # NDI
    NDI_proc = spi.f_NDI(spectral_array=img_array, bands=img_bands, w1=587, w2=621)
    vis.proc_view(NDI_proc, -1, 1)
    file_out = data_folder_out / "NDI_proc.TIFF"  #
    imp_exp.array2geotiff(NDI_proc, geodata, str(file_out), gdal_driver='GTiff')

if NDVI:
    # NDVI
    NDVI_proc = spi.f_NDVI(spectral_array=img_array, bands=img_bands, w1=680, w2=800)  # 490:570  800:550  750:705
    vis.proc_view(NDVI_proc, -1, 1)
    file_out = data_folder_out / "NDVI_proc.TIFF"  #
    imp_exp.array2geotiff(NDVI_proc, geodata, str(file_out), gdal_driver='GTiff')

if MSAVI2:
    # MSAVI2
    MSAVI2_proc = spi.f_MSAVI2(img_array, img_bands, 670, 800)
    vis.proc_view(MSAVI2_proc, -1, 1)
    file_out = data_folder_out / "MSAVI2_proc.TIFF"  #
    imp_exp.array2geotiff(MSAVI2_proc, geodata, str(file_out), gdal_driver='GTiff')

if GIT_THREEBAND_CHL:
    # THREE_Band_CHL
    GIT_THREEBAND_CHL_proc = spi.f_GIT_THREE_BAND(img_array, img_bands, 540, 560, 760, 800, 760, 800)
    vis.proc_view(GIT_THREEBAND_CHL_proc, -1, 1)
    file_out = data_folder_out / "GIT_THREEBAND_CHL_proc.TIFF"  #
    imp_exp.array2geotiff(GIT_THREEBAND_CHL_proc, geodata, str(file_out), gdal_driver='GTiff')

if GIT_THREEBAND_CAR:
    # THREE_Band_CAR
    GIT_THREEBAND_CAR_proc = spi.f_GIT_THREE_BAND(img_array, img_bands, 510, 520, 690, 710, 760, 800)
    vis.proc_view(GIT_THREEBAND_CAR_proc, -1, 1)
    file_out = data_folder_out / "GIT_THREEBAND_CAR_proc.TIFF"  #
    imp_exp.array2geotiff(GIT_THREEBAND_CAR_proc, geodata, str(file_out), gdal_driver='GTiff')

if GIT_THREEBAND_ANT:
    # THREE_Band_ANT
    GIT_THREEBAND_ANT_proc = spi.f_GIT_THREE_BAND(img_array, img_bands, 530, 570, 690, 710, 760, 800)
    vis.proc_view(GIT_THREEBAND_ANT_proc, -1, 1)
    file_out = data_folder_out / "GIT_THREEBAND_ANT_proc.TIFF"  #
    imp_exp.array2geotiff(GIT_THREEBAND_ANT_proc, geodata, str(file_out), gdal_driver='GTiff')

if CRI1:
    # CRI1
    CRI1_proc = spi.f_CRI(img_array, img_bands, 510, 550)
    vis.proc_view(CRI1_proc, -1, 1)
    file_out = data_folder_out / "CRI1_proc.TIFF"  #
    imp_exp.array2geotiff(CRI1_proc, geodata, str(file_out), gdal_driver='GTiff')

if CRI2:
    # CRI2
    CRI2_proc = spi.f_CRI(img_array, img_bands, 510, 670)
    vis.proc_view(CRI2_proc, -1, 1)
    file_out = data_folder_out / "CRI2_proc.TIFF"  #
    imp_exp.array2geotiff(CRI2_proc, geodata, str(file_out), gdal_driver='GTiff')

if TO:
    # TO
    TO_proc = spi.f_TO(img_array, img_bands, 550, 670, 700, 800)
    vis.proc_view(TO_proc, -1, 1)
    file_out = data_folder_out / "TO_proc.TIFF"  #
    imp_exp.array2geotiff(TO_proc, geodata, str(file_out), gdal_driver='GTiff')

if AUC:
    # AUC
    AUC_proc = spi.f_AUC(img_array, img_bands, 490, 545)
    vis.proc_view(AUC_proc, -1, 1)
    file_out = data_folder_out / "AUC_proc.TIFF"  #
    imp_exp.array2geotiff(AUC_proc, geodata, str(file_out), gdal_driver='GTiff')

if LAUC:
    # LAUC
    LAUC_proc = spi.f_LAUC(img_array, img_bands, 650, 700)
    vis.proc_view(LAUC_proc, -1, 1)
    file_out = data_folder_out / "LAUC_proc.TIFF"  #
    imp_exp.array2geotiff(LAUC_proc, geodata, str(file_out), gdal_driver='GTiff')

if ANMB:
    # ANMB
    ANMB_proc = spi.f_ANMB(img_array, img_bands, 650, 725)
    vis.proc_view(ANMB_proc, 40, 55)
    file_out = data_folder_out / "ANMB_proc.TIFF"  #
    imp_exp.array2geotiff(ANMB_proc, geodata, str(file_out), gdal_driver='GTiff')

if ANCB:
    # ANCB
    ANCB_proc = spi.f_ANCB(img_array, img_bands, 650, 700, 675)
    vis.proc_view(ANCB_proc, -1, 1)
    file_out = data_folder_out / "ANCB_proc.TIFF"  #
    imp_exp.array2geotiff(ANCB_proc, geodata, str(file_out), gdal_driver='GTiff')

if PRI_canopy:
    # PRI_canopy
    PRI_canopy_proc = spi.f_PRI(img_array, img_bands, 531, 550)
    vis.proc_view(PRI_canopy_proc, -1, 1)
    file_out = data_folder_out / "PRI_canopy.TIFF"  #
    imp_exp.array2geotiff(PRI_canopy_proc, geodata, str(file_out), gdal_driver='GTiff')

if PRI_leaf:
    # PRI_leaf
    PRI_leaf_proc = spi.f_PRI(img_array, img_bands, 531, 570)
    vis.proc_view(PRI_leaf_proc, -1, 1)
    file_out = data_folder_out / "PRI_leaf_proc.TIFF"  #
    imp_exp.array2geotiff(PRI_leaf_proc, geodata, str(file_out), gdal_driver='GTiff')

if triPRI:
    # triPRI
    triPRI_proc = spi.f_triPRI(img_array, img_bands, 490, 520, 545)
    vis.proc_view(triPRI_proc, -1, 1)
    file_out = data_folder_out / "triPRI_proc.TIFF"  #
    imp_exp.array2geotiff(triPRI_proc, geodata, str(file_out), gdal_driver='GTiff')

if CCI:
    # CCI_leaf
    CCI_proc = spi.f_CCI(img_array, img_bands, 531, 645)
    vis.proc_view(CCI_proc, -1, 1)
    file_out = data_folder_out / "CCI_proc.TIFF"  #
    imp_exp.array2geotiff(CCI_proc, geodata, str(file_out), gdal_driver='GTiff')

if ARI1:
    # ARI1
    ARI1_proc = spi.f_ARI1(img_array, img_bands, 550, 700)
    vis.proc_view(ARI1_proc, -1, 1)
    file_out = data_folder_out / "ARI1_proc.TIFF"  #
    imp_exp.array2geotiff(ARI1_proc, geodata, str(file_out), gdal_driver='GTiff')

if ARI2:
    # AR12
    ARI2_proc = spi.f_ARI2(img_array, img_bands, 550, 700, 800)
    vis.proc_view(ARI2_proc, -1, 1)
    file_out = data_folder_out / "ARI2_proc.TIFF"  #
    imp_exp.array2geotiff(ARI2_proc, geodata, str(file_out), gdal_driver='GTiff')

if TVI:
    # TVI
    TVI_proc = spi.f_TVI(img_array, img_bands, 650, 700, 675)
    vis.proc_view(TVI_proc, -1, 1)
    file_out = data_folder_out / "TVI_proc.TIFF"  #
    imp_exp.array2geotiff(TVI_proc, geodata, str(file_out), gdal_driver='GTiff')

if TTVI:
    # TTVI
    TTVI_proc = spi.f_TTVI(img_array, img_bands, 740, 783, 865)
    vis.proc_view(TTVI_proc, -1, 1)
    file_out = data_folder_out / "TTVI_proc.TIFF"  #
    imp_exp.array2geotiff(TTVI_proc, geodata, str(file_out), gdal_driver='GTiff')

if MTVI2:
    # MTVI2 (or MCARI2)
    MTVI2_proc = spi.f_MTVI2(img_array, img_bands, 550, 670, 800)
    vis.proc_view(MTVI2_proc, -1, 1)
    file_out = data_folder_out / "MTVI2_proc.TIFF"  #
    imp_exp.array2geotiff(MTVI2_proc, geodata, str(file_out), gdal_driver='GTiff')

if PSRI:
    # PSRI
    PSRI_proc = spi.f_PSRI(img_array, img_bands, 500, 678, 750)
    vis.proc_view(PSRI_proc, -1, 1)
    file_out = data_folder_out / "PSRI_proc.TIFF"  #
    imp_exp.array2geotiff(PSRI_proc, geodata, str(file_out), gdal_driver='GTiff')

if SIPI:
    # SIPI
    SIPI_proc = spi.f_SIPI(img_array, img_bands, 445, 680, 800)
    vis.proc_view(SIPI_proc, -1, 1)
    file_out = data_folder_out / "SIPI_proc.TIFF"  #
    imp_exp.array2geotiff(SIPI_proc, geodata, str(file_out), gdal_driver='GTiff')

if RGRI:
    # RGRI
    RGRI_proc = spi.f_RGRI(img_array, img_bands, 699, 599)
    vis.proc_view(RGRI_proc, -1, 1)
    file_out = data_folder_out / "RGRI_proc.TIFF"  #
    imp_exp.array2geotiff(RGRI_proc, geodata, str(file_out), gdal_driver='GTiff')

if PRI_norm:
    # PRI_norm
    PRI_norm_proc = spi.f_PRI_norm(img_array, img_bands, 531, 570, 670, 700, 800)
    vis.proc_view(PRI_norm_proc, -1, 1)
    file_out = data_folder_out / "PRI_norm_proc.TIFF"  # OUTPUT GeoTIFF FILE
    imp_exp.array2geotiff(RGRI_proc, geodata, str(file_out), gdal_driver='GTiff')

if LWVI_2:
    # LWVI_2
    LWVI_2_proc = spi.f_LWVI_2(spectral_array=img_array, bands=img_bands, w1=1094, w2=1205)
    vis.proc_view(LWVI_2_proc, 0, 1)
    file_out = data_folder_out / "LWVI_2_norm_proc_morning.TIFF"  # OUTPUT GeoTIFF FILES
    imp_exp.array2geotiff(LWVI_2_proc, geodata, str(file_out), gdal_driver='GTiff')

if AUC1200:
    # AUC1200
    AUC1200_proc = spi.f_AUC1200(img_array, img_bands, 1120, 1268)
    vis.proc_view(AUC1200_proc, 0, 8)
    file_out = data_folder_out / "AUC1200_norm_proc_morning.TIFF"  # OUTPUT GeoTIFF FILE
    imp_exp.array2geotiff(AUC1200_proc, geodata, str(file_out), gdal_driver='GTiff')

if AUC1450:
    # AUC1450
    AUC1450_proc = spi.f_AUC1450(img_array, img_bands, 1305, 1648)
    vis.proc_view(AUC1450_proc, 0, 9)
    file_out = data_folder_out / "AUC1450_norm_proc_morning.TIFF"  # OUTPUT GeoTIFF FILE
    imp_exp.array2geotiff(AUC1450_proc, geodata, str(file_out), gdal_driver='GTiff')

if ANMB1200:
    # ANMB1200
    ANMB1200_proc = spi.f_ANMB1200(img_array, img_bands, 1120, 1268)
    vis.proc_view(ANMB1200_proc, 0, 9)
    file_out = data_folder_out / "ANMB1200_norm_proc_morning.TIFF"  # OUTPUT GeoTIFF FILE
    imp_exp.array2geotiff(ANMB1200_proc, geodata, str(file_out), gdal_driver='GTiff')

if ANMB1450:
    # ANMB1450
    ANMB1450_proc = spi.f_ANMB1450(img_array, img_bands, 1305, 1648)
    vis.proc_view(ANMB1450_proc, 0, 9)
    file_out = data_folder_out / "ANMB1450_norm_proc_morning.TIFF"  # OUTPUT GeoTIFF FILE
    imp_exp.array2geotiff(ANMB1450_proc, geodata, str(file_out), gdal_driver='GTiff')

if IOW2:
    # IOW2
    IOW2_proc = spi.f_IOW2(img_array, img_bands, 1126, 1193)
    vis.proc_view(IOW2_proc, 0, 1)
    file_out = data_folder_out / "IOW2_norm_proc_morning.TIFF"  # OUTPUT GeoTIFF FILE
    imp_exp.array2geotiff(IOW2_proc, geodata, str(file_out), gdal_driver='GTiff')

# %% OUTPUT STACKED IMAGE TO SELECTED OUT FILE (work in progress)

# output in ENVI format without georeferencing

imp_exp.array2envi(hdr_out, img_array, dtype=np.float32, ext='bsq', interleave='bsq')

# output modified single band georeferenced image data in geoTIF or other GDAL formats

imp_exp.array2geotiff(NDI_proc, GeoTransform, file_out, gdal_driver='GTiff')

# output a hyperspectral or multispectral image with georeferencing

imp_exp.array2geoenvi(img_array, GeoTransform, Projection, file_out, driver)
