# -*- coding: utf-8 -*-
"""
Created on Wed Jun  2 10:17:17 2021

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
import os
import rasterio

from time import time
from multiprocessing import Pool, RawArray, cpu_count

# import HSS modules

from modules.import_export import read_array, array2geoenvi
from modules.spectral_functions import refl_heavy, rad_irrad_ratio
from modules.visualization import *

# import csv file
#######################################################################

# define folder and file of  hyperspectral image
data_folder = Path(r"D:\Tumba\hyperspec\pass_test_subset_Tumba")
img_file = data_folder / "Tumba1_pass3_rad_geo_crop.bsq"  #
file_hdr = data_folder / "Tumba1_pass3_rad_geo_crop.hdr"  #

# define folder and file of CSV dataframe of spectra (non-imaging)
data_folder = Path(r"D:\Tumba\Flox_data\data_20190918")
spectra_file = data_folder / "FLOX_irrad_hyperspec.csv"

# define output folders
file_out = r"D:\Tumba\hyperspec\pass_test_subset_Tumba\Tumba1_pass_3_refl_2pi.bsq"
hdr_out = r"D:\Tumba\hyperspec\pass_test_subset_Tumba\Tumba1_pass_3_refl_2pi.hdr"

img_array, alpha, GeoTransform, geodata, Projection, envi_data, hdr_data, img_bands, \
        driver = read_array(str(img_file), str(file_hdr))

# import CSV dataframe spectra (non-imaging)
spectra_df = pd.read_csv(spectra_file, sep=',', index_col=0)
spec_array = spectra_df.to_numpy()
spec_bands = list(spectra_df.index.values)
spec_samples = list(spectra_df.columns.values)

img_array = img_array

flight1 = spectra_df.loc[:, '12_09_18':'12_20_25']
flight2 = spectra_df.loc[:, '13_55_36':'14_12_28']

flight1_mean = flight1.mean(axis=1) * 2 * math.pi
flight2_mean = flight2.mean(axis=1) * 2 * math.pi

flight1 = flight1_mean.plot()
flight2 = flight2_mean.plot()

cosine_irrad = flight1_mean

img_array_refl = refl_heavy(img_array, img_bands, cosine_irrad)

array2geoenvi(img_array_refl, GeoTransform, Projection, file_out, driver)
