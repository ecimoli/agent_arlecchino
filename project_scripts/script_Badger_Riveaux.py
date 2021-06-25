# -*- coding: utf-8 -*-
"""
Created on Wed Sep 30 17:34:12 2020

@author: ecimoli
"""

# to do at some stage:
    
# create an user input section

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
data_folder = Path(r"E:\Badger\Specim_FX10\Flight_1")
img_file = data_folder / "FX10e_Flight1_FX10_2021-04-07_03-30-26_rad_pass_1.bil" # 
file_hdr = data_folder / "FX10e_Flight1_FX10_2021-04-07_03-30-26_rad_pass_1.hdr" #

# define output folders
file_out=r"E:\Riveaux/testing.bsq"
hdr_out=r"E:\Riveaux/testing.hdr"

# define folder and file of CSV dataframe of spectra (non-imaging)
data_folder = Path(r"R:\SET\Spatial Science\UAV\_data\Riveaux_HuonPine\20210107\Spectral_Evolution\2021_Jan_07_Riveaux_Creek_IRRAD_samples")
spectra_file = data_folder / "Specim_FX10_sensor_riveaux_solar_irrad.csv" 

# define folder and file of CSV dataframe samples related to spectra
data_folder = Path(r"R:\SET\Spatial Science\UAV\_data\Badger_Creek\20210407\Spectral_Evolution\20210407_BadgerCreek_Solar_Irradiance")
spectra_file = data_folder / "badger_solar_irrad.csv"

# define folder and file of CSV dataframe samples related to spectra
data_folder = Path(r"R:\SET\Spatial Science\UAV\_data\Riveaux_HuonPine\20210107\Spectral_Evolution\2021_Jan_07_Riveaux_Creek_IRRAD_samples")
spectra_file = data_folder / "riveaux_solar_irrad.csv"

data_folder = Path(r"E:\Ice_tests")
spectra_file = data_folder / "t4_samples_mean.csv"

#%% import data

# # extract one band image array and geodata (useful for georeferenced images)
# img_array, geodata = imp_exp.read_GTiff(test_file_raw, gdal_driver='GTiff')


# import image and geodata from ENVI format
img_array, alpha, GeoTransform, Projection, envi_data, hdr_data, img_bands, driver = imp_exp.read_array(str(img_file), str(file_hdr))

# import CSV dataframe spectra (non-imaging)
spectra_df = pd.read_csv(spectra_file, sep=',', index_col=0)
spec_array = spectra_df.to_numpy()
spec_bands = list(spectra_df.index.values)
spec_samples = list(spectra_df.columns.values)

#%%

spec_array, spec_bands = specf.f_spectral_bin(spec_array.T,spec_bands,3)

binned_df = pd.DataFrame(spec_array.T, index = spec_bands, columns = spec_samples)
binned_df.index.name = 'Wavelength (nm)'


outfile_csv = data_folder / "binned3_badger_solar_irrad.csv" # select your output file
binned_df.to_csv(outfile_csv)

#%% clear outliers / convert nans /negative noise
img_array[img_array > 1] = 1
img_array[img_array < 0] = 0.00001

#%% basic visualization and statistics
vis.img_view(img_array,img_bands,450,650,750) # need to add bands into plot (maximun of three for composite)
vis.stats_view(img_array,img_bands)

#%% spectra pre-processing

img_array = specf.f_savgol(img_array,img_bands,5,1)
vis.stats_view(img_array,img_bands) 
 
img_array = specf.f_continuum_removal(img_array,img_bands)
vis.stats_view(img_array_test,img_bands)

#%% Ouput files

# output in ENVI format without georeferencing

envi.save_image(hdr_out, img_array, dtype=np.float32, ext='bsq',interleave='bsq')

# output modified single band georeferenced image data in geoTIF or other GDAL formats

imp_exp.array2raster(img_array, GeoTransform, file_out, gdal_driver='GTiff')

# output a hyperspectral or multispectral image with georeferencing

imp_exp.array2array(img_array, GeoTransform, Projection, file_out, driver)
