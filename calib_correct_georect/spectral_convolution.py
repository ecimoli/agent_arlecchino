# -*- coding: utf-8 -*-
"""
Created on Tue Oct 23 10:21:57 2018

@author: Arko Lucieer & Ecimoli

#author:        Arko Lucieer, Juliane Bendig, Emiliano Cimoli
#organization:  TerraLuma (University of Tasmania)
#detail:        Function for reading a particular calibration file and spectrally convolving it to sensor spectral sampling interval
#created:       Wed 23rd October 2018
#modified:      Fri 23 April 2021
                Thu 6 May 2021
#version:       

#change:        05/05/2021: Arko - New calibration file (explicit lamp settings)
                06/05/2021: Arko - Radiance unit conversion in scripts + optimisation of output
"""
##############################################################################
# IMPORT STATEMENTS

from pathlib import Path
import time
import numpy as np
import sys	
import pandas as pd
import spectral_functions as specf

#%% import HSS modules 
sys.path.append(r'C:\Users\ecimoli\gitlab\HSS\modules')

import calibration_functions
t0 = time.perf_counter()

#%%

##############################################################################
### USER INPUT
##############################################################################

# Input files
convert_file = Path(r"R:\SET\Spatial Science\UAV\_data\Badger_Creek\20210407\Spectral_Evolution\20210407_BadgerCreek_Solar_Irradiance\binned_badger_solar_irrad.csv")
ref_sensor_file = Path(r"E:\Auxiliary\Specim_FX10_sensor_FWHM_bin_2_1.csv")

# Output file name with Labsphere radiance at sensor spectral resolution
sensor_converted_file = Path(r"R:\SET\Spatial Science\UAV\_data\Badger_Creek\20210407\Spectral_Evolution\20210407_BadgerCreek_Solar_Irradiance\binned3_FX10_badger_solar_irrad.csv")

wvl_col = 0 # column ID for wavelengths

# Unit conversion
# Labsphere radiance provided in mW/cm^2/sr/nm
# mW/cm^2/sr/nm to W/m^2/sr/nm requires multiplication by 10
# set to 1 if no conversion required
UNITCONV = 100000

# Format header of the output radiance file (note the need to define unit)
outspec_header = "Wavelength [nm], Radiance [W/m^2/sr/nm]"

##############################################################################
### MAIN
##############################################################################
    
# Read Labsphere radiance calibration file
convert_rad = pd.read_csv(convert_file, sep=',', index_col=0)
centres1 = list(convert_rad.index.values) 
fwhm1 = calibration_functions.build_fwhm(centres1)  # derive FWHM of radiance spectrum from wavelengths if FWHM unknown
min_labwvl = min(centres1)
max_labwvl = max(centres1)
print("Minimum Labsphere wavelength = %.1f; maximum wavelength = %.1f" % (min_labwvl, max_labwvl))

# Perform unit conversion if required
if UNITCONV != 1:
    convert_rad = convert_rad * UNITCONV
    print("Unit conversion factor = %.1f" % UNITCONV)

# Read sensor wavelengths and FWHM
insensor = pd.read_csv(ref_sensor_file, sep=',', index_col=0)
centres2 = list(insensor.index.values) 
fwhm2 = list(insensor.iloc[:,0])
min_sensorwvl = min(centres2)
max_sensorwvl = max(centres2)
print("Minimum sensor wavelength = %.1f; maximum wavelength = %.1f" % (min_sensorwvl, max_sensorwvl))

# create the spectral resampling matrix
M = calibration_functions.create_resampling_matrix(centres1, fwhm1, centres2, fwhm2)

# if file to be converted has several spectrums this operation with loop the convolution procedure to each column
cols=insensor.shape[0]
rows=convert_rad.shape[1]
convert_resrad=np.zeros((cols,rows),dtype=float)

for i in range(rows):
    # This is where the resampling 'magic' aka convolution happens
    convert_resrad[:,i] = np.dot(M, list(convert_rad.iloc[:,i]))

outspec = np.column_stack((centres2,convert_resrad))

#creates a dataframe to be outputted as CSV
headers = convert_rad.columns.tolist()
indexes = insensor.index.tolist()
outspec_df = pd.DataFrame(outspec[:,1:], index=indexes, columns=headers)
outspec_df.index.name = 'Wavelength (nm)'

# Write CSV output
outspec_df.to_csv(sensor_converted_file)

t1 = time.perf_counter()
tdiff = t1 - t0
print("Finished!")
print("It took %.3f second for this code to run" % (tdiff))