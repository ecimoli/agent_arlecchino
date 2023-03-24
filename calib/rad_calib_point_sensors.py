# -*- coding: utf-8 -*-
"""
Created on Thu Apr 22 12:34:41 2021

@author: ecimoli
"""
                                                        
##############################################################################
# IMPORT STATEMENTS
    
from pathlib import Path
import time
import numpy as np
import scipy.stats
import os
import matplotlib.pyplot as plt
import pandas as pd
from numpy import genfromtxt
from pathlib import Path
from scipy.signal import savgol_filter


t0 = time.perf_counter()

##############################################################################
### USER INPUT
##############################################################################
    
# Define folders
sphere_data_folder = Path(r"R:\SET\Spatial Science\UAV\_data\Calibration_facility\20201217_Flame_GA_SpecRadCal\Cosine_averaged_data\sphere" )
DC_data_folder = Path(r"R:\SET\Spatial Science\UAV\_data\Calibration_facility\20201217_Flame_GA_SpecRadCal\Cosine_averaged_data\DC" )
lamp_data_folder = Path(r"R:\SET\Spatial Science\UAV\_data\Calibration_facility\20201217_Flame_GA_SpecRadCal" )
output_data_folder = Path(r"R:\SET\Spatial Science\UAV\_data\Calibration_facility\20201217_Flame_GA_SpecRadCal\Cosine_averaged_data" )

# define input files within each folder
sphere_file = sphere_data_folder / "flame_cosine_sphere_rad_field_samples.csv" # import sphere DN raw data
DC_file = DC_data_folder / "flame_cosine_DC_rad_field_samples.csv" # import Dark Current (DC) DN raw data
lamp_file = lamp_data_folder / "20201217_FLMS150811_labsphere.csv" # import lamp radiance in W m-2 nm-1 sr-1. This is provided by the sphere manufacturer and varies depending on the lamp used and aperture

# define output files
calib_coeff_IT_csv = output_data_folder/ "calib_coeff_IT.csv" # select your output file
calib_coeff_AVG_csv = output_data_folder / "calib_voeff_AVG_irrad.csv" # select your output file

# define IT times in the order files are imported from the CSV dataframe (thus per columns) and in milliseconds

int_times = list([100000, 10000, 120000, 140000, 160000, 180000, 20000, 40000, 5000, 60000, 80000])

# select if calibration coefficients have to go through a Savitzky-Golay filter and select window length and polynomial order
SAVGOL = True
win_len = 5
polynumb = 1

##############################################################################
# IMPORT DATA FROM CSV FILES

sphere_rad = pd.read_csv(sphere_file, sep=',', index_col=0)
DC_rad = pd.read_csv(DC_file, sep=',', index_col=0)   
lamp_rad = pd.read_csv(lamp_file, sep=',', index_col=0)

##############################################################################
# CALCULATE CALIBRATION COEFFICIENTS

lamp_df = []
int_times_df = []

for i in range(len(int_times)):
    lamp_df.append(lamp_rad)

lamp_df = pd.concat(lamp_df, axis=1, ignore_index=True) 
lamp_df = pd.DataFrame(data=lamp_df.values, columns=sphere_rad.columns, index=sphere_rad.index)

int_times_append = pd.DataFrame({'col': int_times})
for i in range(len(lamp_rad)):
    int_times_df.append(int_times_append)

int_times_df = pd.concat(int_times_df, axis=1, ignore_index=True)
int_times_df = (int_times_df.T)/1000 #change units to seconds
int_times_df = pd.DataFrame(data=int_times_df.values, columns=sphere_rad.columns, index=sphere_rad.index)

# PERFORM RADIOMETRIC CORRECTION EQUATION

denominator = np.subtract(sphere_rad, DC_rad.to_numpy())

nominator = np.multiply(lamp_df, int_times_df.to_numpy())

calib_coeff_IT = np.divide(nominator, denominator.to_numpy())

calib_coeff_AVG = calib_coeff_IT.mean(axis=1)

if SAVGOL == True:
    
    calib_coeff_IT_smooth = savgol_filter(calib_coeff_IT.replace(np.nan, 0),win_len,polynumb,axis=1)
    calib_coeff_IT_smooth = pd.DataFrame(data=calib_coeff_IT_smooth, columns=sphere_rad.columns,index=sphere_rad.index)

    calib_coeff_AVG_smooth = savgol_filter(calib_coeff_AVG.replace(np.nan, 0),win_len,polynumb)
    calib_coeff_AVG_smooth = pd.DataFrame(data=calib_coeff_AVG_smooth, index=sphere_rad.index)                                                                                  
    
##############################################################################
# CALCULATE RESPONSE FOR EACH SENSOR BAND
sub_nom = np.subtract(sphere_rad, DC_rad.to_numpy())

numerator = np.divide(sub_nom, int_times_df.to_numpy())

sub_den = sub_nom.max().to_numpy()

denominator = np.divide(sub_den, int_times_df.to_numpy())

resp_df = np.divide(numerator, denominator)

##############################################################################

# CONTROL PLOTTING

#subplot 1 lamp source from sphere
ax1 = lamp_df.plot()
ax1.grid(linestyle='--')
plt.savefig(output_data_folder / 'lamp.pdf')

#subplot 2 sphere measurements from sensor
ax2 = sphere_rad.plot()
ax2.grid(linestyle='--')
plt.savefig(output_data_folder / 'sphere.pdf')

#subplot 3 dark current from sensor
ax3 = DC_rad.plot()
ax3.grid(linestyle='--')
plt.savefig(output_data_folder / 'DC.pdf')

#subplot 4 calibration coefficients per IT
ax4 = calib_coeff_IT.plot()
ax4.grid(linestyle='--')
ax4.set_ylim(0,0.4)
plt.savefig(output_data_folder / 'calib_coeff_IT.pdf')

#subplot 5 average calibration coefficients
ax5 = calib_coeff_AVG.plot()
ax5.grid(linestyle='--')
plt.savefig(output_data_folder / 'calib_coef_AVG.pdf')

#subplot 6 sensor response 
ax6 = resp_df.plot()
ax6.grid(linestyle='--')
plt.savefig(output_data_folder / 'sensor_response.pdf')

if SAVGOL == True:
    
    #subplot 7 calibration coefficients per IT smoothed
    ax7 = calib_coeff_IT_smooth.plot()
    ax7.grid(linestyle='--')
    ax7.set_ylim(0,0.5)
    plt.savefig(output_data_folder / 'calib_coeff_smooth.pdf')

    #subplot 8 average calibration coefficients smoothed
    ax8 = calib_coeff_AVG_smooth.plot()
    ax8.grid(linestyle='--')
    plt.savefig(output_data_folder / 'calib_coeff_AVG_smooth.pdf')                             
    
##############################################################################

# EXPORTING COEFFICIENTS AND REPORT FILE

if SAVGOL == False:
    calib_coeff_IT.to_csv(calib_coeff_IT_csv)
    calib_coeff_AVG.to_csv(calib_coeff_AVG_csv)

if SAVGOL == True:
    calib_coeff_IT_smooth.to_csv(calib_coeff_IT_csv)
    calib_coeff_AVG_smooth.to_csv(calib_coeff_AVG_csv)
