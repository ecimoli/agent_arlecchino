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
import spectral.io.envi as envi

t0 = time.perf_counter()

##############################################################################
### USER INPUT
##############################################################################

# Define folders
sphere_data_folder = Path(r"C:\Users\ecimoli\PycharmProjects\HSS\calib\inputs")
DC_data_folder = Path(r"C:\Users\ecimoli\PycharmProjects\HSS\calib\inputs")
lamp_data_folder = Path(r"C:\Users\ecimoli\PycharmProjects\HSS\calib\inputs")
input_data_folder = Path(r"C:\Users\ecimoli\PycharmProjects\HSS\calib\inputs")
output_data_folder = Path(r"C:\Users\ecimoli\PycharmProjects\HSS\calib\inputs\out")

# create output folder in case not existent
if not os.path.exists(os.path.join(input_data_folder, 'output')):
    os.mkdir(os.path.join(input_data_folder, 'output'))

# define input image files within each folder
sphere_file = sphere_data_folder / "Rad_Cal_AK10_2x1_A25_3ms_2012-01-01_00-48-06.hdr"  # import sphere DN raw data
DC_file = DC_data_folder / "DARKREF_Rad_Cal_AK10_2x1_A25_3ms_2012-01-01_00-48-06.hdr"  # import Dark Current (DC) DN raw data
lamp_file = lamp_data_folder / "AK10_labsphere.csv"  # output, from previous code, import convolved lamp radiance in W m-2 nm-1 sr-1. This is provided by the sphere manufacturer and varies depending on the lamp used and aperture

# define output files
calib_coeff_IT_csv = output_data_folder / "calib_coeff_IT.csv"  # select your output file
calib_coeff_AVG_csv = output_data_folder / "calib_voeff_AVG_irrad.csv"  # select your output file

# define IT times of the acquired pushbroom image in milliseconds
# TODO expand this so the code can import multiple images at different integration times and correct them all in batch.

int_time = list([100000])

# select if calibration coefficients have to go through a Savitzky-Golay filter and select window length and polynomial order
SAVGOL = True
win_len = 5
polynumb = 1

##############################################################################
# IMPORT LAMP DATA FROM CSV FILES

lamp_rad = pd.read_csv(lamp_file, sep=',', index_col=0)

##############################################################################
# IMPORT ACQUIRED IMAGE DATA FILES
# TODO expand this so the code can import multiple images at different integration times and correct them all in batch.

sphere_img = envi.open(sphere_file).load()
DC_img = envi.open(DC_file).load()

# Calculate mean for every pixel in the pushbroom sensor across the multiple sample lines
sphere_img = np.mean(sphere_img, axis=0)
DC_img = np.mean(DC_img, axis=0)

##############################################################################
# CALCULATE CALIBRATION COEFFICIENTS
# This is designed for broadcasting multiple integration times, but right now it only uses one anyway, can be improved to
# import multiple images, taken at different integration times.

# Creates a dataframe with the lamp radiance values for the number of integrating times to be processed (its will be only one for now).
lamp_df = []
for i in range(len(int_time)):
    lamp_df.append(lamp_rad)
lamp_df = pd.concat(lamp_df, axis=1, ignore_index=True)
lamp_df = pd.DataFrame(data=lamp_df.values, columns=int_time, index=lamp_rad.index)

# Creates a dataframe with the integration time for every wavelength (it will be the same, but just for broadcasting).
int_times_df = []
int_times_append = pd.DataFrame({'col': int_time})
for i in range(len(lamp_rad)):
    int_times_df.append(int_times_append)

int_times_df = pd.concat(int_times_df, axis=1, ignore_index=True)
int_times_df = (int_times_df.T) / 1000  # change units to seconds from miliseconds
int_times_df = pd.DataFrame(data=int_times_df.values, columns=int_time, index=lamp_rad.index)

##############################################################################
# PERFORM RADIOMETRIC CORRECTION EQUATION, FOR EACH PIXEL (Equation 6)

denominator = np.subtract(sphere_img, DC_img)

nominator = np.multiply(lamp_df, int_times_df.to_numpy())

calib_coeff_IT = np.divide(np.ravel(nominator.values), denominator)

calib_coeff_all_pixel_AVG = calib_coeff_IT.mean(axis=0)

##############################################################################
# CALCULATE RESPONSE FOR EACH SENSOR BAND, FOR EACH PIXEL (Equation 5)

sub_nom = np.subtract(sphere_img, DC_img)

numerator = np.divide(sub_nom, np.ravel(int_times_df.to_numpy()))

sub_den = sub_nom.max()

denominator = np.divide(sub_den, int_times_df.to_numpy())

resp_df = np.divide(numerator, np.ravel(denominator))

##############################################################################
# CREATE DATAFRAMES FOR EASY PLOTTING AND EXPORT
sphere_img_df = pd.DataFrame(data=sphere_img.T, index=lamp_rad.index)
DC_img_df = pd.DataFrame(data=DC_img.T, index=lamp_rad.index)
calib_coeff_IT_df = pd.DataFrame(data=calib_coeff_IT.T, index=lamp_rad.index)
calib_coeff_all_pixel_AVG_df = pd.DataFrame(data=calib_coeff_all_pixel_AVG.T, index=lamp_rad.index)
resp_df = pd.DataFrame(data=resp_df .T, index=lamp_rad.index)

##############################################################################
# CONTROL PLOTTING

# subplot 1 lamp source from sphere
ax1 = lamp_df.plot()
ax1.grid(linestyle='--')
plt.savefig(output_data_folder / 'lamp_radiance.pdf')

# subplot 2 sphere measurements from sensor for every pixel
ax2 = sphere_img_df.plot()
ax2.grid(linestyle='--')
plt.savefig(output_data_folder / 'sphere.pdf')

# subplot 3 dark current from sensor for every pixel
ax3 = DC_img_df.plot()
ax3.grid(linestyle='--')
plt.savefig(output_data_folder / 'DC.pdf')

# subplot 4 calibration coefficients per IT for every pixel
ax4 = calib_coeff_IT_df.plot()
ax4.grid(linestyle='--')
ax4.set_ylim(0, 0.4)
plt.savefig(output_data_folder / 'calib_coeff_IT.pdf')

# subplot 5 average calibration coefficients for the average of all pixels
ax5 = calib_coeff_all_pixel_AVG_df.plot()
ax5.grid(linestyle='--')
plt.savefig(output_data_folder / 'calib_coef_AVG.pdf')

# subplot 6 sensor response
ax6 = resp_df.plot()
ax6.grid(linestyle='--')
plt.savefig(output_data_folder / 'sensor_response.pdf')

if SAVGOL == True:
    calib_coeff_IT_smooth = savgol_filter(calib_coeff_IT_df.replace(np.nan, 0), win_len, polynumb, axis=1)
    calib_coeff_IT_smooth = pd.DataFrame(data=calib_coeff_IT_smooth, index=lamp_rad.index)

    # subplot 7 calibration coefficients per IT smoothed
    ax7 = calib_coeff_IT_smooth.plot()
    ax7.grid(linestyle='--')
    ax7.set_ylim(0, 0.5)
    plt.savefig(output_data_folder / 'calib_coeff_smooth.pdf')

##############################################################################
# EXPORTING COEFFICIENTS AND REPORT FILE
# Will export a CSV file that that includes spectral response for every pixel
# in the imager and will need to be applied to the imagery according o Equation 7 on a per-pixel basis.

if SAVGOL == False:
    calib_coeff_IT_df.to_csv(calib_coeff_IT_csv)

if SAVGOL == True:
    calib_coeff_IT_smooth.to_csv(calib_coeff_IT_csv)
