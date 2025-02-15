# -*- coding: utf-8 -*-
"""
Created on Tue Oct 23 10:21:57 2018

@author: Arko Lucieer

#author:        Arko Lucieer, Juliane Bendig, Emiliano Cimoli
#organization:  TerraLuma (University of Tasmania)
#detail:        Function for reading a particular calibration file and spectrally convolving it to sensor spectral sampling interval
#created:       Wed 23rd October 2018
#modified:      Fri 23 April 2021
                Thu 6 May 2021
#version:       

#change:        05/05/2021: Arko - New calibration file (explicit lamp settings)
                06/05/2021: Arko - Radiance unit conversion in project_scripts + optimisation of output
"""
from pathlib import Path
import time
import numpy as np
from calib import calibration_functions
import spectral.io.envi as envi

t0 = time.perf_counter()

##############################################################################
### USER INPUT
##############################################################################
# Input files
# labsphere_file is the factory provided data on the sphere outputs
labsphere_file = Path(r"C:\Users\ecimoli\PycharmProjects\HSS\calib\inputs\LabsphereHELIOS_CalibData_101531.csv")
# sensor file is the wavelength and FWHM of the sensor to be calibrated. Can be a CSV file or hdr file
sensor_file = Path(
    r"C:\Users\ecimoli\PycharmProjects\HSS\calib\inputs\Rad_Cal_AK10_2x1_A25_3ms_2012-01-01_00-48-06.hdr")

# Output file name with Labsphere radiance at sensor spectral resolution
sensor_labsphere_file = Path(r"C:\Users\ecimoli\PycharmProjects\HSS\calib\inputs\AK10_labsphere.csv")
wvl_col = 0  # column ID for wavelengths

# column number for lamp setting, select the right one based on your acquired file
# lamp_col = 1 # Lamp A, C, D full [mW/cm2-sr-nm]
# lamp_col = 2 # Lamp D: 10W [mW/cm2-sr-nm]
# lamp_col = 3 # Lamp C: 35W [mW/cm2-sr-nm]
# lamp_col = 4 # Lamp A: 25%; VA: 55.100% [mW/cm2-sr-nm]
lamp_col = 5  # Lamp A: 50%; VA: 42.9133% [mW/cm2-sr-nm]
# lamp_col = 6 # Lamp A: 75%; VA: 30.2533% [mW/cm2-sr-nm]
# lamp_col = 7 # Lamp A: 100%; VA: 0.00% [mW/cm2-sr-nm]

# Unit conversion
# Labsphere radiance provided in mW/cm^2/sr/nm
# mW/cm^2/sr/nm to W/m^2/sr/nm requires multiplication by 10
# set to 1 if no conversion required
UNITCONV = 10

# Format header of the output radiance file (note the need to define unit)
outspec_header = "Wavelength [nm], Radiance [W/m^2/sr/nm]"

##############################################################################
### MAIN
##############################################################################

# Read Labsphere radiance calibration file
labsphere_rad = np.genfromtxt(labsphere_file, dtype=np.float32, delimiter=',', skip_header=1,
                              usecols=(wvl_col, lamp_col))
centres1 = labsphere_rad[:, 0]  # get central wavelengths
fwhm1 = calibration_functions.build_fwhm(centres1)  # derive FWHM of radiance spectrum from wavelengths if FWHM unknown
min_labwvl = min(centres1)
max_labwvl = max(centres1)
print("Minimum Labsphere wavelength = %.1f; maximum wavelength = %.1f" % (min_labwvl, max_labwvl))

# Perform unit conversion if required
if UNITCONV != 1:
    labsphere_rad[:, 1] = labsphere_rad[:, 1] * UNITCONV
    print("Unit conversion factor = %.1f" % UNITCONV)

# Read sensor wavelengths and FWHM
# extract wavelength and FWHM information in case sensor file is an hdr
if str(sensor_file).endswith(('.hdr')):
    # import image and geodata from ENVI format into a numpy array
    insensor_hdr = envi.read_envi_header(sensor_file)
    fwhm2 = np.array(insensor_hdr['fwhm']).astype(float)
    centres2 = np.array(insensor_hdr['wavelength']).astype(float)
    min_sensorwvl = min(centres2)
    max_sensorwvl = max(centres2)
    print("Minimum sensor wavelength = %.1f; maximum wavelength = %.1f" % (min_sensorwvl, max_sensorwvl))
elif str(sensor_file).endswith(('.csv')):
    insensor = np.genfromtxt(sensor_file, dtype=np.float32, delimiter=',', skip_header=1)
    centres2 = insensor[:, 0]
    fwhm2 = insensor[:, 1]
    min_sensorwvl = min(centres2)
    max_sensorwvl = max(centres2)
    print("Minimum sensor wavelength = %.1f; maximum wavelength = %.1f" % (min_sensorwvl, max_sensorwvl))

# create the spectral resampling matrix
M = calibration_functions.create_resampling_matrix(centres1, fwhm1, centres2, fwhm2)

# This is where the resampling 'magic' aka convolution happens
labsphere_resrad = np.dot(M, labsphere_rad[:, 1])

# Write CSV output
outspec = np.column_stack((centres2, labsphere_resrad))
np.savetxt(sensor_labsphere_file, outspec, delimiter=',', fmt=['%.3f', '%.8f'], header=outspec_header)

t1 = time.perf_counter()
tdiff = t1 - t0
print("Finished!")
print("It took %.3f second for this code to run" % (tdiff))
