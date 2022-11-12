
README file for TerraLuma sensor radiometric calibration code.

################################################################

Following data acquisition at Terraluma calibration facility, there are two main Python scripts required to generate radiometric calibration coefficient for your sensor:

 - convolve_labsphere.py (requires custom module calibration_functions.py)
 - rad_calib_point_sensors.py (or rad_calib_imaging_sensors.py, if it is an imaging spectrometer, not yet developed, work in progress)
 
Each python script allows to select the location of the folders and filenames where your data is located and where you would like your files and figure outputs to be saved. 

The convolve_labsphere.py code resamples the radiance coming from the integrating sphere to the wavelengths corresponding to the sensor to be calibrated.

It requires the following input files:

-CSV Labsphere original lamp radiance file "LabsphereHELIOS_CalibData_101531_AL.csv"
-CSV file with sensor information file including wavelenghts and Full-Width-To-Half-Maximun(FWHM).

It also requires to manually select desired lamp was used and under which settings at which the sensor was calibrated.

And produces the following output files:

-CSV with spectrally convolved labsphere radiance to the wavelengths of the sensor.

Once the spectrally resolved radiance has been convuluted to the sensor wavelengths and Full-Width-To-Half-Maximun(FWHM), switch to the the rad_calib_point_sensors.py script to produce the 
final calibration coeffiecients. All input CSV files in this script are imported as a pandas Dataframes with wavelengths being the index names (rows) and the header identifies the each IT 
for which the data was accquired every column being the different integration times (IT)

It requires the following input files:

-CSV file of spectrally convolved labsphere integrating sphere radiance. Rows = wavelenghts, column = lamp radiance.
-CSV file with all sphere radiance data acquired with your sensor for different integration times (IT). Rows = wavelenghts, column = sphere radiance for different ITs.
-CSV file with all dark current (DC) data acquired with your sensor for the same integration times (IT). Rows = wavelenghts, column = sphere radiance for different ITs.

It also requires to manually input the integration times for which the data was acquired in milliseconds (ms). 

And produces the following output files:

-CSV file with all calibration coefficients for each integrating time. 
-CSV file with all calibration coefficients averaged. Typically this is to be used as calibration coefficient for your sensor if response of the sensor is assumed linear. 
-Several PDF files with figures of the input data and calibration coeffiecients for sanity check.


################################################################

This package also includes a data handling file for Ocean Insight (or Ocean Optics) sensors named: ocean_insight_data_imp.py

This script allows to import multiple files from any Ocean Insight sensor into a single dataframe in Python and outputs a CSV file such as the one required for running the radiometric calibration code. 

