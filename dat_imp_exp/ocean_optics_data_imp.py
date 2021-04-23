# -*- coding: utf-8 -*-
"""
Created on Thu Apr 22 14:13:02 2021

@author: ecimoli

Select folder where all .txt files from any Ocean Optics device to be exported are stored
Its better to make folders for unique dataypes 
e.g., all IRRAD measurements of one specific task in one folder, 
all samples measurements in another and so on.

# -*- coding: utf-8 -*-
"""
# importing modules
import os
import pandas as pd
import glob
import numpy as np


file_n_start = 123 # character in the file name where naming starts
file_n_end = -20 # character in the file name where naming starts
meta_lines = 13# number of metadata lines associated with the file

# set the path of your files folder 
path = r"R:\SET\Spatial Science\UAV\_data\Calibration_facility\20201217_Flame_GA_SpecRadCal\Cosine_averaged_data\DC" 

# for rad/irrad files
outfile_csv = r"R:\SET\Spatial Science\UAV\_data\Calibration_facility\20201217_Flame_GA_SpecRadCal\Cosine_averaged_data\DC\flame_cosine_DC_field_samples.csv" # select your output file
spectra_outfile_csv = r"R:\SET\Spatial Science\UAV\_data\Calibration_facility\20201217_Flame_GA_SpecRadCal\Cosine_averaged_data\DC\flame_cosine_DC_rad_field_samples.csv" # select your output file
    
#%% creates necessary variables
all_files = glob.glob(path + "/*.txt")

file_n = []
meta_df = []        
spectra_df = []
all_data = []
spectra_rad_df = []

#%% read metadata into a pandas dataframe 

for filename in all_files:
    
    # read file number into a list of strings
    
     fn = filename[file_n_start:file_n_end] #select which characters range of the file name are kept for the dataframe column headings
     file_n.append(fn)

    # reads the metadata of all files into a single pandas dataframe per column
    
     with open(filename, 'r') as f_in:
        row = {}
        for i, line in enumerate(f_in):
            if i<=meta_lines: # indicates the line from which the metadata ends
             line = line.strip().split(':', maxsplit=1)
            if len(line) != 2:
                continue
            row[line[0]] = line[1]
        if row:
            all_data.append(row)
        else:
           break
            
     meta_df = pd.DataFrame(all_data).T
 
#%% read spectral data into a single pandas dataframe per column  

for filename in all_files:
    
         df = pd.read_fwf(filename, header=0, colspecs = [(8,None)], skiprows=meta_lines) 
         
         spectra_df.append(df)
         
#%% format and output dataframes 

# files ouput for rad / irrad files
wave = pd.read_fwf(filename, header=0, colspecs = [(0,7)], skiprows=meta_lines) 
spectra_df = pd.concat(spectra_df, axis=1, ignore_index=True) 
spectra_df = pd.concat([wave, spectra_df], axis=1, ignore_index=True)
spectra_df = spectra_df.set_index(0)
spectra_df.index.name = 'Wavelength (nm)'
# add headers
meta_df.columns = file_n
spectra_df.columns = file_n

# merge metadata with spectra for extra dataframe if needed
 
full_df = [meta_df, spectra_df]
full_df = pd.concat(full_df)

# output dataframes

full_df.to_csv(outfile_csv)
spectra_df.to_csv(spectra_outfile_csv)
