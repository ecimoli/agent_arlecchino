# -*- coding: utf-8 -*-
"""
Created on Fri Mar  5 09:25:46 2021

Select folder where all .sed files from the Spectral Evolution are stored. 
Its better to make folders for unique dataypes 
e.g., all IRRAD measurements of one specific task in one folder, 
all samples measurements in another and so on.

@author: ecimoli & TerraLuma lab
"""
##############################################################################
# IMPORT STATEMENTS
import os
import pandas as pd
import glob
import numpy as np
from pathlib import Path

##############################################################################
### USER INPUT
##############################################################################

file_format = 0 # 0 for refl or 1 for rad_irrad. Select if the spectral evolution files format is reflectance (0) (three columns) or radiance/irradiance (1) (one column)
file_n_start = 122# character in the file name where naming starts
file_n_end = -4 # character in the file name where naming starts
meta_lines = 33 # number of metadata lines associated with the file

# set the path of your files folder 

data_folder = Path(r"R:\SET\Spatial Science\UAV\_data\Badger_Creek\20210407\Spectral_Evolution\20210408_BadgerCreek_leaf_spectra_SED" )

if file_format == 0:
# set name and output folder of your exported .csv dataframes
# for refl files

    outfile_csv = data_folder / "badger_lab_samples_refl_all_meta.csv" # select your output file
    spectra_ref_outfile_csv = data_folder / "badger_lab_samples_ref.csv" # select your output file
    spectra_rad_outfile_csv = data_folder / "badger_lab_samples_rad.csv" # select your output file
    spectra_refl_outfile_csv = data_folder / "badger_lab_samples_refl.csv" # select your output file

elif file_format == 1:
# for rad/irrad files
    outfile_csv = data_folder / "badger_solar_irrad_all_meta.csv" # select your output file
    spectra_outfile_csv = data_folder / "badger_solar_irrad.csv" # select your output file
    
#%% creates necessary variables
all_files = glob.glob(str(data_folder)  + "/*.sed")

file_n = []
meta_df = []        
spectra_df = []
all_data = []
spectra_ref_df = []
spectra_rad_df = []
spectra_refl_df = []

#%% read metadata into a pandas dataframe 

for filename in all_files:
    
    # read file number into a list of strings
    
     fn = filename[file_n_start:file_n_end] #select which charachters range of the file name are kept for the dataframe column headings
     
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

    if file_format == 0:
        
        # skiprows indicates the line from which the metadata ends and the spectrum starts and is defined by meta_lines
    
        ref_df = pd.read_csv(filename, header=None, sep='\s+', skiprows=meta_lines) # target radiance dataframe
        spectra_ref_df.append(ref_df)
        rad_df = pd.read_csv(filename, header=None, sep='\s+', skiprows=meta_lines) # target radiance dataframe
        spectra_rad_df.append(rad_df)
        refl_df = pd.read_csv(filename, header=None, sep='\s+', skiprows=meta_lines) # reflectance dataframe
        spectra_refl_df.append(refl_df)

    elif file_format == 1:
    
    # skiprows indicates the line from which the metadata ends and the spectrum starts    
    
        df = pd.read_csv(filename, header=None, sep='\s+', skiprows=meta_lines) 
        spectra_df.append(df)
         
#%% format and output dataframes 

# files ouput for rad / irrad files    
if file_format == 0:
    
     wave = ref_df[0] # define wavelength vector
     spectra_ref_df = pd.concat(spectra_ref_df, axis=1)
     spectra_ref_df = spectra_ref_df[1]
     spectra_rad_df = pd.concat(spectra_rad_df, axis=1)
     spectra_rad_df = spectra_rad_df[2]
     spectra_refl_df = pd.concat(spectra_refl_df, axis=1)
     spectra_refl_df = spectra_refl_df[3]
     
    # add wavelength (nm) as index

     spectra_ref_df = pd.concat([wave, spectra_ref_df], axis=1, ignore_index=True)
     spectra_ref_df = spectra_ref_df.set_index(0)
     spectra_ref_df.index.name = 'Wavelength (nm)'
     
     spectra_rad_df = pd.concat([wave, spectra_rad_df], axis=1, ignore_index=True)
     spectra_rad_df = spectra_rad_df.set_index(0)
     spectra_rad_df.index.name = 'Wavelength (nm)'
     
     spectra_refl_df = pd.concat([wave, spectra_refl_df], axis=1, ignore_index=True)
     spectra_refl_df = spectra_refl_df.set_index(0)
     spectra_refl_df.index.name = 'Wavelength (nm)'
     
    # add headers
    
     meta_df.columns = file_n
     spectra_ref_df.columns = file_n
     spectra_rad_df.columns = file_n
     spectra_refl_df.columns = file_n
    
    # merge metadata with spectra for extra dataframe if needed
    
     full_refl_df = [meta_df, spectra_refl_df]
     full_refl_df = pd.concat(full_refl_df)
    
    # output dataframes
    
     full_refl_df.to_csv(outfile_csv)
    
     spectra_ref_df.to_csv(spectra_ref_outfile_csv)
     spectra_rad_df.to_csv(spectra_rad_outfile_csv)
     spectra_refl_df.to_csv(spectra_refl_outfile_csv)

# files ouput for rad / irrad files
elif file_format == 1:
     
     spectra_df_concat = pd.concat(spectra_df, axis=1)
     wave = spectra_df[0] # define wavelength vector
     wave = wave[0] # define wavelength vector
     spectra_df = spectra_df_concat[1]
     
     # add wavelength (nm) as index
     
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