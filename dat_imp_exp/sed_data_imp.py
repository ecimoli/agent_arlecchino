# -*- coding: utf-8 -*-
"""
Created on Fri Mar  5 09:25:46 2021

Select folder where all .sed files from the Spectral Evolution are stored. 
Its better to make folders for unique dataypes 
e.g., all IRRAD measurements of one specific task in one folder, 
all samples measurements in another and so on.

@author: ecimoli & SPECTRAL HUNTERS PTY
"""
# importing modules
import os
import pandas as pd
import glob
import numpy as np

file_format = 0 # 0 for refl or 1 for rad_irrad. Select if the spectral evolution files format is reflectance (0) (three columns) or radiance/irradiance (1) (one column)
file_n_start = 104 # character in the file name where naming starts
file_n_end = -4 # character in the file name where naming starts
meta_lines = 26 # number of metadata lines associated with the file

# set the path of your files folder 
path = r"R:\SET\Spatial Science\UAV\_data\Swansea_Brodribb\20210218\spectra\Corrected_3_24_2021" 
# path = r"E:\Swansea\Spectral_evolution\20210217\IRRAD_data"
# path = r"R:\SET\Spatial Science\UAV\_data\Riveaux_HuonPine\20210107\Spectral_Evolution\2021_Jan_07_Riveaux_Creek_8_RAD_field_samples"

if file_format == 0:
# set name and output folder of your exported .csv dataframes
# for refl files
    # outfile_csv = r"R:\SET\Spatial Science\UAV\_data\IMAS\20210303_Plastic_Spectra\20210303_Plastic_Polymers_library\20210303_lab_spectra_polymers.csv" # select your output file
    # spectra_ref_outfile_csv = r"R:\SET\Spatial Science\UAV\_data\IMAS\20210303_Plastic_Spectra\20210303_Plastic_Polymers_library\20210303_lab_spectra_ref_only_polymers.csv" # select your output file
    # spectra_rad_outfile_csv = r"R:\SET\Spatial Science\UAV\_data\IMAS\20210303_Plastic_Spectra\20210303_Plastic_Polymers_library\20210303_lab_spectra_rad_only_polymers.csv" # select your output file
    # spectra_refl_outfile_csv = r"R:\SET\Spatial Science\UAV\_data\IMAS\20210303_Plastic_Spectra\20210303_Plastic_Polymers_library\20210303_lab_spectra_refl_only_polymers.csv" # select your output file

    outfile_csv = r"R:\SET\Spatial Science\UAV\_data\Swansea_Brodribb\20210218\spectra\Corrected_3_24_2021\swansea_panels.csv" # select your output file
    spectra_ref_outfile_csv = r"R:\SET\Spatial Science\UAV\_data\Swansea_Brodribb\20210218\spectra\Corrected_3_24_2021\swansea_panels_ref.csv" # select your output file
    spectra_rad_outfile_csv = r"R:\SET\Spatial Science\UAV\_data\Swansea_Brodribb\20210218\spectra\Corrected_3_24_2021\swansea_panels_rad.csv" # select your output file
    spectra_refl_outfile_csv = r"R:\SET\Spatial Science\UAV\_data\Swansea_Brodribb\20210218\spectra\Corrected_3_24_2021\swansea_panels_refl.csv" # select your output file

elif file_format == 1:
# for rad/irrad files
    outfile_csv = r"R:\SET\Spatial Science\UAV\_data\Riveaux_HuonPine\20210107\Spectral_Evolution\2021_Jan_07_Riveaux_Creek_8_RAD_field_samples\20210107_RAD_field_samples.csv" # select your output file
    spectra_outfile_csv = r"R:\SET\Spatial Science\UAV\_data\Riveaux_HuonPine\20210107\Spectral_Evolution\2021_Jan_07_Riveaux_Creek_8_RAD_field_samples\20210107_RAD_spectra_field_samples.csv" # select your output file
    
#%% creates necessary variables
all_files = glob.glob(path + "/*.sed")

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
 
#%% read spectral data into a singl pandas dataframe per column  

for filename in all_files:

    if file_format == 0:
        
          # skiprows indicates the line from which the metadata ends and the spectrum starts
    
        ref_df = pd.read_fwf(filename, header=0, colspecs = [(0,6),(6,20)], skiprows=meta_lines, index_col = 0) # target radiance dataframe
        spectra_ref_df.append(ref_df)
        rad_df = pd.read_fwf(filename, header=0, colspecs = [(0,6),(20,34)], skiprows=meta_lines, index_col = 0) # target radiance dataframe
        spectra_rad_df.append(rad_df)
        refl_df = pd.read_fwf(filename, header=0, colspecs = [(0,6),(36,None)], skiprows=meta_lines, index_col = 0) # reflectance dataframe
        spectra_refl_df.append(refl_df)

    elif file_format == 1:
    
    # skiprows indicates the line from which the metadata ends and the spectrum starts    
    
         df = pd.read_fwf(filename, header=0, colspecs = [(6,None)], skiprows=32, index_col = 0)  # select number from which the column starts
        
         spectra_df.append(df)
         
#%% format and output dataframes 

wave = pd.read_fwf(filename, header=0, colspecs = [(0,6)], skiprows=meta_lines)   

# files ouput for rad / irrad files    
if file_format == 0:
    
     spectra_ref_df = pd.concat(spectra_ref_df, axis=1, ignore_index=True)
     spectra_rad_df = pd.concat(spectra_rad_df, axis=1, ignore_index=True)
     spectra_refl_df = pd.concat(spectra_refl_df, axis=1, ignore_index=True)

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
    
     spectra_df = pd.concat(spectra_df, axis=1, ignore_index=True)
     
     # add headers
     meta_df.columns = file_n
     spectra_df.columns = file_n
    
    # merge metadata with spectra for extra dataframe if needed
         
     full_df = [meta_df, spectra_df]
     full_df = pd.concat(full_df)
    
    # output dataframes
    
     full_df.to_csv(outfile_csv)
     spectra_df.to_csv(spectra_outfile_csv)