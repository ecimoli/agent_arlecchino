# -*- coding: utf-8 -*-
"""
Created on Fri May 21 14:25:58 2021

@author: ecimoli
"""

##############################################################################
# IMPORT STATEMENTS
import os
import pandas as pd
import glob
import numpy as np
from pathlib import Path
import matplotlib
##############################################################################
### USER INPUT
##############################################################################

file_n_start = 80# character in the file name where naming starts
file_n_end = -4 # character in the file name where naming starts
meta_lines = 11 # number of spectrums in the file

# set the path of your files folder

data_folder = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_transects\2019_transect_6\CE2019_t6_forward_2019-11-24_10-28-11")

# set name and output folder of your exported .csv dataframes
# for refl files

outfile_csv = data_folder / "after_dark_zone.csv" # select your output file
spectra_mean_outfile_csv = data_folder / "after_dark_zone.csv" # select your output file

#%% creates necessary variables
all_files = glob.glob(str(data_folder) + "/*.txt")

file_n = []
meta_df = []
spectra_df = []
all_data = []
spectra_mean = []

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

        # skiprows indicates the line from which the metadata ends and the spectrum starts and is defined by meta_lines
        mean_df = pd.read_csv(filename, header=None, sep='\s+', skiprows=meta_lines) # reflectance dataframe
        spectra_mean.append(mean_df)

#%% format and output dataframes

wave = mean_df[0] # define wavelength vector
spectra_mean = pd.concat(spectra_mean, axis=1)

# add wavelength (nm) as index
spectra_mean = pd.concat([wave, spectra_mean], axis=1, ignore_index=True)
spectra_mean = spectra_mean.set_index(0)
spectra_mean.index.name = 'Wavelength (nm)'
spectra_mean = spectra_mean.drop(spectra_mean.columns[[0, 1]], axis=1)  #select columns or spectrums to drop including wavelength

spectra_mean.plot()

spectra_mean = spectra_mean.mean(axis=1)
# add headers
meta_df.columns = file_n
spectra_mean.columns = file_n

# merge metadata with spectra for extra dataframe if needed
full_df = [meta_df, spectra_mean]
full_df = pd.concat(full_df)

# output dataframes
full_df.to_csv(outfile_csv)
spectra_mean.to_csv(spectra_mean_outfile_csv)
