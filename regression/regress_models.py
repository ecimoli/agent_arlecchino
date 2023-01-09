# -*- coding: utf-8 -*-
"""
Created on Tue May 11 12:22:54 2021

@author: ecimoli
"""

# %% ##########################################################################
# IMPORT STATEMENTS & DEPENDECIES

import os
import numpy as np
import pysptools.spectro as spectro
from scipy.signal import savgol_filter
from pathlib import Path
import time
import numpy as np
import scipy.stats
import os
import matplotlib.pyplot as plt
import pandas as pd
from numpy import genfromtxt
from pathlib import Path
import spectral.io.envi as envi
from scipy.stats import binned_statistic
import math

# %% import dataframes

# define folders
data_folder_in = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data")
spectra_file = data_folder_in / "2019_2018_ice_cores_means_refl.csv"
variables_file = data_folder_in / "CE18_19_samples.xlsx"
# indices_file = data_folder_in / "2019_2018_ice_cores_means.csv"
outfile = data_folder_in / "2019_2018_ice_cores_means_refl.csv" # select your output file with model info



spectra_array = pd.read_csv(spectra_file, sep=',', index_col=0)
spectra_array.plot()
variables_array = pd.read_excel(variables_file, index_col=0)

indices_array = pd.read_csv(indices_file, sep=',', index_col=0)