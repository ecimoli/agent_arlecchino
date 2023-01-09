
# -*- coding: utf-8 -*-
"""
Created on Wed Sep 30 17:34:12 2020

Code to convert to transmittance and smoothing

@author: ecimoli
"""

__version__ = '0.1'


import glob
import numpy as np
from pathlib import Path
from data_imp.numpy_imp import *
import matplotlib
import seaborn as sns
from dask.distributed import performance_report
from specidx.spec_idx import *
from modules.visual import *
from data_imp.xarray_imp import *
from modules.filters_xr import *
from modules.spec_func import *
from dask.distributed import performance_report
from natsort import natsorted
import pandas as pd

# %% import dataframe

# define folder and file of hyperspectral image
data_folder_in = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data")
csv_file = data_folder_in / "2019_2018_ice_cores_means.csv"
outfile = outfile_csv = data_folder_in / "2019_2018_ice_cores_means_refl.csv" # select your output file

spectra_array = pd.read_csv(csv_file, sep=',', index_col=0)

spectra_array = spectra_array.reindex(natsorted(spectra_array.columns), axis=1)
index_stack = pd.DataFrame()

led18_array = pd.read_csv(r"D:\2019_Cape_Evans_data\2018-19_processed_data\2018_ice_core_LS_means.csv", sep=',', index_col=0)
led19_array = pd.read_csv(r"D:\2019_Cape_Evans_data\2018-19_processed_data\2019_ice_core_LS_means.csv", sep=',', index_col=0)
led19_array.plot()
led18_array.plot()
spectra_array.plot()

# means of lights
led_2018 = led18_array[['LS_1-4','LS_8']].mean(axis=1)
sol_2018 = led18_array[['LS_sol_12-19','LS_sol_20','LS_sol_21-28','LS_sol_37-40']].mean(axis=1)
sol1_2019 = led19_array[['1-12_day13','13-17_day15_35_ms','1-12_day13_2']].mean(axis=1)
sol2_2019 = led19_array[['22-30_day_19_30_ms_2','22-30_day_19_35_ms_2','22-30_day_19_35_ms_1','18-21_day16_30_ms','18-21_day16_30_ms']].mean(axis=1)

led_2018.plot()
sol_2018.plot()
sol1_2019.plot()
sol2_2019.plot()

cores_led_2018 = spectra_array.iloc[:, 0:18].div(led_2018, axis=0)
cores_sol_2018 = spectra_array.iloc[:, 18:54].div(sol_2018, axis=0)
cores_sol1_2019 = spectra_array.iloc[:, 54:90].div(sol1_2019, axis=0)
cores_sol2_2019 = spectra_array.iloc[:, 90:173].div(sol2_2019, axis=0)

refl_array = pd.concat([cores_led_2018, cores_sol_2018, cores_sol1_2019, cores_sol2_2019], axis=1)

refl_array.plot()
refl_array.to_csv(outfile_csv)
# %% import entire ENVI image data
# define working folders and files

# define folder and file of hyperspectral image
data_folder_in = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\CE18_19_HIce_transects\2019_transect_3\CE2019_T3_BA4_forward_2019-11-20_11-39-39")
img_file = data_folder_in / "blue_panel.bil"  #
hdr_file = data_folder_in / "blue_panel.hdr"  #

# dask web interface: http://distributed.dask.org/en/latest/web.html
client = Client(processes=False)
print(client)
print("Open browser and enter the following URL for Dask dashboard: " + str(client.dashboard_link))
t0 = time.perf_counter()

# open xarray with chunks creates a dask array
img_array = load_envi_rioxr(hdr_file, img_file, band=1, x=300, y=300, x_label='x', y_label='y')
img_bands = img_array.coords[
            'wavelength'].values  # creates a wavelengths vector array for compatibility with other functions

# open reference spectra

# open xarray with chunks creates a dask array

t_img_array = ref_norm_xr(darray, spectra_df, dim=None)

t_img_array.isel(wavelength=80).plot()
t_img_array.isel(x=10, y=10).plot()
img_array.isel(x=10, y=10).plot()


# crop wavelength range

peak = spectral_array.sel(wavelength=slice(w1, w2))

# smooth


# export