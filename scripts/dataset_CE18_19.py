# -*- coding: utf-8 -*-
"""
Created on Tue May 11 12:22:54 2021

@author: ecimoli
"""
# %% ##########################################################################
# IMPORT STATEMENTS & DEPENDECIES
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import numpy as np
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
from sklearn.linear_model import LinearRegression
from scipy.signal import savgol_filter
from datetime import datetime, date

# %% import dataframes

# define folders----------------------------
data_folder_in = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\regress")
# cores
spec_file = data_folder_in / "2019_2018_ice_cores_means_refl.csv"
idx_file = data_folder_in / "2019_2018_spec_idx.csv"
samp_file = data_folder_in / "CE18_19_samples.xlsx"
# light
trs_panels_file = data_folder_in / "2024_TRS_panels_lab.xlsx"
trios_panels_file = data_folder_in / "2019_TriOS_panels_mW_PFD.xlsx"
com_light_file = data_folder_in / "2019_community_light_mW_PFD.xlsx"
# transects trios
trios_all_T_file = data_folder_in / "2019_TriOS_SAM_transects.csv"
# TiFi air irradiance
trios_air_T2_file = data_folder_in / "2019_TiFi_Air_20191118_T2.csv"
trios_air_T3_file = data_folder_in / "2019_TiFi_Air_BlueA4_20191120_T3.csv"
trios_air_T4_file = data_folder_in / "2019_TiFi_Air_RedB4_20191120_T4.csv"
trios_air_T6_file = data_folder_in / "2019_TiFi_Air_20191124_T6.csv"

# import files--------------------------
# cores
spec_array = pd.read_csv(spec_file, sep=',', index_col=0).T
idx_array = pd.read_csv(idx_file, sep=',', index_col=0)
samp_array = pd.read_excel(samp_file, index_col=0)
# light
trs_panels_array = pd.read_excel(trs_panels_file, index_col=0)
com_light_mW = pd.read_excel(com_light_file, sheet_name='mW', index_col=0)
com_light_PFD = pd.read_excel(com_light_file, sheet_name='PFD', index_col=0)
trios_panels = pd.read_excel(trios_panels_file,  index_col=0)

# transects trios
trios_all_T = pd.read_csv(trios_all_T_file, sep=',', index_col=0)
# TiFi air irradiance
trios_air_T2 = pd.read_csv(trios_air_T2_file, sep=',', index_col=0)
trios_air_T3 = pd.read_csv(trios_air_T3_file, sep=',', index_col=0)
trios_air_T4 = pd.read_csv(trios_air_T4_file, sep=',', index_col=0)
trios_air_T6 = pd.read_csv(trios_air_T6_file, sep=',', index_col=0)

# Plot spectral examples
ax = spec_array[120:132].T.plot(cmap='viridis')
# Move legend outside
ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
plt.show()
# Adjust layout
plt.tight_layout()

# Drop NaNs
spec_array = spec_array.dropna(axis=1, how='all')

# Smoothing
spec_array_smooth = savgol_filter(spec_array, 9,
                                  polyorder=1)  # more parameters can be addedd e.g., derivatives
spec_array_smooth = pd.DataFrame(data=spec_array_smooth, columns=spec_array.columns,
                                 index=spec_array.index)  # 1st row as the column names
# Plot smoothed example
ax = spec_array_smooth[120:132].T.plot(cmap='viridis')
spec_array = spec_array_smooth
# Move legend outside
ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
plt.show()
# Adjust layout
plt.tight_layout()

# cropping
minb = min(spec_array.columns, key=lambda x: abs(x - 450))
maxb = min(spec_array.columns, key=lambda x: abs(x - 750))
minbi = np.where(spec_array.columns == minb)[0][0]
maxbi = np.where(spec_array.columns == maxb)[0][0]
spec_array = spec_array.iloc[:, minbi:maxbi]

# %% Remove samples/rows from dataframe such as outliers, NaNs, missing/bad samples
# test 2018
# spec_array = spec_array[:-119]
# samp_array = samp_array[:-119]
# idx_array = idx_array[:-119]
#
# # test 2019
# spec_array = spec_array[-119:]
# samp_array = samp_array[-119:]
# idx_array = idx_array[-119:]

# remove missing samples
spec_array = spec_array.drop(labels=['C75', 'C61', 'C61mid', 'C61top', 'C61top2'], axis=0)
samp_array = samp_array.drop(labels=['C75', 'C61', 'C61mid', 'C61top', 'C61top2'], axis=0)
idx_array = idx_array.drop(labels=['C75', 'C61', 'C61mid', 'C61top', 'C61top2'], axis=0)

# remove outliers bad samples
spec_array = spec_array.drop(labels=['C9', 'C47', 'C48', 'C70top', 'C73mid', 'C79top2'], axis=0)
samp_array = samp_array.drop(labels=['C9', 'C47', 'C48', 'C70top', 'C73mid', 'C79top2'], axis=0)
idx_array = idx_array.drop(labels=['C9', 'C47', 'C48', 'C70top', 'C73mid', 'C79top2'], axis=0)

# calculate derivative spectra
# 1st derivative
dR_array = spec_array.diff(axis=1)
dR_array = dR_array.iloc[:, 1:]
ax = dR_array[120:132].T.plot(cmap='viridis')
ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
plt.show()
# Adjust layout
plt.tight_layout()
# 2nd derivative
ddR_array = dR_array.diff(axis=1)
ddR_array = ddR_array.iloc[:, 1:]
ax = ddR_array[120:132].T.plot(cmap='viridis')
ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
plt.show()
# Adjust layout
plt.tight_layout()

# DD+DT:chla and PPC:PSC remove samples/rows from analyses
spec_array_acp = spec_array[samp_array['DD+DT:chla'].notna()]
dR_array_acp = dR_array[samp_array['DD+DT:chla'].notna()]
ddR_array_acp = ddR_array[samp_array['DD+DT:chla'].notna()]
samp_array_acp = samp_array[samp_array['DD+DT:chla'].notna()]
idx_array_acp = idx_array[samp_array['DD+DT:chla'].notna()]

# Fuco:chla remove samples/rows from analyses
spec_array_fuc = spec_array[samp_array['Fuco:chla'].notna()]
dR_array_fuc = dR_array[samp_array['DD+DT:chla'].notna()]
ddR_array_fuc = ddR_array[samp_array['DD+DT:chla'].notna()]
samp_array_fuc = samp_array[samp_array['Fuco:chla'].notna()]
idx_array_fuc = idx_array[samp_array['Fuco:chla'].notna()]

# %% Preliminary plotting
# settings sns parameters
sns.set()
sns.set_theme(style='white')
sns.set_context("paper", font_scale=1.5)
sns.cubehelix_palette(as_cmap=True, reverse=True)

panels_palette = {
    'red': 'firebrick',
    'green': 'forestgreen',
    'blue': 'royalblue',
    'grey': 'grey',
    'black': 'dimgray',
    'natural': 'powderblue',
}

colors = ['dimgray', 'grey', 'blue', 'purple']
labels = ['Legend 1', 'Legend 2', 'Legend 3', 'Legend 4']

core_sections = ["abovetop", "top", "middle", "bottom"]

panels_treatments = ['natural', "red", "green", "blue", "black", 'grey']
# %% plot selected spectrums
spec_array[115:130].T.plot()
plt.legend([], [], frameon=False)

# add spectrums means plus minus std both radiance and transmittance
result = pd.concat([samp_array, spec_array], axis=1)

#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# all bottoms NATURAL----------------------------------------
result.loc['mean_bottom_natural'] = result.loc[
    (result['Location_label'] == 'natural') & (result['Cut_label'] == 'bottom')].mean(axis=0)
result.loc['std_bottom_natural'] = result.loc[
    (result['Location_label'] == 'natural') & (result['Cut_label'] == 'bottom')].std(axis=0)

# Create the line plot for the mean spectra
wavelengths = result.columns[37:194].to_numpy().astype(int)
mean_spectrum = result.loc['mean_bottom_natural'][37:194].to_numpy().astype(float)
std_deviation = result.loc['std_bottom_natural'][37:194].to_numpy().astype(float)
plt.plot(wavelengths, mean_spectrum, label='Mean Spectra', color='dimgrey')

# Fill between the upper and lower bounds defined by mean +/- std deviation
plt.fill_between(wavelengths, mean_spectrum - std_deviation, mean_spectrum + std_deviation,
                 alpha=0.5, color='powderblue', label='Mean +/- Std Deviation')

# all bottoms RED--------------------------------------------
result.loc['mean_bottom_red'] = result.loc[
    (result['Location_label'] == 'red') & (result['Cut_label'] == 'bottom')].mean(axis=0)
result.loc['std_bottom_red'] = result.loc[(result['Location_label'] == 'red') & (result['Cut_label'] == 'bottom')].std(
    axis=0)

# Create the line plot for the mean spectra
wavelengths = result.columns[37:194].to_numpy().astype(int)
mean_spectrum = result.loc['mean_bottom_red'][37:194].to_numpy().astype(float)
std_deviation = result.loc['std_bottom_red'][37:194].to_numpy().astype(float)
plt.plot(wavelengths, mean_spectrum, label='Mean Spectra', color='dimgrey')

# Fill between the upper and lower bounds defined by mean +/- std deviation
plt.fill_between(wavelengths, mean_spectrum - std_deviation, mean_spectrum + std_deviation,
                 alpha=0.5, color='firebrick', label='Mean +/- Std Deviation')

# all bottoms GREEN-----------------------------------
result.loc['mean_bottom_green'] = result.loc[
    (result['Location_label'] == 'green') & (result['Cut_label'] == 'bottom')].mean(axis=0)
result.loc['std_bottom_green'] = result.loc[
    (result['Location_label'] == 'green') & (result['Cut_label'] == 'bottom')].std(axis=0)

# Create the line plot for the mean spectra
wavelengths = result.columns[37:194].to_numpy().astype(int)
mean_spectrum = result.loc['mean_bottom_green'][37:194].to_numpy().astype(float)
std_deviation = result.loc['std_bottom_green'][37:194].to_numpy().astype(float)
plt.plot(wavelengths, mean_spectrum, label='Mean Spectra', color='forestgreen')

# Fill between the upper and lower bounds defined by mean +/- std deviation
plt.fill_between(wavelengths, mean_spectrum - std_deviation, mean_spectrum + std_deviation,
                 alpha=0.5, color='forestgreen', label='Mean +/- Std Deviation')

# all bottoms BLUE-------------------------------------------------
result.loc['mean_bottom_blue'] = result.loc[
    (result['Location_label'] == 'blue') & (result['Cut_label'] == 'bottom')].mean(axis=0)
result.loc['std_bottom_blue'] = result.loc[
    (result['Location_label'] == 'blue') & (result['Cut_label'] == 'bottom')].std(axis=0)

# Create the line plot for the mean spectra
wavelengths = result.columns[37:194].to_numpy().astype(int)
mean_spectrum = result.loc['mean_bottom_blue'][37:194].to_numpy().astype(float)
std_deviation = result.loc['std_bottom_blue'][37:194].to_numpy().astype(float)
plt.plot(wavelengths, mean_spectrum, label='Mean Spectra', color='dimgrey')

# Fill between the upper and lower bounds defined by mean +/- std deviation
plt.fill_between(wavelengths, mean_spectrum - std_deviation, mean_spectrum + std_deviation,
                 alpha=0.5, color='royalblue', label='Mean +/- Std Deviation')

# all bottoms BLACK----------------------------------------------
result.loc['mean_bottom_black'] = result.loc[
    (result['Location_label'] == 'black') & (result['Cut_label'] == 'bottom')].mean(axis=0)
result.loc['std_bottom_black'] = result.loc[
    (result['Location_label'] == 'black') & (result['Cut_label'] == 'bottom')].std(axis=0)

# Create the line plot for the mean spectra
wavelengths = result.columns[37:194].to_numpy().astype(int)
mean_spectrum = result.loc['mean_bottom_black'][37:194].to_numpy().astype(float)
std_deviation = result.loc['std_bottom_black'][37:194].to_numpy().astype(float)
plt.plot(wavelengths, mean_spectrum, label='Mean Spectra', color='dimgrey')

# Fill between the upper and lower bounds defined by mean +/- std deviation
plt.fill_between(wavelengths, mean_spectrum - std_deviation, mean_spectrum + std_deviation,
                 alpha=0.5, color='dimgray', label='Mean +/- Std Deviation')

# all bottoms GREY-------------------------------------------------------
result.loc['mean_bottom_grey'] = result.loc[
    (result['Location_label'] == 'grey') & (result['Cut_label'] == 'bottom')].mean(axis=0)
result.loc['std_bottom_grey'] = result.loc[
    (result['Location_label'] == 'grey') & (result['Cut_label'] == 'bottom')].std(axis=0)

# Create the line plot for the mean spectra
wavelengths = result.columns[37:194].to_numpy().astype(int)
mean_spectrum = result.loc['mean_bottom_grey'][37:194].to_numpy().astype(float)
std_deviation = result.loc['std_bottom_grey'][37:194].to_numpy().astype(float)
plt.plot(wavelengths, mean_spectrum, label='Mean Spectra', color='dimgrey')

# Fill between the upper and lower bounds defined by mean +/- std deviation
plt.fill_between(wavelengths, mean_spectrum - std_deviation, mean_spectrum + std_deviation,
                 alpha=0.5, color='grey', label='Mean +/- Std Deviation')

#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# all middles NATURAL----------------------------------------
result.loc['mean_middle_natural'] = result.loc[
    (result['Location_label'] == 'natural') & (result['Cut_label'] == 'middle')].mean(axis=0)
result.loc['std_middle_natural'] = result.loc[
    (result['Location_label'] == 'natural') & (result['Cut_label'] == 'middle')].std(axis=0)

# Create the line plot for the mean spectra
wavelengths = result.columns[37:194].to_numpy().astype(int)
mean_spectrum = result.loc['mean_middle_natural'][37:194].to_numpy().astype(float)
std_deviation = result.loc['std_middle_natural'][37:194].to_numpy().astype(float)
plt.plot(wavelengths, mean_spectrum, label='Mean Spectra', color='dimgrey')

# Fill between the upper and lower bounds defined by mean +/- std deviation
plt.fill_between(wavelengths, mean_spectrum - std_deviation, mean_spectrum + std_deviation,
                 alpha=0.5, color='powderblue', label='Mean +/- Std Deviation')

# all middles RED--------------------------------------------
result.loc['mean_middle_red'] = result.loc[
    (result['Location_label'] == 'red') & (result['Cut_label'] == 'middle')].mean(axis=0)
result.loc['std_middle_red'] = result.loc[(result['Location_label'] == 'red') & (result['Cut_label'] == 'middle')].std(
    axis=0)

# Create the line plot for the mean spectra
wavelengths = result.columns[37:194].to_numpy().astype(int)
mean_spectrum = result.loc['mean_middle_red'][37:194].to_numpy().astype(float)
std_deviation = result.loc['std_middle_red'][37:194].to_numpy().astype(float)
plt.plot(wavelengths, mean_spectrum, label='Mean Spectra', color='dimgrey')

# Fill between the upper and lower bounds defined by mean +/- std deviation
plt.fill_between(wavelengths, mean_spectrum - std_deviation, mean_spectrum + std_deviation,
                 alpha=0.5, color='firebrick', label='Mean +/- Std Deviation')

# all middles GREEN--------------------------------------
result.loc['mean_middle_green'] = result.loc[
    (result['Location_label'] == 'green') & (result['Cut_label'] == 'middle')].mean(axis=0)
result.loc['std_middle_green'] = result.loc[
    (result['Location_label'] == 'green') & (result['Cut_label'] == 'middle')].std(axis=0)

# Create the line plot for the mean spectra
wavelengths = result.columns[37:194].to_numpy().astype(int)
mean_spectrum = result.loc['mean_middle_green'][37:194].to_numpy().astype(float)
std_deviation = result.loc['std_middle_green'][37:194].to_numpy().astype(float)
plt.plot(wavelengths, mean_spectrum, label='Mean Spectra', color='forestgreen')

# Fill between the upper and lower bounds defined by mean +/- std deviation
plt.fill_between(wavelengths, mean_spectrum - std_deviation, mean_spectrum + std_deviation,
                 alpha=0.5, color='forestgreen', label='Mean +/- Std Deviation')

#all middles BLUE-------------------------------------------
result.loc['mean_middle_blue'] = result.loc[
    (result['Location_label'] == 'blue') & (result['Cut_label'] == 'middle')].mean(axis=0)
result.loc['std_middle_blue'] = result.loc[
    (result['Location_label'] == 'blue') & (result['Cut_label'] == 'middle')].std(axis=0)

# Create the line plot for the mean spectra
wavelengths = result.columns[37:194].to_numpy().astype(int)
mean_spectrum = result.loc['mean_middle_blue'][37:194].to_numpy().astype(float)
std_deviation = result.loc['std_middle_blue'][37:194].to_numpy().astype(float)
plt.plot(wavelengths, mean_spectrum, label='Mean Spectra', color='dimgrey')

# Fill between the upper and lower bounds defined by mean +/- std deviation
plt.fill_between(wavelengths, mean_spectrum - std_deviation, mean_spectrum + std_deviation,
                 alpha=0.5, color='royalblue', label='Mean +/- Std Deviation')

#all middles BLACK------------------------------------------
result.loc['mean_middle_black'] = result.loc[
    (result['Location_label'] == 'black') & (result['Cut_label'] == 'middle')].mean(axis=0)
result.loc['std_middle_black'] = result.loc[
    (result['Location_label'] == 'black') & (result['Cut_label'] == 'middle')].std(axis=0)

# Create the line plot for the mean spectra
wavelengths = result.columns[37:194].to_numpy().astype(int)
mean_spectrum = result.loc['mean_middle_black'][37:194].to_numpy().astype(float)
std_deviation = result.loc['std_middle_black'][37:194].to_numpy().astype(float)
plt.plot(wavelengths, mean_spectrum, label='Mean Spectra', color='dimgrey')

# Fill between the upper and lower bounds defined by mean +/- std deviation
plt.fill_between(wavelengths, mean_spectrum - std_deviation, mean_spectrum + std_deviation,
                 alpha=0.5, color='dimgray', label='Mean +/- Std Deviation')

#all middles GREY-------------------------------------------
result.loc['mean_middle_grey'] = result.loc[
    (result['Location_label'] == 'grey') & (result['Cut_label'] == 'middle')].mean(axis=0)
result.loc['std_middle_grey'] = result.loc[
    (result['Location_label'] == 'grey') & (result['Cut_label'] == 'middle')].std(axis=0)

# Create the line plot for the mean spectra
wavelengths = result.columns[37:194].to_numpy().astype(int)
mean_spectrum = result.loc['mean_middle_grey'][37:194].to_numpy().astype(float)
std_deviation = result.loc['std_middle_grey'][37:194].to_numpy().astype(float)
plt.plot(wavelengths, mean_spectrum, label='Mean Spectra', color='dimgrey')

# Fill between the upper and lower bounds defined by mean +/- std deviation
plt.fill_between(wavelengths, mean_spectrum - std_deviation, mean_spectrum + std_deviation,
                 alpha=0.5, color='grey', label='Mean +/- Std Deviation')

#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# all tops NATURAL-----------------------------------------
result.loc['mean_top_natural'] = result.loc[
    (result['Location_label'] == 'natural') & (result['Cut_label'] == 'top')].mean(axis=0)
result.loc['std_top_natural'] = result.loc[
    (result['Location_label'] == 'natural') & (result['Cut_label'] == 'top')].std(axis=0)

# Create the line plot for the mean spectra
wavelengths = result.columns[37:194].to_numpy().astype(int)
mean_spectrum = result.loc['mean_top_natural'][37:194].to_numpy().astype(float)
std_deviation = result.loc['std_top_natural'][37:194].to_numpy().astype(float)
plt.plot(wavelengths, mean_spectrum, label='Mean Spectra', color='dimgrey')

# Fill between the upper and lower bounds defined by mean +/- std deviation
plt.fill_between(wavelengths, mean_spectrum - std_deviation, mean_spectrum + std_deviation,
                 alpha=0.5, color='powderblue', label='Mean +/- Std Deviation')

# all tops RED--------------------------------------------
result.loc['mean_top_red'] = result.loc[
    (result['Location_label'] == 'red') & (result['Cut_label'] == 'top')].mean(axis=0)
result.loc['std_top_red'] = result.loc[(result['Location_label'] == 'red') & (result['Cut_label'] == 'top')].std(
    axis=0)

# Create the line plot for the mean spectra
wavelengths = result.columns[37:194].to_numpy().astype(int)
mean_spectrum = result.loc['mean_top_red'][37:194].to_numpy().astype(float)
std_deviation = result.loc['std_top_red'][37:194].to_numpy().astype(float)
plt.plot(wavelengths, mean_spectrum, label='Mean Spectra', color='dimgrey')

# Fill between the upper and lower bounds defined by mean +/- std deviation
plt.fill_between(wavelengths, mean_spectrum - std_deviation, mean_spectrum + std_deviation,
                 alpha=0.5, color='firebrick', label='Mean +/- Std Deviation')

# all tops GREEN--------------------------------------
result.loc['mean_top_green'] = result.loc[
    (result['Location_label'] == 'green') & (result['Cut_label'] == 'top')].mean(axis=0)
result.loc['std_top_green'] = result.loc[
    (result['Location_label'] == 'green') & (result['Cut_label'] == 'top')].std(axis=0)

# Create the line plot for the mean spectra
wavelengths = result.columns[37:194].to_numpy().astype(int)
mean_spectrum = result.loc['mean_top_green'][37:194].to_numpy().astype(float)
std_deviation = result.loc['std_top_green'][37:194].to_numpy().astype(float)
plt.plot(wavelengths, mean_spectrum, label='Mean Spectra', color='forestgreen')

# Fill between the upper and lower bounds defined by mean +/- std deviation
plt.fill_between(wavelengths, mean_spectrum - std_deviation, mean_spectrum + std_deviation,
                 alpha=0.5, color='forestgreen', label='Mean +/- Std Deviation')

#all tops BLUE-------------------------------------------
result.loc['mean_top_blue'] = result.loc[
    (result['Location_label'] == 'blue') & (result['Cut_label'] == 'top')].mean(axis=0)
result.loc['std_top_blue'] = result.loc[
    (result['Location_label'] == 'blue') & (result['Cut_label'] == 'top')].std(axis=0)

# Create the line plot for the mean spectra
wavelengths = result.columns[37:194].to_numpy().astype(int)
mean_spectrum = result.loc['mean_top_blue'][37:194].to_numpy().astype(float)
std_deviation = result.loc['std_top_blue'][37:194].to_numpy().astype(float)
plt.plot(wavelengths, mean_spectrum, label='Mean Spectra', color='dimgrey')

# Fill between the upper and lower bounds defined by mean +/- std deviation
plt.fill_between(wavelengths, mean_spectrum - std_deviation, mean_spectrum + std_deviation,
                 alpha=0.5, color='royalblue', label='Mean +/- Std Deviation')

#all tops BLACK------------------------------------------
result.loc['mean_top_black'] = result.loc[
    (result['Location_label'] == 'black') & (result['Cut_label'] == 'top')].mean(axis=0)
result.loc['std_top_black'] = result.loc[
    (result['Location_label'] == 'black') & (result['Cut_label'] == 'top')].std(axis=0)

# Create the line plot for the mean spectra
wavelengths = result.columns[37:194].to_numpy().astype(int)
mean_spectrum = result.loc['mean_top_black'][37:194].to_numpy().astype(float)
std_deviation = result.loc['std_top_black'][37:194].to_numpy().astype(float)
plt.plot(wavelengths, mean_spectrum, label='Mean Spectra', color='dimgrey')

# Fill between the upper and lower bounds defined by mean +/- std deviation
plt.fill_between(wavelengths, mean_spectrum - std_deviation, mean_spectrum + std_deviation,
                 alpha=0.5, color='dimgray', label='Mean +/- Std Deviation')

#all tops GREY-------------------------------------------
result.loc['mean_top_grey'] = result.loc[
    (result['Location_label'] == 'grey') & (result['Cut_label'] == 'top')].mean(axis=0)
result.loc['std_top_grey'] = result.loc[
    (result['Location_label'] == 'grey') & (result['Cut_label'] == 'top')].std(axis=0)

# Create the line plot for the mean spectra
wavelengths = result.columns[37:194].to_numpy().astype(int)
mean_spectrum = result.loc['mean_top_grey'][37:194].to_numpy().astype(float)
std_deviation = result.loc['std_top_grey'][37:194].to_numpy().astype(float)
plt.plot(wavelengths, mean_spectrum, label='Mean Spectra', color='dimgrey')

# Fill between the upper and lower bounds defined by mean +/- std deviation
plt.fill_between(wavelengths, mean_spectrum - std_deviation, mean_spectrum + std_deviation,
                 alpha=0.5, color='grey', label='Mean +/- Std Deviation')

#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# all abovetops NATURAL-----------------------------------------
result.loc['mean_abovetop_natural'] = result.loc[
    (result['Location_label'] == 'natural') & (result['Cut_label'] == 'abovetop')].mean(axis=0)
result.loc['std_abovetop_natural'] = result.loc[
    (result['Location_label'] == 'natural') & (result['Cut_label'] == 'abovetop')].std(axis=0)

# Create the line plot for the mean spectra
wavelengths = result.columns[37:194].to_numpy().astype(int)
mean_spectrum = result.loc['mean_abovetop_natural'][37:194].to_numpy().astype(float)
std_deviation = result.loc['std_abovetop_natural'][37:194].to_numpy().astype(float)
plt.plot(wavelengths, mean_spectrum, label='Mean Spectra', color='dimgrey')

# Fill between the upper and lower bounds defined by mean +/- std deviation
plt.fill_between(wavelengths, mean_spectrum - std_deviation, mean_spectrum + std_deviation,
                 alpha=0.5, color='powderblue', label='Mean +/- Std Deviation')

# all abovetops RED--------------------------------------------
result.loc['mean_abovetop_red'] = result.loc[
    (result['Location_label'] == 'red') & (result['Cut_label'] == 'abovetop')].mean(axis=0)
result.loc['std_abovetop_red'] = result.loc[(result['Location_label'] == 'red') & (result['Cut_label'] == 'abovetop')].std(
    axis=0)

# Create the line plot for the mean spectra
wavelengths = result.columns[37:194].to_numpy().astype(int)
mean_spectrum = result.loc['mean_abovetop_red'][37:194].to_numpy().astype(float)
std_deviation = result.loc['std_abovetop_red'][37:194].to_numpy().astype(float)
plt.plot(wavelengths, mean_spectrum, label='Mean Spectra', color='dimgrey')

# Fill between the upper and lower bounds defined by mean +/- std deviation
plt.fill_between(wavelengths, mean_spectrum - std_deviation, mean_spectrum + std_deviation,
                 alpha=0.5, color='firebrick', label='Mean +/- Std Deviation')

# all abovetops GREEN--------------------------------------
result.loc['mean_abovetop_green'] = result.loc[
    (result['Location_label'] == 'green') & (result['Cut_label'] == 'abovetop')].mean(axis=0)
result.loc['std_abovetop_green'] = result.loc[
    (result['Location_label'] == 'green') & (result['Cut_label'] == 'abovetop')].std(axis=0)

# Create the line plot for the mean spectra
wavelengths = result.columns[37:194].to_numpy().astype(int)
mean_spectrum = result.loc['mean_abovetop_green'][37:194].to_numpy().astype(float)
std_deviation = result.loc['std_abovetop_green'][37:194].to_numpy().astype(float)
plt.plot(wavelengths, mean_spectrum, label='Mean Spectra', color='forestgreen')

# Fill between the upper and lower bounds defined by mean +/- std deviation
plt.fill_between(wavelengths, mean_spectrum - std_deviation, mean_spectrum + std_deviation,
                 alpha=0.5, color='forestgreen', label='Mean +/- Std Deviation')

#all abovetops BLUE-------------------------------------------
result.loc['mean_abovetop_blue'] = result.loc[
    (result['Location_label'] == 'blue') & (result['Cut_label'] == 'abovetop')].mean(axis=0)
result.loc['std_abovetop_blue'] = result.loc[
    (result['Location_label'] == 'blue') & (result['Cut_label'] == 'abovetop')].std(axis=0)

# Create the line plot for the mean spectra
wavelengths = result.columns[37:194].to_numpy().astype(int)
mean_spectrum = result.loc['mean_abovetop_blue'][37:194].to_numpy().astype(float)
std_deviation = result.loc['std_abovetop_blue'][37:194].to_numpy().astype(float)
plt.plot(wavelengths, mean_spectrum, label='Mean Spectra', color='dimgrey')

# Fill between the upper and lower bounds defined by mean +/- std deviation
plt.fill_between(wavelengths, mean_spectrum - std_deviation, mean_spectrum + std_deviation,
                 alpha=0.5, color='royalblue', label='Mean +/- Std Deviation')

#all abovetops BLACK------------------------------------------
result.loc['mean_abovetop_black'] = result.loc[
    (result['Location_label'] == 'black') & (result['Cut_label'] == 'abovetop')].mean(axis=0)
result.loc['std_abovetop_black'] = result.loc[
    (result['Location_label'] == 'black') & (result['Cut_label'] == 'abovetop')].std(axis=0)

# Create the line plot for the mean spectra
wavelengths = result.columns[37:194].to_numpy().astype(int)
mean_spectrum = result.loc['mean_abovetop_black'][37:194].to_numpy().astype(float)
std_deviation = result.loc['std_abovetop_black'][37:194].to_numpy().astype(float)
plt.plot(wavelengths, mean_spectrum, label='Mean Spectra', color='dimgrey')

# Fill between the upper and lower bounds defined by mean +/- std deviation
plt.fill_between(wavelengths, mean_spectrum - std_deviation, mean_spectrum + std_deviation,
                 alpha=0.5, color='dimgray', label='Mean +/- Std Deviation')

#all abovetops GREY-------------------------------------------
result.loc['mean_abovetop_grey'] = result.loc[
    (result['Location_label'] == 'grey') & (result['Cut_label'] == 'abovetop')].mean(axis=0)
result.loc['std_abovetop_grey'] = result.loc[
    (result['Location_label'] == 'grey') & (result['Cut_label'] == 'abovetop')].std(axis=0)

# Create the line plot for the mean spectra
wavelengths = result.columns[37:194].to_numpy().astype(int)
mean_spectrum = result.loc['mean_abovetop_grey'][37:194].to_numpy().astype(float)
std_deviation = result.loc['std_abovetop_grey'][37:194].to_numpy().astype(float)
plt.plot(wavelengths, mean_spectrum, label='Mean Spectra', color='dimgrey')

# Fill between the upper and lower bounds defined by mean +/- std deviation
plt.fill_between(wavelengths, mean_spectrum - std_deviation, mean_spectrum + std_deviation,
                 alpha=0.5, color='grey', label='Mean +/- Std Deviation')

# %% plot under-ice panels data
# Trios

# light
trs_panels_array = pd.read_excel(trs_panels_file, index_col=0)
com_light_mW = pd.read_excel(com_light_file, sheet_name='mW', index_col=0)
com_light_PFD = pd.read_excel(com_light_file, sheet_name='PFD', index_col=0)
trios_panels = pd.read_excel(trios_panels_file,  index_col=0)

# Plot perspex transmittance
# Define colors for each line
line_colors = ['grey', 'black', 'firebrick', 'forestgreen', 'royalblue']

# Plot every column with specified colors
for i, column in enumerate(trs_panels_array.columns):
    plt.plot(trs_panels_array[column], label=column, color=line_colors[i % len(line_colors)])  # Use modulo to cycle through colors

plt.xlabel('Index')
plt.ylabel('Values')

# Move legend outside plot
plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))

plt.show()
# Adjust layout
plt.tight_layout()

#%%
# PLOT community light
start_column = 0
end_column = 25

fig, ax1 = plt.subplots()
# Plotting the mean and standard deviation for the first DataFrame with the primary y-axis
ax1.plot(com_light_mW_means.index, com_light_mW_means, label='Mean Spectra', color='dimgrey')
ax1.fill_between(com_light_mW_means.index, com_light_mW_means - com_light_mW_std, com_light_mW_means + com_light_mW_std,
                 alpha=0.5, color='royalblue', label='Mean +/- Std Deviation')
ax1.set_xlabel('X-axis Label')
ax1.set_ylabel('Primary Y-axis Label', color='black')
ax1.tick_params(axis='y', labelcolor='black')
ax1.legend(loc='upper left')

# Creating a secondary y-axis for the additional DataFrame
ax2 = ax1.twinx()
# Assuming com_light_PFD has similar structure as com_light_mW
com_light_PFD_means = com_light_PFD.iloc[:, start_column:end_column].mean(axis=1)
com_light_PFD_std = com_light_PFD.iloc[:, start_column:end_column].std(axis=1)
ax2.plot(com_light_PFD_means.index, com_light_PFD_means, label='Mean Spectra PFD', color='red')
ax2.fill_between(com_light_PFD_means.index, com_light_PFD_means - com_light_PFD_std, com_light_PFD_means + com_light_PFD_std,
                 alpha=0.5, color='orange', label='Mean +/- Std Deviation PFD')
ax2.set_ylabel('Secondary Y-axis Label', color='black')
ax2.tick_params(axis='y', labelcolor='black')
ax2.legend(loc='upper right')

plt.title('Your Plot Title')
plt.tight_layout()
plt.show()

#TODO add Kd

#%% Plot under panels light

trios_panels

#%% Transects data
# transects trios
trios_all_T = pd.read_csv(trios_all_T_file, sep=',', index_col=0)
# TiFi air irradiance
trios_air_T2 = pd.read_csv(trios_air_T2_file, sep=',', index_col=0)
trios_air_T3 = pd.read_csv(trios_air_T3_file, sep=',', index_col=0)
trios_air_T4 = pd.read_csv(trios_air_T4_file, sep=',', index_col=0)
trios_air_T6 = pd.read_csv(trios_air_T6_file, sep=',', index_col=0)


# %% Histplots
# chla and log chla
fig, axes = plt.subplots(nrows=1, ncols=2)
axes[0].set_title('Chl-a(mg/m2) all 173 core sections (2018/2019)')
axes[1].set_title('log(Chl-a(mg/m2) all 173 core sections (2018/2019)')
sns.histplot(data=samp_array, x='Chl-a(mg/m2)', hue='Cut_label', color=".3", palette='Greys_r', multiple="stack",
             ax=axes[0])
sns.histplot(data=samp_array, x='logChl-a(mg/m2)', hue='Cut_label', color=".3", palette='Greys_r', multiple="stack",
             ax=axes[1])

# hplc data
fig, axes = plt.subplots(nrows=1, ncols=3)
axes[0].set_title('48 HPLC cores section 2019')
axes[1].set_title('48 HPLC cores2019')
axes[2].set_title('48 HPLC cores2019')
sns.histplot(data=samp_array_acp, x='DD+DT:chla', hue='Cut_label', multiple="stack", palette='Greys_r', ax=axes[0])
sns.histplot(data=samp_array_fuc, x='Fuco:chla', hue='Cut_label', multiple="stack", palette='Greys_r', ax=axes[2])
sns.histplot(data=samp_array_acp, x='PPC:PSC', hue='Cut_label', multiple="stack", palette='Greys_r', ax=axes[1])

# %% season time analyses of natural

samp_array['Date'] = pd.to_datetime(samp_array['Date']).dt.date
natural_rows = samp_array[samp_array['Location_label'] == 'natural']
# season boxplot
fig, axes = plt.subplots(nrows=1, ncols=2)
sns.boxplot(data=natural_rows, x='Chl-a(mg/m2)', y='Field_camp', hue='Field_camp', dodge=False, ax=axes[0],linewidth=0.7,fliersize=1.5)
# date progression boxplot
sns.boxplot(data=natural_rows, x='Chl-a(mg/m2)', y='Date', hue='Field_camp', dodge=False, ax=axes[1],linewidth=0.7,fliersize=1.5)


# Move the legend to the top outside the plots
axes[0].legend(loc='upper center', bbox_to_anchor=(0.5, 1.15))
axes[1].legend(loc='upper center', bbox_to_anchor=(0.5, 1.15))

# Adjust layout
plt.tight_layout()

# %% OBSERVATIONS BY CORE SECTIONS
# total natural and panels

fig, axes = plt.subplots(nrows=2, ncols=2)

ax1 = sns.boxplot(data=samp_array, x='Chl-a(mg/m2)', y='Cut_label', hue='Cut_label', palette='Greys_r',  order=core_sections, dodge=False,
            ax=axes[0, 0], fliersize=1.7, linewidth=0.6)
ax2 = sns.boxplot(data=samp_array, x='PPC:PSC', y='Cut_label', hue='Cut_label', palette='Greys_r', order=core_sections, dodge=False,
            ax=axes[0, 1], fliersize=1.5,  linewidth=0.6)
ax3 = sns.boxplot(data=samp_array, x='DD+DT:chla', y='Cut_label', hue='Cut_label', palette='Greys_r',  order=core_sections, dodge=False,
            ax=axes[1, 0], fliersize=1.7, linewidth=0.6)
ax4 = sns.boxplot(data=samp_array, x='Fuco:chla', y='Cut_label', hue='Cut_label', palette='Greys_r',  order=core_sections, dodge=False,
            ax=axes[1, 1],  fliersize=1., linewidth=0.6)

ax1.get_legend().remove()
ax2.get_legend().remove()
ax3.get_legend().remove()
ax4.get_legend().remove()
ax1.set_ylabel('')
ax2.set_ylabel('')
ax3.set_ylabel('')
ax4.set_ylabel('')
fig.legend(labels, loc='lower right', bbox_to_anchor=(1, -0.1), ncol=len(labels), bbox_transform=fig.transFigure)
# plt.figlegend(loc='upper center',bbox_to_anchor=(0.85,0.25))

# Adjust layout
plt.tight_layout()

# only natural
natural_rows = samp_array[samp_array['Location_label'] == 'natural']
fig, axes = plt.subplots(nrows=2, ncols=2)
ax1 = sns.boxplot(data=natural_rows, x='Chl-a(mg/m2)', y='Cut_label', hue='Cut_label', palette='Greys_r', order=core_sections, dodge=False,
            ax=axes[0, 0], linewidth=0.6, fliersize=1.7)
ax2 = sns.boxplot(data=natural_rows, x='PPC:PSC', y='Cut_label', hue='Cut_label', palette='Greys_r', order=core_sections, dodge=False,
            ax=axes[0, 1], linewidth=0.6, fliersize=1.7)
ax3 = sns.boxplot(data=natural_rows, x='DD+DT:chla', y='Cut_label', hue='Cut_label', palette='Greys_r', order=core_sections, dodge=False,
            ax=axes[1, 0], linewidth=0.6, fliersize=1.7)
ax4 = sns.boxplot(data=natural_rows, x='Fuco:chla', y='Cut_label', hue='Cut_label', palette='Greys_r', order=core_sections, dodge=False,
            ax=axes[1, 1], linewidth=0.6, fliersize=1.7)

ax1.get_legend().remove()
ax2.get_legend().remove()
ax3.get_legend().remove()
ax4.get_legend().remove()
ax1.set_ylabel('')
ax2.set_ylabel('')
ax3.set_ylabel('')
ax4.set_ylabel('')

# Adjust layout
plt.tight_layout()

# only panels
panels_rows = samp_array[samp_array['Location_label'] != 'natural']
fig, axes = plt.subplots(nrows=2, ncols=2)
ax1 = sns.boxplot(data=panels_rows, x='Chl-a(mg/m2)', y='Cut_label', hue='Cut_label', palette='Greys_r', fliersize=0,
            order=core_sections, dodge=False, ax=axes[0, 0], linewidth=0.6)
# Add in points to show each observation
sns.stripplot(x='Chl-a(mg/m2)', y='Cut_label', data=panels_rows,
              size=4, hue='Location_label', palette=panels_palette, order=core_sections, alpha=0.6, linewidth=0, ax=axes[0, 0])
ax2 =sns.boxplot(data=panels_rows, x='PPC:PSC', y='Cut_label', hue='Cut_label', palette='Greys_r', fliersize=0,
            order=core_sections, dodge=False, ax=axes[0, 1], linewidth=0.6)
# Add in points to show each observation
sns.stripplot(x='PPC:PSC', y='Cut_label', data=panels_rows, size=4, hue='Location_label', palette=panels_palette,
            order=core_sections, linewidth=0,  alpha=0.6,ax=axes[0, 1])
ax3 = sns.boxplot(data=panels_rows, x='DD+DT:chla', y='Cut_label', hue='Cut_label', palette='Greys_r', fliersize=0,
            order=core_sections, dodge=False, ax=axes[1, 0], linewidth=0.6)
# Add in points to show each observation
sns.stripplot(x='DD+DT:chla', y='Cut_label', data=panels_rows,
              size=4, hue='Location_label', palette=panels_palette,
              order=core_sections, linewidth=0,  alpha=0.6,ax=axes[1, 0])
# Add in points to show each observation
ax4 = sns.boxplot(data=panels_rows, x='Fuco:chla', y='Cut_label', hue='Cut_label', palette='Greys_r', fliersize=0,
            order=core_sections, dodge=False, ax=axes[1, 1], linewidth=0.6)
sns.stripplot(x='Fuco:chla', y='Cut_label', data=panels_rows, size=4, hue='Location_label', palette=panels_palette,
              order=core_sections, linewidth=0,  alpha=0.6,ax=axes[1, 1])

ax1.get_legend().remove()
ax2.get_legend().remove()
ax3.get_legend().remove()
ax4.get_legend().remove()
ax1.set_ylabel('')
ax2.set_ylabel('')
ax3.set_ylabel('')
ax4.set_ylabel('')


# Adjust layout
plt.tight_layout()

# %% OBSERVATIONS BY LIGHT TREATMENTS CHLA
# chla
fig, axes = plt.subplots(nrows=2, ncols=2)
axes[0, 0].set_title('bottom core (0-3cm)')
axes[0, 1].set_title('middle core (3-6 cm)')
axes[1, 0].set_title('top core (6-9 cm)')
axes[1, 1].set_title('above top core (9-12cm)')
# bottom
bottom_rows = samp_array[samp_array['Cut_label'] == 'bottom']
ax1 = sns.boxplot(data=bottom_rows, x='Chl-a(mg/m2)', y='Location_label', hue='Location_label', order=panels_treatments, palette=panels_palette ,fliersize=0, dodge=False,
            ax=axes[0, 0], linewidth=0.6)
# Add in points to show each observation
sns.stripplot(x='Chl-a(mg/m2)', y='Location_label', data=bottom_rows,
              size=4, hue='Location_label', palette=panels_palette, order=panels_treatments, linewidth=0,  alpha=0.6, ax=axes[0, 0])

# middle
middle_rows = samp_array[samp_array['Cut_label'] == 'middle']
ax2 = sns.boxplot(data=middle_rows, x='Chl-a(mg/m2)', y='Location_label', hue='Location_label', order=panels_treatments,fliersize=0, palette=panels_palette , dodge=False,
            ax=axes[0, 1], linewidth=0.6)
# Add in points to show each observation
sns.stripplot(x='Chl-a(mg/m2)', y='Location_label', data=middle_rows,
              size=4, hue='Location_label', palette=panels_palette, order=panels_treatments,  alpha=0.6, linewidth=0, ax=axes[0, 1])

# top
top_rows = samp_array[samp_array['Cut_label'] == 'top']
ax3 = sns.boxplot(data=top_rows, x='Chl-a(mg/m2)', y='Location_label', hue='Location_label',  order=panels_treatments,fliersize=0, palette=panels_palette, dodge=False,
            ax=axes[1, 0], linewidth=0.6)
# Add in points to show each observation
sns.stripplot(x='Chl-a(mg/m2)', y='Location_label', data=top_rows,
              size=4, hue='Location_label', order=panels_treatments, palette=panels_palette,  alpha=0.6, linewidth=0, ax=axes[1, 0])

# above top
abovetop_rows = samp_array[samp_array['Cut_label'] == 'abovetop']
ax4 = sns.boxplot(data=abovetop_rows, x='Chl-a(mg/m2)', y='Location_label', hue='Location_label', order=panels_treatments,fliersize=0, palette=panels_palette, dodge=False,
            ax=axes[1, 1], linewidth=0.6)
# Add in points to show each observation
sns.stripplot(x='Chl-a(mg/m2)', y='Location_label', data=abovetop_rows, alpha=0.6,
              size=4, hue='Location_label', order=panels_treatments, palette=panels_palette, linewidth=0, ax=axes[1, 1])

ax1.get_legend().remove()
ax2.get_legend().remove()
ax3.get_legend().remove()
ax4.get_legend().remove()
ax1.set_ylabel('')
ax2.set_ylabel('')
ax3.set_ylabel('')
ax4.set_ylabel('')


# Adjust layout
plt.tight_layout()

# %% OBSERVATIONS BY LIGHT TREATMENTS DDDT
# dddt
fig, axes = plt.subplots(nrows=2, ncols=2)
axes[0, 0].set_title('bottom core (0-3cm)')
axes[0, 1].set_title('middle core (3-6 cm)')
axes[1, 0].set_title('top core (6-9 cm)')
axes[1, 1].set_title('above top core (9-12cm)')
# bottom
bottom_rows = samp_array_acp[samp_array_acp['Cut_label'] == 'bottom']
bottom_rows = bottom_rows[bottom_rows['Location_label'] != 'green']
ax1 = sns.boxplot(data=bottom_rows, x='DD+DT:chla', y='Location_label', hue='Location_label',  order=panels_treatments, palette=panels_palette , dodge=False,
            ax=axes[0, 0],linewidth=0.6, fliersize=0)
# Add in points to show each observation
sns.stripplot(x='DD+DT:chla', y='Location_label', data=bottom_rows,
              size=4, hue='Location_label', order=panels_treatments, palette=panels_palette,  alpha=0.6, linewidth=0, ax=axes[0, 0])

# middle
middle_rows = samp_array_acp[samp_array_acp['Cut_label'] == 'middle']
middle_rows = middle_rows[middle_rows['Location_label'] != 'green']
ax2 = sns.boxplot(data=middle_rows, x='DD+DT:chla', y='Location_label', order=panels_treatments, hue='Location_label', palette=panels_palette , dodge=False,
            ax=axes[0, 1],linewidth=0.6, fliersize=0)
# Add in points to show each observation
sns.stripplot(x='DD+DT:chla',  y='Location_label', data=middle_rows,
              size=4, hue='Location_label', order=panels_treatments, palette=panels_palette,  alpha=0.6, linewidth=0, ax=axes[0, 1])

# top
top_rows = samp_array_acp[samp_array_acp['Cut_label'] == 'top']
top_rows = top_rows[top_rows['Location_label'] != 'green']
ax3 = sns.boxplot(data=top_rows, x='DD+DT:chla', y='Location_label', hue='Location_label', order=panels_treatments, palette=panels_palette, dodge=False,
            ax=axes[1, 0],linewidth=0.6, fliersize=0)
# Add in points to show each observation
sns.stripplot(x='DD+DT:chla',  y='Location_label', data=top_rows,
              size=4, hue='Location_label', palette=panels_palette, order=panels_treatments,  alpha=0.6, linewidth=0, ax=axes[1, 0])

# above top
abovetop_rows = samp_array_acp[samp_array_acp['Cut_label'] == 'abovetop']
abovetop_rows = abovetop_rows[abovetop_rows['Location_label'] != 'green']
ax4 = sns.boxplot(data=abovetop_rows, x='DD+DT:chla', y='Location_label', hue='Location_label', order=panels_treatments, palette=panels_palette, dodge=False,
            ax=axes[1, 1],linewidth=0.6, fliersize=0)
# Add in points to show each observation
sns.stripplot(x='DD+DT:chla',  y='Location_label', data=abovetop_rows,
              size=4, hue='Location_label', palette=panels_palette, order=panels_treatments,  alpha=0.6, linewidth=0, ax=axes[1, 1])


ax1.get_legend().remove()
ax2.get_legend().remove()
ax3.get_legend().remove()
ax4.get_legend().remove()
ax1.set_ylabel('')
ax2.set_ylabel('')
ax3.set_ylabel('')
ax4.set_ylabel('')

# Adjust layout
plt.tight_layout()

# %% OBSERVATIONS BY LIGHT TREATMENTS PCSC
fig, axes = plt.subplots(nrows=2, ncols=2)
axes[0, 0].set_title('bottom core (0-3cm)')
axes[0, 1].set_title('middle core (3-6 cm)')
axes[1, 0].set_title('top core (6-9 cm)')
axes[1, 1].set_title('above top core (9-12cm)')
# bottom
bottom_rows = samp_array_acp[samp_array_acp['Cut_label'] == 'bottom']
bottom_rows = bottom_rows[bottom_rows['Location_label'] != 'green']
ax1 = sns.boxplot(data=bottom_rows, x='PPC:PSC', y='Location_label', order=panels_treatments, hue='Location_label', palette=panels_palette , dodge=False,
            ax=axes[0, 0],linewidth=0.6, fliersize=0)
# Add in points to show each observation
sns.stripplot(x='PPC:PSC', y='Location_label', data=bottom_rows,
              size=4, hue='Location_label', palette=panels_palette, order=panels_treatments, alpha=0.6,  linewidth=0, ax=axes[0, 0])

# middle
middle_rows = samp_array_acp[samp_array_acp['Cut_label'] == 'middle']
middle_rows = middle_rows[middle_rows['Location_label'] != 'green']
ax2 = sns.boxplot(data=middle_rows, x='PPC:PSC', y='Location_label', order=panels_treatments, hue='Location_label', palette=panels_palette , dodge=False,
            ax=axes[0, 1],linewidth=0.6, fliersize=0)
# Add in points to show each observation
sns.stripplot(x='PPC:PSC',  y='Location_label', data=middle_rows,
              size=4, hue='Location_label', palette=panels_palette, order=panels_treatments,  alpha=0.6, linewidth=0, ax=axes[0, 1])

# top
top_rows = samp_array_acp[samp_array_acp['Cut_label'] == 'top']
top_rows = top_rows[top_rows['Location_label'] != 'green']
ax3 = sns.boxplot(data=top_rows, x='PPC:PSC', y='Location_label', order=panels_treatments, hue='Location_label', palette=panels_palette, dodge=False,
            ax=axes[1, 0],linewidth=0.6, fliersize=0)
# Add in points to show each observation
sns.stripplot(x='PPC:PSC',  y='Location_label', data=top_rows,
              size=4, hue='Location_label', palette=panels_palette, order=panels_treatments,  alpha=0.6, linewidth=0, ax=axes[1, 0])

# above top
abovetop_rows = samp_array_acp[samp_array_acp['Cut_label'] == 'abovetop']
abovetop_rows = abovetop_rows[abovetop_rows ['Location_label'] != 'green']
ax4 = sns.boxplot(data=abovetop_rows, x='PPC:PSC', y='Location_label', order=panels_treatments, hue='Location_label', palette=panels_palette, dodge=False,
            ax=axes[1, 1],linewidth=0.6, fliersize=0)
# Add in points to show each observation
sns.stripplot(x='PPC:PSC',  y='Location_label', data=abovetop_rows,
              size=4, hue='Location_label', palette=panels_palette, order=panels_treatments,  alpha=0.6, linewidth=0, ax=axes[1, 1])

ax1.get_legend().remove()
ax2.get_legend().remove()
ax3.get_legend().remove()
ax4.get_legend().remove()
ax1.set_ylabel('')
ax2.set_ylabel('')
ax3.set_ylabel('')
ax4.set_ylabel('')

# Adjust layout
plt.tight_layout()

# %% OBSERVATIONS BY LIGHT TREATMENTS FUCO

fig, axes = plt.subplots(nrows=2, ncols=2)
axes[0, 0].set_title('bottom core (0-3cm)')
axes[0, 1].set_title('middle core (3-6 cm)')
axes[1, 0].set_title('top core (6-9 cm)')
axes[1, 1].set_title('above top core (9-12cm)')
# bottom
bottom_rows = samp_array_fuc[samp_array_fuc['Cut_label'] == 'bottom']
bottom_rows = bottom_rows[bottom_rows['Location_label'] != 'green']
ax1 = sns.boxplot(data=bottom_rows, x='Fuco:chla', y='Location_label', order=panels_treatments, hue='Location_label', palette=panels_palette , dodge=False,
            ax=axes[0, 0],linewidth=0.6, fliersize=0)
# Add in points to show each observation
sns.stripplot(x='Fuco:chla', y='Location_label', data=bottom_rows,
              size=4, hue='Location_label', palette=panels_palette, order=panels_treatments,  alpha=0.6, linewidth=0, ax=axes[0, 0])

# middle
middle_rows = samp_array_fuc[samp_array_fuc['Cut_label'] == 'middle']
middle_rows = middle_rows[middle_rows['Location_label'] != 'green']
ax2 = sns.boxplot(data=middle_rows, x='Fuco:chla', y='Location_label', order=panels_treatments, hue='Location_label', palette=panels_palette , dodge=False,
            ax=axes[0, 1],linewidth=0.6, fliersize=0)
# Add in points to show each observation
sns.stripplot(x='Fuco:chla',  y='Location_label', data=middle_rows,
              size=4, hue='Location_label', palette=panels_palette, order=panels_treatments,  alpha=0.6, linewidth=0, ax=axes[0, 1])

# top
top_rows = samp_array_fuc[samp_array_fuc['Cut_label'] == 'top']
top_rows = top_rows[top_rows['Location_label'] != 'green']
ax3 = sns.boxplot(data=top_rows, x='Fuco:chla', y='Location_label', order=panels_treatments, hue='Location_label', palette=panels_palette, dodge=False,
            ax=axes[1, 0],linewidth=0.6, fliersize=0)
# Add in points to show each observation
sns.stripplot(x='Fuco:chla',  y='Location_label', data=top_rows,
              size=4, hue='Location_label', palette=panels_palette, order=panels_treatments, alpha=0.6,  linewidth=0, ax=axes[1, 0])

# above top
abovetop_rows = samp_array_fuc[samp_array_fuc['Cut_label'] == 'abovetop']
abovetop_rows = abovetop_rows[abovetop_rows ['Location_label'] != 'green']
ax4 = sns.boxplot(data=abovetop_rows, x='Fuco:chla', y='Location_label', order=panels_treatments, hue='Location_label', palette=panels_palette, dodge=False,
            ax=axes[1, 1],linewidth=0.6, fliersize=0)
# Add in points to show each observation
sns.stripplot(x='Fuco:chla',  y='Location_label', data=abovetop_rows,
              size=4, hue='Location_label', palette=panels_palette, order=panels_treatments,  alpha=0.6, linewidth=0, ax=axes[1, 1])

ax1.get_legend().remove()
ax2.get_legend().remove()
ax3.get_legend().remove()
ax4.get_legend().remove()
ax1.set_ylabel('')
ax2.set_ylabel('')
ax3.set_ylabel('')
ax4.set_ylabel('')

# Adjust layout
plt.tight_layout()

# %% TRANSECT 6 stats
# KDE plots
sns.kdeplot(data=samp_array, x='Chl-a(mg/m2)', hue=samp_array['Location_label', 'Cut_label'], multiple="stack", )

transect6 = samp_array.tail(14)
transect6 = transect6.drop(labels=['C85mid', 'C85top', 'C90mid', 'C90top'], axis=0)
sns.kdeplot(data=transect6, x='Chl-a(mg/m2)',
            fill=True, common_norm=False, palette="crest",
            alpha=.5, linewidth=0)
# %% TriOS
trios_all_T


# %% Prepare datasets linear regression
ln_folder_in = Path(r"F:\2019_Cape_Evans_data\2018-19_processed_data\regress")
ln_folder_out = Path(r"F:\2019_Cape_Evans_data\2018-19_processed_data\regress\ln_regress")

ln_chla_spectra = pd.concat([samp_array, idx_array], axis=1)
ln_chla_spectra = pd.concat([ln_chla_spectra, np.log(ln_chla_spectra['Chl-a(mg/m2)']).rename('logChl-a(mg/m2)')],
                            axis=1)
ln_chla_spectra.to_csv(ln_folder_out / "ln_chla_idx.csv")

ln_dddt_spectra = pd.concat([samp_array_acp, idx_array_acp], axis=1)
ln_dddt_spectra.to_csv(ln_folder_out / "ln_dddt_idx.csv")

ln_pcsc_spectra = pd.concat([samp_array_acp, idx_array_acp], axis=1)
ln_pcsc_spectra.to_csv(ln_folder_out / "ln_pcsc_idx.csv")

ln_fuc_spectra = pd.concat([samp_array_fuc, idx_array_fuc], axis=1)
ln_fuc_spectra.to_csv(ln_folder_out / "ln_fuc_idx.csv")

# %% Prepare datasets RFM
rfm_folder_in = Path(r"F:\2019_Cape_Evans_data\2018-19_processed_data\regress")
rfm_folder_out = Path(r"F:\2019_Cape_Evans_data\2018-19_processed_data\regress\rfm_regress")

# chl-a
rfm_chla_spectra = pd.concat(
    [samp_array['logChl-a(mg/m2)'], spec_array.iloc[:, 90:150], idx_array[['LAUC_650_700', 'ANMB_650_700', 'R_710']]],
    axis=1)
rfm_chla_spectra.to_csv(rfm_folder_out / "rfm_chla_spectra.csv")

# DDDT
rfm_dddt_spectra = pd.concat([samp_array_acp['DD+DT:chla'], spec_array_acp], axis=1)
rfm_dddt_spectra.to_csv(rfm_folder_out / "rfm_dddt_spectra.csv")

rfm_dddt_dR_spectra = pd.concat([samp_array_acp['DD+DT:chla'], dR_array_acp], axis=1)
rfm_dddt_dR_spectra.to_csv(rfm_folder_out / "rfm_dddt_dR_spectra.csv")

rfm_dddt_dR_spectra = pd.concat([samp_array_acp['DD+DT:chla'], ddR_array_acp, idx_array_acp[list(idx_array_acp.columns)]], axis=1)
rfm_dddt_dR_spectra.to_csv(rfm_folder_out / "rfm_dddt.csv")

# PPC:PSC
rfm_pcsc_spectra = pd.concat([samp_array_acp['PPC:PSC'], spec_array_acp], axis=1)
rfm_pcsc_spectra.to_csv(rfm_folder_out / "rfm_pcsc_spectra.csv")

rfm_pcsc_dR_spectra = pd.concat([samp_array_acp['PPC:PSC'], dR_array_acp], axis=1)
rfm_pcsc_dR_spectra.to_csv(rfm_folder_out / "rfm_pcsc_dR_spectra.csv")

rfm_dddt_dR_spectra = pd.concat([samp_array_acp['PPC:PSC'], ddR_array_acp, idx_array_acp[list(idx_array_acp.columns)]], axis=1)
rfm_dddt_dR_spectra.to_csv(rfm_folder_out / "rfm_pcsc.csv")

# Fuco
rfm_fuc_spectra = pd.concat([samp_array_fuc['Fuco:chla'], spec_array_fuc], axis=1)
rfm_fuc_spectra.to_csv(rfm_folder_out / "rfm_fuc_spectra.csv")

rfm_fuc_dR_spectra = pd.concat([samp_array_acp['DD+DT:chla'], dR_array_fuc], axis=1)
rfm_fuc_dR_spectra.to_csv(rfm_folder_out / "rfm_fuc_dR_spectra.csv")
