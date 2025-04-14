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
from scipy.signal import convolve
from scipy import stats

# %% import dataframes

# define folders----------------------------
data_folder_in = Path(r"C:\Users\ecimoli\OneDrive - University of Tasmania\Backups\regress")
# cores
spec_file = data_folder_in / "2019_2018_ice_cores_means_refl.csv"
idx_file = data_folder_in / "2019_2018_spec_idx.csv"
samp_file = data_folder_in / "CE18_19_samples.xlsx"
# light
trs_panels_file = data_folder_in / "2024_TRS_panels_lab_AK10.csv"
trios_panels_file = data_folder_in / "2019_TriOS_panels_mW_PFD.xlsx"
com_light_file = data_folder_in / "2019_community_light_mW_PFD.xlsx"
# transects trios
trios_all_T_file = data_folder_in / "2019_TriOS_SAM_transects.csv"
# TiFi air irradiance
trios_air_T2_file = data_folder_in / "2019_TiFi_Air_20191118_T2.csv"
trios_air_T2_AK10_file = data_folder_in / "2019_TiFi_Air_20191118_T2_AK10.csv"
trios_air_T3_file = data_folder_in / "2019_TiFi_Air_BlueA4_20191120_T3.csv"
trios_air_T4_file = data_folder_in / "2019_TiFi_Air_RedB4_20191120_T4.csv"
trios_air_T6_file = data_folder_in / "2019_TiFi_Air_20191124_T6.csv"
# species
species_file = data_folder_in / "2019_species_data_corrected_noblack.csv"
#PAM
PAM_file = data_folder_in / "Fvfm_colours_PAM.xlsx"
# Kd
Kd_file = data_folder_in / "2018_Kd_TriOS_AK10.csv"
# TS
TS_file = data_folder_in / "2019_CapeEvans_Ice_T_S_Profiles.xlsx"

# import files--------------------------
# cores
spec_array = pd.read_csv(spec_file, sep=',', index_col=0).T
idx_array = pd.read_csv(idx_file, sep=',', index_col=0)
samp_array = pd.read_excel(samp_file, index_col=0)
# light
trs_panels_array = pd.read_csv(trs_panels_file, sep=',', index_col=0)
com_light_mW = pd.read_excel(com_light_file, sheet_name='mW', index_col=0)
com_light_PFD = pd.read_excel(com_light_file, sheet_name='PFD', index_col=0)
trios_panels_mW = pd.read_excel(trios_panels_file, sheet_name='mW',  index_col=0)
trios_panels_PFD = pd.read_excel(trios_panels_file, sheet_name='PFD',  index_col=0)
# transects trios
trios_all_T = pd.read_csv(trios_all_T_file, sep=',', index_col=0)
# TiFi air irradiance
trios_air_T2 = pd.read_csv(trios_air_T2_file, sep=',', index_col=0)
trios_air_T2_AK10 = pd.read_csv(trios_air_T2_AK10_file, sep=',', index_col=0)
trios_air_T3 = pd.read_csv(trios_air_T3_file, sep=',', index_col=0)
trios_air_T4 = pd.read_csv(trios_air_T4_file, sep=',', index_col=0)
trios_air_T6 = pd.read_csv(trios_air_T6_file, sep=',', index_col=0)
# species
# species_data = pd.read_csv(species_file, sep=',', index_col=0)
# #PAM
# PAM_data = pd.read_excel(PAM_file,  sheet_name='fvfm', index_col=0)
# # Kd
# Kd_data = pd.read_csv(Kd_file, sep=',', index_col=0)
# # TS
# TC_data = pd.read_excel(TS_file, sheet_name='TC',  index_col=0)
# S_data = pd.read_excel(TS_file, sheet_name='S',  index_col=0)
# CHLA_data_ug = pd.read_excel(TS_file, sheet_name='CHLA_ug',  index_col=0)
# CHLA_data_m2 = pd.read_excel(TS_file, sheet_name='CHLA_mg',  index_col=0)

# %% Initial filtering, cropping and smoothing
# Plot initial spectral examples
ax = spec_array[120:132].T.plot(cmap='viridis')
# Move legend outside
ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
plt.show()
# Adjust layout
plt.tight_layout()

# Drop NaNs
spec_array = spec_array.dropna(axis=1, how='all')

# Smoothing HI
spec_array_smooth = savgol_filter(spec_array, 9,
                                  polyorder=3)  # more parameters can be addedd e.g., derivatives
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

# cropping HI
minb = min(spec_array.columns, key=lambda x: abs(x - 420))
maxb = min(spec_array.columns, key=lambda x: abs(x - 750))
minbi = np.where(spec_array.columns == minb)[0][0]
maxbi = np.where(spec_array.columns == maxb)[0][0]
spec_array = spec_array.iloc[:, minbi:maxbi]

# %% Remove samples/rows from dataframe such as outliers and missing/bad samples

# remove missing samples
spec_array = spec_array.drop(labels=['C75', 'C61', 'C61mid', 'C61top', 'C61top2'], axis=0)
samp_array = samp_array.drop(labels=['C75', 'C61', 'C61mid', 'C61top', 'C61top2'], axis=0)
idx_array = idx_array.drop(labels=['C75', 'C61', 'C61mid', 'C61top', 'C61top2'], axis=0)

# remove outliers bad samples
spec_array = spec_array.drop(labels=['C9', 'C47', 'C48', 'C70top', 'C73mid', 'C79top2'], axis=0)
samp_array = samp_array.drop(labels=['C9', 'C47', 'C48', 'C70top', 'C73mid', 'C79top2'], axis=0)
idx_array = idx_array.drop(labels=['C9', 'C47', 'C48', 'C70top', 'C73mid', 'C79top2'], axis=0)

#%% Plot mean and standard deviation for the dR_array only bottom cores
# calculate derivative spectra for HI data
# 1st derivative
dR_array = spec_array.diff(axis=1)
dR_array = dR_array.iloc[:, 1:]
ax = dR_array[120:132].T.plot(cmap='viridis')
ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
plt.show()

# add spectrums means plus minus std both radiance and transmittance
result = pd.concat([samp_array, dR_array], axis=1)

#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# all bottoms NATURAL----------------------------------------
result_filtered = result.loc[
    (result['Location_label'] == 'natural') & (result['Cut_label'] == 'bottom')]

# Calculate mean and standard deviation
result.loc['mean_bottom_natural'] = result_filtered.mean(axis=0)
result.loc['std_bottom_natural'] = result_filtered.std(axis=0)

# Create the line plot for the mean spectra
wavelengths = result.columns[41:245].to_numpy().astype(int)
mean_spectrum = result.loc['mean_bottom_natural'][41:245].to_numpy().astype(float)
std_deviation = result.loc['std_bottom_natural'][41:245].to_numpy().astype(float)
plt.plot(wavelengths, mean_spectrum, label='Mean Spectra', color='dimgrey')

# Fill between the upper and lower bounds defined by mean +/- std deviation
plt.fill_between(wavelengths, mean_spectrum - std_deviation, mean_spectrum + std_deviation,
                 alpha=0.5, color='powderblue', label='Mean +/- Std Deviation')

# Increase font size for axis labels
plt.xlabel('Wavelength', fontsize=14)
plt.ylabel('Spectra', fontsize=14)
plt.title('Mean Spectra with Standard Deviation', fontsize=16)
plt.legend(fontsize=12, loc='center left', bbox_to_anchor=(1, 0.5))
plt.show()

#%%

# Filter for Location_label that is NOT 'natural' and Cut_label is 'bottom'
result_filtered = result.loc[
    (result['Location_label'] != 'natural') & (result['Cut_label'] == 'bottom')]

# Calculate mean and standard deviation
result.loc['mean_bottom_not_natural'] = result_filtered.mean(axis=0)
result.loc['std_bottom_not_natural'] = result_filtered.std(axis=0)

# Create the line plot for the mean spectra
wavelengths = result.columns[41:245].to_numpy().astype(int)
mean_spectrum = result.loc['mean_bottom_not_natural'][41:245].to_numpy().astype(float)
std_deviation = result.loc['std_bottom_not_natural'][41:245].to_numpy().astype(float)
plt.plot(wavelengths, mean_spectrum, label='Mean Spectra', color='dimgrey')

# Fill between the upper and lower bounds defined by mean +/- std deviation
plt.fill_between(wavelengths, mean_spectrum - std_deviation, mean_spectrum + std_deviation,
                 alpha=0.5, color='grey', label='Mean +/- Std Deviation')

# Increase font size for axis labels
plt.xlabel('Wavelength', fontsize=14)
plt.ylabel('Spectra', fontsize=14)
plt.title('Mean Spectra with Standard Deviation', fontsize=16)
plt.legend(fontsize=12, loc='center left', bbox_to_anchor=(1, 0.5))
plt.show()
# %% Plot mean and standard deviation for the ddR_array only bottom cores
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
dR_array_fuc = dR_array[samp_array['Fuco:chla'].notna()]
ddR_array_fuc = ddR_array[samp_array['Fuco:chla'].notna()]
samp_array_fuc = samp_array[samp_array['Fuco:chla'].notna()]
idx_array_fuc = idx_array[samp_array['Fuco:chla'].notna()]

# %% Preliminary random_plotting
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

core_sections = ["abovetop", "top", "middle", "bottom"]

panels_treatments = ['natural', "red", "green", "blue", "black", 'grey']

panels_treatments_species = ["Natural",  "Red", "Green",  'Blue'] #, 'Black', 'Grey']

panels_palette_species = {
    'Natural': 'powderblue',
    'Red': 'firebrick',
    'Green': 'forestgreen',
    'Blue': 'royalblue',
    # 'Grey': 'grey',
    # 'Black': 'dimgray',
}

line_colors = ['grey', 'black', 'firebrick', 'forestgreen', 'royalblue']
# %% TEMP & SALINITY PLOT

# Plot smoothed example
ax = TC_data.plot(cmap='viridis')
plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))

# Plot with rotation and other parameters
ax = S_data.plot(cmap='viridis')
plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))

colors = ['black', 'grey']  # Define colors for the plots

# Plot for CHLA_data_ug
plt.figure(figsize=(10, 6))
for index, (row, color) in enumerate(zip(CHLA_data_ug.iterrows(), colors)):
    plt.plot(CHLA_data_ug.columns, row[1].values, marker='o', linestyle='-', color=color)
plt.title('CHLA Data Plot')
plt.xlabel('Columns')
plt.ylabel('Values')
plt.xticks(rotation=45)
plt.gca().invert_yaxis()  # Invert Y-axis
plt.tight_layout()
plt.show()

# Plot for CHLA_data_m2
plt.figure(figsize=(10, 6))
for index, (row, color) in enumerate(zip(CHLA_data_m2.iterrows(), colors)):
    plt.plot(CHLA_data_m2.columns, row[1].values, marker='o', linestyle='-', color=color)
plt.title('CHLA Data Plot')
plt.xlabel('Columns')
plt.ylabel('Values')
plt.xticks(rotation=45)
plt.gca().invert_yaxis()  # Invert Y-axis
plt.tight_layout()
plt.show()

#%% PAM data
# Check the column names in the PAM_data DataFrame
print(PAM_data.columns)

# Ensure the column names used in sns.boxplot match the actual column names
grouped_replicate = PAM_data.groupby(['Treatement', 'Replicate']).mean()

# Reset the index to make 'Treatement' a regular column
grouped_replicate.reset_index(inplace=True)

# Plotting the boxplot with larger size
plt.figure(figsize=(12, 8))  # Adjust the figure size as needed
sns.boxplot(data=grouped_replicate, x='Treatement', y='Yield', order=panels_treatments_species, palette=panels_palette_species)
plt.xlabel('Treatement')
plt.ylabel('Yield')  # Ensure 'Yield' is the correct column name
plt.title('Boxplot of Treatment Groups')
plt.show()
# %% SPECIES DATA
# Assuming 'df' is your DataFrame and 'label1' and 'label2' are the two label columns
# 'value' is the column for which you want to create a histogram

fig, axes = plt.subplots(nrows=1, ncols=6, sharey=True)
axes[0].set_title('Nitzschia stellata', fontsize=11, fontstyle='italic')
axes[1].set_title('Navicula glaciei', fontsize=11, fontstyle='italic')
axes[2].set_title('Nitszchia lecointei', fontsize=11, fontstyle='italic')
axes[3].set_title('Bekeleya adaliense', fontsize=11, fontstyle='italic')
axes[4].set_title('Entomoneis', fontsize=11, fontstyle='italic')
axes[5].set_title('Pleurosigma', fontsize=11, fontstyle='italic')

stellata_rows = species_data[species_data['species'] == 'Nitzschia stellata']

ax1 = sns.barplot(data=stellata_rows, y='count', x='treatment', hue='treatment', order=panels_treatments_species, palette=panels_palette_species, dodge=False,
            ax=axes[0], linewidth=0.3, errwidth=0.8)

ax1.legend().remove()  # Remove legend
axes[0].set_ylabel('')  # Remove y-axis title

adeliensis_rows = species_data[species_data['species'] == 'Bekeleya adaliense']

ax1 = sns.barplot(data=adeliensis_rows, y='count', x='treatment', hue='treatment', order=panels_treatments_species, palette=panels_palette_species, dodge=False,
            ax=axes[1], linewidth=0.3, errwidth=0.8)
ax1.legend().remove()  # Remove legend
axes[1].set_ylabel('')  # Remove y-axis title

glaciei_rows = species_data[species_data['species'] == 'Navicula glaciei']

ax1 = sns.barplot(data=glaciei_rows, y='count', x='treatment', hue='treatment', order=panels_treatments_species, palette=panels_palette_species, dodge=False,
            ax=axes[2], linewidth=0.3, errwidth=0.8)
ax1.legend().remove()  # Remove legend
axes[2].set_ylabel('')  # Remove y-axis title

laecontii_rows = species_data[species_data['species'] == 'Nitszchia lecointei']

ax1 = sns.barplot(data=laecontii_rows, y='count', x='treatment', hue='treatment', order=panels_treatments_species, palette=panels_palette_species, dodge=False,
            ax=axes[3], linewidth=0.3, errwidth=0.8)
ax1.legend().remove()  # Remove legend
axes[3].set_ylabel('')  # Remove y-axis title


Entomoneis_rows = species_data[species_data['species'] == 'Entomeneis Kjellmanni']

ax1 = sns.barplot(data=Entomoneis_rows, y='count', x='treatment', hue='treatment', order=panels_treatments_species, palette=panels_palette_species, dodge=False,
            ax=axes[4], linewidth=0.3, errwidth=0.8)
ax1.legend().remove()  # Remove legend
axes[4].set_ylabel('')  # Remove y-axis title

Pleurosigma_rows = species_data[species_data['species'] == 'Pleurosigma']

ax1 = sns.barplot(data=Pleurosigma_rows, y='count', x='treatment', hue='treatment', order=panels_treatments_species, palette=panels_palette_species, dodge=False,
            ax=axes[5], linewidth=0.3, errwidth=0.8)
ax1.legend().remove()  # Remove legend
axes[5].set_ylabel('')  # Remove y-axis title

# Rotate x-axis labels
for ax in axes:
    plt.setp(ax.get_xticklabels(), rotation=90)

# Reduce size of x-axis labels
for ax in axes:
    ax.tick_params(axis='x', labelsize=11)

plt.tight_layout()
plt.show()


for ax in axes:
    plt.setp(ax.get_xticklabels(), rotation=90, fontsize=14)  # Increase font size to 14
    ax.tick_params(axis='y', labelsize=12)  # Increase font size to 14

plt.tight_layout()
plt.show()


# plot abundance histograms

grouped_replicate = species_data.groupby(['treatment', 'replicate']).mean()

# Reset the index to make 'treatment' a regular column
grouped_replicate.reset_index(inplace=True)

# Plotting the boxplot with larger size
plt.figure(figsize=(12, 8))  # Adjust the figure size as needed
sns.boxplot(data=grouped_replicate, x='treatment', y='count', order=panels_treatments_species, palette=panels_palette_species)  # Replace 'value_column' with the actual column name you want to plot
plt.xlabel('Treatment')
plt.ylabel('Value')  # Replace 'Value' with the appropriate label
plt.title('Boxplot of Treatment Groups')
plt.show()


# plot abundance histograms

grouped_replicate = species_data.groupby(['treatment', 'replicate']).sum()

# Reset the index to make 'treatment' a regular column
grouped_replicate.reset_index(inplace=True)

# Plotting the boxplot with larger size
plt.figure(figsize=(12, 8))  # Adjust the figure size as needed
sns.boxplot(data=grouped_replicate, x='treatment', y='count', order=panels_treatments_species, palette=panels_palette_species)  # Replace 'value_column' with the actual column name you want to plot
plt.xlabel('Treatment')
plt.ylabel('Value')  # Replace 'Value' with the appropriate label
plt.title('Boxplot of Treatment Groups')
plt.show()

# %% Histplots of corest overview
# Filter data to include only rows where Location_label is 'natural'
natural_samp_array = samp_array[samp_array['Location_label'] == 'natural']

# chla and log chla for natural samples
# Filter data to include only rows where Location_label is 'natural'
natural_samp_array = samp_array[samp_array['Location_label'] == 'natural']

# chla and log chla for natural samples
fig, axes = plt.subplots(nrows=1, ncols=2)

sns.histplot(data=natural_samp_array, x='Chl-a(mg/m2)', hue='Cut_label', color=".3", palette='Greys_r', multiple="stack", ax=axes[0])
sns.histplot(data=natural_samp_array, x='logChl-a(mg/m2)', hue='Cut_label', color=".3", palette='Greys_r', multiple="stack", ax=axes[1])

# Add internal tick marks and remove legends
for ax in axes:
    ax.tick_params(axis='both', which='both', direction='in')
    ax.legend_.remove()

plt.show()

# Filter data to include only rows where Location_label is not 'natural'
not_natural_samp_array = samp_array[samp_array['Location_label'] != 'natural']

# chla and log chla for not natural samples
fig, axes = plt.subplots(nrows=1, ncols=2)

sns.histplot(data=not_natural_samp_array, x='Chl-a(mg/m2)', hue='Cut_label', color=".3", palette='Greys_r', multiple="stack", ax=axes[0])
sns.histplot(data=not_natural_samp_array, x='logChl-a(mg/m2)', hue='Cut_label', color=".3", palette='Greys_r', multiple="stack", ax=axes[1])

# Add internal tick marks and remove legends
for ax in axes:
    ax.tick_params(axis='both', which='both', direction='in')
    ax.legend_.remove()

plt.show()

# Filter data to include only rows where Location_label is 'natural'
natural_samp_array_acp = samp_array_acp[samp_array_acp['Location_label'] == 'natural']
natural_samp_array_fuc = samp_array_fuc[samp_array_fuc['Location_label'] == 'natural']

# hplc data for natural samples
fig, axes = plt.subplots(nrows=1, ncols=3)

sns.histplot(data=natural_samp_array_acp, x='DD+DT:chla', hue='Cut_label', multiple="stack", palette='Greys_r', ax=axes[0])
sns.histplot(data=natural_samp_array_fuc, x='Fuco:chla', hue='Cut_label', multiple="stack", palette='Greys_r', ax=axes[2])
sns.histplot(data=natural_samp_array_acp, x='PPC:PSC', hue='Cut_label', multiple="stack", palette='Greys_r', ax=axes[1])

# Remove legends
for ax in axes:
    ax.legend_.remove()

plt.show()

# Filter data to include only rows where Location_label is not 'natural'
not_natural_samp_array_acp = samp_array_acp[samp_array_acp['Location_label'] != 'natural']
not_natural_samp_array_fuc = samp_array_fuc[samp_array_fuc['Location_label'] != 'natural']

# hplc data for not natural samples
fig, axes = plt.subplots(nrows=1, ncols=3)

sns.histplot(data=not_natural_samp_array_acp, x='DD+DT:chla', hue='Cut_label', multiple="stack", palette='Greys_r', ax=axes[0])
sns.histplot(data=not_natural_samp_array_fuc, x='Fuco:chla', hue='Cut_label', multiple="stack", palette='Greys_r', ax=axes[2])
sns.histplot(data=not_natural_samp_array_acp, x='PPC:PSC', hue='Cut_label', multiple="stack", palette='Greys_r', ax=axes[1])

# Remove legends
for ax in axes:
    ax.legend_.remove()

plt.show()
# %% Season time analyses of natural cores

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
# Adjust layout
plt.tight_layout()

# Filter the DataFrame to include only rows where 'Location_label' is 'natural' and 'Cut_label' is 'bottom'
natural_bottom_rows = samp_array[(samp_array['Location_label'] == 'natural') & (samp_array['Cut_label'] == 'bottom')]

# Season boxplot
fig, axes = plt.subplots(nrows=1, ncols=2)
sns.boxplot(data=natural_bottom_rows, x='Chl-a(mg/m2)', y='Field_camp', hue='Field_camp', dodge=False, ax=axes[0], linewidth=0.7, fliersize=1.5)

# Date progression boxplot
sns.boxplot(data=natural_bottom_rows, x='Chl-a(mg/m2)', y='Date', hue='Field_camp', dodge=False, ax=axes[1], linewidth=0.7, fliersize=1.5)

# Remove the legend
axes[0].get_legend().remove()
axes[1].get_legend().remove()

# Adjust layout
plt.tight_layout()


# Filter the DataFrame to include only rows where 'Location_label' is 'natural' and 'Cut_label' is 'middle'
natural_middle_rows = samp_array[(samp_array['Location_label'] == 'natural') & (samp_array['Cut_label'] == 'middle')]

# Season boxplot
fig, axes = plt.subplots(nrows=1, ncols=2)
sns.boxplot(data=natural_middle_rows, x='Chl-a(mg/m2)', y='Field_camp', hue='Field_camp', dodge=False, ax=axes[0], linewidth=0.7, fliersize=1.5)

# Date progression boxplot
sns.boxplot(data=natural_middle_rows, x='Chl-a(mg/m2)', y='Date', hue='Field_camp', dodge=False, ax=axes[1], linewidth=0.7, fliersize=1.5)

# Remove the legend
axes[0].get_legend().remove()
axes[1].get_legend().remove()

# Adjust layout
plt.tight_layout()

# Filter the DataFrame to include only rows where 'Location_label' is 'natural' and 'Cut_label' is 'middle'
natural_top_rows = samp_array[(samp_array['Location_label'] == 'natural') & (samp_array['Cut_label'] == 'top')]

# Season boxplot
fig, axes = plt.subplots(nrows=1, ncols=2)
sns.boxplot(data=natural_top_rows, x='Chl-a(mg/m2)', y='Field_camp', hue='Field_camp', dodge=False, ax=axes[0], linewidth=0.7, fliersize=1.5)

# Date progression boxplot
sns.boxplot(data=natural_top_rows, x='Chl-a(mg/m2)', y='Date', hue='Field_camp', dodge=False, ax=axes[1], linewidth=0.7, fliersize=1.5)

# Remove the legend
axes[0].get_legend().remove()
axes[1].get_legend().remove()

# Adjust layout
plt.tight_layout()
# %% Plot selected spectrums
spec_array[115:130].T.plot()
plt.legend([], [], frameon=False)

# add spectrums means plus minus std both radiance and transmittance
result = pd.concat([samp_array, spec_array], axis=1)

#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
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

#%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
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

#%% Season analyses only 2019 by date
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Filter out rows where Field_camp is CE2018_K043
samp_array = samp_array[samp_array['Field_camp'] != 'CE2018_K043']

# Convert Date column to datetime
samp_array['Date'] = pd.to_datetime(samp_array['Date']).dt.date

# Filter for natural rows
natural_rows = samp_array[samp_array['Location_label'] == 'natural']

# Create subplots with shared axes
fig, axes = plt.subplots(nrows=1, ncols=3, figsize=(15, 5), sharey='row', sharex='col')

# Define cut labels
cut_labels = ['bottom', 'middle', 'top']

# Plot for each cut label
for i, cut_label in enumerate(cut_labels):
    # Filter the DataFrame to include only rows where 'Cut_label' is the current cut label
    cut_rows = natural_rows[natural_rows['Cut_label'] == cut_label]

    # Date progression boxplot
    sns.boxplot(data=cut_rows, y='Date', x='Chl-a(mg/m2)', dodge=False, ax=axes[i], linewidth=0.7, fliersize=1.5, color='grey')
    axes[i].set_xlabel('')
    axes[i].set_ylabel('')
    axes[i].set_title('')
    axes[i].legend().remove()

# Adjust layout
plt.tight_layout()
plt.show()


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

#%% Plot perspex transmittance

trs_panels_array = trs_panels_array/100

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

#%% Plot community light cavity AK10

# # transect 6
# start_column = 0
# end_column = 25

# transect 2
start_column = 26
end_column = 34

# # ice cores
# start_column = 35
# end_column = 38

# Select rows to compute mean for cavities
com_light_mW_means = com_light_mW.iloc[0:100, start_column:end_column].mean(axis=1)
com_light_mW_std = com_light_mW.iloc[0:100, start_column:end_column].std(axis=1)

# compute mean corrected for Kd
com_light_mW_cav_means = np.exp(1.2*Kd_data['Kd(m-1).4'] + np.log(com_light_mW_means))
com_light_mW_cav_std = np.exp(1.2*Kd_data['Kd(m-1).4'] + np.log(com_light_mW_std))

com_light_mW_means.plot()
com_light_mW_cav_means.plot()

fig, ax1 = plt.subplots()
# Plotting the mean and standard deviation for the first DataFrame with the primary y-axis
# com_light_mW_cav_means = com_light_mW.iloc[0:100, start_column:end_column].mean(axis=1)
# com_light_mW_cav_std = com_light_mW.iloc[0:100, start_column:end_column].std(axis=1)
ax1.plot(com_light_mW_cav_means.index, com_light_mW_cav_means, label='Mean Spectra', color='dimgrey')
ax1.fill_between(com_light_mW_cav_means.index, com_light_mW_cav_means - com_light_mW_cav_std, com_light_mW_cav_means + com_light_mW_cav_std,
                 alpha=0.5, color='powderblue', label='Mean +/- Std Deviation')
ax1.set_xlabel('X-axis Label')
ax1.set_ylabel('Primary Y-axis Label', color='black')
ax1.tick_params(axis='y', labelcolor='black')
plt.show()
# Adjust layout
plt.tight_layout()

#%% Plot transmittance ice

# get solar data
trios_air_T2_AK10_means = trios_air_T2_AK10.mean(axis=1)
trios_air_T2_AK10_std = trios_air_T2.std(axis=1)

trios_air_T2_AK10_means_df = trios_air_T2_AK10_means.iloc[0:100].to_frame()
com_light_mW_cav_means_df = (com_light_mW_cav_means + com_light_mW_cav_std).iloc[0:100].to_frame()

# Perform row-wise division
ice_T = com_light_mW_cav_means_df.div(trios_air_T2_AK10_means_df)

filter_size = 6
filter_values = np.ones(filter_size) / filter_size

# Apply the filter to smooth the ice_T column
smoothed_ice_T = ice_T.apply(lambda x: convolve(x, filter_values, mode='same'), axis=0)

trios_air_T2_AK10_means_df.plot()
com_light_mW_cav_means_df.plot()
ice_T.plot()
smoothed_ice_T.plot(label='Mean Spectra', color='dimgrey')
plt.show()
# Adjust layout
plt.tight_layout()

#%% Plot panels modified community light

cropped = trs_panels_array.iloc[0:100]
com_light_mW_cav_means_df = com_light_mW_cav_means_df
com_light_mW_cav_means_df.plot()
cropped.plot()

type(cropped)

type(com_light_mW_cav_means_df)

trs_panels_array_com = cropped.mul(com_light_mW_cav_means_df.values.flatten(), axis=0)

trs_panels_array_com = trs_panels_array_com.rolling(window=3, axis=0).mean()

trs_panels_array_com = trs_panels_array_com * 1.3

for i, column in enumerate(trs_panels_array_com.columns):
    plt.plot(trs_panels_array_com[column], label=column, color=line_colors[i % len(line_colors)])  # Use modulo to cycle through colors

plt.xlabel('Index')
plt.ylabel('Values')

# Move legend outside plot
plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))

plt.show()
# Adjust layout
plt.tight_layout()

#%% Plot under panels light TRIOS

start_column = 0  # Assuming the first column index is 0
end_column = None  # Include all columns

# Assuming 'another_dataframe' is your other DataFrame of the same shape as trios_panels_mW
fig, ax1 = plt.subplots()

# Plot every 3rd column of trios_panels_mW
for i, column in enumerate(trios_panels_mW.columns[::3]):
    ax1.plot(trios_panels_mW[column], label=column, color=line_colors[i % len(line_colors)])

plt.xlabel('Index')
plt.ylabel('Values')

# Move legend outside plot
plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))

plt.show()
# Adjust layout
plt.tight_layout()

# Create a twin y-axis
ax2 = ax1.twinx()

# Plot every 3rd column of the other DataFrame with different colors
for i, column in enumerate(trios_panels_PFD.columns[::3]):
    ax2.plot(trios_panels_PFD[column], label=column, color=line_colors[i % len(line_colors)])

ax2.set_ylabel('Values (Other DataFrame)')
ax2.legend(loc='upper right')

plt.tight_layout()
plt.show()

# Move legend outside plot
plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))

#%% Plot under panels light
start_column = 0  # Assuming the first column index is 0
end_column = None  # Include all columns

# Assuming 'another_dataframe' is your other DataFrame of the same shape as trios_panels_mW
fig, ax1 = plt.subplots()

# Plot every 3rd column of trios_panels_mW
for i, column in enumerate(trios_panels_mW.columns[1::3]):
    ax1.plot(trios_panels_mW[column], label=column, color=line_colors[i % len(line_colors)])

ax1.set_xlabel('Index')
ax1.set_ylabel('Values')

plt.tight_layout()
plt.show()

# Create a twin y-axis
fig, ax2 = plt.subplots()

# Plot every 3rd column of the other DataFrame with different colors
for i, column in enumerate(trios_panels_PFD.columns[::2]):
    ax2.plot(trios_panels_PFD[column], label=column, color=line_colors[i % len(line_colors)])

ax2.set_ylabel('Values (Other DataFrame)')
ax2.legend(loc='upper right')

plt.tight_layout()
plt.show()

#%% TRIOS SOLAR IRRADIANCE Transects data
# Solar irradiance T6
# Plotting the mean and standard deviation for the first DataFrame with the primary y-axis
fig, ax1 = plt.subplots()
trios_air_T6_means = trios_air_T6.mean(axis=1)
trios_air_T6_std = trios_air_T6.std(axis=1)
ax1.plot(trios_air_T6_means.index, trios_air_T6_means, label='Mean Spectra', color='dimgrey')
ax1.fill_between(trios_air_T6_means.index, trios_air_T6_means - trios_air_T6_std, trios_air_T6_means + trios_air_T6_std,
                 alpha=0.5, color='gainsboro', label='Mean +/- Std Deviation')
ax1.set_xlabel('X-axis Label')
ax1.set_ylabel('Primary Y-axis Label', color='black')
ax1.tick_params(axis='y', labelcolor='black')

plt.title('Your Plot Title')
plt.tight_layout()
plt.show()

# Solar irradiance T2
# Plotting the mean and standard deviation for the first DataFrame with the primary y-axis
fig, ax1 = plt.subplots()
trios_air_T2_means = trios_air_T2.mean(axis=1)
trios_air_T2_std = trios_air_T2.std(axis=1)
ax1.plot(trios_air_T2_means.index, trios_air_T2_means, label='Mean Spectra', color='dimgrey')
ax1.fill_between(trios_air_T2_means.index, trios_air_T2_means - trios_air_T2_std, trios_air_T2_means + trios_air_T2_std,
                 alpha=0.5, color='powderblue', label='Mean +/- Std Deviation')
ax1.set_xlabel('X-axis Label')
ax1.set_ylabel('Primary Y-axis Label', color='black')
ax1.tick_params(axis='y', labelcolor='black')

plt.title('Your Plot Title')
plt.tight_layout()
plt.show()

#%% Under-ice TRIOS transects data
trios_water_T2 = trios_all_T.loc[:, trios_all_T.loc['Comment'] == 'T2'].loc['399.045907':'799.8880575']

trios_water_T2 = trios_water_T2.apply(pd.to_numeric, errors='coerce')

# Now you can perform slice indexing
trios_water_T2_means = trios_water_T2.mean(axis=1)
trios_water_T2_std = trios_water_T2.std(axis=1)

# Plotting the mean and standard deviation for the first DataFrame with the primary y-axis
fig, ax1 = plt.subplots()
ax1.plot(trios_water_T2_means.index, trios_water_T2_means, label='Mean Spectra', color='dimgrey')
ax1.fill_between(trios_water_T2_means.index, trios_water_T2_means - trios_water_T2_std, trios_water_T2_means + trios_water_T2_std,
                 alpha=0.5, color='powderblue', label='Mean +/- Std Deviation')
ax1.set_xlabel('X-axis Label')
ax1.set_ylabel('Primary Y-axis Label', color='black')
ax1.tick_params(axis='y', labelcolor='black')

plt.title('Your Plot Title')
plt.tight_layout()
plt.show()


#%% Calculate PFD for all data from (mW/m^2*nm)

# solar light natural#########################################################
trios_air_T2_means_cropped = trios_air_T2.iloc[:700].mean(axis=1)
trios_air_T2_std_cropped = trios_air_T2.iloc[:700].std(axis=1)

product = trios_air_T2_means_cropped.iloc[1:92].index.values * 0.00836 / 1000
trios_air_T2_means_PFD = trios_air_T2_means_cropped.iloc[1:92].mul(product, axis=0)
trios_air_T2_std_PFD = trios_air_T2_std_cropped.iloc[1:92].mul(product, axis=0)

# Community light natural##################################################

product = com_light_mW_cav_means.iloc[1:90].index.values * 0.00836 / 1000
com_light_PFD_cav_means = com_light_mW_cav_means.iloc[1:90].mul(product, axis=0)
com_light_PFD_cav_std = com_light_mW_cav_std.iloc[1:90].mul(product, axis=0)

# Community light natural shifted#########################################

product = trs_panels_array_com.iloc[1:90].index.values * 0.00836 / 1000
trs_panels_array_com_PFD = trs_panels_array_com.iloc[1:90].mul(product, axis=0)

# under-ice PAR natural######################################

# product = trios_water_T2_means.values.index.values * 0.00836 / 1000
trios_water_T2_means_PFD = trios_water_T2_means.iloc[1:90].mul(product, axis=0)
trios_water_T2_std_PFD = trios_water_T2_std.iloc[1:90].mul(product, axis=0)


# under-ice PAR artificial################################################
under_trios_panels_mW_all = trios_panels_mW.iloc[:, 1::3].copy()
under_trios_panels_mW_mean = trios_panels_mW.iloc[:, 1::3].copy().mean(axis=1)
under_trios_panels_mW_std = trios_panels_mW.iloc[:, 1::3].copy().std(axis=1)
product = under_trios_panels_mW_mean.iloc[1:92].index.values * 0.00836 / 1000
under_trios_panels_PFD_all = under_trios_panels_mW_all.iloc[1:92].mul(product, axis=0)
under_trios_panels_PFD_mean = under_trios_panels_mW_mean.iloc[1:92].mul(product, axis=0)
under_trios_panels_PFD_std = under_trios_panels_mW_std.iloc[1:92].mul(product, axis=0)

# Solar light artificial################################################

trios_panels_mW_mean = trios_panels_mW.iloc[:, ::3].copy().mean(axis=1)
trios_panels_mW_std = trios_panels_mW.iloc[:, ::3].copy().std(axis=1)
product = trios_panels_mW_mean.iloc[1:92].index.values * 0.00836 / 1000
trios_panel_mean_PFD = trios_panels_mW_mean.iloc[1:92].mul(product, axis=0)
trios_panel_std_PFD = trios_panels_mW_std.iloc[1:92].mul(product, axis=0)

#PRINT

print(trios_air_T2_means_PFD.sum(axis=0), trios_air_T2_std_PFD.sum(axis=0))
print(com_light_PFD_cav_means.sum(axis=0), com_light_PFD_cav_std.sum(axis=0))
print(trs_panels_array_com_PFD.sum(axis=0), trs_panels_array_com_PFD.sum(axis=0).mean(),trs_panels_array_com_PFD.sum(axis=0).std())
print(trios_water_T2_means_PFD.sum(axis=0), trios_water_T2_std_PFD.sum(axis=0))
print(under_trios_panels_PFD_all.sum(axis=0),under_trios_panels_PFD_mean.sum(axis=0), under_trios_panels_PFD_std.sum(axis=0))

# percentage reduction in light vs percentage reduction in biomass

natural_bottoms = samp_array[(samp_array['Location_label'] == 'natural') & (samp_array['Cut_label'] == 'bottom') & (samp_array['Field_camp'] == 'CE2019_K043')]
natural_std_chl_a = natural_bottoms['Chl-a(mg/m2)'].std()
natural_mean_chl_a = natural_bottoms['Chl-a(mg/m2)'].mean()

panels_bottoms = samp_array[(samp_array['Surface_desc'] == 'panel') & (samp_array['Cut_label'] == 'bottom')]
panel_std_chl_a = panels_bottoms['Chl-a(mg/m2)'].std()
panel_mean_chl_a = panels_bottoms['Chl-a(mg/m2)'].mean()

print(natural_mean_chl_a,natural_std_chl_a,panel_mean_chl_a,panel_std_chl_a)

# middle
natural_middle = samp_array[(samp_array['Location_label'] == 'natural') & (samp_array['Cut_label'] == 'middle') & (samp_array['Field_camp'] == 'CE2019_K043')]
natural_std_chl_amiddle = natural_middle['Chl-a(mg/m2)'].std()
natural_mean_chl_amiddle = natural_middle['Chl-a(mg/m2)'].mean()

panels_middle = samp_array[(samp_array['Surface_desc'] == 'panel') & (samp_array['Cut_label'] == 'middle')]
panel_std_chl_amiddle = panels_middle['Chl-a(mg/m2)'].std()
panel_mean_chl_amiddle = panels_middle['Chl-a(mg/m2)'].mean()

print(natural_mean_chl_amiddle,natural_std_chl_amiddle,panel_mean_chl_amiddle,panel_std_chl_amiddle)
# top
natural_top = samp_array[(samp_array['Location_label'] == 'natural') & (samp_array['Cut_label'] == 'top') & (samp_array['Field_camp'] == 'CE2019_K043')]
natural_std_chl_atop = natural_top['Chl-a(mg/m2)'].std()
natural_mean_chl_atop = natural_top['Chl-a(mg/m2)'].mean()

panels_top = samp_array[(samp_array['Surface_desc'] == 'panel') & (samp_array['Cut_label'] == 'top')]
panel_std_chl_atop = panels_top['Chl-a(mg/m2)'].std()
panel_mean_chl_atop= panels_top['Chl-a(mg/m2)'].mean()

print(natural_mean_chl_atop,natural_std_chl_atop,panel_mean_chl_atop,panel_std_chl_atop)

# abovetop
natural_abovetop = samp_array[(samp_array['Location_label'] == 'natural') & (samp_array['Cut_label'] == 'abovetop') & (samp_array['Field_camp'] == 'CE2019_K043')]
natural_std_chl_aabovetop = natural_abovetop['Chl-a(mg/m2)'].std()
natural_mean_chl_aabovetop = natural_abovetop['Chl-a(mg/m2)'].mean()

panels_abovetop = samp_array[(samp_array['Surface_desc'] == 'panel') & (samp_array['Cut_label'] == 'abovetop')]
panel_std_chl_aabovetop = panels_abovetop['Chl-a(mg/m2)'].std()
panel_mean_chl_aabovetop= panels_abovetop['Chl-a(mg/m2)'].mean()

print(natural_mean_chl_atop,natural_std_chl_aabovetop,panel_mean_chl_aabovetop,panel_std_chl_aabovetop)


# Remove NaN values before performing t-tests
natural_bottoms_clean = natural_bottoms['Chl-a(mg/m2)'].dropna()
panels_bottoms_clean = panels_bottoms['Chl-a(mg/m2)'].dropna()
natural_middle_clean = natural_middle['Chl-a(mg/m2)'].dropna()
panels_middle_clean = panels_middle['Chl-a(mg/m2)'].dropna()
natural_top_clean = natural_top['Chl-a(mg/m2)'].dropna()
panels_top_clean = panels_top['Chl-a(mg/m2)'].dropna()
natural_abovetop_clean = natural_abovetop['Chl-a(mg/m2)'].dropna()
panels_abovetop_clean = panels_abovetop['Chl-a(mg/m2)'].dropna()

# Perform t-tests
t_statistic, p_value = stats.ttest_ind(natural_bottoms_clean, panels_bottoms_clean, equal_var=False)
print("T-statistic:", t_statistic)
print("P-value:", p_value)

t_statistic, p_value = stats.ttest_ind(panels_middle_clean, natural_middle_clean, equal_var=False)
print("T-statistic:", t_statistic)
print("P-value:", p_value)

t_statistic, p_value = stats.ttest_ind(panels_top_clean, natural_top_clean, equal_var=False)
print("T-statistic:", t_statistic)
print("P-value:", p_value)

t_statistic, p_value = stats.ttest_ind(panels_abovetop_clean, natural_abovetop_clean, equal_var=False)
print("T-statistic:", t_statistic)
print("P-value:", p_value)

# %%
# Remove NaN values before performing t-tests
natural_bottoms_clean = natural_bottoms['Fuco:chla'].dropna()
panels_bottoms_clean = panels_bottoms['Fuco:chla'].dropna()
natural_middle_clean = natural_middle['Fuco:chla'].dropna()
panels_middle_clean = panels_middle['Fuco:chla'].dropna()
natural_top_clean = natural_top['Fuco:chla'].dropna()
panels_top_clean = panels_top['Fuco:chla'].dropna()
natural_abovetop_clean = natural_abovetop['Fuco:chla'].dropna()
panels_abovetop_clean = panels_abovetop['Fuco:chla'].dropna()

# Perform t-tests
t_statistic, p_value = stats.ttest_ind(natural_bottoms_clean, panels_bottoms_clean, equal_var=False)
print("T-statistic:", t_statistic)
print("P-value:", p_value)

t_statistic, p_value = stats.ttest_ind(panels_middle_clean, natural_middle_clean, equal_var=False)
print("T-statistic:", t_statistic)
print("P-value:", p_value)

t_statistic, p_value = stats.ttest_ind(panels_top_clean, natural_top_clean, equal_var=False)
print("T-statistic:", t_statistic)
print("P-value:", p_value)

t_statistic, p_value = stats.ttest_ind(panels_abovetop_clean, natural_abovetop_clean, equal_var=False)
print("T-statistic:", t_statistic)
print("P-value:", p_value)
# %% OBSERVATIONS BY CORE SECTIONS
# total natural and panels

fig, axes = plt.subplots(nrows=2, ncols=2)

# add row condition to keep only
condition_2019 = samp_array['Field_camp'] == 'CE2019_K043'  # Modify this condition as per your requirement
condition_2018 = samp_array['Field_camp'] == 'CE2018_K043'  # Modify this condition as per your requirement

# Filter the DataFrame based on the condition
filtered_data_2019 = samp_array[condition_2019]
filtered_data_2018 = samp_array[condition_2018]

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

# Adjust layout
plt.tight_layout()

# only natural 2018
natural_rows = filtered_data_2018[filtered_data_2018['Location_label'] == 'natural']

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

def extract_first_three_letters(index):
    return index[:3]

# multiply by volume
filtered_data_2018['Chl-a(ug/L)'] = filtered_data_2018['Chl-a(ug/L)'].mul(0.4167)
# Group by the first three letters of the index name and sum the rows
summed_data_2018 = filtered_data_2018.groupby(extract_first_three_letters).sum()
summed_data_2018['Chl-a(ug/L)'] = summed_data_2018['Chl-a(ug/L)'].div(0.4167 * 10)
mean_chl = summed_data_2018['Chl-a(ug/L)'].mean()
std_chl = summed_data_2018['Chl-a(ug/L)'].std()
print(mean_chl, std_chl)


# only natural 2019
natural_rows_2019 = filtered_data_2019[filtered_data_2019['Location_label'] == 'natural']

fig, axes = plt.subplots(nrows=2, ncols=2)
ax1 = sns.boxplot(data=natural_rows_2019, x='Chl-a(mg/m2)', y='Cut_label', hue='Cut_label', palette='Greys_r', order=core_sections, dodge=False,
            ax=axes[0, 0], linewidth=0.6, fliersize=1.7)
ax2 = sns.boxplot(data=natural_rows_2019, x='PPC:PSC', y='Cut_label', hue='Cut_label', palette='Greys_r', order=core_sections, dodge=False,
            ax=axes[0, 1], linewidth=0.6, fliersize=1.7)
ax3 = sns.boxplot(data=natural_rows_2019, x='DD+DT:chla', y='Cut_label', hue='Cut_label', palette='Greys_r', order=core_sections, dodge=False,
            ax=axes[1, 0], linewidth=0.6, fliersize=1.7)
ax4 = sns.boxplot(data=natural_rows_2019, x='Fuco:chla', y='Cut_label', hue='Cut_label', palette='Greys_r', order=core_sections, dodge=False,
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


def extract_first_three_letters(index):
    return index[:3]

natural_rows_2019 = natural_rows_2019[~natural_rows_2019.index.str.contains('top2')]

# Count the occurrences of each unique set of the first 3 letters in the index names
letter_counts = natural_rows_2019.index.str[:3].value_counts()
# Get the index names where the first 3 letters appear only once
unique_first_three = letter_counts[letter_counts == 1].index
# Filter out rows where the first 3 letters appear only once
natural_rows_2019 = natural_rows_2019[~natural_rows_2019.index.str[:3].isin(unique_first_three)]

# multiply by volume
ug_col_2019 = natural_rows_2019['Chl-a(ug/L)'].mul(0.4167)
# Group by the first three letters of the index name and sum the rows
summed_data_2019 = ug_col_2019.groupby(extract_first_three_letters).sum()
# Calculate natural values from summed data
summed_data_2019_natural = summed_data_2019.div(0.4167 * 3)

# Calculate mean and standard deviation
mean_chl_natural = summed_data_2019_natural.mean()
std_chl_natural = summed_data_2019_natural.std()

print("Mean Chl-a (ug/L) - Natural:", mean_chl_natural)
print("Standard Deviation Chl-a (ug/L) - Natural:", std_chl_natural)


# only panels 2019
panels_rows_2019 = samp_array[samp_array['Location_label'] != 'natural']
fig, axes = plt.subplots(nrows=2, ncols=2)
ax1 = sns.boxplot(data=panels_rows_2019, x='Chl-a(mg/m2)', y='Cut_label', hue='Cut_label', palette='Greys_r', fliersize=0,
            order=core_sections, dodge=False, ax=axes[0, 0], linewidth=0.6)
# Add in points to show each observation
sns.stripplot(x='Chl-a(mg/m2)', y='Cut_label', data=panels_rows_2019,
              size=4, hue='Location_label', palette=panels_palette, order=core_sections, alpha=0.6, linewidth=0, ax=axes[0, 0])
ax2 =sns.boxplot(data=panels_rows_2019, x='PPC:PSC', y='Cut_label', hue='Cut_label', palette='Greys_r', fliersize=0,
            order=core_sections, dodge=False, ax=axes[0, 1], linewidth=0.6)
# Add in points to show each observation
sns.stripplot(x='PPC:PSC', y='Cut_label', data=panels_rows_2019, size=4, hue='Location_label', palette=panels_palette,
            order=core_sections, linewidth=0,  alpha=0.6, ax=axes[0, 1])
ax3 = sns.boxplot(data=panels_rows_2019, x='DD+DT:chla', y='Cut_label', hue='Cut_label', palette='Greys_r', fliersize=0,
            order=core_sections, dodge=False, ax=axes[1, 0], linewidth=0.6)
# Add in points to show each observation
sns.stripplot(x='DD+DT:chla', y='Cut_label', data=panels_rows_2019,
              size=4, hue='Location_label', palette=panels_palette,
              order=core_sections, linewidth=0,  alpha=0.6, ax=axes[1, 0])
# Add in points to show each observation
ax4 = sns.boxplot(data=panels_rows_2019, x='Fuco:chla', y='Cut_label', hue='Cut_label', palette='Greys_r', fliersize=0,
            order=core_sections, dodge=False, ax=axes[1, 1], linewidth=0.6)
sns.stripplot(x='Fuco:chla', y='Cut_label', data=panels_rows_2019, size=4, hue='Location_label', palette=panels_palette,
              order=core_sections, linewidth=0,  alpha=0.6, ax=axes[1, 1])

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

panels_rows_2019 = panels_rows_2019[~panels_rows_2019.index.str.contains('top2')]

# Count the occurrences of each unique set of the first 3 letters in the index names
letter_counts = panels_rows_2019.index.str[:3].value_counts()
# Get the index names where the first 3 letters appear only once
unique_first_three = letter_counts[letter_counts == 1].index
# Filter out rows where the first 3 letters appear only once
panels_rows_2019 = panels_rows_2019[~panels_rows_2019.index.str[:3].isin(unique_first_three)]

# multiply by volume
panels_ug_col_2019 = panels_rows_2019['Chl-a(ug/L)'].mul(0.4167)
# Group by the first three letters of the index name and sum the rows
panels_summed_data_2019 = panels_ug_col_2019.groupby(extract_first_three_letters).sum()
# Calculate natural values from summed data
panels_summed_data_2019= panels_summed_data_2019.div(0.4167 * 3)

# Calculate mean and standard deviation
mean_chl_panels = panels_summed_data_2019.mean()
std_chl_panels = panels_summed_data_2019.std()

print("Mean Chl-a (ug/L) - panels:", mean_chl_panels)
print("Standard Deviation Chl-a (ug/L) - panels:", std_chl_panels)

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

# %% OBSERVATIONS BY LIGHT TREATMENTS FUCO:CHLA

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

# %% TRANSECT cores 6 stats
# KDE plots
sns.kdeplot(data=samp_array, x='Chl-a(mg/m2)', hue=samp_array['Location_label', 'Cut_label'], multiple="stack", )

transect6 = samp_array.tail(14)
transect6 = transect6.drop(labels=['C85mid', 'C85top', 'C90mid', 'C90top'], axis=0)
sns.kdeplot(data=transect6, x='Chl-a(mg/m2)',
            fill=True, common_norm=False, palette="crest",
            alpha=.5, linewidth=0)
# %% TriOS all data processing
trios_all_T


# %% Prepare datasets linear regression HI
ln_folder_in = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\regress")
ln_folder_out = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\regress\ln_regress_onlybot")

ln_chla_spectra = pd.concat([samp_array, idx_array], axis=1)
ln_chla_spectra = pd.concat([ln_chla_spectra, np.log(ln_chla_spectra['Chl-a(mg/m2)']).rename('logChl-a(mg/m2)')],
                            axis=1)
ln_chla_spectra.to_csv(ln_folder_out / "ln_chla_idx_new.csv")

ln_dddt_spectra = pd.concat([samp_array_acp, idx_array_acp], axis=1)
ln_dddt_spectra.to_csv(ln_folder_out / "ln_dddt_idx_new.csv")

ln_pcsc_spectra = pd.concat([samp_array_acp, idx_array_acp], axis=1)
ln_pcsc_spectra.to_csv(ln_folder_out / "ln_pcsc_idx_new.csv")

ln_fuc_spectra = pd.concat([samp_array_fuc, idx_array_fuc], axis=1)
ln_fuc_spectra.to_csv(ln_folder_out / "ln_fuc_idx_new.csv")


# %% Prepare datasets RFM
rfm_folder_in = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\regress")
rfm_folder_out = Path(r"D:\2019_Cape_Evans_data\2018-19_processed_data\regress\ln_regress")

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
